# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pure dewarping adapted from CZUR-Developer/czur_doc (Apache-2.0).

The CZUR-Research/czur_doc_dewarp model predicts output-to-source UV.
"""

import paddle
import paddle.nn as nn
import paddle.nn.functional as F

from ._config import CzurDocDewarpConfig


class LayerNorm2D(nn.Layer):
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(channels, epsilon=eps)

    def forward(self, x):
        return self.norm(x.transpose([0, 2, 3, 1])).transpose([0, 3, 1, 2])


class DirectLayerNorm2D(nn.LayerNorm):
    """The ConvNeXt checkpoint stores the affine parameters on the layer itself."""

    def __init__(self, channels):
        super().__init__(channels, epsilon=1e-6)

    def forward(self, x):
        return super().forward(x.transpose([0, 2, 3, 1])).transpose([0, 3, 1, 2])


class GlobalResponseNorm(nn.Layer):
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = self.create_parameter(
            [channels], default_initializer=nn.initializer.Constant(0.0)
        )
        self.bias = self.create_parameter(
            [channels], default_initializer=nn.initializer.Constant(0.0)
        )

    def forward(self, x):
        # x is channels-last, matching timm's ConvNeXtV2 implementation.
        x_g = paddle.sqrt(paddle.sum(paddle.square(x), axis=[1, 2], keepdim=True))
        x_n = x_g / (paddle.mean(x_g, axis=-1, keepdim=True) + self.eps)
        return (
            x
            + self.bias.reshape([1, 1, 1, -1])
            + self.weight.reshape([1, 1, 1, -1]) * x * x_n
        )


class GlobalResponseNormMlp(nn.Layer):
    def __init__(self, channels: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(channels, hidden)
        self.act = nn.GELU()
        self.grn = GlobalResponseNorm(hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.grn(x)
        return self.fc2(x)


class ConvNeXtBlock(nn.Layer):
    def __init__(self, channels: int):
        super().__init__()
        self.conv_dw = nn.Conv2D(channels, channels, 7, padding=3, groups=channels)
        self.norm = nn.LayerNorm(channels, epsilon=1e-6)
        self.mlp = GlobalResponseNormMlp(channels, channels * 4)

    def forward(self, x):
        y = self.conv_dw(x).transpose([0, 2, 3, 1])
        y = self.mlp(self.norm(y)).transpose([0, 3, 1, 2])
        return x + y


class ConvNeXtStage(nn.Layer):
    def __init__(self, incoming: int, channels: int, depth: int, first: bool = False):
        super().__init__()
        self.downsample = (
            nn.Identity()
            if first
            else nn.Sequential(
                DirectLayerNorm2D(incoming), nn.Conv2D(incoming, channels, 2, stride=2)
            )
        )
        self.blocks = nn.Sequential(*[ConvNeXtBlock(channels) for _ in range(depth)])

    def forward(self, x):
        return self.blocks(self.downsample(x))


class ConvNeXtBackbone(nn.Layer):
    def __init__(self, dims, depths):
        super().__init__()
        self.stem_0 = nn.Conv2D(3, dims[0], 4, stride=4)
        self.stem_1 = DirectLayerNorm2D(dims[0])
        # Match the flattened timm feature extractor keys in model.safetensors.
        self.stages_0 = ConvNeXtStage(dims[0], dims[0], depths[0], first=True)
        self.stages_1 = ConvNeXtStage(dims[0], dims[1], depths[1])
        self.stages_2 = ConvNeXtStage(dims[1], dims[2], depths[2])
        self.stages_3 = ConvNeXtStage(dims[2], dims[3], depths[3])

    def forward(self, x):
        x1 = self.stages_0(self.stem_1(self.stem_0(x)))
        x2 = self.stages_1(x1)
        x3 = self.stages_2(x2)
        return x1, x2, x3, self.stages_3(x3)


class LightConvNeXtBlock(nn.Layer):
    def __init__(self, channels: int, expansion: int = 2):
        super().__init__()
        hidden = channels * expansion
        self.dwconv = nn.Conv2D(channels, channels, 3, padding=1, groups=channels)
        self.norm = LayerNorm2D(channels)
        self.pwconv1 = nn.Conv2D(channels, hidden, 1)
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv2D(hidden, channels, 1)

    def forward(self, x):
        residual = x
        x = self.dwconv(x)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        return residual + x


class UpFuseBlock(nn.Layer):
    def __init__(self, incoming: int, skip: int, outgoing: int):
        super().__init__()
        self.project = nn.Sequential(
            nn.Conv2D(incoming + skip, outgoing, 1, bias_attr=False),
            LayerNorm2D(outgoing),
            nn.GELU(),
        )
        self.refine = LightConvNeXtBlock(outgoing, 2)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.refine(self.project(paddle.concat([x, skip], axis=1)))


class Attention(nn.Layer):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        qkv = self.qkv(x).reshape([0, 0, 3, self.heads, self.head_dim])
        q, k, v = paddle.unstack(qkv.transpose([2, 0, 3, 1, 4]), axis=0)
        attn = F.softmax(paddle.matmul(q, k, transpose_y=True) * self.scale, axis=-1)
        output = paddle.matmul(attn, v).transpose([0, 2, 1, 3])
        return self.proj(output.flatten(2))


class SpatialDecoderBlock(nn.Layer):
    def __init__(self, dim, heads, grid_size, kernel_size):
        super().__init__()
        self.grid_size = grid_size
        self.dim = dim
        self.norm1 = nn.LayerNorm(dim, epsilon=1e-6)
        self.attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim, epsilon=1e-6)
        self.mlp = nn.Sequential(
            ("fc1", nn.Linear(dim, dim * 4)),
            ("act", nn.GELU()),
            ("fc2", nn.Linear(dim * 4, dim)),
        )
        self.local_norm = nn.LayerNorm(dim, epsilon=1e-6)
        self.local_conv = nn.Conv2D(
            dim, dim, kernel_size, padding=kernel_size // 2, groups=dim
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        local = self.local_norm(x).transpose([0, 2, 1])
        local = local.reshape([-1, self.dim, self.grid_size, self.grid_size])
        return x + self.local_conv(local).flatten(2).transpose([0, 2, 1])


class CzurDocDewarpNet(nn.Layer):
    """Map a batch of FP32 RGB images in [0, 1] to pixel-centered inverse UV."""

    def __init__(self, config=CzurDocDewarpConfig()):
        super().__init__()
        self.input_size = config.input_size
        self.uv_size = config.uv_size
        self.patch_size = config.patch_size
        self.grid_size = self.input_size // self.patch_size
        dims = config.backbone_dims
        c1, c2, c3, c4 = config.unet_channels
        self.backbone = ConvNeXtBackbone(dims, config.backbone_depths)
        self.deep_project = nn.Sequential(
            nn.Conv2D(dims[3], c4, 1, bias_attr=False),
            LayerNorm2D(c4),
            nn.GELU(),
            LightConvNeXtBlock(c4),
        )
        self.up3 = UpFuseBlock(c4, dims[2], c3)
        self.up2 = UpFuseBlock(c3, dims[1], c2)
        self.up1 = UpFuseBlock(c2, dims[0], c1)
        token_stride = self.patch_size // 4
        self.unet_to_tokens = nn.Conv2D(
            c1, config.encoder_token_dim, token_stride, stride=token_stride
        )
        embed = config.decoder_embed_dim
        self.decoder_embed = nn.Linear(config.encoder_token_dim, embed)
        # The fixed positional embedding is included in the original weights.
        self.decoder_pos_embed = self.create_parameter([1, self.grid_size**2, embed])
        self.decoder_blocks = nn.LayerList(
            [
                SpatialDecoderBlock(
                    embed,
                    config.decoder_num_heads,
                    self.grid_size,
                    config.decoder_local_kernel,
                )
                for _ in range(config.decoder_depth)
            ]
        )
        self.decoder_norm = nn.LayerNorm(embed, epsilon=1e-6)
        self.decoder_pred = nn.Linear(embed, self.patch_size**2 * 2)

        # The Hugging Face checkpoint stores the sampling grid and both
        # normalization constants alongside the trained parameters.
        axis = paddle.arange(self.uv_size, dtype="float32")
        y, x = paddle.meshgrid(axis, axis)
        self.register_buffer(
            "identity_pix_128", paddle.stack([x, y], axis=-1).unsqueeze(0)
        )
        self.register_buffer(
            "input_mean",
            paddle.to_tensor([0.485, 0.456, 0.406], dtype="float32").reshape(
                [1, 3, 1, 1]
            ),
        )
        self.register_buffer(
            "input_std",
            paddle.to_tensor([0.229, 0.224, 0.225], dtype="float32").reshape(
                [1, 3, 1, 1]
            ),
        )

    @classmethod
    def from_safetensors(cls, weights_path):
        """Load the complete CZUR-Research/czur_doc_dewarp model.safetensors."""
        from safetensors import safe_open

        with safe_open(str(weights_path), framework="np") as weights:
            keys = set(weights.keys())
            if not any(k.startswith("geometry.") for k in keys):
                raise ValueError(
                    f"No CzurDoc-Dewarp geometry weights in {weights_path}"
                )
            model = cls()
            params = model.state_dict()
            expected = {"geometry." + name for name in params}
            if keys != expected:
                raise ValueError(
                    f"Invalid CzurDoc-Dewarp weights. Missing {sorted(expected - keys)}, "
                    f"unexpected {sorted(keys - expected)}"
                )
            linear_weights = {
                f"{name}.weight"
                for name, layer in model.named_sublayers()
                if isinstance(layer, nn.Linear)
            }
            for name, param in params.items():
                array = weights.get_tensor("geometry." + name)
                # Torch and Paddle transpose Linear weights, even square projections.
                if name in linear_weights:
                    array = array.T.copy()
                if tuple(param.shape) != array.shape:
                    raise ValueError(
                        f"Expected geometry.{name} with shape {tuple(param.shape)}, got {array.shape}"
                    )
                param.set_value(array)
        model.eval()
        return model

    def forward(self, rgb):
        features = self.backbone((rgb - self.input_mean) / self.input_std)
        unet = self.deep_project(features[3])
        unet = self.up3(unet, features[2])
        unet = self.up2(unet, features[1])
        unet = self.up1(unet, features[0])
        tokens = self.unet_to_tokens(unet).flatten(2).transpose([0, 2, 1])
        decoded = self.decoder_embed(tokens) + self.decoder_pos_embed
        for block in self.decoder_blocks:
            decoded = block(decoded)
        patches = self.decoder_pred(self.decoder_norm(decoded))

        # Reassemble the two displacement channels from the decoder patches.
        g, p = self.grid_size, self.patch_size
        flow = patches.reshape([-1, g, g, p, p, 2]).transpose([0, 5, 1, 3, 2, 4])
        flow = flow.reshape([-1, 2, self.input_size, self.input_size])
        delta = F.interpolate(
            flow,
            size=[self.uv_size, self.uv_size],
            mode="bilinear",
            align_corners=False,
        ).transpose([0, 2, 3, 1])
        delta = (delta * (self.uv_size / self.input_size)).astype("float32")
        return (self.identity_pix_128 + delta + 0.5) * (2.0 / self.uv_size) - 1.0
