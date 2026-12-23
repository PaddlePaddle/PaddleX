---
comments: true
---

# 文本图像矫正模块使用教程

## 一、概述

文本图像矫正模块通过几何变换校正文档图像中的弯曲、倾斜和透视变形，便于后续文字识别。模块提供 `UVDoc` 和 `CzurDoc-Dewarp` 两个独立的模型。使用 `model_name` 选择模型，使用 `engine` 选择推理引擎。

## 二、支持模型列表

> 推理耗时仅统计模型推理过程，不含前后处理。表中 `-` 表示暂无对应测试数据。

<table>
<thead>
<tr>
<th>模型</th><th>模型下载链接</th>
<th>CER </th>
<th>GPU推理耗时（ms）<br/>[常规模式 / 高性能模式]</th>
<th>CPU推理耗时（ms）<br/>[常规模式 / 高性能模式]</th>
<th>模型存储大小（MB）</th>
<th>介绍</th>
</tr>
</thead>
<tbody>
<tr>
<td>UVDoc</td>
<td><a href="https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/UVDoc_infer.tar">推理模型</a>/<a href="https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/UVDoc_pretrained.pdparams">训练模型</a></td>
<td>0.179</td>
<td>19.05 / 19.05</td>
<td>- / 869.82</td>
<td>30.3</td>
<td>高精度文本图像矫正模型</td>
</tr>
<tr>
<td>CzurDoc-Dewarp</td>
<td><a href="https://huggingface.co/CZUR-Research/czur_doc_dewarp/tree/main">静态图模型</a> / <a href="https://huggingface.co/CZUR-Research/czur_doc_dewarp/resolve/main/model.safetensors">动态图权重</a></td>
<td>-</td>
<td>- / -</td>
<td>- / -</td>
<td>99.4（静态图）/ 99.0（动态图）</td>
<td>文档展平模型，适用于已裁剪的弯曲书页或文档。输出与原图尺寸一致，越界区域填白。</td>
</tr>
</tbody>
</table>

<strong>UVDoc 测试环境</strong>

  <ul>
      <li><b>性能测试环境</b>
          <ul>
              <li><strong>测试数据集：</strong><a href="https://www3.cs.stonybrook.edu/~cvl/docunet.html">DocUNet benchmark</a>数据集。</li>
              <li><strong>硬件配置：</strong>
                  <ul>
                      <li>GPU：NVIDIA Tesla T4</li>
                      <li>CPU：Intel Xeon Gold 6271C @ 2.60GHz</li>
                  </ul>
              </li>
              <li><strong>软件环境：</strong>
                  <ul>
                      <li>Ubuntu 20.04 / CUDA 11.8 / cuDNN 8.9 / TensorRT 8.6.1.6</li>
                      <li>paddlepaddle 3.0.0 / paddlex 3.0.3</li>
                  </ul>
              </li>
          </ul>
      </li>
      <li><b>推理模式说明</b></li>
  </ul>

<table border="1">
    <thead>
        <tr>
            <th>模式</th>
            <th>GPU配置</th>
            <th>CPU配置</th>
            <th>加速技术组合</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>常规模式</td>
            <td>FP32精度 / 无TRT加速</td>
            <td>FP32精度 / 8线程</td>
            <td>PaddleInference</td>
        </tr>
        <tr>
            <td>高性能模式</td>
            <td>选择先验精度类型和加速策略的最优组合</td>
            <td>FP32精度 / 8线程</td>
            <td>选择先验最优后端（Paddle/OpenVINO/TRT等）</td>
        </tr>
    </tbody>
</table>

## 三、快速集成

请参考 [PaddleX 本地安装教程](../../../installation/installation.md) 安装 PaddleX，并将[示例图片](https://paddle-model-ecology.bj.bcebos.com/paddlex/imgs/demo_image/doc_test.jpg)保存为 `doc_test.jpg`。以下两个示例可以独立运行。

### UVDoc

使用 `UVDoc` 时，PaddleX 会自动获取模型文件。默认优先从 Hugging Face 下载，也可以通过环境变量 `PADDLE_PDX_MODEL_SOURCE` 选择 `huggingface`、`aistudio`、`bos` 或 `modelscope`。

```python
from paddlex import create_model

model = create_model(model_name="UVDoc")
for res in model.predict("doc_test.jpg", batch_size=1):
    res.print()
    res.save_to_img(save_path="./output/UVDoc.png")
```

### CzurDoc-Dewarp

`CzurDoc-Dewarp` 只进行文档展平，不执行自动裁剪或外观增强。若照片中包含页面以外的背景，建议先裁剪出页面。

首次运行时，PaddleX 会从 Hugging Face 仓库 [CZUR-Research/czur_doc_dewarp](https://huggingface.co/CZUR-Research/czur_doc_dewarp) 自动下载所选引擎需要的文件。后续运行会复用缓存。默认使用 Paddle 静态图。

```python
from paddlex import create_model

model = create_model(model_name="CzurDoc-Dewarp")
for res in model.predict("doc_test.jpg", batch_size=1):
    res.print()
    res.save_to_img(save_path="./output/CzurDoc-Dewarp.png")
```

使用动态图时，请安装 `safetensors` 并在 `create_model()` 中设置 `engine="paddle_dynamic"`。静态图和动态图分别缓存到 `~/.paddlex/official_models/CzurDoc-Dewarp` 和 `~/.paddlex/official_models/CzurDoc-Dewarp_safetensors`。可用 `PADDLE_PDX_CACHE_HOME` 更改默认缓存根目录。

如需离线部署，可点击下表中的文件名手动下载，将同一行的文件放入同一目录。

| 推理引擎 | 所需文件 |
| --- | --- |
| Paddle 静态图（`paddle_static`） | [`inference.yml`](https://huggingface.co/CZUR-Research/czur_doc_dewarp/resolve/main/inference.yml)、[`inference.json`](https://huggingface.co/CZUR-Research/czur_doc_dewarp/resolve/main/inference.json)、[`inference.pdiparams`](https://huggingface.co/CZUR-Research/czur_doc_dewarp/resolve/main/inference.pdiparams) |
| Paddle 动态图（`paddle_dynamic`） | [`inference.yml`](https://huggingface.co/CZUR-Research/czur_doc_dewarp/resolve/main/inference.yml)、[`model.safetensors`](https://huggingface.co/CZUR-Research/czur_doc_dewarp/resolve/main/model.safetensors) |

也可以使用 Hugging Face 命令行工具，按需运行以下命令之一。

```bash
# Paddle 静态图
hf download CZUR-Research/czur_doc_dewarp inference.yml inference.json inference.pdiparams \
    --local-dir output/CzurDoc-Dewarp

# Paddle 动态图
hf download CZUR-Research/czur_doc_dewarp inference.yml model.safetensors \
    --local-dir output/CzurDoc-Dewarp
```

在 `create_model()` 中设置 `model_dir="output/CzurDoc-Dewarp"` 即可使用本地文件。目录中同时包含两种格式时，默认优先使用静态图。

### 推理结果

处理 `doc_test.jpg` 时，两个模型的 `res.print()` 都会显示以下字段。

```text
{'res': {'input_path': 'doc_test.jpg', 'page_index': None, 'doctr_img': '...'}}
```

- `input_path` 表示输入图像的路径。
- `page_index` 表示页码索引，输入单张图片时为 `None`。
- `res["doctr_img"]` 是矫正后的 RGB 图像。打印时用 `...` 省略像素数据。可用 `res.save_to_img()` 保存图像，或用 `res.save_to_json()` 保存预测结果。

下图展示了 `UVDoc` 对示例图片的矫正结果。

<img src="https://raw.githubusercontent.com/cuicheng01/PaddleX_doc_images/refs/heads/main/images/modules/image_unwarp/doc_test_res.jpg">

### 接口说明

通过 `create_model()` 创建图像矫正模型时，可设置以下参数。

<table>
<thead>
<tr>
<th>参数</th>
<th>参数说明</th>
<th>参数类型</th>
<th>可选项</th>
<th>默认值</th>
</tr>
</thead>
<tr>
<td><code>model_name</code></td>
<td>模型名称（必填）</td>
<td><code>str</code></td>
<td><code>UVDoc</code>、<code>CzurDoc-Dewarp</code></td>
<td>无</td>
</tr>
<tr>
<td><code>model_dir</code></td>
<td>模型文件目录</td>
<td><code>str | None</code></td>
<td>省略时自动下载并缓存所选模型。使用本地模型时，指定包含 <code>inference.yml</code> 和对应模型文件的目录。</td>
<td><code>None</code></td>
</tr>
<tr>
<td><code>device</code></td>
<td>模型推理设备</td>
<td><code>str | None</code></td>
<td>例如 <code>gpu:0</code> 或 <code>cpu</code>。省略时由推理引擎选择设备。</td>
<td><code>None</code></td>
</tr>
<tr>
<td><code>use_hpip</code></td>
<td>是否启用高性能推理插件（仅 <code>UVDoc</code> 支持）</td>
<td><code>bool</code></td>
<td>无</td>
<td><code>False</code></td>
</tr>
<tr>
<td><code>hpi_config</code></td>
<td>高性能推理配置</td>
<td><code>dict</code> | <code>None</code></td>
<td>无</td>
<td><code>None</code></td>
</tr>
<tr>
<td><code>engine</code></td>
<td>推理引擎</td>
<td><code>str | None</code></td>
<td>两个模型均支持 <code>paddle</code>（自动选择）、<code>paddle_static</code> 和 <code>paddle_dynamic</code>。<code>UVDoc</code> 还支持 <code>hpi</code>、<code>onnxruntime</code> 和 <code>transformers</code>。</td>
<td><code>None</code></td>
</tr>
<tr>
<td><code>engine_config</code></td>
<td>推理引擎配置</td>
<td><code>dict | None</code></td>
<td>不同引擎支持不同字段，请参考<a href="../../instructions/model_python_API.md#4-推理引擎与配置">推理引擎与配置</a>。</td>
<td><code>None</code></td>
</tr>
<tr>
<td><code>pp_option</code></td>
<td>用于改变运行模式等配置项</td>
<td><code>PaddlePredictorOption</code></td>
<td>关于推理配置的详细说明，请参考<a href="../../instructions/model_python_API.md#5-兼容配置paddlepredictoroption">兼容配置（PaddlePredictorOption）</a>。</td>
<td><code>None</code></td>
</tr>
</table>

在文档预处理产线中，可通过 `SubModules.DocUnwarping` 下的 `model_name` 和 `model_dir` 选择矫正模型及其文件目录。

* 调用图像矫正模型的 `predict()` 方法进行推理预测，`predict()` 方法参数有 `input` 和 `batch_size`，具体说明如下：

<table>
<thead>
<tr>
<th>参数</th>
<th>参数说明</th>
<th>参数类型</th>
<th>可选项</th>
<th>默认值</th>
</tr>
</thead>
<tr>
<td><code>input</code></td>
<td>待预测数据，支持多种输入类型</td>
<td><code>Python Var</code>/<code>str</code>/<code>dict</code>/<code>list</code></td>
<td>
<ul>
  <li><b>Python 变量</b>，如 <code>numpy.ndarray</code> 表示的图像数据。使用 <code>CzurDoc-Dewarp</code> 时，传入 BGR 格式的 <code>uint8</code> 图像。</li>
  <li><b>文件路径</b>，如图像文件的本地路径：<code>/root/data/img.jpg</code></li>
  <li><b>URL链接</b>，如图像文件的网络URL：<a href = "https://paddle-model-ecology.bj.bcebos.com/paddlex/imgs/demo_image/general_ocr_rec_001.png">示例</a></li>
  <li><b>本地目录</b>，该目录下需包含待预测数据文件，如本地路径：<code>/root/data/</code></li>
  <li><b>列表</b>，列表元素需为上述类型数据，如<code>[numpy.ndarray, numpy.ndarray]</code>，<code>[\"/root/data/img1.jpg\", \"/root/data/img2.jpg\"]</code>，<code>[\"/root/data1\", \"/root/data2\"]</code></li>
</ul>
</td>
<td>无</td>
</tr>
<tr>
<td><code>batch_size</code></td>
<td>批大小</td>
<td><code>int</code></td>
<td>任意整数</td>
<td>1</td>
</tr>
</table>

* 对预测结果进行处理，每个样本的预测结果均为对应的Result对象，且支持打印、保存为图片、保存为`json`文件的操作:

<table>
<thead>
<tr>
<th>方法</th>
<th>方法说明</th>
<th>参数</th>
<th>参数类型</th>
<th>参数说明</th>
<th>默认值</th>
</tr>
</thead>
<tr>
<td rowspan = "3"><code>print()</code></td>
<td rowspan = "3">打印结果到终端</td>
<td><code>format_json</code></td>
<td><code>bool</code></td>
<td>是否对输出内容进行使用 <code>JSON</code> 缩进格式化</td>
<td><code>True</code></td>
</tr>
<tr>
<td><code>indent</code></td>
<td><code>int</code></td>
<td>指定缩进级别，以美化输出的 <code>JSON</code> 数据，使其更具可读性，仅当 <code>format_json</code> 为 <code>True</code> 时有效</td>
<td>4</td>
</tr>
<tr>
<td><code>ensure_ascii</code></td>
<td><code>bool</code></td>
<td>控制是否将非 <code>ASCII</code> 字符转义为 <code>Unicode</code>。设置为 <code>True</code> 时，所有非 <code>ASCII</code> 字符将被转义；<code>False</code> 则保留原始字符，仅当<code>format_json</code>为<code>True</code>时有效</td>
<td><code>False</code></td>
</tr>
<tr>
<td rowspan = "3"><code>save_to_json()</code></td>
<td rowspan = "3">将结果保存为json格式的文件</td>
<td><code>save_path</code></td>
<td><code>str</code></td>
<td>保存的文件路径，当为目录时，保存文件命名与输入文件类型命名一致</td>
<td>无</td>
</tr>
<tr>
<td><code>indent</code></td>
<td><code>int</code></td>
<td>指定缩进级别，以美化输出的 <code>JSON</code> 数据，使其更具可读性，仅当 <code>format_json</code> 为 <code>True</code> 时有效</td>
<td>4</td>
</tr>
<tr>
<td><code>ensure_ascii</code></td>
<td><code>bool</code></td>
<td>控制是否将非 <code>ASCII</code> 字符转义为 <code>Unicode</code>。设置为 <code>True</code> 时，所有非 <code>ASCII</code> 字符将被转义；<code>False</code> 则保留原始字符，仅当<code>format_json</code>为<code>True</code>时有效</td>
<td><code>False</code></td>
</tr>
<tr>
<td><code>save_to_img()</code></td>
<td>将结果保存为图像格式的文件</td>
<td><code>save_path</code></td>
<td><code>str</code></td>
<td>保存的文件路径，当为目录时，保存文件命名与输入文件类型命名一致</td>
<td>无</td>
</tr>
</table>

* 此外，也支持通过属性获取带结果的可视化图像和预测结果，具体如下：

<table>
<thead>
<tr>
<th>属性</th>
<th>属性说明</th>
</tr>
</thead>
<tr>
<td rowspan = "1"><code>json</code></td>
<td rowspan = "1">获取预测的<code>json</code>格式的结果</td>
</tr>
<tr>
<td rowspan = "1"><code>img</code></td>
<td rowspan = "1">获取格式为<code>dict</code>的可视化图像</td>
</tr>

</table>

关于更多 PaddleX 的单模型推理的 API 的使用方法，可以参考[PaddleX单模型Python脚本使用说明](../../instructions/model_python_API.md)。

## 四、二次开发

当前模块暂时不支持微调训练，仅支持推理集成。关于该模块的微调训练，计划在未来支持。

使用 `UVDoc` 时，可参考 [PaddleX 高性能推理指南](../../../pipeline_deploy/high_performance_inference.md)启用高性能推理插件。
