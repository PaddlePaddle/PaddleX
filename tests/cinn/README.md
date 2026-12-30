# MambaVision 动态图与 CINN 训推对照

使用 [PaddleClas #3432](https://github.com/PaddlePaddle/PaddleClas/pull/3432) 合入的 11 个分类模型。PaddleX 负责加载配置和启动训练。两种模式从相同的预训练权重出发，推理也单独加载这份权重。每个规格保留两份训练日志、两份推理日志和逐图输出。

## 复核已发布的结果

在本分支的 PaddleX 根目录运行下列命令。需要 Bash、Git、Python 3.10 及以上版本和 NumPy。跳过 Git LFS 大文件即可检查 [AI Studio 56907](https://aistudio.baidu.com/modelsdetail/56907/space) 的原始记录，无需 GPU、图片和权重。

```bash
export PDX_ROOT="$PWD"
export REVIEW="$(mktemp -d)"
export SPACE="$REVIEW/MambaVision-CINN"
export REV=c826478097a61ff1be9594172063652cd0726bad
GIT_LFS_SKIP_SMUDGE=1 git clone --no-checkout https://git.aistudio.baidu.com/MambaVision/MambaVision-CINN.git "$SPACE"
GIT_LFS_SKIP_SMUDGE=1 git -C "$SPACE" checkout --detach "$REV"
(cd "$SPACE" && sha256sum --quiet -c script/files.sha256)
python tests/cinn/mambavision/compare_results.py \
  --archive "$SPACE/scripts" --model all --output "$REVIEW/verified"
cat "$REVIEW/verified/status.json"
```

预期复核到 22,000 个逐步 Loss 和 1,100 对预测。Top-1 和 Top-5 集合分别一致 1,100 对，Top-5 顺序一致 1,099 对。`evidence=verified` 表示原始记录、编译证据和统计结果相符。`convergence=not_assessed` 表示未评估完整训练收敛性。详见[各规格数据和复核规则](mambavision/run_model.md)。

## 重新运行 Tiny

先按[环境、PaddleClas 逐步 Loss 补丁与数据准备](mambavision/run_model.md#环境与依赖)设置 `MV_DATASET` 等变量。下面以物理 2 号卡为例，运行前选择一张空闲卡。短测将训练缩至每种模式 3 步，推理仍预热 50 次、计时 100 次。

```bash
export MV_WEIGHTS_DIR="$HOME/.cache/paddlex/mambavision"
export MV_DEVICE=gpu:2
bash tests/cinn/run_mambavision.sh MambaVision_T weights
MV_OUTPUT="$REVIEW/smoke" MV_STEPS=3 bash tests/cinn/run_mambavision.sh MambaVision_T all
```

| 入口 | 行为 |
| --- | --- |
| `MambaVision_T weights` 或 `all weights` | 校验已有文件，用 Git LFS 从固定提交下载缺少的预训练权重 |
| `MambaVision_T train` | 依次执行 CINN 和动态图训练，每种模式默认 1,000 步 |
| `MambaVision_T infer` | 在独立进程中依次执行动态图和 CINN 推理 |
| `MambaVision_T all` | 对同一规格依次执行训练和推理 |

将 `MambaVision_T` 替换为[清单](mambavision/asset_manifest.json)中的其他模型名即可切换规格。`MV_OUTPUT` 和 `MV_DATASET` 使用绝对路径。重复同一阶段时选择新的输出目录。`scripts/train_log/` 和 `scripts/infer_log/` 分别位于 `$MV_OUTPUT/<模型名>/` 下。正式复核需两种模式各完成 1,000 步，详见[完整命令](mambavision/run_model.md#正式对照)。
