# 复现 MambaVision 动态图与 CINN 对照

[快速复核](../README.md)只读取发布在星河的日志和模型输出。本页前半部分介绍如何在当前 PaddleX 分支重跑，后半部分列出 2026 年 12 月 16 日在 A40 上取得的原始结果。两种模式都使用 [PaddleClas #3432](https://github.com/PaddlePaddle/PaddleClas/pull/3432) 的模型实现和同一份初始权重，CINN 是运行时选择的编译后端。

## 环境与依赖

在 Linux 的 Bash 下，从本分支的 PaddleX 根目录执行[快速复核](../README.md)第一段命令，保留 `PDX_ROOT`、`REVIEW` 和 `SPACE`。以下步骤使用干净的检出目录。本分支已经包含模型配置、[训练用例](../../../train_benchmark/image_classification)和推理工具，无需安装外部 benchmark 调度器。星河归档中的 PaddleX 和 benchmark 补丁只用于还原历史实验，不要叠加到本分支。

### PaddleClas 与原始 Loss

训练要求输出每一步的 `step_loss`。PaddleClas 的 `loss` 是累计均值，下面的[独立补丁](https://git.aistudio.baidu.com/api/v1/repos/MambaVision/MambaVision-CINN/media/script%2Fpatches%2FPaddleClas.patch?ref=c826478097a61ff1be9594172063652cd0726bad)在 `Global.print_step_loss=True` 时额外记录当前值，保留原有均值和模型实现。仅复核归档或执行推理时无需此补丁。

```bash
cd "$PDX_ROOT"
export CLS="$PDX_ROOT/paddlex/repo_manager/repos/PaddleClas"
export CLS_REV=c83f912acf93028ef0d5607df9084af07f557a51
git clone --no-checkout https://github.com/PaddlePaddle/PaddleClas.git "$CLS"
git -C "$CLS" checkout --detach "$CLS_REV"
PATCH="$SPACE/script/patches/PaddleClas.patch"
printf '%s  %s\n' cf83e48c12e499f29c4af64b974cfe737d3e4df617e9bb422d7505ef78fbf334 "$PATCH" | sha256sum -c -
git -C "$CLS" apply --check "$PATCH"
git -C "$CLS" apply "$PATCH"
```

### Python 环境

示例适用于 Linux x86_64、Python 3.10 和 CUDA 12.9。其他环境请按[飞桨安装说明](https://www.paddlepaddle.org.cn/install/quick)选择支持 CINN 的 GPU 构建。实测版本为 PaddlePaddle 3.4.0、NumPy 1.26.4 和 OpenCV 4.10.0.84。PaddleClas 的旧版依赖声明和这里的图像处理依赖存在冲突，先安装 PaddleX 所需依赖，再以 `--no-deps` 安装 PaddleClas。

```bash
python3.10 -m venv "$REVIEW/venv"
source "$REVIEW/venv/bin/activate"
python -m pip install -U pip
python -m pip install 'https://paddle-whl.cdn.bcebos.com/stable/cu129/paddlepaddle-gpu/paddlepaddle_gpu-3.4.0-cp310-cp310-linux_x86_64.whl'
python -m pip install -e '.[cv]' 'numpy==1.26.4' 'setuptools<81' \
  'pillow==11.3.0' 'PyYAML==6.0.2' 'protobuf==5.29.6' 'gast==0.7.0' \
  scipy scikit-learn easydict tqdm visualdl prettytable ujson faiss-cpu pytest
python -m pip install --no-deps "$CLS"
printf 'develop\n%s\n' "$(git -C "$CLS" rev-parse HEAD)" > "$CLS/.pdx_gen.version"
touch "$CLS/.installed"
export PADDLE_PDX_PADDLECLAS_PATH="$CLS"
export PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True
export PYTHONPATH="$PDX_ROOT:$CLS${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_PATH=/usr/local/cuda
export MV_DEVICE=gpu:2
CUDA_VISIBLE_DEVICES="${MV_DEVICE#gpu:}" python -c 'import paddle; print(paddle.__version__); assert paddle.is_compiled_with_cinn()'
(cd "$CLS" && python -m unittest discover -s tests -p test_step_loss.py -v)
```

### 数据与权重

使用已获授权的 `ILSVRC2012_train_benchmark` 解压目录，其中应有 `val.txt`、`label.txt` 和 `images/`。将下面的 `SOURCE` 改为本地目录。准备程序从 `val.txt` 选取前 32,000 条作为训练候选数据，各规格按顺序读取前 `batch_size × 1,000` 条。推理固定取第 49,001 至 49,100 行，和训练候选池没有相同内容的图片。准备程序会创建指向原图的链接，需保留原目录。

```bash
export SOURCE="$PDX_ROOT/dataset/ILSVRC2012_train_benchmark"
export MV_DATASET="$REVIEW/data"
python "$SPACE/script/prepare.py" "$SOURCE" "$MV_DATASET"
cmp "$MV_DATASET/lists.sha256" "$SPACE/scripts/lists.sha256"
cmp "$MV_DATASET/images.sha256" "$SPACE/scripts/images.sha256"

export MV_WEIGHTS_DIR="$HOME/.cache/paddlex/mambavision"
bash tests/cinn/run_mambavision.sh MambaVision_T weights
```

若已按此方法准备过数据，只需将 `MV_DATASET` 指向已有目录并执行两条 `cmp`。每次启动时入口还会核对 `train.txt`、`val.txt`、`label.txt` 的 SHA-256。

[权重工具](weights.py)从 [AI Studio 56907](https://aistudio.baidu.com/modelsdetail/56907/space) 的 `c826478097a61ff1be9594172063652cd0726bad` 下载缺少的文件，需要 Git LFS。`all weights` 对应约 10.92 GB。离线运行时，把 `MV_WEIGHTS_DIR` 指向存有真实 `.pdparams` 的目录。若只检出了 LFS 指针，请使用上面的独立缓存目录。已有文件的大小或 SHA-256 与[固定清单](asset_manifest.json)不一致时，工具会保留文件并退出。

## 正式对照

先按[短测示例](../README.md#重新运行-tiny)检查环境。正式测试使用新的输出目录。下面两个阶段也可以合为一次 `bash tests/cinn/run_mambavision.sh MambaVision_T all`。

```bash
export MV_OUTPUT="$REVIEW/full"
MV_STEPS=1000 bash tests/cinn/run_mambavision.sh MambaVision_T train
bash tests/cinn/run_mambavision.sh MambaVision_T infer
python tests/cinn/mambavision/compare_results.py \
  --runs "$MV_OUTPUT" --model MambaVision_T --output "$REVIEW/tiny-check"
```

每个规格选择一张空闲的物理 GPU，在该卡上依次执行两种模式。重新运行全部规格时，另选一个新目录并预留训练检查点和优化器状态所需空间。

```bash
export MV_OUTPUT="$REVIEW/all-models"
for dir in train_benchmark/image_classification/MambaVision_*/; do
  MV_STEPS=1000 bash tests/cinn/run_mambavision.sh "$(basename "$dir")" all || exit 1
done
python tests/cinn/mambavision/compare_results.py \
  --runs "$MV_OUTPUT" --model all --output "$REVIEW/all-check"
```

- 训练依次执行 `*_dynamicTostatic.sh` 和 `*_dynamic.sh`。CINN 同时开启 `Train.dy2st` 和 `Train.use_cinn`，动态图同时关闭。使用单卡 FP32、`scan_impl=parallel`、AdamW、固定学习率 0.0001、权重衰减 0.01 和种子 1234。保留随机裁剪及翻转，关闭打乱和多进程读图。
- [推理](infer.py)使用同一份初始权重，先运行动态图，再用 `paddle.jit.to_static(full_graph=True, backend="CINN")` 执行 CINN。每次前向的批量大小为 1，前后同步 GPU。排除预处理、输入传输与后处理时间。
- CINN 默认使用 `FLAGS_deny_cinn_ops='concat;slice;split;split_with_num'`，这四类算子由原生内核执行。训练和推理的 CINN 日志均应包含 `Compiling subgraph with CINN backend`，动态图日志不应包含此标记。
- 输出位于 `$MV_OUTPUT/<模型名>/scripts/`。`train_log/` 保存 `dy.log`、`cinn.log` 和逐步数据，`infer_log/` 保存两份日志、计时、输入摘要与 logits。每个阶段单独生成 `comparison.json`。保留运行时的 GPU 占用记录，新跑结果的 `infer_shared_gpu_observed` 默认为空。

### 单独启动训练用例

调试某一模式时，可在同一环境的 PaddleX 根目录直接执行对应脚本。单个用例默认训练 50 步，下例显式设置为 3 步。先用 `weights` 入口准备好 `MV_WEIGHTS_DIR` 中的权重。直接入口也会校验权重，并拒绝覆盖当前模式的训练目录、日志和已有对照摘要。两种模式可以在同一新目录中各执行一次。

```bash
export MV_OUTPUT="$REVIEW/direct"
export TRAIN_LOG_DIR="$MV_OUTPUT/benchmark_logs"
MV_STEPS=3 bash train_benchmark/image_classification/MambaVision_T/MambaVision_T_bs32_fp32_DP_N1C1_dynamic.sh
```

## 复核规则

[比较器](compare_results.py)支持 `--runs` 指向新结果，或 `--archive` 指向星河的 `scripts/`。归档中 Tiny 的文件直接放在 `train_log/`、`infer_log/`，其他规格放在各自的同名子目录，日志支持 `.log` 和 `.log.txt`。复核输出路径必须尚不存在。

[复核规则](acceptance.json)要求四次运行的权重、模型、Paddle 版本和物理卡匹配，检查训练清单、步号、原始 Loss、推理输入、计时和编译记录。复核时还会比对运行命令中的模型名、推理模式、最后一次前向记录与计时摘要，防止不同实验的日志混用。比较器从两份 `100 × 1000` 的 logits 重新计算分类准确率、预测一致性和数值差异，并与两个阶段的摘要对照。可在 `comparison.csv` 和 `comparison.json` 中查看逐规格指标。`status.json` 的 `accuracy_thresholds` 为 `null`，保留原始差异供评审判断。

在装有 PaddleClas 的环境中设置 `MV_SPACE_DIR`，可以同时执行模块集成测试和真实归档的异常数据测试。

```bash
MV_SPACE_DIR="$SPACE" python -m pytest -q tests/cinn tests/modules/image_classification/test_mambavision.py
```

## 原始实验结果

原实验使用 NVIDIA A40、Python 3.10.12、PaddlePaddle 3.4.0 cu129 和单卡 FP32，代码基于 [PaddleX bdfccac](https://github.com/PaddlePaddle/PaddleX/tree/bdfccac738d44aa4ae3820109556e1cd6301044e)、[PaddleClas c83f912](https://github.com/PaddlePaddle/PaddleClas/tree/c83f912acf93028ef0d5607df9084af07f557a51) 和 [benchmark 2153c1b](https://github.com/PaddlePaddle/benchmark/tree/2153c1bf7209ee25fab8a0179dd44267d25c45b5)，配套补丁保存在星河固定版本中。下表展示这些归档的复算值。尚未评估国产芯片上的性能或完整 ImageNet-1K 的训练收敛性。

| 模型 | 输入边长 | 训练批量 | 训练吞吐量变化 | 推理吞吐量变化 | 推理同卡并发 |
| --- | ---: | ---: | ---: | ---: | --- |
| `MambaVision_T` | 224 | 32 | +0.04% | +101.23% | 未观察到 |
| `MambaVision_T2` | 224 | 24 | +0.16% | +131.93% | 未观察到 |
| `MambaVision_S` | 224 | 20 | +0.19% | +105.19% | 未观察到 |
| `MambaVision_B` | 224 | 12 | +5.10% | +123.51% | 是 |
| `MambaVision_B_21K` | 224 | 8 | +18.16% | +131.39% | 未观察到 |
| `MambaVision_L` | 224 | 6 | +6.96% | +112.91% | 是 |
| `MambaVision_L_21K` | 224 | 3 | +30.45% | +131.22% | 未观察到 |
| `MambaVision_L2` | 224 | 5 | +9.51% | +87.70% | 未观察到 |
| `MambaVision_L2_512_21K` | 512 | 2 | -1.18% | -16.81% | 未观察到 |
| `MambaVision_L3_256_21K` | 256 | 2 | +18.26% | +44.05% | 是 |
| `MambaVision_L3_512_21K` | 512 | 2 | -1.80% | -16.32% | 未观察到 |

2026 年 12 月 16 日的 11 组对照共计 22,000 个逐步 Loss 和 1,100 对预测。每份 CINN 训练及推理日志各有 1 次编译标记，所有动态图日志均为 0 次。下面列出 Tiny 的分项结果。

| MambaVision_T，224 × 224 | 动态图 | CINN | 吞吐量变化 |
| --- | ---: | ---: | ---: |
| 训练，batch 32，第 50–999 步，图/秒 | 131.263747 | 131.316020 | +0.04% |
| 推理，batch 1，100 次平均耗时，毫秒/图 | 31.181848 | 15.495289 | +101.23% |
| 训练，第 50–149 步中位耗时，毫秒/步 | 243.505 | 243.455 | +0.02% |
| 推理，预热后 100 次中位耗时，毫秒/图 | 31.013320 | 15.509861 | +99.96% |
| 训练峰值显存，MiB | 5071.62 | 3935.66 | — |
| 推理峰值显存，MiB | 130.31 | 129.65 | — |
| 末 100 步平均 Loss | 1.214610 | 1.212858 | — |
| 固定 100 图 Top-1 / Top-5 准确率 | 82% / 92% | 82% / 92% | — |

训练吞吐量按 950 步总样本数除以总 `batch_cost` 计算，包含读图。推理预热 50 次，随后计时 100 次，前向调用前后同步 GPU，排除预处理和后处理。训练峰值显存取全程分配峰值，推理取预热和计时阶段分配峰值中的较大值。吞吐量变化按 CINN 与动态图的速度比减 1 计算，耗时指标按动态图耗时除以 CINN 耗时减 1 计算。

11 个规格共用同一批 100 张推理图片。Top-1 类别及 Top-5 类别集合均有 1,100 对一致，前五名顺序有 1,099 对一致。B_21K 在一张图上的第 3、4 名互换。全部规格中最大的 logits 绝对差为 0.004085，最大的单步 Loss 绝对差为 3.28659。未采集首步梯度样本。短程训练和小样本推理不能证明全量收敛。

11 个规格的训练吞吐量几何平均提升 7.37%。B、L、L3_256_21K 推理时观察到同卡并发，剔除这三组后，8 个规格的推理吞吐量几何平均提升 69.13%。两种 512 分辨率规格的训练与推理均有回退。详见[完整指标](https://git.aistudio.baidu.com/api/v1/repos/MambaVision/MambaVision-CINN/media/scripts%2Fsummary.csv?ref=c826478097a61ff1be9594172063652cd0726bad)及[逐模型曲线](https://git.aistudio.baidu.com/api/v1/repos/MambaVision/MambaVision-CINN/media/scripts%2Freport.pdf?ref=c826478097a61ff1be9594172063652cd0726bad)。
