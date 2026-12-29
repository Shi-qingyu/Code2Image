# PhyCoVE 草稿加噪强度消融

对 `bottom53_direct_compound` 中已有成片的 37 条编辑做配对比较。复用 33 条仿真、4 条实拍的 0.50 成片，每条再跑 0.70、0.80、0.90、0.95，共新增 148 条。另 16 条缺少基线成片，无法配对。

## 启动

在挂载同一份代码、数据和草稿的八卡 GPU 节点运行。需要仓库的 `.venv`、`.venv-sglang`、`.venv-qwen-image` 和系统的 `ffmpeg`、`ffprobe`。沿用原批次的 H3 Ref2VA 和本地 Qwen 评审。预先准备好的草稿可以直接使用，无需 GPT 密钥、SAM 或 Genesis。

```bash
cd /mnt/geminihzceph/qingyushi/projects/code2video/Code2Image
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# 可选，核对基线和待生成数量，不加载模型、不写文件
bash scripts/run_phycove_noise.sh --dry-run

# 可选，先跑手机掉落沙发，生成四条新视频并检查九宫格
bash scripts/run_phycove_noise.sh --case phone_sofa_drop/edit_heavy_phone

# 全量运行，已有结果通过校验后自动复用。中断后重新执行这一行
bash scripts/run_phycove_noise.sh
```

默认 H3 模型 ID 与基线请求一致，为 `MiniMaxAI/MiniMax-H3`。原运行日志中的快照是 `12253298adb81e36757eabebb81d2ba1c0cc70cc`。如果节点没有对应 HF 缓存，可在上述命令前用 `export H3_MODEL=/mnt/geminihzceph/public/model/MiniMax-H3` 指向同版的本地模型根目录。整个实验和续跑保持同一模型路径。模型标识会参与缓存校验，脚本不校验整套模型权重的字节内容。

## 执行与续跑

- 入口为 [run_phycove_noise.sh](../scripts/run_phycove_noise.sh)，实现见 [phycove_noise.py](../code2image/bench/phycove_noise.py)。默认输入为 `outputs/code2video_editing/bottom53_direct_compound/`，仅从原批次读取数据。可通过 `--input`、`--out` 选择输入和独立结果目录。
- 逐条核验源片、草稿、目标片和 0.50 成片的 SHA256 以及生成请求和采样回执。固定原片、草稿、提示词、seed 42、完整调度 200 步和视频 flow shift 12。改变强度会同时改变实际去噪步数，运行后以回执中的 `video_sigma`、`denoise_steps` 为准。
- H3 只接收源片参考、编辑提示词和加噪草稿。脚本用一个本地 H3 服务按案例依次跑四档，默认 TP=2、端口 30010。可用 `--port` 改端口。每条生成完成后单独校验、保存，服务退出后再统一评估。请勿让两个生成进程同时写同一输出目录。
- `--case scene/case_id` 可重复指定。汇总表反映最近一次命令选中的案例，未选中案例的成片和评分缓存仍保留。
- `--skip-judge` 跳过新的 Qwen 评分。去掉此参数重跑会补评缺失项。`--report-only` 仅在 CPU 上读取已有成片和评分缓存，可以在中断后生成阶段报告。它不会调用 H3 或 Qwen。
- `--dry-run` 只检查匹配和生成缓存。它不验证 GPU 驱动、模型加载或服务连通性。

## 查看结果

默认目录为 `outputs/code2video_editing/bottom53_direct_compound_noise/`。

| 相对路径 | 内容 |
| --- | --- |
| `comparisons/<split>/<scene>/<case_id>/comparison.mp4` | 五档齐全后生成的对比视频，前 96 帧、24 fps、4 秒 |
| `s0.80/<split>/<scene>/<case_id>/` | 以 0.80 为例，含 `output.mp4`、`output.request.json`、`draft_init.json` |
| `results.csv` | 逐案例、逐强度列出成片路径、就绪状态、实际 σ、更新次数、各项指标及评分错误 |
| `summary.json` | `available` 为每档可用结果，`paired` 为五档都有成片且该项指标均有效的案例汇总，`*_n` 为有效样本数 |
| `ref2va_draft.log` | H3 服务日志 |

有独立 H3 基线时，九宫格按下表排列。默认从 `outputs/h3_phycove/<split>/<scene>/<case_id>/edited.mp4` 读取该视频，可用 `--h3-baseline-root` 调整。缺少该基线时，五档成片并排显示，源片、目标片、草稿另存为 `references.mp4`。

| 左 | 中 | 右 |
| --- | --- | --- |
| Source | Target | H3 baseline |
| Draft | 0.50 | 0.70 |
| 0.80 | 0.90 | 0.95 |

## 比较强度

先看 `paired`，检查原片误差下降时，草稿运动一致度和编辑遵循度是否也在下降。再回看同一案例中接触、遮挡、形状和背景变化。

- **原片外观**。将前 96 帧缩放到 256×144，取源片与 GT 的 RGB 通道平均绝对差不超过 5 的像素。`source_mae` 是这些像素上输出与源片的平均绝对误差，范围 0–255，越低越好。`source_coverage` 为这些像素的占比。`conflict_source_mae` 进一步限定为草稿与源片差异至少 25 的像素，衡量草稿明显偏离时能否恢复原片。这是像素相似性近似，可能受配准误差影响。
- **草稿运动**。`draft_motion` 对草稿和输出分别计算相隔 4 帧的 RGB 平均绝对差，减去 10 后截断至非负，取两者逐像素最小值之和除以最大值之和。范围 0–1，越高表示变化的位置、时间和强度越接近。两者都静止时留空。这个指标无法区分物体身份或运动方向，草稿本身的物理错误也可能被保留。
- **编辑与物理**。复用 [PhyCoVE 评分](phycove_score.md) 的 Qwen EA 和 PC，各为 1–5 分，越高越好。汇总使用 EA、PC 的均值和外观、运动指标的中位数。
