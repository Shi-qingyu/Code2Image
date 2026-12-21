# Genesis 与 MiniMax-H3 的八卡物理评测

[统一入口](../scripts/run_physics_bench_8gpu.sh)按提示词配对生成视频，分别汇报三个数据集上的物理合理性（PC）、语义一致性（SA）、生成覆盖率和配对差值。三个数据集的 PC 定义不同，分开解读。

## 启动

沿用 [scripts/run_genesis.sh](../scripts/run_genesis.sh) 的主环境、Qwen3.8-27B、Qwen-Image-2.1、SAM 3、SAM 3D Objects、Genesis、gsplat 和支持 H3 的 SGLang。默认采用本地 Qwen 进行首帧改写、场景规划和物理程序生成。可用 `--vlm-backend gpt` 让程序通过 API 发送提示词、首帧和场景信息，需设置 `OPENAI_API_KEY`。评分器单独选择。

先跑 PhyWorldBench 的力学小样本。28 条原始提示，四组各三个种子，最多生成 336 条 H3 视频。加 `--arms h3 guided --seeds 42` 可缩减到 56 条。

```bash
bash scripts/run_genesis_phyworldbench_8gpu.sh all \
    --subset pilot28 --out outputs/world_pilot
```

只比较 H3 直出和完整管线时，三个数据集各跑一个种子，最多生成 3,108 条视频。首次使用 VideoPhy 官方评分器时用第一行准备独立环境和权重。已有环境可设置 `VIDEOPHY_PYTHON`、`VIDEOPHY_REPO`、`VIDEOPHY_CKPT`。如果只使用本地 Qwen 评分，可跳过安装，在评测命令中加 `--judge qwen`。

```bash
bash scripts/setup_videophy_judge.sh
bash scripts/run_physics_bench_8gpu.sh all all \
    --devices 0,1,2,3,4,5,6,7 --arms h3 guided --seeds 42 \
    --out outputs/physics_pair
```

默认的四组、三个种子覆盖 1,554 条提示，最多生成 **18,648 条 H3 视频**。还会保留每条提示的重建资产、仿真轨迹和参考视频。完整运行或单独运行某一套的命令如下。

```bash
bash scripts/run_physics_bench_8gpu.sh all all

# 分别运行时选其中一行
bash scripts/run_genesis_videophy_8gpu.sh all
bash scripts/run_genesis_phyworldbench_8gpu.sh all
bash scripts/run_genesis_phygenbench_8gpu.sh all
```

统一入口的第一个位置参数是数据集，第二个是阶段。专用脚本已填好数据集。旧的 `scripts/run_videophy_8gpu.sh` 仍用于 PyBullet 实验。

## 数据集和评分

首次创建计划时会下载缺失的提示与评分标注，缓存到 `outputs/benchmark_data`。`--limit N` 取每套筛选后的前 N 条。仅在单套入口使用 `--subset` 和 `--data`。

| 数据集 | 提示与子集 | 默认评分方式 |
| --- | --- | --- |
| [VideoPhy-1](https://huggingface.co/datasets/videophysics/videophy_test_public) | 344 条去重提示。`--subset solid` 或 `rigid8`。`--data` 可传原版 CSV | [VideoCon-Physics](https://github.com/Hritikbansal/videophy) 的 PC、SA 连续分和两者平均值 Avg |
| [PhyWorldBench](https://github.com/g-jing/phy-world-bench) | 350 场景 × 3 版本。`--variant event`、`physics`、`detailed` 或 `all`。`pilot28` 默认取 event，包含碰撞、滑动摩擦、自由落体、拉伸压缩。`--data` 可传 `prompts-with-standard-and-index.json` | 本地 Qwen 均匀取 8 帧，先描述后按标注打分。全部物理标准通过计 PC，物体和事件均通过计 SA |
| [PhyGenBench](https://github.com/OpenGVLab/PhyGenBench) | 160 条。`--subset mechanics` 取 Force 类。`--data` 可传包含 `prompts.json`、`explicit_prompts.json` 及三个 `*_question.json` 的目录 | 本地 Qwen 均匀取 32 帧，分别评估关键帧、事件顺序、自然程度。三个 0–3 分的平均值取整后除以 3 得 PC，另计 SA |

本地 Qwen 的结果用 `local-qwen-*` 标识，Joint 为每条视频的 SA × PC。它替代了 PhyWorldBench 的云端评委和 PhyGenEval 的多模型评分流程，适合组内比较，不能当作官方榜单成绩。`--judge qwen` 也会将 VideoPhy 改为 Qwen 二值评判。可用 `--judge-model`、`--judge-python` 和 `--judge-frames` 设置本地评分器。只给生成模型提供相应的输入提示与参考素材，评测标注只在评分时使用。

## 实验设计与 GPU 分配

| 组别 | 生成输入 |
| --- | --- |
| `h3` | 原始提示 → H3 T2VA |
| `enhanced` | VLM 增强视频提示 → H3 T2VA |
| `static` | 原始提示 + 重复 Genesis 参考首帧的视频 → H3 Ref2VA |
| `guided` | 原始提示 + Genesis 驱动的动态 3DGS 视频 → H3 Ref2VA |

各组用相同的 H3 种子（默认 `42 43 44`）、时长（5 秒）、步数（50）、画幅（16:9）和短边（768）。两组 Ref2VA 使用相同的参考指令。每条提示只生成一份动态参考（`--draft-seed 42`），所有 H3 种子共享。静态视频取自同一份参考。所有评分均对照原始任务。

1. 按阶段分片准备参考。默认 `--vlm-gpus 2`，8 卡分成 4 组并发规划。生图、分割、重建、仿真和渲染按每卡一个任务分配。每个模型在同一阶段的同一进程中复用。Genesis 对每个场景启动独立进程。
2. H3 先用 FL2VA 分区跑文本组，释放后再用 Ref2VA 跑参考组。每条请求使用全部 8 卡，默认 `--tp 2`、Ulysses 4。`CUDA_VISIBLE_DEVICES` 已设置时优先沿用，可用 `--devices` 显式覆盖。已有服务可传 `--t2va-url` 和 `--ref2va-url`，需共享参考视频的绝对路径并自行管理显存。
3. 评分时，VideoCon 每卡一个进程。本地 Qwen 默认 `--judge-gpus 2`，分成 4 组。分组大小须整除可见卡数。

## 分阶段与续跑

```bash
# 生成并保留视频
bash scripts/run_physics_bench_8gpu.sh all infer --arms h3 guided --seeds 42 --out outputs/physics_pair
# 按已有 plan.json 补缺失或过期的评分
bash scripts/run_physics_bench_8gpu.sh all score --out outputs/physics_pair
# 只读取已有分数
bash scripts/run_physics_bench_8gpu.sh all report --out outputs/physics_pair
```

`plan` 只写任务清单，`prepare` 只准备参考及增强提示，`generate` 只按已有清单调用 H3。`infer` 包含 prepare 和 generate，`all` 还会评分和汇总。生成过程中断后用原命令继续。`generate`、`score`、`report`、`export`、`collect` 从 `--out` 读取已保存的清单，无需重填种子和组别。自定义评分器的参数仍须在 `score` 时传入。修改生成设置、已有评分协议、同路径的权重或实现时请换输出目录。

默认每套输出在 `outputs/physics_bench/<benchmark>/`。

- `comparison.csv` 汇总每项配对比较的双方均分、差值、区间和配对数量。三套一起运行时写到 `--out` 根目录，单独运行时写到对应数据集目录。
- `plan.json` 保存原始提示、标注、组别、种子、模型与生成配置。`judge.json` 记录评分器配置。
- `cases/<id>/genesis/` 保存首帧、物理程序、轨迹、`reference.mp4` 及静态组的 `frozen.mp4`。`cases/<id>/<seed>/` 保存各组的 MP4、请求、耗时和评分。
- `scores.csv` 包含所有计划样本及状态。`summary.json` 包含各组均分、类别和提示版本统计、配对差值、胜平负及 95% 区间。`--out` 根目录的 `*.failures.json` 记录未完成项，单样本准备失败时可查对应 `*.error.log`。

先查看 `coverage` 和 `missing_as_zero`（未评分按零计），再看 `deltas`。`guided - h3` 衡量整套方案的变化，`guided - static` 衡量动态参考相对冻结首帧的变化，`enhanced - h3` 衡量单独增强提示的变化。单组均分只纳入该组种子齐全的提示，配对差值只纳入双方种子齐全的提示。先在提示内平均种子，再对提示等权平均。区间按场景做 5,000 次 bootstrap，同一场景的多个版本一起抽样。分数与差值统一为 0–100 分制。

## 用官方工具复评

```bash
bash scripts/run_physics_bench_8gpu.sh all export --out outputs/physics_pair
```

每套的 `export/<arm>/<seed>/` 下会生成视频软链接。VideoPhy 另有 `videos.csv`，PhyWorldBench 使用 `001-1.mp4` 一类的原始编号，PhyGenBench 使用 `output_video_1.mp4` 一类的原始编号，子集保留完整数据集序号。

官方工具需另行运行，可能使用外部 API。每个组别和种子分别复评后，把 [PhyWorldBench](https://github.com/g-jing/phy-world-bench/blob/main/evaluate_videos.py) 同一配置的 `*_automatic_result_<id>.json` 放进对应的 `export/<arm>/<seed>/results/`，把 [PhyGenEval](https://github.com/OpenGVLab/PhyGenBench/blob/main/PhyGenEval/overall.py) 按完整提示顺序输出的模型 JSON 放在对应的 `export/<arm>/<seed>/results.json`。也可以传 `--results ROOT` 指向相同的 `ROOT/<arm>/<seed>/` 结构。

```bash
bash scripts/run_genesis_phyworldbench_8gpu.sh collect --out outputs/physics_pair
bash scripts/run_genesis_phygenbench_8gpu.sh collect --out outputs/physics_pair
```

导入报告独立保存在各数据集的 `upstream/` 下。PhyGenEval 的 PC 读取其输出的 `*_average`，按 3 分满分换算到 100 分。
