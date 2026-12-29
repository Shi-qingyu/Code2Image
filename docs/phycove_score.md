# 给已有的 PhyCoVE 视频打分

在 Code2Image 根目录运行。脚本只读视频，不启动 H3。默认使用本地 Qwen3.8-27B 和网格近似分 `cf_proxy`，不访问外部 API。要计算基于对象跟踪的 CF，见下文的 `--cf auto`。

```bash
# 先评一例。之后跑全量会复用这条记录
bash scripts/score_h3_phycove.sh --case ball_box_rebound/edit_fast_initial_velocity

# 508 个仿真案例和 25 个实拍案例
bash scripts/score_h3_phycove.sh

# 同样一条指令评估草稿加噪版，结果自动写到 h3_draft_init_scores
bash scripts/score_h3_phycove.sh \
  --input outputs/code2video_editing/pilot/h3_draft_init \
  --case ball_box_rebound/edit_fast_initial_velocity \
  --case ball_box_rebound/edit_remove_football_at_2s
```

默认读 `outputs/h3_phycove/<split>/<scene>/<case>/edited.mp4`，也支持 `<input>/predicted/<split>/cases/<scene>/<case>/output.mp4`。源片、目标片、英文定量指令和干预时刻从 `data/PhyCoVE` 的两份 `metadata.jsonl` 获取。不会把带有 GT 的 `comparison.mp4` 交给评分模型。评估不同生成方法时，使用相同案例、指令版本和评分设置。

## 在 H3 低分的 53 例上运行编辑流程并评分

[固定清单](../examples/phycove_bottom53.csv) 来自原 H3 评测。532 个 EA 和 PC 都有效的案例按两项均分升序排列，取前 53 个，含 48 个仿真样例和 5 个实拍样例。清单自带原始分数，在 GPU 节点上不依赖此前的 H3 输出目录。

按[编辑流程指南](code2video_editing_m2_m5.md) 准备模型环境，设置 `CODEX_API` 或 `OPENAI_API_KEY`。生成阶段会向 GPT 服务发送关键帧、物理程序和指令，可能产生费用。默认使用 `gpt-6.3-astra`，可用 `GPT_MODEL` 和 `OPENAI_BASE_URL` 指定已有部署。

```bash
bash scripts/run_phycove_bottom53.sh --dry-run
bash scripts/run_phycove_bottom53.sh --asset-mode compound --dry-run
bash scripts/run_phycove_bottom53.sh
# 仅重试上一轮已登记成片的评分
bash scripts/run_phycove_bottom53.sh --score-only
```

脚本默认使用 `CUDA_VISIBLE_DEVICES` 指定的卡，未设置时用 0–7 号卡。观察阶段 Qwen 默认使用前两张卡。默认走[关键帧初态推断](code2video_editing_m2_m5.md)，每条编辑只仿真一次，渲染成功的 RGB 草稿直接交给 H3。加 `--workflow fitted` 恢复拟合与重放，需要严格复核时继续加 `--with-reviews`。H3 退出后使用本地 Qwen 和 CF_proxy 评分。生成中断时重跑原命令即可复用匹配的缓存。可用 `--out` 指定独立实验目录，复跑时保持一致。

默认结果在 `outputs/code2video_editing/bottom53_direct/`。用 `--workflow fitted` 继续使用 `outputs/code2video_editing/bottom53/`，仅评分时也要选相同工作流或指定相同的 `--out`。成片位于 `predicted/<split>/cases/<scene>/<case_id>/output.mp4`。`scores/scores.csv` 列出全部 53 例的评分和错误，`scores/comparison.csv` 给出每例相对 H3 的分数变化，`scores/paired_summary.json` 仅对两项评审都有效的样例做配对比较，Joint 差值以百分点计。缺失成片或评分失败时仍会汇总可用结果并返回非零退出码。请结合有效样本数解读结果，尤其关注弹性体和流体的重建与重放误差。

参数化资产实验可在生成、续跑和 `--score-only` 时传入相同的 `--asset-mode primitive` 或 `--asset-mode compound`。默认输出分别为 `bottom53_direct_primitive/` 和 `bottom53_direct_compound/`。两种模式已接入刚体和四类 MPM 材料。请同时检查成片覆盖率，按[物理机制](phycove_materials.md)区分体积形变、布料约束和持续入流等任务。

## 本地运行条件

- 主进程默认使用 `.venv/bin/python` 和 `imageio-ffmpeg`。可设置 `PYTHON` 或 `IMAGEIO_FFMPEG_EXE`。本地模型进程使用 `.venv-qwen-image/bin/python`，支持 `--qwen-python` 和 `--model /path/to/Qwen3.8-27B`。默认权重路径与本仓库的 PhyCoVE 渲染脚本一致。
- 评分提示词和量表直接读取本地 `../PhyCoVE/eval/judge/`。如果代码仓库在别处，传入 `--repo /path/to/PhyCoVE` 或设置 `PHYCOVE_REPO`。数据集路径单独用 `--data` 指定。
- 默认用 `CUDA_VISIBLE_DEVICES`，未设置时用 0–7 号卡。八卡分为四组，每组两卡加载一个模型，各自处理不同案例。单卡可传 `--devices 0`，需能容纳模型和完整多图上下文。显存不足时可用 `--devices 0,1,2,3 --gpus-per-worker 4`。
- `--subset simulation` 或 `--subset real` 选择子集，`--limit 5` 只取清单前五例，`--dry-run` 只清点文件和匹配缓存。用 `--judge none --cf proxy` 可只算 CPU 近似分。

## 分数含义

| 字段 | 计算方式 |
| --- | --- |
| `ea` | 编辑遵循度，1–5 分。模型依据源片、目标片、候选片、指令和干预时间评判 |
| `pc` | 物理合理性，1–5 分。单独一次对话，只给候选片。定时编辑从干预帧开始 |
| `joint_pct` | EA 和 PC 均不低于 4 的百分比。分母为两项均有分数的案例数 |
| `cf_proxy` | 本地近似分，范围为 −1 至 1。按时空网格计算 RGB、前景和运动强度变化投影，考虑过冲和提前改变。相机漂移、光照及实拍差异均可干扰它 |
| `cf` | 选用跟踪模式时，读取 PhyCoVE 评分器针对 `minimax_h3` 产生的有效逐视频 `kq`，在可评分视频间等权平均 |

评审和近似分按时间戳对齐 24 fps 的前 96 帧，保留原速度。短片解码不足 96 帧会记为失败。评审先解码至 640×360，EA 按每张 16 帧拼图，PC 按每张 9 帧且相邻拼图重叠 1 帧。相比论文，默认评审模型不同，H3 的额外尾帧已裁去，并采用统一缩放，因此分数用于本地对照。`cf_proxy` 不参与 `cf` 平均值，也不可和论文 CF 直接比较。

## 用官方跟踪与评分代码计算 CF

需要 [PhyCoVE 评测仓库](https://github.com/Hammour-steak/PhyCoVE/tree/main/eval/metrics) 中的 `cf` 和 `common`，以及单独的 CUDA Python 环境。该环境需包含 NumPy、OpenCV、PyTorch、torchvision、SAM 2 和 CoTracker3。设置下列路径后，在 GPU 机器上执行。

```bash
export CF_PYTHON=/path/to/tracking-env/bin/python
export COTRACKER_REPO=/path/to/co-tracker
export COTRACKER_CKPT=/path/to/scaled_offline.pth
export SAM2_CKPT=/path/to/sam2_hiera_large.pt
export SAM2_CFG=sam2_hiera_l.yaml
bash scripts/score_h3_phycove.sh --cf auto
```

脚本在 `<out>/cf_work` 内为 533 个候选视频创建软链接，复制评测代码，限定单个被评模型并调整空统计和分片处理。原始评测仓库保持不变。跟踪阶段每卡一个分片，CPU 默认并行度为 8，可通过 `NPROC` 调整。GPU 日志在 `cf_work/logs/`。GPU 跟踪结束后才加载 Qwen。可加 `--judge none` 只跑 CF。

- `--cf auto` 和 `--cf rescore` 用完整数据集。自动轨迹尚未人工核验。检查 `cf_sim_todo_main.json`、`cf_real_final.json` 及对应视频。需要人工判断的物体缺失、相机变化、液体变化和提前删除可能影响分数。
- 按上游 `eval/metrics/README.md` 提供复核记录后用 `--cf rescore` 重算。它只重用已有轨迹。新增 SAM 2 提示需要先生成对应的轨迹，使用实拍候选选择时要同时准备 `real_pred_picks.json`、`realcand_list.json` 和所选轨迹。
- `--cf existing` 可从同一工作目录读取已有跟踪分，也可和 `--case` 配合。视频内容变化后要使用新的 `--cf-work`。接续同一批跟踪时保持相同的 GPU 分片数。

## 可选的 API 评审

只有显式指定 `--judge openai` 才会把帧拼图和评分提示发送至配置的 Responses API，可能产生费用。使用 `OPENAI_API_KEY`、可选的 `OPENAI_BASE_URL` 和有权限的模型。默认模型名和推理强度取自上游评测说明，可通过 `--model` 和 `--effort` 覆盖。全部 533 条对应 1,066 次评分请求，失败重试另计。建议使用单独输出目录。

```bash
bash scripts/score_h3_phycove.sh --judge openai --model gpt-6-astra \
  --cf none --limit 1 --out outputs/h3_phycove_api_scores
```

## 查看结果与续跑

默认结果目录为 `outputs/h3_phycove_scores/`，可用 `--out` 更改。

- `summary.json` 包含总分、仿真与实拍分组、编辑类型与交互类别分组。每个指标的 `*_n` 给出有效样本数。未计算或参考变化不可测时为 `null`。
- `scores.csv` 和 `scores.jsonl` 每行一个案例，列出分数、错误、CF 未评分原因和成片路径。`onset` 从 0 计，指令第 49 帧对应 48。
- `cases/<split>/<scene>/<case>/` 保存逐项评分、解释和缓存签名。`manifest.json` 保存输入路径、视频摘要、任务和配置。

原命令重跑时，已匹配的逐项评分直接复用，失败项会重新处理。用 `--no-resume` 强制重算评审和近似分。清单和汇总只反映最近一次选择的案例与指标，需保留多组汇总时分别指定 `--out`。缺视频或评审失败时仍尽量写出已有结果，并返回非零退出码。
