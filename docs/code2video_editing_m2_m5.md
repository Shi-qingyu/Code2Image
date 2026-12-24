# PhyCoVE 视频编辑 M2–M7 运行指南

**`bash scripts/run_code2video_editing.sh` 默认运行到 `refine`，用 M7 草稿加噪生成 H3 视频及三栏对比。** 只需要 M5 草稿时加 `--stop-after render`。直接调用 Python 的默认终点仍为 `scene`。

## 环境准备

在仓库根目录的同一个 Bash 终端执行。准备好 `data/PhyCoVE`、[M1 所需的 Qwen 与 SAM 3 环境](code2video_editing_m1.md)、[SAM 3D Objects 权重](sam3d.md) 和 CUDA。GPT 将收到源片关键帧、观测数据、物理程序与重放对比图，编辑阶段还会收到原始指令和草稿对比图。

```bash
export GPT_MODEL="${GPT_MODEL:-gpt-6.3-astra}"
if [[ -z "${CODEX_API:-}" && -z "${OPENAI_API_KEY:-}" ]]; then
  read -rsp '请输入 GPT API 密钥 ' OPENAI_API_KEY
  echo
  export OPENAI_API_KEY
fi
```

使用网关时按部署设置 `OPENAI_BASE_URL` 和 `GPT_MODEL`。程序优先使用 `CODEX_API`，默认采用 Responses API 与 `--gpt-effort medium`。网关只支持 Chat Completions 时追加 `--gpt-api chat`。

- M2、M3 和 3DGS 渲染使用 `.venv-sam3d`，需要 OpenCV、SciPy、gsplat 和默认配置 `third_party/sam-3d-objects/checkpoints/hf/pipeline.yaml`。参见 [SAM 3D GPU 环境](sam3d_gpu_setup.md)。用 `--sam3d-python`、`--sam3d-repo`、`--sam3d-config` 覆盖路径。
- Genesis 使用 `.venv-genesis`，缺失时可用 `bash scripts/setup_genesis_gpu.sh` 安装，已有环境用 `--genesis-python` 指定。Genesis 和 OpenCV 需要系统库 `libGL.so.1`，若导入时报缺库，在运行容器里安装对应的系统包。
- 各阶段默认使用第一张可见 GPU。需要指定设备时，在命令后添加例如 `--qwen-devices 0,1 --sam3-devices 0 --sam3d-device 0 --genesis-device 0`。`--backend cpu` 只切换 Genesis，SAM 3D 和 3DGS 仍需要 GPU。

## 从头运行默认两例

默认使用 `ball_box_rebound` 的加速和第 49 帧删除足球两条指令。只想检查任务和缓存时执行第一条命令。`--dry-run` 不加载模型、不发送请求，也不能验证驱动、动态库或 API 权限。

```bash
bash scripts/run_code2video_editing.sh --dry-run

bash scripts/run_code2video_editing.sh --resume
```

脚本默认传入 `--stop-after refine`，接受下列 Python 命令的所有选项。当计算节点缺少 `libGL.so.1` 时，脚本优先尝试仓库 SAM 3D 环境中 Nsight Compute 附带的 Mesa 库，只修改本次进程的运行库搜索路径。此类节点建议用 `bash scripts/run_code2video_editing.sh` 替换下文的 `.venv/bin/python -m code2image.video_edit run`。

每段源片共享一套跟踪、3D 资产和物理程序。程序先验证源片重放，合格后逐条执行编辑。默认草稿为 640×360、24 fps、96 帧，`--width` 可指定 32 的正整数倍。指令第 49 帧对应内部索引 48，即 2 秒。

### 用未通过 M4 验收的拟合结果试跑 M5

临时加上 `--skip-replay-check`，让 `fit` 的复查和独立 `replay` 的数值检查只记录问题，继续执行编辑。两项检查仍会运行，失败时 `manifest.jsonl` 记录 `replay_bypassed`，原始报告保留 `passed: false`。仿真、渲染错误和 M5 草稿审核仍会阻止发布对应草稿。

已有 `ball_box_rebound` 的完整拟合缓存时，使用与上次相同的模型和设备参数续跑。例如本次 Qwen 使用了两张卡。

```bash
bash scripts/run_code2video_editing.sh --resume --start-at replay \
  --qwen-devices 0,1 --gpt-model gpt-6.3-astra --skip-replay-check --stop-after render
```

首次运行可省略 `--start-at replay`。去掉 `--skip-replay-check` 即恢复严格验收，即使命中了缓存也会重新检查报告。用此开关生成的草稿适合检查流程，不能据此认定源片物理重放合格。

## 跑完计划中的五条指令

共 3 个源视频，4 条仿真编辑和 1 条实拍编辑。两条命令按子集分开执行，`--case` 使用 `场景/编辑`，不带子集前缀。此前运行过的两例会按缓存签名复用。

```bash
.venv/bin/python -m code2image.video_edit run \
  --data data/PhyCoVE --out outputs/code2video_editing/pilot \
  --split simulation --resume --stop-after render \
  --case ball_box_rebound/edit_fast_initial_velocity \
  --case ball_box_rebound/edit_low_restitution \
  --case ball_box_rebound/edit_remove_football_at_2s \
  --case soccer_ball_collision/edit_add_midpoint_ball

.venv/bin/python -m code2image.video_edit run \
  --data data/PhyCoVE --out outputs/code2video_editing/pilot \
  --split real --resume --stop-after render \
  --case cup_two_bottle_collision/edit_remove_right_bottle
```

## 看结果和排错

默认结果目录为 `outputs/code2video_editing/pilot/predicted/<split>/`。下表中，源目录指 `sources/<scene>/`，案例目录指 `cases/<scene>/<case_id>/`。可将 `--stop-after` 改为任一阶段，逐段检查。

| 阶段 | 目录 | 重点检查 |
| --- | --- | --- |
| M1 · `prepare → observe → track → scene` | 源目录 | `tracks.mp4`、`scene_plan.json` 中的对象 ID、支撑和接触假设 |
| M2 · `assets` | 源目录 | `scene_assets.json`、`camera.json`、`assets/`、`background.png` 和补全区域 `background_mask.png` |
| M3 · `pose` | 源目录 | `scene.json`、`poses.npz`、`pose_metrics.json`、`visual_replay/reference.mp4` 中的配准和遮挡 |
| M4 · `program → fit → replay` | 源目录 | 初稿 `source_candidate.phys`、`fit_spec.json`、拟合后的 `physics.phys` 与 `fitted_scene.json`、`fit.json`、`replay_review.json`、`replay/source_replay.mp4`、`replay/metrics.json` |
| M5 · `edit → simulate → render` | 案例目录 | `patch.json`、`checks.json`、`diff.json`、`interventions.json`、`motion/`、`events.json`、`controls/`、`draft.mp4`、`edit_review.json` |
| M7 · `refine --noise-mode global`（默认） | 案例目录 | `draft_init.json`、`output.request.json`、`output.mp4`、`comparison.mp4` |
| M6 · `refine --noise-mode none`（对照） | 案例目录 | `pe_dual.json`、`output.request.json`、`output.mp4`、`comparison.mp4` |

**交给 H3 的草稿只取本次审核通过的 `drafts/<scene>/<case_id>.mp4`。** 案例目录里的 `draft.mp4` 也可能是未通过审核的诊断结果。先检查命令退出状态、`manifest.jsonl` 与对应的审核文件。重新生成时，旧版发布文件会移到 `previous_drafts/`。拟合没有通过时可查看源目录的 `attempts/fit/<时间戳>/round_*/candidate_replay.mp4`、`events.json` 和 `metrics.json`。

```bash
root=outputs/code2video_editing/pilot/predicted/simulation
tail -20 "$root/manifest.jsonl"
cat "$root/sources/ball_box_rebound/replay_review.json"
cat "$root/cases/ball_box_rebound/edit_remove_football_at_2s/edit_review.json"
```

- **源片重放失败**　先对照 `tracks.mp4`、视觉重放和物理重放。默认各评估物体的可见帧中心误差中位数应在画面对角线的 3% 以内，接触时刻与证据窗口的偏差不超过 2 帧。分别由 `--max-center-error` 和 `--max-contact-error` 控制。漏碰、多碰、顺序异常或 GPT 审核失败也会阻止进入编辑。先排查 ID、几何、尺度和程序假设。
- **编辑失败**　检查 `edit_review.json` 与 `attempts/`。GPT 依据实际仿真结果修正补丁。干预前漂移、删除后的残留碰撞或掩码都会导致拒绝。若标记 `source_model_error`，回查源片重放。
- **预算与复跑**　默认每轮拟合最多 `--fit-trials 12` 次，`--substeps 16` 指每视频帧的仿真步数。`--repairs 1` 控制格式修复，`--reviews 2` 控制额外复查轮数。直接重跑默认复用完整匹配的缓存。指定 `--start-at` 时必须有有效的上游结果。修复后可配合 `--no-resume` 强制重算指定范围。

```bash
# 保持其他参数与原任务一致，使用已有源程序初稿，增大拟合预算并继续到渲染
.venv/bin/python -m code2image.video_edit run \
  --case ball_box_rebound/edit_fast_initial_velocity \
  --start-at fit --fit-trials 24 --no-resume --stop-after render
```

## 刚体与四类 MPM 材料

固定相机下，M1 从源视频识别材料，在 `scene_plan.json` 记录 `simulation_material`。M4 在 `physics.phys` 中确定求解器和参数。M5 支持首帧初速度、受限外力、首帧克隆、删除和按帧修改下表参数。运行 [53 例批处理](phycove_score.md) 时无需另加材料开关。

| 材料 | Genesis 类 | 可拟合与编辑的材料参数 |
|---|---|---|
| 刚体 | `Rigid` | 质量、摩擦系数、恢复系数 |
| 弹性体 | `MPM.Elastic` | 密度、杨氏模量、泊松比 |
| 塑性体 | `MPM.ElastoPlastic` | 以上三项及屈服应力 `yield_stress`（Pa） |
| 沙粒 | `MPM.Sand` | 以上三项基本参数及内摩擦角 `friction_angle`（度） |
| 液体 | `MPM.Liquid` | 以上三项基本参数及运动黏度 `kinematic_viscosity`（m²/s） |

MPM 基本参数为 `density`（kg/m³）、`young`（Pa）和 `poisson`。默认粒子间距 `--particle-size 0.01` 米，网格密度 `--grid-density 64` 格/米。薄物体可能需要更小的间距与更密的网格，这会增加显存、磁盘和仿真时间。求解器根据网格和材料自动提高每帧子步数。中途修改材料或删除物体时，保留其余粒子的速度、形变梯度和塑性状态。运动文件中 `__particles` 和 `__F` 分别保存粒子位置与形变梯度。

仿真域默认按初始几何范围向外扩展。如果飞溅或滚动颗粒接近边界，可用 `--mpm-bounds X0 Y0 Z0 X1 Y1 Z1` 指定更大的世界坐标范围，单位为米。可以先对杯中水的黏度编辑跑到草稿阶段。

```bash
bash scripts/run_code2video_editing.sh --stop-after render \
  --case cup_water_drop/edit_high_viscosity_water --out outputs/code2video_editing/water
```

单目估计依赖可见的物体边界和尺度。对源片中可辨认的直立圆形或矩形容器，场景计划可用 `fill` 指定容器、截面和填充高度比例。程序据此建立简化的开口容器和独立的内容物体积。为减少薄壁漏水，求解器按网格间距设置耦合距离，并在每个子步把越过内壁的内容物粒子投影回内侧，允许从开口流出。这项几何修正不额外向容器施加反冲。透明液体、薄膜和复杂容器的重建仍可能失败。弹性体采用体积模型，悬挂布料、预张力和固定边缘没有专门的约束求解。

液体默认运动黏度为 10⁻⁶ m²/s，使用 Genesis 每步应变与剪切系数的近似换算，尚未做流变标定。涉及粒子的接触时间由逐帧几何邻近估计，在 `events.json` 标为 `particle_proximity`，网格物体采用有向包围盒。只有刚体对可触发 `on_contact`。拟合时还会比较投影粒子的中心、范围及渲染掩码。审核失败的样例仍按原流程记录。

## 可选的 M2 真值轨迹诊断

先跑到 `assets`，在 `sources/<scene>/scene_assets.json` 查找带 `asset` 的对象 ID。为每个对象指定对应的 PhyCoVE 真值 ID。下例左侧的名称仅作示例，应按你的跟踪结果填写。对该场景，B01 是星星玩具球，B02 是足球，C01 是玩具箱。

```bash
.venv/bin/python -m code2image.video_edit.oracle_render \
  --case ball_box_rebound/edit_remove_football_at_2s \
  --map star_ball=B01 --map football=B02 --map toy_box=C01
```

该命令分别输出 `oracle_asset/simulation/sources/<scene>/draft.mp4` 和 `oracle_asset/simulation/cases/<scene>/<case_id>/draft.mp4`，用于检查投影、遮挡和删除时刻。只支持固定透视相机、物体尺寸可用且无需新增资产的仿真用例。正式推理不会读取这些真值或产物。

## M7 草稿加噪与单视频参考（默认）

已经有草稿时，使用主环境和本地 `.venv-sglang` 的 SGLang 1.0.0、标准 H3 Ref2VA 权重、FFmpeg 与 FFprobe 即可。单独从 `refine` 开始不需要 GPT、独立的 Qwen PE 或物理仿真。默认使用当前可见 GPU，未设置 `CUDA_VISIBLE_DEVICES` 时使用 0–7 号卡，TP 为 2。通过 `--devices` 和 `--tp` 可调整。

```bash
# 读取两条已有 CPU 草稿，输出到 pilot/h3_draft_init，保留 pilot/h3_cpu_drafts
bash scripts/run_ball_box_rebound_draft_init.sh

# 仅做加速案例，用更低的噪声强度单独保存一次实验
bash scripts/run_ball_box_rebound_draft_init.sh \
  --case ball_box_rebound/edit_fast_initial_velocity --noise-strength 0.35 \
  --out outputs/code2video_editing/pilot/h3_draft_init_035
```

通用入口为 `bash scripts/run_code2video_editing.sh --start-at refine --draft-root DIR --out OUT`。草稿路径为 `DIR/<scene>/<case_id>.mp4`。省略 `--draft-root` 则读取本轮 `predicted/<split>/drafts/`。外部 `--ref2va-url` 未接入这套扩展，若传入会报错。服务进程通过 `SGLANG_EXTERNAL_MODEL_PACKAGE` 加载仓库内的 [H3 扩展](../code2image/video_edit/h3_draft_pipeline/__init__.py)，无需修改虚拟环境。

H3 的 `conditions` 只有源视频，提示词用原始定量编辑指令，要求源片只提供外观和镜头。模型仍能看到源片运动。草稿只进入目标 latent 初始化，96 帧按 24 fps 保留，复制末帧至 107 帧。全局加噪使用 H3 原生 VAE 和采样器的实际视频 σ，越低越偏向保留草稿，越高留给模型重绘的空间越大。

`--noise-strength` 默认 0.5，取值在 0 与 1 之间。`--steps` 默认 200，表示完整调度表的步数。按视频 shift 12 计算，最近的内部节点约为 σ=0.493，索引 185，从这里去噪约 15 步。音频分支使用相同索引及自身 σ，从零归一化 latent 加噪，只保留联合模型所需的状态。跳过音频解码，传输所需的静音轨在发布前移除。

每例写到 `<out>/predicted/<split>/cases/<scene>/<case_id>/`。在 `output.request.json` 查看源片与草稿各自的角色，在 `draft_init.json` 查看实际起始索引、σ、去噪步数、种子和草稿摘要。`output.mp4` 保留 H3 尾帧，`comparison.mp4` 按 **Source | Target | Output** 拼接前 96 帧。沿用同一输出目录改参数会更新同名成片，比较不同强度时请分开指定 `--out`。

## M6 双参考生成和三栏对比（对照）

先准备 [H3 和 Qwen PE 环境](phycove_render.md)。从 M4 拟合缓存继续，沿用两条默认编辑，并临时允许源片重放不达标，可运行以下命令。

```bash
bash scripts/run_code2video_editing.sh --resume --start-at replay --noise-mode none \
  --qwen-devices 0,1 --gpt-model gpt-6.3-astra --skip-replay-check
```

仅运行 M6 时用 `--start-at refine --noise-mode none`。下面的命令复用两条 CPU 试跑草稿，输出到单独目录。

```bash
bash scripts/run_code2video_editing.sh --start-at refine --noise-mode none \
  --draft-root outputs/code2video_editing/pilot/cpu_preview/simulation/drafts \
  --out outputs/code2video_editing/pilot/h3_cpu_drafts
```

每个案例的结果在 `<out>/predicted/<split>/cases/<scene>/<case_id>/`。Qwen PE 先读取成对的源片帧和草稿帧，再释放显存。H3 接收原始源片和编辑草稿，分别提供外观与运动参考。没有草稿会报错。可用 `--devices`、`--tp`、`--steps` 和 `--ref2va-url` 配置 H3，用 `--pe-devices` 指定 Qwen PE 使用的设备。

原始 H3 成片保存为 `output.mp4`，保留额外尾帧。成片写入后才解码目标视频，按 **Source | Target | Output** 从左到右拼成 `comparison.mp4`，三路均使用前 96 帧、24 fps、4 秒。再次运行时会复用输入及参数匹配的 H3 成片并重建对比。

## 独立的八卡 H3 实验入口

先确认对应仿真案例的 `drafts/` 文件已发布，并准备 [H3 双视频渲染环境](phycove_render.md)。以下命令对一条模拟刚体样例运行 Qwen PE 和 H3 双参考生成。源视频提供外观，草稿提供编辑运动。

```bash
bash scripts/run_phycove_render_8gpu.sh \
  --data data/PhyCoVE \
  --draft-root outputs/code2video_editing/pilot/predicted/simulation/drafts \
  --out outputs/code2video_editing/pilot/h3_simulation \
  --case ball_box_rebound/edit_fast_initial_velocity \
  --arms dual --no-preview --seed 42
```

可重复传入已通过的仿真 `--case`。`--draft-root` 必须保留，省略后现有渲染器会用编辑真值轨迹生成草稿。`--no-preview` 只禁用预览。H3 成片位于 `h3_simulation/predictions/PhyCoVE/quantitative_en/<model>/videos/<scene>/<case_id>.mp4`。若修改草稿或推理设置，请指定新的 H3 输出目录。
