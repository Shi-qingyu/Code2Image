# PhyCoVE 视频编辑 M2–M7 运行指南

**两个 Shell 入口默认采用 `--workflow direct`，每条编辑只运行一次 Genesis。** `bash scripts/run_code2video_editing.sh` 默认运行到 H3 精修，添加 `--stop-after render` 只生成 RGB 草稿。原流程通过 `--workflow fitted` 保留。底层 Python 入口沿用原默认值 `fitted` 和 `scene`，显式传入 `--workflow direct` 会默认运行到 `refine`。

## 环境准备

在仓库根目录的同一个 Bash 终端执行。运行基准时需准备 `data/PhyCoVE`。两种输入都需要[M1 所需的 Qwen 与 SAM 3 环境](code2video_editing_m1.md) 和 CUDA。默认的 `sam3d` 模式还需要 [SAM 3D Objects 权重](sam3d.md)。GPT 将收到源片关键帧、观测数据、物理程序与编辑指令。仅启用复核时发送重放和草稿对比图。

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

脚本默认传入 `--stop-after refine`，接受下列 Python 命令的所有选项。当计算节点缺少 `libGL.so.1` 时，脚本优先尝试仓库 SAM 3D 环境中 Nsight Compute 附带的 Mesa 库，只修改本次进程的运行库搜索路径。此类节点建议用 `bash scripts/run_code2video_editing.sh --workflow fitted` 替换下文拟合示例中的 `.venv/bin/python -m code2image.video_edit run`。

每段源片共享一套跟踪、3D 资产和初态。默认草稿为 640×360、24 fps、96 帧，`--width` 可指定 32 的正整数倍。指令第 49 帧对应内部索引 48，即 2 秒。

## 使用基本几何体与组合几何体

在 Direct 流程中，`--asset-mode` 同时选择物理几何与草稿渲染方式。两种参数化模式均保留 Qwen 观测、SAM 3 跟踪和 GPT 规划，跳过 SAM 3D 和高斯渲染。CPU 根据 Genesis 输出的刚体位姿或粒子状态渲染彩色 RGB 草稿，后续可照常交给 H3。

| 模式 | 物体表示 | 默认输出目录（位于 `outputs/code2video_editing/`） |
| --- | --- | --- |
| `sam3d`（默认） | 重建网格、碰撞体和高斯外观 | `direct/` |
| `primitive` | 每个有限物体选一个长方体、球、椭球、圆柱或胶囊体 | `direct_primitive/` |
| `compound` | 可混用单体和由 2–32 个部件组成的物体 | `direct_compound/` |

```bash
# 同一源片的两种表示。只检查资产时将 render 换成 assets
bash scripts/run_code2video_editing.sh --asset-mode primitive \
  --case curling_collision/edit_blue_mass_x3 --stop-after render
bash scripts/run_code2video_editing.sh --asset-mode compound \
  --case curling_collision/edit_blue_mass_x3 --stop-after render

# 批量入口也按模式分目录，先检查执行计划
bash scripts/run_phycove_bottom53.sh --asset-mode compound --dry-run
```

两种模式省略 `--workflow` 时会选择 `direct`。形状和材质独立选择，每个物体有一个 ID、一种材质、一个初始位姿、一组线速度和角速度。材质可选 `rigid`、`elastic`、`plastic`、`liquid` 或 `sand`。固定物体必须是刚体。

- 组合刚体的各部件共用一个刚体位姿，可留出凹槽或开口。相交部件可能重复计算惯量，建模时尽量让相邻部件只在边界接触。
- 组合软体、液体和沙粒的部件描述初始体积。程序在局部坐标中对几何并集采样，重叠区域只计算一次质量，仿真后由粒子决定形变。初态生成时保留规划中明确指定的四类 MPM 材质。不同材质或独立运动的物体须分 ID。
- 开口容器可以在两种模式下指定 `hollow: true`。圆柱和长方体分别展开为底板加 16 块或 4 块侧壁，共用一个刚体。初始内容物单独建模。详见[材质和填充物](#刚体与四类-mpm-材料)和[基准中仍需适配的物理机制](phycove_materials.md)。

在 `sources/<scene>/scene_plan.json` 查看 GPT 选择的形状。下面是锅盖的几何字段，整个组合体会按局部包围盒中心重新居中。

```json
{
  "shape": "compound",
  "parts": [
    {"shape": "cylinder", "size": [0.24, 0.24, 0.02], "offset": [0, 0, 0]},
    {"shape": "sphere", "size": [0.04, 0.04, 0.04], "offset": [0, 0, 0.03], "color": [0.12, 0.12, 0.12]}
  ]
}
```

- 单体使用 `size_m`，部件使用 `size` 与 `offset`，均以米计。尺寸是局部 XYZ 全长。圆柱和胶囊沿局部 Z 轴，横截面为圆，胶囊总长含两端半球。`rotation_deg` 为 XYZ 角度，按 Rz Ry Rx 组合。父体旋转相对世界，部件旋转相对父体。未指定的颜色从源片关键帧的掩码区域估计。水平地面用固定 `plane` 表示，画面沿用背景。
- 物体深度由投影轮廓和尺寸估算。默认垂直视场 36°、俯角 12°，可用 `--primitive-fov-y`、`--primitive-pitch` 覆盖。相机高度按支撑关系推断，缺少可靠参照时用 1.2 米，也可用 `--primitive-camera-height` 显式指定。单目尺度与相机参数均为估计值。
- `scene_assets.json` 保存局部几何和世界位姿，`assets/object_*.obj` 供离线检查。实际仿真与渲染读取编辑后的 `cases/<scene>/<case_id>/scene.json` 中的 `parts`。等比缩放同步修改部件尺寸和偏移。首帧 `add` 支持克隆，也支持直接给出 `geometry`、`position`、`color`（RGB 0–1）、`mass`（固定体用 null）、`friction`、`restitution` 创建新刚体。

只想试做资产时，可以直接从[八个示例](../examples/primitive_assets.json)导出带颜色的局部坐标 OBJ 和 MTL。此命令只依赖 NumPy，不会启动模型或物理引擎。父体的世界旋转保留在 JSON 中。

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path
from code2image.video_edit import primitives

out = Path("outputs/primitive_assets")
out.mkdir(parents=True, exist_ok=True)
for name, spec in json.loads(Path("examples/primitive_assets.json").read_text()).items():
    plan = primitives.plan_geometry(spec, "compound")
    primitives.write_obj(out / f"{name}.obj", primitives.body_parts(plan))
PY
```

## 从感知到编辑的简化流程

默认结果在 `outputs/code2video_editing/direct/predicted/<split>/`，其中源目录为 `sources/<scene>/`，案例目录为 `cases/<scene>/<case_id>/`。下列阶段均可传给 `--stop-after`。指定 `--start-at` 时要求上游缓存与输入、模型、代码和配置匹配。

| 阶段 | 操作和检查点 |
| --- | --- |
| `prepare → observe → track → scene` | Qwen 观察源片，SAM 3 生成轨迹与掩码。GPT 校对对象、支撑、尺度和容器信息。可在 `tracks.mp4` 与 `scene_plan.json` 检查。编辑指令留到 `edit` 阶段。 |
| `assets → keyframes` | SAM 3D 为每个物体从清晰关键帧重建网格与高斯。相机和物体配准后，用稀疏观测修正初始位置。查看源目录的 `scene_assets.json`、`keyframes/scene.json` 和 `keyframes/keyframes.json`。在物体后来经过的区域，优先用首帧无遮挡的像素修正背景残影。对照 `background.png` 和 `keyframes/background.png`。 |
| `program` | GPT 查看起始帧、跨时刻采样、资产锚点和早期速度，估计初态。模型输出在源目录的 `initial/state.json`，校验后的位姿在 `initial/scene.json`，物性和速度在 `initial/program.json` 与 `initial/physics.phys`。 |
| `edit → simulate → render` | GPT 按指令修改副本。查看案例目录的 `patch.json`、`diff.json`、`scene.json`、`program.json` 与 `interventions.json`。Genesis 输出 `motion/` 和 `events.json`。3DGS 直接生成 `draft.mp4`，省去逐帧控制图。 |
| `refine` | H3 的外观参考为源片，目标 latent 从已发布的 `drafts/<scene>/<case_id>.mp4` 加噪初始化。核对案例目录的 `draft_init.json`、`output.mp4` 和 `comparison.mp4`。 |

```bash
# 默认的两条编辑，先检查共享初态，再生成各自的草稿
bash scripts/run_code2video_editing.sh --stop-after program
bash scripts/run_code2video_editing.sh --start-at edit --stop-after render

# 只重跑精修。保持上游输出，另存不同噪声强度的成片
bash scripts/run_code2video_editing.sh --start-at refine \
  --draft-root outputs/code2video_editing/direct/predicted/simulation/drafts \
  --out outputs/code2video_editing/direct_sigma07 --noise-strength 0.7

# 自有源片无需 PhyCoVE 清单或目标视频。可重复传入 --instruction
bash scripts/run_code2video_editing.sh --source-video /path/to/source.mp4 \
  --instruction "把球的初速度提高 20%，方向不变。" \
  --instruction "从第 49 帧起移除足球。"
```

自有源片使用固定相机、方形像素、16:9、24 fps、96 帧。结果写入 `predicted/custom/`，源片内容和指令各自决定匿名目录名，改动指令或调整顺序可复用同一源片。三栏对比为源片、草稿、成片。PhyCoVE 任务在生成完成后制作源片、目标、H3 基线和本次成片的对比，缺少基线时省略该栏。

**支持的编辑范围**　首帧可以调整初始位置、旋转、线速度、角速度、全局重力，或对独立资产执行克隆、替换和等比缩放。替换使用场景内现有资产，沿用目标物体的物性。缩放同时作用于碰撞几何和高斯外观。容器与填充物的耦合几何暂不支持单独缩放或替换。物体删除和可用的材料参数变化支持中途执行，物体速度与姿态等初始量只在第一帧设置。原始指令中的帧号从 1 开始，补丁的 `frame_index` 从 0 开始。

**近似与限制**　单目尺度、质量、遮挡前状态和旋转存在不确定性。传送带等外部驱动机构在简化流程中可用固定支撑和被载物体的初速度近似，无法保证持续驱动。定时编辑前的运动来自同一初态的仿真，可能与源片有偏差。无需多轮搜索时，首先检查 `initial/state.json` 中的假设与 `diff.json`。只有 `fitted` 模式会对照源片重放。

## 使用 fitted 做重放对照

以下拟合、重放及复核命令使用 `--workflow fitted`。默认只拟合一轮，记录误差后继续执行编辑。增加 `--with-reviews` 可要求复核通过才发布草稿。

新生成的复核记录标注 `decision: skipped` 和 `passed: null`。数值结果见 `fit.json` 的 `metrics` 与 `replay/metrics.json`。默认续跑可复用签名与文件校验均匹配的旧拟合，包括此前被拒的结果。此时保留旧报告，以当次运行日志为准。已跳过复核的缓存不能代替严格验收。

```bash
# 恢复源片与编辑草稿复核
bash scripts/run_code2video_editing.sh --workflow fitted --with-reviews --stop-after render
# 保留两次 GPT 复核，仅放宽源片重放的验收条件
bash scripts/run_code2video_editing.sh --workflow fitted --with-reviews --skip-replay-check --stop-after render
```

### 使用 fitted 跑完计划中的五条指令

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

### 查看 fitted 结果和排错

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

**交给 H3 的草稿只取本次发布的 `drafts/<scene>/<case_id>.mp4`。** 案例目录里的 `draft.mp4` 也可能是未通过审核的诊断结果。先检查命令退出状态、`manifest.jsonl` 与对应的审核文件。重新生成时，旧版发布文件会移到 `previous_drafts/`。开启复核后，拟合没有通过时可查看源目录的 `attempts/fit/<时间戳>/round_*/candidate_replay.mp4`、`events.json` 和 `metrics.json`。

```bash
root=outputs/code2video_editing/pilot/predicted/simulation
tail -20 "$root/manifest.jsonl"
cat "$root/sources/ball_box_rebound/replay_review.json"
cat "$root/cases/ball_box_rebound/edit_remove_football_at_2s/edit_review.json"
```

- **源片重放失败**　先对照 `tracks.mp4`、视觉重放和物理重放。默认各评估物体的可见帧中心误差中位数应在画面对角线的 3% 以内，接触时刻与证据窗口的偏差不超过 2 帧。分别由 `--max-center-error` 和 `--max-contact-error` 控制。仅严格复核模式会因数值超标、漏碰、多碰、顺序异常或 GPT 审核失败而阻止编辑。先排查 ID、几何、尺度和程序假设。
- **编辑失败**　先检查 `manifest.jsonl` 与 `attempts/`。启用复核后再查看 `edit_review.json`，GPT 会依据实际仿真结果修正补丁。干预前漂移、删除后的残留碰撞或掩码都会导致拒绝。若标记 `source_model_error`，回查源片重放。
- **预算与复跑**　默认每轮拟合最多 `--fit-trials 12` 次，`--substeps 16` 指每视频帧的仿真步数。`--repairs 1` 控制格式修复，`--reviews 2` 控制补看源帧的次数上限，启用复核时也控制复核后的额外修正轮数。直接重跑默认复用完整匹配的缓存。指定 `--start-at` 时必须有有效的上游结果。修复后可配合 `--no-resume` 强制重算指定范围。

```bash
# 保持其他参数与原任务一致，使用已有源程序初稿，增大拟合预算并继续到渲染
.venv/bin/python -m code2image.video_edit run \
  --case ball_box_rebound/edit_fast_initial_velocity \
  --start-at fit --fit-trials 24 --no-resume --stop-after render
```

## 刚体与四类 MPM 材料

固定相机下，M1 从源视频识别材料，在 `scene_plan.json` 记录 `simulation_material`。M4 在 `physics.phys` 中确定求解器和参数。M5 支持首帧初速度、受限外力、首帧克隆、删除和按帧修改下表参数。三种资产模式均可使用下表材料，运行 [53 例批处理](phycove_score.md) 时无需另加材料开关。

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
bash scripts/run_code2video_editing.sh --asset-mode primitive --stop-after render \
  --case cup_water_drop/edit_high_viscosity_water --out outputs/code2video_editing/water
bash scripts/run_code2video_editing.sh --asset-mode compound --stop-after render \
  --case gym_landing_mat/edit_young_modulus_rebound
```

单目估计依赖可见的物体边界和尺度。对源片中可辨认的直立圆形或矩形容器，场景计划可用 `fill` 指定容器、截面和填充高度比例。程序据此建立简化的开口容器和独立的内容物体积。为减少薄壁漏水，求解器按网格间距设置耦合距离，并在每个子步把越过内壁的内容物粒子投影回内侧，允许从开口流出。这项几何修正不额外向容器施加反冲。

若内容物有源帧定位框但无法单独分割，M2 按容器内腔与液位生成独立体积，并用框内像素的中位颜色近似外观。`sam3d` 在 `scene_assets.json` 将其标记为 `reconstruction.proxy = cavity`。M3 预览中该体积随容器移动，观测覆盖率为零，仿真从首帧开始独立求解。缺少实测轨迹时无法据此证明重放准确。弹性体采用体积模型，悬挂布料、预张力和固定边缘没有专门的约束求解。

在参数化模式下，初始填充物与直立容器的 `shape` 相同。只需提供 `fill`，内腔和液位决定尺寸、位置与方向。圆形用 `round`，矩形用 `rectangular`，`fraction` 为占内腔高度的比例。对于编辑阶段的新增操作，参考[四材质补丁](../examples/primitive_materials.json)。也可在首帧给已建模的空容器加水，例如以下单条 `edits` 元素。

```json
{
  "op": "add", "frame_index": 0, "object_id": "water",
  "fill": {"container": "cup", "section": "round", "fraction": 0.7},
  "color": [0.12, 0.58, 0.85], "material": "liquid",
  "density": 1000, "young": 180000, "poisson": 0.30, "kinematic_viscosity": 0.000001
}
```

新增体积默认静止，可再设置 `initial_velocity` 和 `initial_angular_velocity`。几何与初态使用米、米/秒和弧度/秒。初始质量约等于粒子数乘以间距的三次方再乘密度。几何远小于粒子间距时体积误差会很大。

液体的 `young` 和 `poisson` 用于控制数值可压缩性。示例参数是一次落地测试采用的有效值。可检查参数化模式的 `events.json` 中 `liquid_volume_ratio[物体 ID]`，每帧值为所有等体积初始粒子的平均 `det(F)`，删除后为 `null`。数值远低于 1 时应排查过低的压力刚度、网格分辨率和碰撞。该指标无法单独验证液面、浮力或容器是否泄漏。CPU 草稿中非刚体采用随形变梯度变化的粒子表面，液体显示为带高光的不透明表面。稀疏飞溅时仍可见颗粒。

液体默认运动黏度为 10⁻⁶ m²/s，使用 Genesis 每步应变与剪切系数的近似换算，尚未做流变标定。涉及粒子的接触时间由逐帧几何邻近估计，在 `events.json` 标为 `particle_proximity`，网格物体采用有向包围盒。只有刚体对可触发 `on_contact`。拟合时还会比较投影粒子的中心、范围及渲染掩码。审核失败的样例仍按原流程记录。

### 在 CPU 上单独测试四种材质

下面的示例只需要主环境、Genesis 环境和 `libGL.so.1`，可在没有模型权重、GPT 密钥和视频素材时运行。修改 `examples/primitive_materials.json` 即可调整各物体的形状、材质、初始位置和速度。从左到右是水、弹性体、黏土和沙粒。输出目录包含物理程序、粒子轨迹和 96 帧视频。

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
import numpy as np
from PIL import Image
from code2image.genesis_program import compile_program
from code2image.runtime import write_json
from code2image.video_edit import patch, physics
from code2image.video_edit.__main__ import options
from code2image.video_edit.cache import read

out = Path("outputs/primitive_materials")
out.mkdir(parents=True, exist_ok=True)
args = options(["run", "--asset-mode", "compound", "--backend", "cpu",
                "--grid-density", "32", "--particle-size", ".018"])
eye = np.array([0., -2.7, 1.45])
forward = np.array([0., 0., .25]) - eye
forward /= np.linalg.norm(forward)
right = np.array([1., 0., 0.])
view = np.eye(4)
view[:3, :3] = [right, np.cross(forward, right), forward]
view[:3, 3] = -view[:3, :3] @ eye
floor = dict(id="floor", shape="plane", dynamic=False, position=[0., 0., 0.],
             size=[3., 2., .01], rotation=np.eye(3).tolist())
base = dict(objects=[floor], asset_mode="compound", view=view.tolist(), frames=96,
            fps=24, width=640, height=360, K=[[935,0,320],[0,935,180],[0,0,1]],
            background=str(out / "background.png"))
Image.new("RGB", (640, 360), (226, 228, 228)).save(base["background"])
source = compile_program('body("floor", gs.materials.Rigid, fixed=True)', base)
edits = read(Path("examples/primitive_materials.json"))
scene, program, timeline, diff = patch.apply_patch(base, source, edits)
write_json(out / "scene.json", scene)
write_json(out / "program.json", program)
(out / "physics.phys").write_text(physics.serialize_program(program))
physics.simulate(args, scene, program, out, timeline)
print(physics.render(args, scene, program, out, controls=False))
PY
```

## 可选的 M2 真值轨迹诊断

先跑到 `assets`，在 `sources/<scene>/scene_assets.json` 查找带 `asset` 的对象 ID。为每个对象指定对应的 PhyCoVE 真值 ID。下例左侧的名称仅作示例，应按你的跟踪结果填写。对该场景，B01 是星星玩具球，B02 是足球，C01 是玩具箱。

```bash
.venv/bin/python -m code2image.video_edit.oracle_render \
  --case ball_box_rebound/edit_remove_football_at_2s \
  --map star_ball=B01 --map football=B02 --map toy_box=C01
```

该命令分别输出 `oracle_asset/simulation/sources/<scene>/draft.mp4` 和 `oracle_asset/simulation/cases/<scene>/<case_id>/draft.mp4`，用于检查投影、遮挡和删除时刻。只支持固定透视相机、物体尺寸可用且无需新增资产的仿真用例。正式推理不会读取这些真值或产物。

## M7 草稿加噪与单视频参考（默认）

已有 `bottom53_direct_compound` 成片时，可用 `bash scripts/run_phycove_noise.sh` 运行[五档加噪强度消融](phycove_noise.md)。该入口复用原草稿与 0.50 对照，另行生成四档成片、九宫格对比视频和配对评估结果。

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

每例写到 `<out>/predicted/<split>/cases/<scene>/<case_id>/`。在 `output.request.json` 查看源片与草稿各自的角色，在 `draft_init.json` 查看实际起始索引、σ、去噪步数、种子和草稿摘要。`output.mp4` 保留 H3 尾帧。沿用同一输出目录改参数会更新同名成片，比较不同强度时请分开指定 `--out`。

PhyCoVE 的 `comparison.mp4` 从左到右为 **Source | Target | H3 baseline | Output**，各取前 96 帧，24 fps，共 4 秒。基线默认读取 `outputs/h3_phycove/<split>/<scene>/<case_id>/edited.mp4`，可用 `--h3-baseline-root` 指定包含 `simulation/` 和 `real/` 的目录。缺少对应文件时保留 **Source | Target | Output** 三栏。目标片和基线只在成片生成后用于拼接。

## M6 双参考生成和视频对比（对照）

先准备 [H3 和 Qwen PE 环境](phycove_render.md)。从 M4 拟合缓存继续，沿用两条默认编辑，可运行以下命令。

```bash
bash scripts/run_code2video_editing.sh --workflow fitted --resume --start-at replay --noise-mode none \
  --qwen-devices 0,1 --gpt-model gpt-6.3-astra
```

仅运行 M6 时用 `--start-at refine --noise-mode none`。下面的命令复用两条 CPU 试跑草稿，输出到单独目录。

```bash
bash scripts/run_code2video_editing.sh --start-at refine --noise-mode none \
  --draft-root outputs/code2video_editing/pilot/cpu_preview/simulation/drafts \
  --out outputs/code2video_editing/pilot/h3_cpu_drafts
```

每个案例的结果在 `<out>/predicted/<split>/cases/<scene>/<case_id>/`。Qwen PE 先读取成对的源片帧和草稿帧，再释放显存。H3 接收原始源片和编辑草稿，分别提供外观与运动参考。没有草稿会报错。可用 `--devices`、`--tp`、`--steps` 和 `--ref2va-url` 配置 H3，用 `--pe-devices` 指定 Qwen PE 使用的设备。

原始 H3 成片保存为 `output.mp4`，保留额外尾帧。`comparison.mp4` 使用与 M7 相同的布局和基线目录。再次运行时会复用输入及参数匹配的 H3 成片并重建对比。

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
