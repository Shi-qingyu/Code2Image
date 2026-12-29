# Code2Video 物理视频编辑实施计划

## 局部仿真推理

使用 [run_code2video_focused.sh](scripts/run_code2video_focused.sh) 可以保留源片背景，只重绘参与编辑的物体。新流程使用 SAM 3D 外观、基本几何体或简化凸包碰撞，并从草稿加噪强度 `0.8` 开始 H3 精修。支持读取已有 Direct 实验的初态和补丁，具体命令见[局部仿真推理说明](docs/code2video_focused.md)。

## 当前默认流程

Direct 可通过 `--asset-mode primitive` 使用基本几何体，或通过 `--asset-mode compound` 组合多个部件。两者均支持刚体、弹性体、弹塑性体、液体和沙粒，从源片观测估计米制几何，并在 CPU 上渲染彩色草稿。参见[参数化资产用法和限制](docs/code2video_editing_m2_m5.md#使用基本几何体与组合几何体)与[基准材质盘点](docs/phycove_materials.md)。下图展示默认 `sam3d` 模式。

`bash scripts/run_code2video_editing.sh` 默认使用 `--workflow direct`。输入为一段源视频和一条或多条编辑指令。每段源片只重建一次，编辑分支共享同一份不可变的物理初态。详见[运行命令、产物和限制](docs/code2video_editing_m2_m5.md)。

```mermaid
flowchart TD
    V[源视频] --> P[Qwen 观测和 SAM 3 跟踪]
    P --> G[GPT 核对实例、支撑关系和几何尺度]
    G --> A[按物体选关键帧，SAM 3D 重建资产和相机]
    A --> K[稀疏中心、早期速度和首帧位置估计]
    K --> I[GPT 看源帧并推断材质、物性、位姿和初速度]
    V --> I
    I --> F[校验并冻结源场景和初态]
    F --> E[GPT 生成局部编辑补丁]
    U[编辑指令] --> E
    E --> S[应用补丁，Genesis 仿真]
    S --> R[3DGS 渲染 RGB 草稿]
    R --> H[H3 编码草稿，加噪并去噪]
    V -->|外观参考| H
    U --> H
    H --> O[编辑成片]
```

1. 感知阶段只看源片。GPT 的第一次几何规划为资产重建提供实例、尺度、支撑和容器先验。SAM 3D 按每个物体的可见性选择关键帧。源帧索引、轴向和单位在各阶段保持一致。
2. [初态推断](code2image/video_edit/direct.py)结合带物体 ID 的视频抽帧与[稀疏观测](code2image/video_edit/keyframe_scene.py)。关键帧可能晚于物体入画或碰撞，GPT 可以修正初始中心和相对朝向，并用 `assumptions` 记录无法由单目源片唯一确定的参数。模型输出 JSON，程序据此生成受限的 Genesis 输入。
3. [编辑](code2image/video_edit/editor.py)独立读取冻结场景、源帧和单条原始指令。[补丁编译器](code2image/video_edit/patch.py)将资产、物性和初态变更应用到副本，保留可检查的差异和定时干预。每条编辑只仿真一次，渲染器与仿真器共用这份副本。背景底图在后续物体经过的区域尽量复用首帧清晰像素，避免把落地后的物体留在背景里。H3 读取 RGB 草稿作为加噪起点。
4. 这条路径省去逐帧 3D 姿态估计、物理参数搜索和未编辑源片重放，仍保留 2D 跟踪和跨关键帧注册。关键帧选错、原始背景残影、未知外力或约束都可能影响结果。诊断时先对照源帧和初态，再看草稿的物体轨迹，最后检查精修前后的外观与运动。

## 备选的拟合流程及原始实验设计

下文 M1–M7 的密集位姿、参数拟合与重放方案由 `--workflow fitted` 保留，用于对照和排错。脚本入口默认运行上面的简化流程。

**第一轮只做 PhyCoVE 的子集，先让同一段源视频生成一份能重放的物理程序，再从这份程序派生多个编辑。** M0 可直接使用现有脚本。新增代码从 M1 开始，每次实现一个里程碑，保存中间结果，按该节的验收条件决定能否进入下一步。文末有可直接交给 agent 的首个任务。

## 1. 最终要交付什么

输入为 `source.mp4 + instruction`。输出包括可修改的源场景和物理程序、结构化编辑、Genesis 编辑轨迹、3DGS 运动草稿、H3 成片和同步对比页。给定同一份源程序，换指令时应只重算受影响的步骤。

**所有需要判断物理规律、选择建模方法、写代码或诊断失败的任务都交给 GPT。** Qwen3.8-27B 负责从视频中提取可见证据、定位指令提到的候选对象，最后做 H3 提示词增强（PE）。GPT 能直接查看关键帧和跟踪结果，独立判断 Qwen 的候选是否成立。

```mermaid
flowchart TD
    S[源视频] --> Q[Qwen 提取视觉证据]
    Q --> T[SAM 3 分割与跨帧跟踪]
    T --> G[GPT 建立物理场景，选择碰撞体与约束]
    G --> A[SAM 3D 资产、相机配准、轨迹估计]
    A --> P[GPT 编写源物理程序和反演方案]
    P --> F[编译、数值拟合、Genesis 重放]
    F -->|默认| B[冻结源程序]
    F -->|--with-reviews| D[GPT 对照源片诊断偏差]
    D -->|修正程序或参数范围| P
    D -->|通过重放验收| B
    U[编辑指令] --> I[Qwen 提取候选对象与指令原文]
    Q --> I
    I --> E[GPT 确定干预并编写代码补丁]
    B --> E
    E --> R[Genesis 重新仿真与 3DGS 渲染]
    R -->|默认| W[编辑草稿]
    R -->|--with-reviews| V[GPT 核对指令与物理后果]
    V -->|修正补丁| E
    V -->|验收通过| W
    S --> PE[Qwen PE]
    U --> PE
    W --> PE
    PE --> H[H3 生成编辑视频]
    S -->|Video 1| H
    W -->|Video 2| H
```

默认跳过下文的 `review_replay` 和 `review_edit`。源片重放误差仅供诊断。使用 `--with-reviews` 可启用相应复核、重试和验收条件。

### GPT 的两类任务

- **开发阶段**由 GPT coding agent 设计并实现仓库代码，包括多物体配准、逆物理优化、物理程序编译、Genesis 转接、定时干预、H3 采样器扩展、测试和故障修复。发现求解器或渲染器缺少能力时，提供最小复现和回归测试，在仓库里修复。
- **每条视频推理时**由 GPT 写该场景的物理程序和每条指令的编辑补丁，根据实际仿真误差修改。3DGS 表示外观，碰撞体提供几何，优化器在 GPT 设计的范围内拟合数值，Genesis 计算运动，渲染器输出画面。运行时只接受可校验的场景描述、受限物理代码和补丁，不能自行改仓库或验收标准。

| 调用 | GPT 读取什么 | GPT 交付什么 |
| --- | --- | --- |
| `plan_scene`，每段源片共享 | 源片关键帧、跟踪 ID、可见运动与遮挡 | `scene_plan.json`，含物体角色、碰撞体、约束、候选接触链和待核实问题 |
| `author_source`，每段源片共享 | 场景计划、标定、尺寸、带置信度的轨迹 | `physics.phys` 源程序和 `fit_spec.json` 反演方案 |
| `review_replay`，每次重放后 | 源帧与重放帧、候选程序、接触日志与残差 | `replay_review.json`，标出首个偏差及需要修正的观测、几何或代码 |
| `author_edit`，每条指令 | 原始指令、候选对象、冻结程序和源片证据 | `patch.json` 物理代码补丁和 `checks.json` 可验证的编辑条件 |
| `review_edit`，每次编辑仿真后 | 指令、实际代码差异、事件日志、同步草稿帧 | `edit_review.json`，确认干预和后果，或指出修补位置 |

例如，星星球撞箱后足球没有移动。GPT 需检查球是否命中箱子、反弹方向是否正确、随后是否真的接触足球，再决定修正碰撞几何、初态或恢复系数。只有 Genesis 算出的接触才能引起被动响应。保留 [CodingDINO](docs/codingdino.md) 的 Three.js 结果作为源片重建基线，禁止沿用其定时动画作为碰撞规则。

### 实验顺序与归因

| 里程碑 | 运动从哪里来 | 需要回答的问题 |
| --- | --- | --- |
| M0 · 几何草稿 Oracle | 编辑后真值轨迹 + 简单球盒 | 即使运动正确，H3 能否遵守编辑？ |
| M1–M2 · 资产 Oracle | 先用源真值，再用编辑真值驱动同一套 SAM 3D 资产 | 物体、相机、遮挡和渲染是否对齐？ |
| M3 · 源片视觉重放 | 从视频估计逐帧位姿，直接驱动资产 | 跟踪和单目配准损失了多少精度？ |
| M4 · 源片物理重放 | GPT 编写物理程序并根据 Genesis 重放误差迭代 | 不编辑时，物理程序能否复现源片的因果链？ |
| M5 · 物理编辑 | GPT 补丁 + Genesis，渲染编辑草稿 | 指令是否改变了正确的对象及后续碰撞？ |
| M6–M7 · 成片 | 默认源片作外观参考，草稿加噪初始化目标 latent。保留双参考对照 | 物理后果能否保留到成片，外观是否改善？ |

Oracle 表示诊断时使用了真值。M0 可与 M1 并行开展，M2 的真值实验依赖 M1 产出的掩码，缺少真值的实拍样例跳过这两项。正式预测从 M1 的源片观测和 M2 的源片资产进入 M3，不能依赖任何 Oracle 产物。

## 2. 样例、数据边界与文件约定

首轮选固定相机、少量刚体。先做下表前两行，跑通源片重放和一次编辑后再扩展。表中是开发样例，正式汇总需另列未参与调参的场景。

| 顺序 | PhyCoVE 样例 | 检查点 |
| --- | --- | --- |
| 1 | `simulation/ball_box_rebound/source` | 区分星星玩具球、玩具箱、足球和地面。检查撞箱、反弹、再接触足球的顺序 |
| 2 | `ball_box_rebound/edit_fast_initial_velocity` | 第 1 帧把玩具球初速度乘 1.2，保留方向，观察其余物体的后续响应 |
| 3 | `ball_box_rebound/edit_low_restitution` | 复用源程序，检查恢复系数减半对反弹的影响 |
| 4 | `ball_box_rebound/edit_remove_football_at_2s` | 第 49 帧移除足球，检查前 48 帧和之后的碰撞 |
| 5 | `soccer_ball_collision/edit_add_midpoint_ball` | 第 1 帧在两球中点添加静止球，检查新接触链 |
| 6 | `real/cup_two_bottle_collision/edit_remove_right_bottle` | 杯子中途入画，两瓶相似。重点检查约 2.1–2.3 秒的跟踪与接触 |

- 读取 `data/PhyCoVE/benchmark_manifest.json` 和 `data/PhyCoVE/real/benchmark_manifest.json`。按各自 manifest 所在目录解析相对路径。源片清单可复用 [video2code_sources.py](code2image/bench/video2code_sources.py)，调用 `load_sources(Path("data"), benchmarks=("phycove",))`，传入的是数据集的父目录。按 `edits[]` 枚举指令，默认 `prompts.quantitative.en`。分别统计源片数和编辑数。
- 调度器持有 `split/scene/case_id` 和路径。给预测进程导出白名单任务，只提供匿名源视频、指令和媒体元数据。模型看不到文件名、case ID、数据集源描述、`edit_dsl`、`physics_diff`、真值 ID、真值相机与轨迹、目标视频或含真值的对比图。`plan_scene / author_source / review_replay` 只看源片及从源片推导的证据。编辑指令与 `intent.json` 仅供定位和编辑分支使用，按实验组向 PE 和 H3 提供指令。
- 新增 `oracle`、`predicted`、`evaluation` 三个独立输出目录。真值读取器仅供 Oracle 和预测冻结后的评测使用。预测链条在真值文件不可读时也要能跑，测试中用拒绝访问的假数据验证。手工标注和修正单列为 `assisted`。
- 时间轴固定为 4 秒、24 fps、96 帧、16:9。内部索引 `i=0..95`，时间 `t=i/24`。指令和数据集的第 `f` 帧对应 `i=f-1`。干预在保存该帧状态前执行，物性变化可能到下次碰撞才可见。不得用补帧或变速掩盖错位。
- 世界坐标采用米、秒、千克，Z 轴向上。记录相机内参 `K`、世界到 OpenCV 相机的 `view`、分辨率和所有缩放补边变换。旋转用物体局部到世界的 `3×3` 矩阵。掩码用原分辨率，Qwen 的 `xyxy` 框单独标注 `0..1000` 坐标系。

### 新增代码和产物布局

建议新增 `code2image/video_edit/` 包，用 `__main__.py` 编排，`gpt_tasks.py` 管理上述调用，`evidence.py` 构造各阶段允许读取的证据。算法与 PhyCoVE 读取器分开。优先抽取现有函数，保留单图 Genesis 和旧 benchmark 入口。以下路径均为拟实现的接口。

```text
outputs/code2video_editing/<run>/<mode>/<split>/
  manifest.jsonl
  sources/<scene>/
    frames.json  inventory.json  tracks.json  masks/<id>/<frame>.png  tracks.mp4
    scene_plan.json  scene.json  camera.json  assets/  background.png  poses.npz
    visual_replay/  physics.phys  program.json  fit_spec.json  fit.json
    attempts/<stage>/<round>/  replay_review.json
    replay/{motion/,events.json,source_replay.mp4,metrics.json}
  cases/<scene>/<case_id>/
    intent.json  patch.json  checks.json  diff.json  scene.json  physics.phys  program.json
    attempts/<stage>/<round>/  edit_review.json
    interventions.json  motion/  events.json  controls/  draft.mp4
    pe_dual.json  output.request.json  output.mp4  comparison.mp4
  drafts/<scene>/<case_id>.mp4
```

`<mode>` 按实验区分，如 `oracle_primitive`、`oracle_asset`、`predicted`。源目录按源视频内容及配置复用，案例目录引用冻结源版本。`drafts/` 暴露给现有 H3 的只读输入。`manifest.jsonl` 每条记录阶段、输入摘要、配置、模型及代码版本、种子、产物、状态和失败原因。写临时文件后原子发布，仅在依赖签名一致且产物完整时跳过。修改补丁不得触发 SAM 3D 重建，修改相机须使相关位姿和后续缓存失效。

### GPT 调用与反馈约定

GPT的token在环境变量$CODEX_API，你可以使用

复用 [gpt.Client](code2image/gpt.py) 和 [genesis_planning._ask、author](code2image/genesis_planning.py) 的结构化校验与编译错误反馈。现有单图入口共享一个模型后端，新视频入口给 Qwen 和 GPT 分别配置客户端。在主进程显式调用 GPT，避免原入口的 `local_complete` 优先级和 `args.prompt` 把请求交给错误模型或将编辑意图带入源片推断。目标配置沿用 `GPT-6.3-Astra-medium`，用 `--gpt-model` 传部署实际提供的 ID，`--gpt-effort medium` 单独传入。GPT 不可用时报告失败，禁止静默切换到 Qwen。凭证从环境读取。

1. 当前 `Client.complete` 接收文本和一张可选图。拼图包含带帧号、时间、物体 ID 的源片局部，以及需要对照的预测帧。数值轨迹、单位、异常帧和接触日志用结构化文本传递。GPT 可指定需要复查的物体和帧区间，程序按同一权限取证。省略本地路径、凭证和原始高斯数组。
2. 每次保存输入摘要、模型 ID、提示词版本、输出、校验错误和选用的候选。源片缓存以源片摘要、观测版本、GPT 模型 ID、推理强度和提示词版本为键，不含编辑指令。编辑缓存包含冻结源版本和指令。只在首次调用、证据改变、编译报错或仿真复查时请求 GPT，数值搜索内部不逐次调模型。
3. 将语法修复和物理修复分开计数。建议各阶段最多补写 1 次格式错误、修正 2 轮物理假设，预算可配置。每轮重新校验、仿真和打分，保留满足硬约束的最佳候选。GPT 不能覆盖程序检测出的失败。预算用尽仍不合格时保存错误、最佳候选和待解决问题，停止该分支。

## 3. 按里程碑实现

### M0 · 用已有代码建立渲染基线

先读 [双视频实验说明](docs/phycove_render.md) 和 [phycove_render.py](code2image/bench/phycove_render.py)。以下是已有命令，在仓库根目录执行。第一条生成几何草稿和诊断预览，第二条需要八卡和模型环境。

```bash
.venv/bin/python -m code2image.bench.phycove_render prepare \
  --data data/PhyCoVE --out outputs/code2video_editing/pilot/oracle_primitive/simulation \
  --case ball_box_rebound/edit_remove_football_at_2s

bash scripts/run_phycove_render_8gpu.sh \
  --data data/PhyCoVE --out outputs/code2video_editing/pilot/oracle_primitive/simulation \
  --case ball_box_rebound/edit_remove_football_at_2s --arms source draft_text dual --seed 42
```

**验收**　逐帧看 `cases/ball_box_rebound/edit_remove_football_at_2s/preview.mp4`。草稿里足球在第 48 帧存在、第 49 帧消失。单独记录成片中的消失时刻、有无残影及玩具球后续运动。草稿正确而成片失败时，保留这个用例给 M6–M7。前端开发可独立继续。

### M1 · Qwen 提取观测，SAM 3 跟踪，GPT 建立物理场景

新增 `dataset.py`、`planning.py`、`tracking.py`。参考 [genesis_planning.py](code2image/genesis_planning.py)、[vlm_worker.py](code2image/vlm_worker.py) 和 [segmentation.py](code2image/segmentation.py)。

1. 解码并保存帧号、PTS、原始尺寸。先均匀抽取含首尾的时间点，结合全片帧差、快速运动、遮挡和新物体入画补采帧。给 Qwen3.8-27B 的帧附上时间和索引。接触候选区间用原始帧率复查。
2. Qwen 第一遍只看源片。`inventory.json` 记录稳定 ID、外观、可见运动、候选关键帧和框，包含可能接触的物体和支撑面。第二遍结合指令，把候选目标、相应原文、时间原文和歧义写入 `intent.json`。新增物体无需在源片找掩码。Qwen 不推断质量、材质参数或碰撞后果。
3. 已有 `prepare_masks` 可用单帧框或手工掩码初始化。新增视频跟踪接口，从每个物体最清晰、遮挡最小的帧双向传播。可先实现逐帧 SAM 3 + 运动预测框 + 掩码重叠和外观关联，再接原生视频预测器。身份不确定时重新检测和关联，保留失败记录。
4. `tracks.json` 每个物体每帧记录 `frame_index, id, status, bbox_px, center_px, mask_path, confidence`。区分 `visible / occluded / out_of_view / unknown`，没有观测时允许空掩码。暂时看不到的物体仍可能参与碰撞。世界中是否存在由 `present` 独立表示。

5. GPT 调用 `plan_scene`，根据源片证据判断哪些物体可动、固定或受外力驱动，选择碰撞代理、支撑关系、物理材料候选和潜在接触链。在源片中暂时静止的足球也可能是可动刚体。每项假设附证据帧和置信度。若有歧义，GPT 指定要补看的源帧或遗漏物体，由 Qwen 和 SAM 3 补观测。无法区分时保留多个假设，不编造精确物性。

沿用 `genesis_planning.parse_plan` 的 ID 约束，匹配 `[A-Za-z][A-Za-z0-9_-]{0,47}`，禁止 `__` 和重复 ID。`inventory.json`、`tracks.json`、`scene_plan.json` 按源片共享，`intent.json` 按编辑保存。下例并列展示各自的记录片段。构造 `plan_scene` 请求时只使用源片字段。

```json
{
  "inventory_item": {"id": "star_ball", "appearance": "red ball with stars",
                     "keyframe": 8, "bbox_2d": [120, 460, 195, 588]},
  "intent": {"candidate_ids": ["star_ball"], "mention": "star-patterned toy ball",
             "time_text": "From frame 1 onwards"},
  "scene_plan_item": {"id": "star_ball", "dynamic": true, "shape": "sphere",
                      "resting_on": "floor", "contact_candidates": ["toy_box", "football"],
                      "evidence_frames": [8, 9], "confidence": 0.8}
}
```

**验收**　输出叠加轮廓、ID、轨迹和帧号的 `tracks.mp4`，逐帧检查碰撞前后不串 ID。实拍杯子晚入画时能被发现。相同源片的两条指令只执行一次跟踪和 GPT 场景推断，生成两份候选意图。检查 GPT 请求中没有指令或真值，`scene_plan.json` 没有悬空 ID、循环支撑或重复定义。

### M2 · 建立物体资产，先用真值运动排查渲染

新增 `assets.py`、`render.py` 和隔离的 `oracle.py`。复用 [genesis_reconstruction.py](code2image/genesis_reconstruction.py) 与 [genesis_render.py](code2image/genesis_render.py)。现有 `reconstruct` 处理单张图，需要抽出单物体观测和多物体配准两个步骤。

1. 对每个参与运动或编辑的物体，取最佳帧及其掩码执行一次 SAM 3D Objects。同帧共享 MoGe 点图。保留局部 `.npz` 中的 `means, covariances, colors, opacities`，另存 PLY 供检查。按 GPT 的 `scene_plan.json` 构建碰撞体，优先用球、箱、平面，复杂物体再用简化网格。几何拟合失败时把尺寸、轮廓残差和叠图交回 GPT 调整假设。物理材质与视觉颜色、纹理单独记录。地面等可仅保留碰撞体。
2. 使用源片估计共享相机、地面、尺度和每个物体的局部原点。结合支撑关系、可见尺寸、深度和尺寸先验联合配准，记录尺度依据和不确定性。不同关键帧的单目深度尺度需要对齐。`scene.json` 沿用现有 `objects, K, view, width, height, fps, frames, background`。把资产到刚体坐标的固定偏移写入文件或一次性烘焙。
3. 静态相机下，用各帧未被动态物体遮挡的像素构建干净背景，补全从未露出的区域，保存补全掩码。准备移除的旧位置、阴影和反射也要处理。要保留遮挡关系的前景另存深度或遮挡层。避免将同一物体同时留在背景和 3DGS 中。
4. 给三种运动来源实现同一个写出接口，分别接真值、观测位姿和 Genesis。与 [genesis_sim._save_frame](code2image/genesis_sim.py) 对齐，每帧写 `motion/00000.npz` 等文件，刚体字段为 `<id>__pos[3]`、`<id>__rot[3,3]`。新增逐物体标量 `<id>__present`，旧文件默认存在。M2 和 M3 尚无物理程序，可从 `dynamic` 构造渲染器所需的 `program.bodies[id].solver`，取 `rigid` 或 `static`。渲染时按存在性筛选，再按相机深度处理遮挡。使用 `μ_world = R μ_local + p` 和 `Σ_world = R Σ_local Rᵀ`。
5. 仅在 Oracle 分支读取 `ground_truth_transforms.json`。参考 [phycove_draft.Camera](code2image/bench/phycove_draft.py) 处理主点偏移和 `view = diag(1,-1,-1,1) @ inv(camera_matrix_world)`。显式保存跟踪 ID 到真值 ID 的映射，逐帧读 `present`。先对齐源关键帧，再用相对变换 `T_gt(t) @ inv(T_gt(key)) @ T_asset(key)` 驱动。现有导出已烘焙 SAM 方向，避免重复旋转。含缩放的矩阵先分解，正交相机未支持时明确报错。
6. 先渲染源真值重放，再保持资产和配准不变，替换为编辑真值轨迹。优先用同一场景的 SET 和 DELETE。Oracle 专属标定和位姿保存在独立目录，不回写源资产。输出无字幕 RGB、每物体掩码、深度和可选光流。

**验收**　关键帧回投到原图后，逐物体检查中心、尺度、朝向和遮挡。用合成旋转测试验证协方差随物体旋转。检查删除帧后背景没有残留足球。与 M0 使用同一运动、草稿分辨率（640×360）和 H3 设置比较，单独记录换用 3DGS 的影响。

### M3 · 从源片估计逐帧位姿，完成视觉重放

新增 `pose.py`，输入只有 M1 观测和 M2 的源片资产。固定相机先在整段视频联合估计一次，先验来自源片，禁止从 Oracle 目录复制标定。

1. 球体用投影半径、中心射线和支撑平面初始化位置。箱体用轮廓、角点或可靠的 2D–3D 对应初始化。结合深度与光流，最小化可见掩码误差、重投影误差、支撑误差和分段运动平滑项。碰撞处允许速度突变。
2. 以关键帧为锚点向两侧拟合。遮挡时降低观测权重并标记预测区间，对称球体缺乏纹理时降低旋转置信度。`poses.npz` 存 `ids, positions[T,N,3], rotations[T,N,3,3], observed[T,N], confidence[T,N]`。
3. 将估计位姿送入 M2 渲染器，保存 `visual_replay/`。绘制观测和回投轨迹，标出接触候选、失跟和高残差区间。这份轨迹用于初始化和评估，编辑时不能强行把物体拉回源片轨迹。

**验收**　比较原片和视觉重放的逐物体可见掩码 IoU、归一化中心误差和接触顺序。把回投叠图和残差交给 GPT 区分相机偏移、尺度漂移、ID 错配和遮挡。GPT 指定回到 M1、M2 或 M3 的哪一个步骤复查，保留无法确定的深度和朝向。

### M4 · GPT 编写源物理程序，用 Genesis 重放结果反复修正

新增 `inverse.py` 和 `simulate.py`。复用 [genesis_program.compile_program](code2image/genesis_program.py) 和 [genesis_sim.py](code2image/genesis_sim.py)。先做无外力的球、箱、地面，之后再处理可观察的施力和释放。

1. **GPT 设计反演方案。** 本地计算早期位置、线速度、可辨识的角速度和接触前后速度变化。将观测、尺度依据、候选接触和不确定性传给 `author_source`。GPT 判断自由滚动、滑动、反弹或外力驱动，指定要拟合的参数、初值、上下界、参数间约束和搜索顺序，写入 `fit_spec.json`。对单目视频无法辨识的绝对质量，固定参考质量并拟合可辨识的质量比。默认重力 `[0,0,-9.81]`。
2. **GPT 生成完整代码。** 同次返回受限的 `physics.phys`。每个场景 ID 定义一条 `body`，固定体与 `dynamic` 一致，动态刚体选质量或密度。几何初态在 `scene.json`，重力、物性、初速度和显式外力在程序中。宿主校验 `fit_spec` 的可调字段、单位和边界，用 `compile_program` 得到 `program.json`。把编译错误连同原程序交给 GPT 修复。以下两物体示例仅展示程序格式。

```python
gravity([0, 0, -9.81])
body("floor", gs.materials.Rigid, fixed=True, friction=0.5)
body("star_ball", gs.materials.Rigid, mass=0.2, friction=0.3, restitution=0.6,
     velocity=[2.0, 0.0, 0.0], angular_velocity=[0.0, 0.0, 0.0])
```

3. **执行反演。** 优化器只改变 GPT 在 `fit_spec.json` 中开放的变量。先做有界粗搜索，再用无梯度局部优化。每次从对应候选的初态重置 Genesis，先按投影球心、轮廓与接触粗筛，靠前候选再做全帧渲染。分阶段优化初态、接触参数、必要的有限时长外力。固定种子、子步数、预算和停止条件。不要假定现有前向 worker 支持反向传播。
4. **目标函数。** 对可见对象按置信度加权，组合中心重投影误差、`1−IoU`、接触对象与顺序、事件时差、穿透或悬空惩罚、参数偏离先验和外力复杂度。误差分别按画面对角线、帧数与物体尺度归一。保存每项权重和分数，留出部分时间段检查泛化。禁止逐帧设置位姿或按预定时刻让被撞物体启动。
5. **GPT 复查重放。** 将本轮最优程序、源片与重放的同帧拼图、逐物体残差、漏碰和多碰的物体对、未触发事件交给 `review_replay`。GPT 标出最早发生偏差的帧、相关证据及修复动作。跟踪或几何问题回 M1–M3，错误的物理假设由 GPT 重写 `physics.phys` 或 `fit_spec.json`，再编译、拟合和重放。每轮都与上一轮在同一组指标上比较。
6. **冻结和审计。** 将最佳拟合值写回 `scene.json` 与 `physics.phys`，重新编译并重放。GPT 复查通过且数值验收达标后，冻结 `scene.json`、`physics.phys`、`program.json`、资产版本、仿真设置和事件日志。`fit.json` 记录搜索范围、候选、参数来源、不确定性和失败原因。`replay/events.json` 保存实际接触和未触发事件。检查 `_Simulation._bounce` 当前使用双方 `max(restitution)` 的补偿逻辑。降低一方系数时，另一方可能主导结果。用单球撞墙实验检查有效反弹速度，若改混合规则，单独版本化并重新拟合源片。

**验收**　关掉观测驱动，只给冻结的 `scene.json + physics.phys` 和仿真设置，重建 `source_replay.mp4`。首例建议门槛为接触对象与顺序正确、关键接触时差不超过 2 帧、可见帧中心误差中位数不超过对角线的 3%。这些是初始工程门槛，须连同观测覆盖率一起报告。失败记 `replay_failed` 并保留诊断，汇总包含失败样本。若多个参数组同样符合源片却导致不同编辑结果，报告反事实的不确定性。

### M5 · 让 GPT 编辑一份冻结的源程序

新增 `editor.py`、`patch.py` 和 `interventions.py`。正式路径的补丁由 GPT 生成，手写 JSON 仅用于单元测试或单列的 `assisted` 对照。

**GPT 编写编辑代码**

1. `author_edit` 同时读取原始指令、`intent.json`、关键帧、对象表、冻结的 `physics.phys`、几何尺寸、初态、单位、物性置信度、接触日志和允许的操作。GPT 最终确定目标 ID、干预时刻、数值含义和受影响的接触链。多解时请求局部帧复查，仍无法确定则返回 `ambiguous` 或 `unsupported`。
2. GPT 输出版本化的 `patch.json` 和 `checks.json`。前者用受限操作表达相对源程序的代码修改，后者列出允许改变的字段、必须保持的前缀和应当检查的物体对。只把指令和物理不变量作为硬约束，推测的后续接触作为待检查项。程序始终独立执行通用校验。
3. 例如，初速度乘 1.2 时，GPT 只修改玩具球的初速度，检查方向不变、足球初态不变。足球是否被撞交给仿真。下面展示 `patch.json`，其中 `frame_index` 从零开始。

```json
{
  "schema_version": 1,
  "edits": [
    {"op": "scale", "object_id": "star_ball", "property": "initial_velocity",
     "factor": 1.2, "frame_index": 0}
  ]
}
```

**补丁执行顺序**

1. 实现纯函数 `apply_patch(scene, program, patch) → (new_scene, new_program, interventions, diff)`。拒绝未知字段、非法 ID、非有限数、越界帧、冲突操作和单位错误。初速度仅能在索引 0 修改。把 `initial_velocity` 映射为 `body.velocity`，整向量乘 1.2，示例从 `[2,0,0]` 变成 `[2.4,0,0]`。保存修改前后的值和未改字段检查结果。源文件保持只读。
2. 第一版实现空编辑、首帧 `set / scale`，覆盖初速度、质量、摩擦和恢复系数，沿用编译约束。将 GPT 的补丁应用到源程序，写出编辑版 `physics.phys` 并重新编译，核对与 `new_program` 等价。后续支持 `append_event`，由 GPT 写一条受限的 `at` 或 `on_contact` 语句，仅用于指令指定的干预。禁止模型代码进入 `exec/eval`。
3. 第二版实现首帧 `remove / add`。删除同时处理资产、碰撞体、依赖事件和背景。新增用来源明确的资产模板或克隆源物体，分配新 ID，计算相对位置、速度及支撑，拒绝初始穿透。中点加球要检查两侧球之后的接触顺序。
4. 第三版实现定时删除和定时改物性。现有 DSL 没有这些动作，单独扩展 `interventions.json` 和求解器适配层。优先在帧边界改变实体状态。若需重建世界，保存并恢复其余物体的位姿、线速度、角速度、约束、活跃外力、事件计数和时钟。先用无修改的分段重放验证连续性。无法可靠恢复时标记 `unsupported`，禁止仅在画面中隐藏物体。
5. 从冻结源状态按相同种子和步长重算。定时编辑在 `i` 帧干预前共享历史，之后只继承场景物理规律和有效外力，不沿用未来被动碰撞或观测轨迹。保存新 `motion/`、`events.json`、`controls/` 和 `draft.mp4`。草稿中保留未编辑区域，并消除旧轨迹残影。

6. `review_edit` 读取实际代码差异、编辑前后事件日志、检查结果和草稿关键帧。GPT 定位目标选择、时刻、单位或代码错误，必要时以冻结源版本为基准重新写补丁。若缺陷在源程序，记录 `source_model_error`，回到只读源片证据的独立重建流程，禁止用编辑结果反向调源参数。若是求解器缺陷，记录最小复现交给 GPT coding agent 修复。

**验收**　空补丁与源重放在约定数值容差内一致。加速只改变指定初始向量，后续影响来自求解器。删除足球时 `i<48` 状态与源重放一致，`i=48` 起无足球像素、无其碰撞和残余触发。比较两次事件日志，确认下游物体没有按源片时间表自动启动。用手写测试补丁对照 GPT 输出，区分指令理解与执行错误。

### M6 · Qwen PE 与 H3 双视频渲染（`--noise-mode none`）

新增 `refine.py`。复用 [phycove_pe.py](code2image/bench/phycove_pe.py)、[phycove_render.parameters](code2image/bench/phycove_render.py)、[h3.py](code2image/bench/h3.py) 和 [inference.py](code2image/bench/inference.py)。[genesis_pipeline._request](code2image/genesis_pipeline.py) 目前只传一条草稿，编辑任务需显式传入源视频。

1. 先用 `phycove_media.check_clip` 检查无标题的源片和草稿。Qwen3.8-27B 默认每路抽取 12 个同步时刻，返回经校验的 `scene` 和 `motion`。保留原始定量指令。快速接触可另开一组，加入仿真事件前后帧，同时记录两路帧号。
2. `dual` 请求设 `source_reference=source.mp4`、`reference=draft.mp4`、`reference_prefix=""`。`<Video 1>` 提供身份、外观、未改区域和相机。`<Video 2>` 提供编辑后的轨迹、接触、出现与消失时刻。运动冲突时遵循草稿，保留源片时间尺度。
3. 只用白名单任务构造 PE 与 H3 参数。现有 `phycove_render.prepare` 省略 `--draft-root` 会读取编辑真值，即使只跑 `source` 组。`--no-preview` 仅禁用预览。新预测入口缺少草稿时须明确失败，独立的 `source` 基线可只取源片。`source` 沿用旧实验的 Qwen 提示词逻辑，仅作对照。正式 `dual` 路径让 Qwen 描述已经通过 GPT 复查的草稿，禁止自行增补碰撞、改写参数或反推物理规律。

| 对照组 | PE 可见内容 | H3 视频输入 | 要隔离的变量 |
| --- | --- | --- | --- |
| `source` | 源片 + 指令 | 源片 | 无草稿基线 |
| `draft_text` | 源片 + 草稿 + 指令 | 源片 | 草稿通过文本传递的增益 |
| `dual` | 与 `draft_text` 共用 PE 结果 | 源片 + 草稿 | 第二路视频及其角色说明的增益 |

下面的已有命令用于接线检查。现有适配器还会读 manifest 的目标路径和哈希做防误用检查。严格隔离实验使用上面的新入口。示例要求 M5 已经写好 `drafts/ball_box_rebound/edit_fast_initial_velocity.mp4`。

```bash
bash scripts/run_phycove_render_8gpu.sh \
  --data data/PhyCoVE --case ball_box_rebound/edit_fast_initial_velocity \
  --draft-root outputs/code2video_editing/pilot/predicted/simulation/drafts \
  --out outputs/code2video_editing/pilot/external_check/simulation \
  --arms source draft_text dual --no-preview --seed 42
```

**验收**　保存 PE 输入帧号、结构化输出、最终提示词、请求和原始成片。用假服务断言参考视频数量与顺序、同一 PE 输出复用、同种子及步数。保留 H3 的额外尾帧，比较时只看前 96 帧。分开报告草稿与 H3 事件误差，检查有无恢复被删物体、忽略碰撞或改变镜头。

**失败诊断**　若成片违背物理约束，将指令、PE 文本、请求角色、草稿事件和同时间的成片关键帧交给 GPT。区分草稿错误、PE 写错事件、参考顺序错误和 H3 忽略运动。GPT 提出纠正文本约束或代码修复方案。修复后的实验单独记录版本，不能把 H3 的偏差写回冻结的源物理程序。

### M7 · 在 H3 目标 latent 上试验草稿加噪

明确区分三种操作。M6 用完整 MP4 作参考。当前本地 SGLang 的 `imgvid_cond_noise_aug_for_inference` 控制共享视觉参考条件，`a·clean + (1−a)·ε` 中 `a=1` 表示干净条件。这里要研究的是**用加噪草稿初始化待生成的视频 latent**。仅改这个参考参数或给 RGB 视频叠噪都无法实现该实验。

1. 默认 `--noise-mode global` 使用本地 SGLang 1.0.0 [扩展](code2image/video_edit/h3_draft_pipeline/__init__.py)。H3 只接收源片作为外观参考，原始编辑指令直接写入提示词，跳过双视频 PE。视觉编码阶段单独编码草稿。在 `TimestepPreparation` 与 `Denoising` 之间初始化，服务端必须写出与请求匹配的 `draft_init.json`。旧双参考对照用 `--noise-mode none`。
2. 用 H3 的 VAE、归一化和目标时间空间网格编码草稿，处理实际目标帧数、补边和 latent 打包。读取真实调度表 `batch.extra["minimax_h3_sigmas"]`，选取起点 `k` 并复用原目标噪声。当前实现对应 `z_k = (1−σ_k)·z_draft + σ_k·ε`，模型时间为 `1−σ_k`。只替换 `minimax_h3_denoise_state` 中 `initial_video_rows` 的目标部分，保留参考行，按调度表副本从同一 `k` 继续采样。
3. 本版为无音轨实验。两路调度从同一索引开始，音频用零归一化 latent 先验及其自身的噪声强度，跳过音频 VAE 解码。默认 `--steps 200 --noise-strength 0.5`。记录实际 `σ_k`、采样次数、噪声种子、草稿摘要和服务版本。缓存按完整步数、期望强度、种子、输入摘要、服务及代码版本区分。
4. 局部初始化尚未实现。后续可合并受影响物体在源片和草稿中的区域，包含删除后的空洞、旧位置、新位置和受影响的阴影。时空膨胀、羽化后投影到 latent 网格。区域内用草稿，区域外用同一噪声、同一 `σ_k` 的源片 latent。

**验收**　`none` 复现原路径。用小张量测试实际 σ 与起点选择、参考行不变及同步调度长度。比较 `none / global` 的接触时差、外观、背景变化和实际步数。比较时同时记录参考视频数量、PE 和实际去噪步数的差异。

## 4. 运行、测试与交付

### M1 启动指令

M1 已支持运行到 `scene`。首次启动请查看 [M1 环境变量和完整启动命令](docs/code2video_editing_m1.md#启动指令)。`--out` 指向单次实验根目录，程序追加 `<mode>/<split>`。`--case` 可重复，`--split` 默认 `simulation`。

```bash
# 在仓库根目录检查缓存和缺失依赖，不加载模型或发请求
.venv/bin/python -m code2image.video_edit run --dry-run

# 仅生成观测、意图和跟踪结果，无需 GPT 密钥
.venv/bin/python -m code2image.video_edit run --stop-after track

# GPT_MODEL 由部署环境提供。两条指令共享跟踪和 GPT 物理场景计划
.venv/bin/python -m code2image.video_edit run \
  --data data/PhyCoVE --out outputs/code2video_editing/pilot --mode predicted \
  --case ball_box_rebound/edit_fast_initial_velocity \
  --case ball_box_rebound/edit_remove_football_at_2s \
  --gpt-model "$GPT_MODEL" --gpt-effort medium --resume --stop-after scene
```

### M2–M7 启动指令

直接调用 Python 时保留 M1 的默认终点 `scene`。用 `--stop-after assets` 运行至资产重建，`pose` 生成视觉重放，`replay` 验证冻结源程序，`render` 生成并审核编辑草稿。

```bash
# M4 先跑到不编辑的物理重放
.venv/bin/python -m code2image.video_edit run \
  --data data/PhyCoVE --out outputs/code2video_editing/pilot --mode predicted \
  --case ball_box_rebound/edit_fast_initial_velocity --resume \
  --gpt-model "$GPT_MODEL" --gpt-effort medium --stop-after replay

# M5 复用冻结的物理程序，执行编辑并渲染
bash scripts/run_code2video_editing.sh --workflow fitted \
  --data data/PhyCoVE --out outputs/code2video_editing/pilot --mode predicted \
  --case ball_box_rebound/edit_fast_initial_velocity --resume \
  --gpt-model "$GPT_MODEL" --gpt-effort medium --seed 42 --stop-after render

# M7 读取已发布的草稿，生成 H3 成片，有基线时按 Source | Target | H3 baseline | Output 对比
bash scripts/run_code2video_editing.sh --workflow fitted --start-at refine \
  --case ball_box_rebound/edit_fast_initial_velocity --seed 42
```

### 后续里程碑的计划接口

当前 `evaluate` 尚未接入该 CLI。下面的评测命令供后续实现使用。

```bash
# 预测产物冻结后，仅由评测进程读取真值
.venv/bin/python -m code2image.video_edit evaluate \
  --data data/PhyCoVE --out outputs/code2video_editing/pilot --mode predicted \
  --case ball_box_rebound/edit_fast_initial_velocity
```

- 阶段顺序为 `prepare → observe → track → scene → assets → pose → program → fit → replay → edit → simulate → render → refine`。`scene` 执行 GPT 的 `plan_scene`，`program` 执行 `author_source`。`replay` 和 `render` 各自包含 GPT 复查与有限次修复。`--stop-after track` 可单独检查视觉观测。支持 `--start-at / --stop-after / --resume`。从中间阶段开始时，检查上游版本和文件完整性。缺少输入、未支持操作、运行失败各自保存原因，单例失败不覆盖其他结果。
- 编排进程用 `.venv` 并持有 GPT 客户端。沿用 [runtime.run_worker](code2image/runtime.py) 分离 `.venv-qwen-image`、`.venv-sam3-gpu`、`.venv-sam3d`、`.venv-genesis`、`.venv-sglang`。按源片并行预处理，按编辑并行仿真。重用同阶段模型，在 H3 前释放前序 GPU 进程。八卡默认共享一个 H3 服务，沿用现有脚本配置，显式传递可见卡号。只有 M6 支持连接已有服务。
- 测试放入 `tests/test_phycove_video_edit_*.py`，匹配当前 `.gitignore` 白名单。用小型合成场景、假模型及假服务覆盖真值隔离、缓存失效、时间换算、坐标变换、遮挡重识别、空补丁、非法编辑、定时删除和双参考顺序。GPU 集成测试单独标记，报告实际运行过和未运行的检查。

再用可记录请求的假 GPT 验证以下路径。

1. 同一源片两条指令共用一次 `plan_scene` 和一份冻结源程序，各自独立调用 `author_edit`。改变编辑指令仅使编辑分支失效。
2. 首次返回遗漏物体的程序时，编译器拒绝执行，GPT 收到错误并补写。编译通过但反弹方向错误时，GPT 收到残差和对照帧，修订后重新仿真。两种错误的计数互相独立。
3. GPT 返回错误的通过结论时，超出硬约束的候选仍须失败。耗尽修复预算或 GPT 不可用时，检查无 Qwen 代写、无真值访问、无额外 H3 请求。

新增测试后，可在仓库根目录按下列命令做离线回归。GPU 用例显式标记 `gpu`，离线用例不要下载权重或请求模型服务。

```bash
.venv/bin/python -m pytest -q -m "not gpu" tests/test_phycove_video_edit_*.py \
  tests/test_phycove_media.py tests/test_phycove_pe.py tests/test_phycove_render.py
```

### 评测与可视化

新增 `evaluate.py`、`gallery.py`。在 `<run>/evaluation/<mode>/<split>/` 写 `metrics.jsonl`、`summary.json` 和 `index.html`。每个案例显示指令、GPT 场景假设、程序差异、迭代前后误差、事件时间线和失败原因。复用 [phycove_media.compare](code2image/bench/phycove_media.py) 输出两组同步视频，支持暂停和单帧查看。

| 对比视图 | 并排展示的内容 | 主要判断 |
| --- | --- | --- |
| 重建 | 源片、跟踪叠图、视觉重放、物理重放 | 哪一阶段开始偏离，物体 ID、轮廓、接触顺序是否正确 |
| 编辑 | 源片、物理草稿、H3 单源、H3 双参考、目标片 | 干预前是否一致，指定修改及其后果是否保留到成片 |

分别报告源片重放、编辑草稿和最终成片的结果。轨迹误差按画面对角线归一，接触按物体对与发生次序匹配，漏碰和多碰单列。记录目标存在性、下游响应、干预前差异和编辑区域外的稳定性。分组汇总完成数、失败数、未支持数和总样本数。简化自动指标标记为 proxy，官方 CF 等指标按 [PhyCoVE 评测说明](data/PhyCoVE/README.md) 另算。

实拍源片和目标片来自不同拍摄，主要比较对象存在性、事件顺序、时间和二维运动后果。`present` 不代表该帧可见。缺失的相机、物性和三维状态保留为空，不做逐像素对齐假设。首轮通过后再扩到 [现有六例 PILOT](code2image/bench/phycove_render.py) 和刚体子集。移动相机、人体驱动、绳索和液体各自需要新建模与验收，单列覆盖情况。

## 5. 可直接交给 GPT coding agent 的第一条任务

> 阅读本文件，以 GPT coding agent 身份实现 M1 以及所需的命令行、缓存和测试。先用 PhyCoVE 的 `ball_box_rebound` 加速与定时删除两条指令。Qwen 提取可见物体和两份指令候选，SAM 3 做跨帧 ID 关联。将匿名源片关键帧和轨迹交给独立的 GPT 客户端，由它判断可动与固定物体、碰撞几何、支撑和接触关系，生成共享的 `scene_plan.json`。提供 `--dry-run`、`--stop-after track` 和 `--stop-after scene`。交付跟踪视频、掩码、观测、意图和场景计划。用假模型验证两条指令只跟踪和规划一次，GPT 源片请求不含指令或真值，静止的可动球不会被错误固定，晚入画与短时遮挡不丢 ID。保留现有单图和 CodingDINO 入口。完成后列出修改文件、可复制的命令、实际验证情况和未解决的问题。
