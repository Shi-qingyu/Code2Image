# 让编辑任务决定物理表示

`python -m code2image.mspr` 是独立的 Minimal Sufficient Physical Representation 实验入口。它复用已有的抽帧、模型 worker、相机配准和背景合成，不改变 `code2image.video_edit` 的入口、缓存或默认行为。使用新的输出目录，已有实验可以只读复用。

## 无人工提案的自动验证

使用 [批量启动脚本](../scripts/run_mspr_validation.sh) 和 [验证入口](../code2image/mspr/validate.py)。默认读取 [固定的 53 个编辑 ID](../examples/phycove_bottom53.csv)，其中 48 个来自 simulation，5 个来自 real。每条指令都重新执行 Qwen3.8 框选、SAM 3 跟踪、SAM 3D 重建、GPT 规划、预演、正式仿真与 CPU 渲染。即使两条指令对应同一段视频，也各自执行框选与重建。任务调度器只取源视频和定量英文指令，模型不接收样本名、历史分数、目标视频、真实参数或手工提案。验证入口拒绝 `--proposal` 和 `--source-dir`。

### 启动

在仓库根目录运行。预先在环境中配置 `CODEX_API` 或 `OPENAI_API_KEY`，按需设置 `OPENAI_BASE_URL`、`GPT_MODEL` 和 `--gpt-api chat`。脚本沿用现有批量任务的默认模型 ID `gpt-6.3-astra`，请使用你的端点实际部署的 ID。在线验证会发送源帧拼图、编辑指令及几何工具摘要给所配置的 GPT 端点。视频格式与本地权重要求见下文。

可以先预览 53 条任务及统一配置。此命令不启动推理，不访问 GPT，也不创建实验目录。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/run_mspr_validation.sh --dry-run
```

单独检查尺子和安检包时，用完整的编辑 ID 选择子集。

```bash
CUDA_VISIBLE_DEVICES=0,1 bash scripts/run_mspr_validation.sh \
  --case simulation/plastic_ruler_coin/edit_add_second_coin \
  --case simulation/metro_security_bag_curtain/edit_delete_curtain_at_frame_12 \
  --out outputs/code2video_editing/mspr_validation/pilot_v3
```

全量运行使用相同的参数和提示词。下面的命令将 8 张卡划分为 4 组，每组并行处理 1 条指令，组内 Qwen 使用两张卡，SAM 3 和 SAM 3D 分阶段使用组内第一张卡。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/run_mspr_validation.sh \
  --gpus-per-worker 2 --max-corrections 3
```

未设置设备时默认使用 `0,1`。只有一张卡时可设置 `CUDA_VISIBLE_DEVICES=0`，注意 Qwen 权重和上下文的显存需求。也可以用 `--source-video PATH --instruction '...'` 传入自己的视频。子集与自定义运行默认使用单独的输出目录。要对照一次建模与闭环修正，可以在新目录运行相同清单并设置 `--max-corrections 0`。一次建模结果也保存在每个闭环实验的第 0 轮。

### 查看结果

默认全量目录为 `outputs/code2video_editing/mspr_validation/bottom53_v3/`。旧批次 `bottom53/` 和 `bottom53_v2/` 留作对照。首次运行新版时不要加 `--resume`。每条任务完成后都会更新统计和批次首页。

| 相对路径 | 内容 |
|---|---|
| `index.html` | 本地审阅首页。按样本查看指令、状态和模型输入输出，失败任务也会列出 |
| `cases/<split>/<scene>/<edit>/model_io/index.html` | 该样本的逐次调用、图片预览、文件链接与对比视频。也可通过 `results.csv` 的 `review` 列定位 |
| `protocol.json` | 按顺序保存输入、源视频摘要、统一配置、提示词及代码指纹 |
| `results.csv` | 每例的状态、代理类型、自由度、修正次数、GPT 请求及工具轮数、静止告警、峰值位移、失败阶段等 |
| `summary.json` | 全部所选样本的计数、首轮通过数、修正后通过数、回退数、未验证数、请求错误与各阶段失败数 |
| `cases/<split>/<scene>/<edit>/` | 源证据、工具输出、提案轨迹、最终模型、仿真诊断、绑定、`draft.mp4` 和源视频并排对比 `comparison.mp4` |
| `records/<split>/<scene>/<edit>/` | 独立进程日志 `worker.log` 及结果回执 `result.json` |

### 人工检查每次模型输入和输出

批量脚本默认启用存档，完整运行、`--case` 子集和自定义视频使用相同规则。单独运行 `python -m code2image.mspr` 时加 `--save-model-io` 可记录实际发生的模型调用。批量调度器还会收集最终产物并生成 HTML。打开批次的 `index.html`，点击样本名，再展开某次调用查看输入和输出。网页使用本地相对路径，可连同目录整体复制。

四个模型的逐次记录位于 `model_io/<阶段>/calls/0000/` 等目录。每次调用分为 `input/`、`output/` 和 `status.json`。编号从 0000 开始，表示模型调用顺序。帧号、物体 ID 和 GPT 修正轮次另有记录。模型返回后先保存原文再解析，GPT 调用成功仍可能产生不可执行的提案，需结合 `trace.json` 判断。中断可能留下 `started` 或仅部分文件。

| 阶段 | 输入 | 输出及检查要点 |
|---|---|---|
| `01_qwen` | `system.txt`、`prompt.json`、按实际顺序交错的 `content.json`、模型看到的 `frame_*.png` | `response.txt`、用量、`receipt.json`、解析后的角色与 `boxes_*.png`。先检查定位是否正确 |
| `02_sam3` | 每次实际输入的原尺寸图像、帧号、像素坐标框，包含重检测 | 每个候选的二值掩码及置信度。阶段 `output/` 另存最后接受的掩码、轨迹和 `tracks.mp4` |
| `03_sam3d` | 深度预测与逐物体重建各自的 RGB、掩码、种子、可用的点图和深度预览 | 每次的 `prediction.json`、点图或配准前 `mesh.npz`、`raw_gaussians.npz`。阶段 `output/objects.json` 关联关键帧和已配准的 GLB、PLY、网格与高斯资产 |
| `04_gpt` | 每次的系统提示、完整用户 JSON、实际发送的拼图或多视图、模型配置。前次工具结果和修正反馈保留在对应请求里 | `response.txt` 为客户端返回的模型文本，能够解析时另有 `response.json`。工具请求、首次候选和各次修正分开保存 |
| `05_simulation` | 正式仿真的 `model.json` | 仿真报告、绑定与运动 NPZ、草稿和并排对比视频 |

输入按推理接口保存。存档不包含 API 密钥、HTTP 头、网络隐藏层或完整进程环境。SAM 3D 点图按 HWC 存储，记录原形状。重复图像和点图在同一份存档内部可能使用硬链接去重，请只读查看。原始高斯和注册后的 3D 资产分别存储，全量实验需要为它们及逐帧记录预留磁盘空间。新批次会校验 Qwen 的提示词、输入帧和原始回复，检查 SAM 每次调用的输入输出文件，并用 GPT 的请求与回复签名核对存档。

对缺少逐次存档的旧批次，可以单独导出已有证据。以下命令只读取历史结果，不重新推理。目标目录必须是原批次以外的新路径。

```bash
.venv/bin/python -m code2image.mspr.review \
  outputs/code2video_editing/mspr_validation/bottom53_v2 \
  --out outputs/code2video_editing/mspr_validation/bottom53_v2_review
```

导出的首页在新目录的 `index.html`。页面会注明证据来源。旧版 Qwen 的原文来自原回执，缩略图只能从留存的源帧重建。旧版 GPT 请求可按摘要核对并恢复部分结构化数据。缺失的原始 GPT 文本、SAM 3 未入选掩码、SAM 3D 配准前的预测无法补回。

首次建模前最多两轮只读工具请求，每轮最多四个工具。随后最多一次初始建模和三次修正。修正时不再开启工具轮次。初始输入阶段失败时记录失败原因。进入选模阶段后即使候选全部无效，仍会执行固定基线并标记 `fallback`。验证会检查最终候选与记录的一致性、请求预算与 96 帧连续 24 fps 的输出。单例失败不停止其他任务。只有全部为 `checks_passed` 时批量命令才返回 0。

**这些计数不代表编辑准确率。** `fixed_only` 统计零自由度结果，包含纯删除。`with_removals` 统计含删除操作的样本数，逐例的 `removal_count` 是实际安排删除的对象数。`no_motion` 提示有自由度但未观测到运动的代理，`no_candidate_response` 提示没有收到候选回复的任务。建议结合 `comparison.mp4`、`trace.json` 和 `unresolved` 复查。流体、一般碰撞、去遮挡和删除引起的连锁运动仍有限制。脚本不会调用 H3 或使用目标视频评分。

### 旧批次的失败与新版检查

旧批次停下时已有 10 条任务写出回执。其中 7 条停在 Qwen 解析阶段，尚未调用 SAM 3。5 条因额外的观测备注被拒，2 条各缺一个 JSON 闭合符。其余 3 条均为 `unverified`，只使用了固定代理。两条安检帘任务的 GPT 都报告目标可能误框到背景安检门，水壶任务缺少受碰撞影响的物体。以上数据只描述已完成的旧版任务。

每个样本仍只请求一次 Qwen。`source/attempts/ground/000.json` 保留原始回复、用量和格式处理记录。v3 允许在唯一 JSON 答案前出现解释文字，拒绝多个候选和不完整的代码块。允许去掉单条观测里的字符串 `note`。如果解析器在错配的结束符或文本末尾报缺少分隔符，只在报错处尝试补一个 `]` 或 `}`，要求唯一可解析且通过原有校验。不会生成坐标、替换帧号或放宽角色、框范围和可见帧检查。审计时从回执重新解析并核对 `grounding.json`。`normalized_groundings` 统计通过审计且做过格式处理的样本数，`grounding_normalizations` 记录单例处理次数。解析失败的错误消息会写入 `results.csv`。

中断后，用原命令加 `--resume`。程序核对输入、设置、代码和已完成结果摘要，只调度尚未开始的任务。已经失败、回退或启动后缺少回执的任务保留原记录，后者标为 `interrupted`，避免用重启重置修正次数。若需要重新测量，使用新的 `--out` 目录。

## 使用手写参数的离线对照实验

在仓库根目录运行。下面的路径指向已有的 SAM 3D 资产。需要复制整个源目录时，请同时更新清单内的绝对路径。模型引用只能指向该目录内的 NPZ 资产。

```bash
source_dir=outputs/code2video_editing/bottom53_focused_full/predicted/simulation/sources/plastic_ruler_coin

OPENBLAS_NUM_THREADS=1 .venv/bin/python -m code2image.mspr \
  --source-dir "$source_dir" \
  --instruction '将尺子的右端在 0.3 秒内下压 3 厘米，随后释放。' \
  --proposal examples/mspr_beam.json \
  --out outputs/mspr/beam --render

OPENBLAS_NUM_THREADS=1 .venv/bin/python -m code2image.mspr \
  --source-dir "$source_dir" \
  --instruction 'From frame 1 onwards, place an identical coin at the midpoint of the line between the edge of the book and the end of the ruler.' \
  --proposal examples/mspr_add_coin.json \
  --out outputs/mspr/midpoint --source-colors --render
```

`--proposal` 读取手写或事先录制的模型。它不调用 GPT，也不根据文字自动改写文件中的参数。单个 JSON 表示一个候选，数组表示按顺序回放多个候选。已有的 `scene_assets.json` 不包含本次 Qwen 框选结果时，只能使用其清单中的物体。复用与新指令不匹配的旧框选时，会退回无角色的 `inventory.json`。离线回放不需要 GPU 和 GPT 密钥。移除 `--render` 可只输出物理结果和可重放的三维绑定。

### 实测及其适用范围

使用 96 帧、24 fps 的原始场景资产。第一组只检验自由振动，第二组只改变附加质量，第三组近似原始的加币指令。前两组选作力学对照，没有为画面中原有硬币建模，在落点附近可能遮住它。建议先看第三组草稿。

| 手写候选 | 初始一阶频率 | 最终一阶频率 | 采样峰值挠度 | 固定端漂移 | 校验 |
|---|---:|---:|---:|---:|---|
| [空载压下后释放](../examples/mspr_beam.json) | 5.412 Hz | 5.412 Hz | 29.94 mm | 0 | 通过内置检查 |
| [中点固定 6 g 后同样激励](../examples/mspr_loaded_beam.json) | 5.065 Hz | 5.065 Hz | 29.94 mm | 0 | 通过内置检查 |
| [新增中点硬币，原硬币延时附着](../examples/mspr_add_coin.json) | 5.065 Hz | 3.949 Hz | 16.27 mm | 0 | 有未验证假设 |

上述频率来自给定参数的有限元解。空载一阶频率与悬臂梁解析值在相对误差 10⁻⁶ 内，空载最后一帧机械能约为采样峰值的 0.67%。资产中可见长轴估计约 0.187 m。示例使用 0.30 m 的物理长度，沿梁按比例映射到原有场景，比例约 0.624。真实尺度、弹性模量、硬币质量、阻尼和边界条件都未由该视频独立标定。

加币示例将可见尺段的起点近似为书边。第一枚硬币在源视频的零基第 3 帧附近触尺并反弹，第 7 帧附近重新接触。示例用一次短力脉冲近似第一次触碰，以 0.29 s 为原硬币转入附着的时刻。在 `u=0.50` 放新增硬币，在 `u=0.84` 接入原币。两者都在相应位置向质量矩阵贡献惯性。重力用保持静态端点挠度的等效端力近似，取 $F_{tip}=mg u^2(3-u)/2$。这种等效不能精确复现全梁的静挠曲线。反弹时刻、碰撞冲量和附着假设会影响结果。第一枚硬币接触前由源视频提供，遮挡或漏分割仍可能出现。该模型不会预测滑动、再次脱离或完整的双向碰撞，`unresolved` 保留这些问题，运行结果为 `unverified`。

### 双硬币草稿的画面检查

本地实测的 [双硬币草稿](../outputs/code2video_editing/mspr_prototype/midpoint/draft.mp4) 及 [仿真报告](../outputs/code2video_editing/mspr_prototype/midpoint/simulation.json) 位于工作区的实验输出目录，未纳入 Git。完整解码得到 96 帧，640 × 360，24 fps。第 0 帧新增硬币已在中点。零基第 3 帧（约 0.125 秒）原尺尖下沿的 SAM 掩码不完整，出现短暂残影。约第 7 帧起，两枚硬币都由梁带动。刻度仍不及原视频清晰。该例绑定了 55,008 个尺子高斯，其中 31,614 个使用了关键帧取色。两枚硬币各使用 316,736 个高斯。视觉点数不会增加梁求解器的节点数。

## 从原视频执行

```bash
.venv/bin/python -m code2image.mspr \
  --source-video data/PhyCoVE/scenes/plastic_ruler_coin/cases/source/video.mp4 \
  --instruction 'From frame 1 onwards, place an identical coin at the midpoint of the line between the edge of the book and the end of the ruler.' \
  --out outputs/mspr/from_video --max-corrections 3 --source-colors --render
```

需提供可用的 `GPT_MODEL` 和 `CODEX_API` 或 `OPENAI_API_KEY`，可选 `OPENAI_BASE_URL`。默认使用 Responses，`--gpt-api chat` 选择 Chat Completions。在线规划会将指令、选中的带标注源帧、资产摘要和可选多视图预览发送到配置的 GPT 端点。密钥从本地模型 worker 的环境中移除。指定 `--source-dir` 并省略 `--proposal` 可以单独运行 GPT 规划和后端。

前端沿用 PhyCoVE 的固定相机、16:9 方形像素、连续 24 fps 和 96 帧限制。需要 Qwen3.8、SAM 3 和 SAM 3D Objects 的本地权重、各自的 Python 环境及 CUDA。默认采用仓库的 Qwen3.8-27B 路径和三个独立 worker。可用 `--qwen-model`、`--qwen-devices`、`--sam3-model`、`--sam3-devices`、`--sam3d-config` 和 `--sam3d-device` 覆盖。其余设置见 `--help` 与 [SAM 3D 环境说明](sam3d.md)。前面的手写参数实验复用了已有资产。旧版自动验证已产生部分在线结果，新版仍待实跑。

## 从可见证据到最少自由度

1. **按指令框选**。Qwen3.8 同时看指令和含时间的源帧，输出 `grounding.json`，每个实例含稳定 ID、关键帧、归一化到 0–1000 的 xyxy 框、可选额外观测和角色。角色覆盖目标、待复制原型、空间参照、支撑和交互物。新增物体尚未出现在源视频中时，只框可见的原型及相关对象。为避免编辑对象和参考物混淆，新实例需要独立 ID 和 `clone_from`。
2. **重建视觉资产**。SAM 3 用框做双向跟踪，SAM 3D 选择清晰掩码并导出配准好的 GLB、网格和 3DGS。前端使用中性的几何清单。缺少尺度锚点时，现有配准采用 1.2 m 相机高度先验。保留原始资产供后续反复试验，几何简化只影响求解器的表示。
3. **让 GPT 选择物理代理**。输入是指令、源帧拼图、对象角色、相机、资产摘要与工具结果。模型选择受影响的自由度、约束、材料、干预、绑定方式和不确定项。沿用在原视频中可见的外界激励，新增质量本身只影响惯性。需要重力时应显式给载荷。给尺子加币的任务不能自动套用压下再松手的示例。
4. **预演、检查和修正**。宿主程序校验模型，执行独立预演，将异常类别、数值和上一个候选交给 GPT。验证通过立即收敛。预算用完强制进入正式求解。进入正式求解后不再调用模型。
5. **迁移外观并渲染**。正式求解只处理物理节点。原始高斯以相邻节点插值，附着物刚性跟随局部截面。支持 `--source-colors` 在配准关键帧的可见掩码和深度范围内一次性取色，之后随三维点运动，遮挡面使用原有资产颜色。原始 NPZ 保持只读。刻度、数字和高光仍受采样分辨率、重建质量、配准和遮挡影响。

### 已实现的工具边界

| 调用 | 能力与限制 |
|---|---|
| `inspect_asset`、`estimate_dimensions` | 返回可见样本统计、主轴和有向尺寸，最多读取 12 万个有效点用于估计 |
| `render_multiview` | 四视角正交点云预览，每个只读回合最多一张图 |
| `fit_primitive`、`extract_centerline` | 基本体拟合残差、分段截面中心线，支持 2–32 个采样点 |
| `compute_convex_hull`、`convex_decomposition` | 依赖 SciPy，后者计算 2–8 个沿长轴分片的近似凸包统计 |
| `generate_shell`、`sample_particles` | 开口盒壳体参数、至多 256 个高斯中心样本。目前不做任意薄壳或体积填充 |
| `run_simulation`、`verify_simulation`、`bind_visual_asset` | 由宿主统一调度，防止绕过修正上限或执行任意代码 |

GPT 通过结构化 JSON 发出只读工具请求，只允许已注册的 ID 和参数。可以先请求两轮工具，每轮最多四个调用。提交首个候选后，每轮修正只允许一次模型回复。非法 JSON、混合工具及候选、非法输入和不可执行的提案都会占用候选名额。控制器不会让模型读写任意路径。

### 候选协议与求解器

输入支持 [单物体 JSON](../examples/mspr_beam.json) 或 `{"objects": [...], "assumptions": [...], "unresolved": [...]}`。模型不能改写已注册的视觉资产名称。未建模的区域保留原视频，不会自动产生接触。物理量采用 SI 单位，时刻相对第 0 帧。以下类型为本次实现范围。

| 代理 | 自由度与约束 | 绑定 |
|---|---|---|
| `fixed` | 静止，可指定世界坐标 `position_m`，也可单独用于按帧移除源物体 | `rigid` |
| `translation` | 世界系三个平移自由度，质量、初速度和分段常力，无自动接触 | `rigid` |
| `elastic_beam` | 直梁局部 XZ 面内的挠度及斜率，一端夹持，另一端接受局部 Z 位移、释放或外力 | `beam_skinning` |
| `attached_mass` | 用 `parent`、从左到右的归一化位置 `u`、质量和可选 `time` 描述附着。视觉中心相对截面的偏移为 `offset_m` | `beam_rigid` |

删除使用 `fixed`、`rigid` 和唯一的 `"intervention": [{"type":"remove","frame_index":11}]`。示例从指令中的第 12 帧开始删除，源帧索引 0–10 保持原目标外观。该操作要求已有源对象，不能同时使用 `clone_from` 或 `position_m`。对明确写作 “From frame N onwards, remove …” 的指令，预演会检查是否遗漏删除以及生效索引是否为 N−1。渲染按各自生效帧擦除跟踪掩码，优先从其他帧借用背景，始终被遮挡的区域使用空间修补。删除前的前景像素不能作为背景。纯删除没有需要重绘的高斯，绑定记录只保存 `source_before_removal`、`remove_frame` 和零高斯计数。审计会核对模型、绑定和渲染的删除时间表。

这一操作只能改变目标可见性。若移除物体会改变其他物体的运动，需要单独建模其他物体。未建模对象继续使用原视频中的运动。目标错框、受影响物体缺失或现有求解器不能表达接触时，规划器应在 `unresolved` 中说明。通过时序检查也无法证明遮挡恢复和后续运动正确。

Euler–Bernoulli 梁使用双节点 Hermite 单元，30 个单元有 31 个节点，夹持后保留 60 个广义自由度。每个节点输出位置与 xyzw 四元数，示例运动维度为 `96 × 31 × 7`。七个输出分量不代表七个独立动力学自由度。附加质量按 $mN^T N$ 装配到相应的单元。延时附着按静止载荷并入，保持附着瞬间的广义动量。预压位移按半余弦准静态加载，可用 `initial_preload` 从初始预压开始。松开及力切换可处于两帧之间。每段常力下使用模态解析演化，避免把视频帧间隔当成显式积分步长。

对高斯中心使用 `sum(w_j T_j(t) inv(T_j(rest)) x)`。参考态是未变形资产，可以区别于带预载的首帧。协方差按混合仿射映射的线性部分 `A Σ Aᵀ` 变换。颜色与透明度在绑定后固定。当前只实现 3DGS 迁移，GLB 保留为视觉资产索引和后续网格输出的输入。直梁绑定使用配准后的主轴，复杂弯曲中心线、扭转、软壳、大变形和一般碰撞需要扩展求解器。

## 修正次数与结果语义

`--max-corrections` 只能取 0 到 3，默认 3。候选编号为 0 到 3，包含首次建模。只读查询不接受候选，不能在修正阶段重开。输入资产准备完成后，即使所有候选失败，也会进行一次正式仿真。

| 状态 | 选择与处理 |
|---|---|
| `checks_passed` | 当前候选通过内置检查，提前进入正式求解 |
| `unverified` | 存在可执行候选，优先选择非指令类问题较少者，再按总问题数和较新的轮次选择。保留剩余问题 |
| `fallback` | 所有候选均无法执行。对一个有资产的目标执行零自由度固定基线，明确记录编辑未完成 |

几何检查涵盖梁节点顺序、连接数量、最大分段长度变化 2% 和峰值挠度与梁长之比 15%。数值检查涵盖有限值、单位四元数、自由运动的相对能量正增量和一阶频率采样混叠。物理检查涵盖夹持漂移及有阻尼的释放后能量衰减。指令检查涵盖角色与克隆、事件时刻及未解决的要求。阈值是原型告警标准。它们不能证明实际视频中的参数可辨识、目标语义完全满足或画面没有伪影。当前未接入自动 RL 训练。`trace.json` 的逐轮指标可用于后续设计奖励和评估修正收益。

## 产物和验证

- `source/` 保存本次重建的框、轨迹、掩码、相机和资产。使用 `--source-dir` 时直接只读使用现有目录。
- `source.jpg`、`tools.json` 和多视图图片按需生成。源视频、掩码和工具摘要不需要写进候选 JSON。
- `trace.json` 保存候选、预演指标、错误及最终选择。`model.json` 保存最终模型。
- `simulation.json` 给出最终状态、每帧机械能、频率、绑定文件索引、启用帧和可选渲染统计。
- `binding_*.npz` 自含视觉数据、参考态、权重和运动。可使用 `binding, motion = load_binding(path)`，再调用 `binding.pose(motion[i])` 取得世界系高斯。请遵守对应的 `start_frame`。
- `draft.mp4` 是可选的无声 CPU 渲染。多个模拟资产共享深度排序，背景来自已去除重绘对象的原片。背景仍是二维视频层，前景和未建模对象的深度遮挡可能错误。

```bash
.venv/bin/python -m pytest -q tests/test_phycove_mspr_*.py
```

缺少 SciPy 时会跳过凸包测试。测试使用合成资产检查手写与模拟 GPT 提案、工具边界、修正预算、解析频率、延时附着、外观传递、源文件不变和 H.264 编解码。要衡量泛化性，建议后续按交互机制留出场景，分别对比固定代理、一次 GPT 选择和最多三轮修正。对相同物体使用多个编辑，分开报告外观误差、接触事件误差、约束违例、自由度数量、失败率和计算开销。
