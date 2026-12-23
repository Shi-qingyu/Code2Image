# Draft Renderability 配对实验

同一个刚体世界换成不同草稿后，MiniMax-H3 能否保留原运动，同时实现提示词指定的外观？每个场景只解算一次。所有草稿读取同一份相机、物体尺寸、逐帧位置和旋转，H3 的同一组请求只切换参考视频文件。实验跳过 VLM 编程。配对思路参考 [WorldDraft](https://arxiv.org/abs/2611.16217) 和 [ProxyGenBench](https://arxiv.org/abs/2611.34457)。这里把人对草稿的偏好、模型对运动的保留和外观实现分开统计。

## 在 CPU 上检查配对

在仓库根目录用主环境 Python 3.11 和 `requirements.txt` 运行。默认不下载依赖，不调用模型。

```bash
.venv/bin/python -m code2image.bench.draft_pilot prepare
```

先看 `outputs/draft_smoke/cases/{drop,collision}/review.mp4`。两条片子各有四格，包含纯色球、灰球、球面深度和带纹理球，512×288、24 fps、4 秒。带标题的预览只供检查。各路输入 MP4 不含文字和音频。

[样例数据](../examples/draft_motion.npz)来自已有的桌面球实验。取 `counterfactual_pairs/runs/{drop,collision}/source/motion` 的 96 个 Genesis 帧和对应的接触记录、物理程序，搭配 `counterfactual_pairs_v2` 的相机，保留以米为单位的尺寸。NPZ 中按场景名保存 JSON 元数据，`<场景>_<物体>__pos` 和 `__rot` 分别为 T×3 位置和 T×3×3 的局部到世界旋转。重放不需要旧输出目录或原图。旧版 H3 视频的相机不同，不能混入这次配对。

## 六种草稿与独立目标

| 模式 | 实现与研究限制 |
| --- | --- |
| `opencv` | OpenCV 抗锯齿圆，按中心深度排序，投影半径近似为 f·r/z |
| `three` | Three.js SVGRenderer，16×10 分段球、Lambert 材质、环境光和方向光，resvg 光栅化。结果只代表这套低模配置 |
| `workbench` | Blender Workbench 浅灰球、深灰台面和工作室光 |
| `eevee` | Blender Eevee、彩色材质、面积光，8 个采样 |
| `cycles` | Blender Cycles、基础材质、4 个采样、两次反弹 |
| `depth` | 逐像素射线与球面相交，按相机 Z 编成灰度 RGB，近亮远暗。整个片段固定深度范围，背景和桌面为黑色 |
| `target` | 单独渲染的 Cycles 视频，木纹、橡胶凹凸、双色面积光、AgX、降噪、六次反弹，默认 64 采样。仅供离线评测 |

OpenCV 需要 `opencv-python-headless`。可用 `OPENCV_PYTHON` 指定装有 OpenCV、NumPy、Pillow 和 imageio-ffmpeg 的独立解释器。Three.js 的测试环境是 Node 20。Blender 使用 4.2 以上的 4.x 命令行，或将 `BLENDER` 设为安装了 `bpy==4.3.0`、`numpy<2` 的 Python 3.11 解释器，文件名需以 python 开头。Workbench 和 Eevee 需要可用的 OpenGL 上下文，在无显示器节点可用 Mesa EGL。首次安装 Node 依赖需要联网。

```bash
npm install --prefix outputs/draft_renderability/tools --no-audit --no-fund \
    three@0.180.0 @resvg/resvg-js@2.6.2

# 2 个缓存世界、12 条草稿、2 条低采样测试目标。不会发起 H3 请求。
.venv/bin/python -m code2image.bench.draft_pilot prepare \
    --suite pilot --limit 2 --width 256 --samples 8 --seeds 42 \
    --out outputs/draft_pilot_mini
```

`plan` 只生成计划和请求。下面的完整配置是 **20 个世界 × 6 种草稿 × 3 个种子**，120 个独立草稿和 20 条目标视频。生成计划不占 GPU。

```bash
.venv/bin/python -m code2image.bench.draft_pilot plan \
    --suite pilot --out outputs/draft_pilot_20
```

把 `plan` 换成 `prepare` 才会模拟和渲染全量数据。除两个录制样例，其他 18 个世界需要 [Genesis 环境](../requirements-genesis.txt) 和系统 OpenGL 库，默认使用 `.venv-genesis/bin/python` 和 CPU。可设 `--genesis-python` 和 `--backend gpu`。四类场景是落球反弹、撞静止球、单球滚动、两球相向碰撞，每类五组初始条件，程序见 [draft_world.py](../code2image/bench/draft_world.py)。这些参数变化只支持桌面球实验，不能外推到 20 种独立任务。自定义条件可用 `--modes flat gray textured depth`，不需要目标时用 `--target none`。

`prepare` 按原参数续跑，已完成的每一条视频都会核对其文件与 `world.json` 的 SHA-256。换模式、种子、场景或生成配置时另选输出目录。更换渲染器版本或模型文件时也应另选目录。每个模式的 `seconds` 是单次渲染加编码墙钟时间，包含外部进程启动，不含仿真、校验和 H3。正式比较成本应统一硬件并重复计时。

## 多物体交互与遮挡

`complex` 共三个 4 秒的固定镜头，默认使用六种草稿、独立 Cycles 目标和一个配对种子 42。每个镜头使用同一段 Genesis 轨迹。准备后先看每个场景的 `review.mp4` 和 `target.mp4`。

| 场景 | 需要保持的事件 | 建议逐帧检查的失败现象 |
| --- | --- | --- |
| `domino` | 红球滚动撞击第一张，八张金绿相间的骨牌依次倾倒 | 数量变化、隔空倒牌、同时倒下、倒下后恢复直立 |
| `occlusion` | 红球经过金色挡板，完全遮挡、重新出现，再撞蓝球 | 穿透挡板、复制红球、蓝球提前运动、再现时身份变化 |
| `tower` | 红色滑块撞击五层积木塔的底层，蓝色顶块落下 | 提前倒塌、积木融合、顶块悬空或变色 |

默认重放 [Genesis CPU 轨迹](../examples/draft_complex_motion.npz)，无须安装 Genesis。要在新目录重新解算，可加 `--resimulate`，其余仿真选项与 `pilot` 相同。要用纯 CPU 轻量模式，可加 `--modes flat depth --target none`。复杂场景支持六种正式模式和 `flat`。使用三维射线与球及旋转盒求交确定可见对象，OpenCV 填充可见轮廓，深度模式按整段视频固定的相机 Z 范围编码前景，桌面仍为黑色。Three.js 对盒面细分，按三角面平均深度绘制，近距离相交处可能有局部误差。

```bash
.venv/bin/python -m code2image.bench.draft_pilot prepare \
    --suite complex --width 384 --samples 16 --seeds 42 \
    --out outputs/draft_pilot_complex

# 在八卡 GPU 节点使用上一步准备好的文件
bash scripts/run_draft_complex_8gpu.sh
```

八卡脚本沿用节点的 `CUDA_VISIBLE_DEVICES`，未设置时使用 0–7，默认 `--tp 2`。脚本只读取已准备好的计划，生成完成后自动评分。节点可使用共享仓库中的同一路径，无需重新安装 Blender 或 Genesis。

`world.json` 的 `contacts` 记录物理接触，`milestones` 记录任务事件。接触时间按物理子步记录，遮挡、倾角首次超过 45°、顶块下降超过自身半高等事件按 24 fps 采样。各路输入的 `alignment.json` 沿可见边缘跨边界取样，完全遮挡且无边缘的帧不参与该物体的统计。

复杂组的 `motion` 仅计算 `world.json` 中 `tracked` 指定的红蓝物体，遮挡后投影仍有至少 90% 可见的样本才计入。容差为投影半径，盒子取其局部 X 边长一半按焦距和深度换算。`visible_samples` 给出实际计分的物体帧数。此分数不能反映所有骨牌的次序或倒塔的完整性。

`scores.csv` 的 `event_*_ref_s`、`event_*_s` 和 `event_*_delta_s` 分别记录参考时间、成片估计时间、估计减参考的秒数。正值表示延迟。依据红球消失再现、两球先接近后分开或蓝色顶块持续下降进行估计。遮挡可能与出画混淆，二维最近距离也不能证明三维接触。无法可靠估计的项留空，包括骨牌翻倒和塔底撞击，需人工复核。输入视频的同类检查另存于 `input_checks.json`。

## 生成与评分

在能读到同一输出目录的 GPU 节点运行。沿用仓库的 SGLang [MiniMax-H3 Ref2VA](https://huggingface.co/MiniMaxAI/MiniMax-H3) 服务、ffmpeg 和 ffprobe。下例只运行准备好的小批次。已有服务可加 `--ref2va-url http://127.0.0.1:30010`。

```bash
.venv/bin/python -m code2image.bench.draft_pilot generate --out outputs/draft_pilot_mini
.venv/bin/python -m code2image.bench.draft_pilot report --out outputs/draft_pilot_mini
```

请求清单在 `requests.jsonl`。每个场景和种子固定同一个提示词及参考指令、模型、步数、时长和画幅。默认使用 50 步、短边 768、16:9、4 秒。服务必须能读取请求中的绝对路径。相同请求种子用于配对，HTTP 客户端无法验证服务内部的初始噪声张量是否逐位一致。重复执行 `generate` 会跳过已保存且请求匹配的结果。超时后先核查服务端是否已接收任务。

- `cases/<场景>/alignment.json` 是输入检查。每球每帧沿 48 个方向取投影半径的 0.82 倍和 1.18 倍处的像素。任意 RGB 通道差至少 20 算有对比度。低于一半方向有对比度的帧计入 `low_contrast_frames`。它只能提示检查轮廓和取景，不能证明运动正确。根目录的 `input_checks.json` 另列彩色输入与独立目标的跟踪结果，与 H3 成片评分分开。
- `cases/<场景>/<种子>/<模式>.mp4` 为 H3 成片。运动分数在每个仿真时间戳取最近的视频帧，跟踪红蓝色块。球心误差 d 和投影半径 r 给出 exp(−0.5·(d/r)²)，漏检和缺帧计 0，再对物体和时间平均。多余尾帧不拉伸进时间轴。另报检出率、检出样本的平均像素误差及触边帧数。色偏、遮挡和背景同色均会影响评分，滚动自旋还要单独检查。
- `blind/ratings.csv` 按编号打乱顺序。对草稿填写 `draft_preference`，对成片分别填 `appearance` 和 `quality`。都用 0–1 分，越大越好，空白代表未评。建议不同评审分别看草稿和成片，使用外观要求、画面清晰度与时序稳定性作为评分依据。文件夹内为编号软链接，分享盲评材料时复制视频本体，避免暴露源文件名。填写后重跑 `report`。
- `scores.csv` 保留每个计划行。状态 `scored` 表示已计算自动运动分数，人工评分和内部损失另看各自覆盖率。`summary.json` 对每个指标先在场景内平均完整的种子组，再跨场景平均。Spearman 对同一世界的各模式排名，平秩取平均，缺模式、缺种子或常量时不计。场景级草稿成本和偏好在各生成种子的行里重复，不能把它们当独立观测。流损失在每个种子内跨噪声水平平均。

## 离线 Flow Matching 评测

[评测接口](../code2image/bench/draft_flow.py)实现共享目标、噪声与噪声水平的配对计算。SGLang 的标准视频生成端点只返回成片，运行此阶段需要接入能访问冻结模型速度预测的离线后端。仓库没有内置 H3 权重加载和分布式单步前向适配器。

```bash
# my_backend:create 是本地可信 Python 模块中的无参工厂，需替换为实际后端
.venv/bin/python -m code2image.bench.draft_pilot flow --out outputs/draft_pilot_mini \
    --flow-backend my_backend:create --sigmas 0.15 0.5 0.85 --baseline static
```

后端声明 `model_id` 和 `convention`，提供 `encode_target(path)`、`predict(z_t, *, timestep, prompt, draft, seed)`，均返回相同形状的浮点 NumPy 数组。只包含目标视频 latent，不含参考、音频或填充行。后端负责 VAE 预处理、时间轴和尺寸对齐、参考条件编码，固定模型参数和音频噪声。

每个场景只编码一次目标 z₀。每个种子产生一个 ε，所有模式和所有 σ 共享。输入为 (1−σ)z₀+σε。`flow` 约定时间 σ，目标为 ε−z₀。`h3` 约定本地 SGLang 原始视频速度，模型时间 1−σ，目标为 z₀−ε。已经反号的上层接口应使用 `flow`。损失是目标元素的平均平方误差。

默认增益是公共纯色草稿冻结首帧的损失减去动态草稿的损失。`--baseline none` 只算损失。仅当后端明确支持同一权重下的空参考条件，才能指定 `--baseline unconditioned`。常规客户端移除参考会切换到 T2VA，不能充当这个对照。每场景的 `flow.json` 记录逐步、逐种子和汇总分数。可用 `--target-dir DIR` 传入同相机、同画幅、同帧率的另一渲染器目标 `DIR/<场景>.mp4`，对照目标同源偏差。该阶段依赖目标真值，是否能预测成片质量须在生成结果和盲评齐全后验证。
