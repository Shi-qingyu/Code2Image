# Code2Image · 稀疏物理高斯驱动视频草稿

这个免训练 baseline 用少量带语义的三维高斯描述物体。PyBullet 用对应的球或盒子做刚体仿真，NumPy 将同一物体的位姿传给稠密外观高斯，合成 RGB 草稿。完整推理用 MiniMax-H3 Ref2VA 根据提示词和草稿生成最终视频。

**[单图重建与刚体动画](docs/sam3d.md)** 在现有入口加 `--sam3d --image` 即可用 VLM 规划实例与运动、SAM 3 分割、SAM 3D Objects 重建，再配准到物理场景。加 `--draft-only` 可先检查仿真草稿和 H3 请求。真实重建需要另行准备 Meta 的授权权重及推理环境。

**[VLM 编程控制 3D 高斯](#用-vlm-编程控制-3d-高斯)** 在 `full` 或 `baseline` 加 `--coding-agent vlm`，让 Qwen-VL 根据原图与绑定后的高斯编写仿真程序。也可以选择 [GPT 编程](#用-gpt-生成物理程序)。程序支持离线重放。

**[Genesis × MiniMax-H3 三套八卡评测](docs/physics_bench.md)** 用 VideoPhy-1、PhyWorldBench 和 PhyGenBench 比较 H3 直出、提示词增强、静态参考与完整物理引导。入口为 `bash scripts/run_physics_bench_8gpu.sh`。

**[Draft Renderability 配对实验](docs/draft_pilot.md)** 固定 Genesis 轨迹与相机，比较 OpenCV、Three.js、Blender 三种渲染模式与深度图。用 `.venv/bin/python -m code2image.bench.draft_pilot prepare` 验证轻量草稿，或加 `--suite complex --out outputs/draft_pilot_complex` 准备多米诺骨牌、遮挡碰撞和积木塔倒塌。准备好复杂场景后用 `bash scripts/run_draft_complex_8gpu.sh` 在 GPU 节点调用 H3。

**[PhyCoVE 双视频编辑](docs/phycove_render.md)** 从编辑后的刚体位姿重渲染草稿，用 Qwen3.8-27B 增强提示词，再把源视频和运动草稿一起交给 MiniMax-H3 Ref2VA。用 `.venv/bin/python -m code2image.bench.phycove_render prepare` 查看六个样例，在 GPU 节点用 `bash scripts/run_phycove_render_8gpu.sh` 生成。

**[PhyCoVE 成片评分](docs/phycove_score.md)** 用 `bash scripts/score_h3_phycove.sh` 对已有 H3 成片计算本地 Qwen 的 EA、PC、Joint 和网格近似分 CF_proxy。准备好 SAM 2 和 CoTracker3 后可用 `--cf auto` 计算基于跟踪的 CF。

**[CodingDINO 视频重建](docs/codingdino.md)** 用 `bash scripts/run_codingdino_8gpu.sh --limit 8` 从 PhyCoVE 取 4 段仿真和 4 段实拍源视频，生成可编辑的 Three.js 代码、逐帧渲染视频和离线对比页。去掉 `--limit 8` 处理全部 PhyCoVE 源视频。

**[PyBullet × VideoPhy-1 八卡对照实验](docs/videophy.md)** 保留原有的刚体草稿实验。入口为 `bash scripts/run_videophy_8gpu.sh`。

## 一张图和提示词生成视频

[scripts/run_full_inference.sh](scripts/run_full_inference.sh) 默认启用 SAM 3D。Qwen3-VL 根据图文规划实例框、材质、碰撞体和初始运动，SAM 3 分割实例，SAM 3D Objects 重建外观高斯。配准后由 PyBullet 驱动刚体运动，渲染草稿。MiniMax-H3 Ref2VA 同时接收原图和运动草稿。当前物理求解支持刚体，暂未接入 MPM 形变。

本共享目录已有主程序、分割环境、模型权重和 SAM 3D 源码。首次在 GPU 节点补装缺失的环境时运行前两行。已有环境可直接设置 `SAM3D_PYTHON` 和 `SGLANG_BIN`，跳过安装。新机器请先按[模型说明](docs/sam3d.md)准备主程序、SAM 3 和 SAM 3D 权重。

```bash
bash scripts/setup_sam3d_gpu.sh
bash scripts/setup_sglang_gpu.sh
bash scripts/run_full_inference.sh --check

bash scripts/run_full_inference.sh \
    --image inputs/ball.jpg \
    --prompt '篮球落在桌面上，反弹后向右滚动' \
    --out outputs/ball_full
```

无参数运行 `bash scripts/run_full_inference.sh` 使用同一篮球图和提示词，输出到 `outputs/full_inference`。也可用 `.venv/bin/python -m code2image full` 传入相同参数。每次推理生成一个镜头，全部产物直接写入 `--out`。

| 文件 | 作用 |
| --- | --- |
| `inference.json` | 最新阶段和状态，成功后含成片路径、帧数和时长 |
| `planned.json`、`masks/`、`raw/`、`registered/` | VLM 场景、实例掩码、原始高斯、配准后的外观资产 |
| `scene.json`、`trajectory.npz`、`contacts.json` | 实际仿真场景、刚体轨迹和接触事件 |
| `hybrid.mp4`、`final.request.json` | 运动草稿和 H3 请求 |
| `final.mp4` | H3 成片，下载并通过解码检查后才替换同名文件 |

### 按阶段运行

```bash
# 用配套的场景跳过 VLM，只验证分割。改为 --draft-only 可跑到物理草稿
bash scripts/run_full_inference.sh --image inputs/ball.jpg --scene examples/sam3d_ball.json \
    --masks-only --out outputs/ball_masks

# 有草稿后单独重跑 H3，自动读取草稿旁 manifest.json 中的提示词和种子
bash scripts/run_full_inference.sh --image inputs/ball.jpg --draft outputs/ball_full/hybrid.mp4 \
    --out outputs/ball_full
```

`--check` 按同一组参数检查所选阶段的本地文件、解释器和可执行文件，不加载模型，也不访问外部服务。GPU 上可用 `bash scripts/setup_sam3d_gpu.sh --check` 和 `bash scripts/setup_sglang_gpu.sh --check` 进一步检查 CUDA 和模型依赖。首次安装需要联网下载依赖，详见 [SAM 3D 环境说明](docs/sam3d_gpu_setup.md)。SGLang 默认使用独立的 `.venv-sglang`，安装版本可用 `SGLANG_VERSION` 调整。

复用草稿时，`full` 会先解码并检查 [H3 支持的参考视频时长](https://huggingface.co/MiniMaxAI/MiniMax-H3)，单段为 2–15 秒。目标时长由 `--seconds` 指定，默认 5 秒。重试非默认时长的任务时，请带上原来的 `--seconds`。

已有服务可指定 `--planner-url http://127.0.0.1:8000/v1 --planner-model YOUR_VLM`、`--ref2va-url http://127.0.0.1:30010`，也可设置 `PLANNER_URL`、`PLANNER_MODEL` 和 `REF2VA_URL`。规划服务会收到原图和提示词。H3 通过 `file://` 读取原图和草稿，需要与主程序共享文件路径。本地服务日志为 `planner.log` 和 `ref2va.log`。复用不同镜头时请分别指定输出目录。

## 用 VLM 编程控制 3D 高斯

通过 `--coding-agent vlm` 使用同一个视觉模型进行场景规划和控制程序生成。第一轮根据原图和提示词生成场景。第二轮根据原图、用户动作要求、配准后的碰撞体、相机和每个物体的高斯统计生成程序。传入 `--scene` 时只进行第二轮。程序按物体 ID 操作绑定的高斯组，求解器在每个物理子步处理碰撞与施力，渲染器每帧更新高斯中心和协方差。当前支持刚体运动。

```bash
# GPU 节点上，从图文开始，运行 VLM、SAM、物理仿真和草稿渲染
bash scripts/run_full_inference.sh --coding-agent vlm \
    --image inputs/ball.jpg \
    --prompt '篮球从静止开始竖直下落，第二次触桌时才受到向右的冲量。' \
    --out outputs/vlm_ball --draft-only
```

去掉 `--draft-only` 可继续调用 H3。默认按 GPU 设置启动本地 SGLang，规划与编程之间会释放模型显存供 SAM 使用。已有兼容 Chat Completions 的图文服务可以传 `--planner-url http://127.0.0.1:8000/v1 --planner-model YOUR_VLM`。需要认证时设置 `CODE2IMAGE_API_KEY`。该模式会将图片发送给所选 VLM。

### 本地 CPU 验证

只有图片和提示词时，可以让 VLM 连续生成场景和程序。下面的命令用程序采样的高斯表示外观，规划结果写入 `outputs/vlm_from_image/planned.json`，程序和草稿写入 `outputs/vlm_from_image/prompt/`。

```bash
OMP_NUM_THREADS=16 bash scripts/run_baseline_8gpu.sh --coding-agent vlm --devices '' \
    --image inputs/ball.jpg \
    --prompt '篮球从静止开始竖直下落，初始线速度和角速度都为零。仅在篮球第二次触碰桌面时，给篮球一个沿世界坐标 +X 方向的 0.12 N·s 冲量，使它向右滚动。' \
    --samples 512 --draft-only --out outputs/vlm_from_image
```

下面的命令用已知场景和 1024 个合成篮球高斯验证配准、VLM 编程、仿真和渲染，跳过 SAM 和 H3。它在本共享目录使用 `.venv-sam3` 的 Transformers 及本地 Qwen2.5-VL 3B 权重，无需 API 密钥。

```bash
.venv/bin/python -m scripts.make_ball_cloud
OMP_NUM_THREADS=16 bash scripts/run_full_inference.sh --coding-agent vlm --devices '' \
    --image inputs/ball.jpg --scene examples/sam3d_ball.json \
    --sam3d-cloud basketball=outputs/synthetic_ball.npz \
    --prompt '篮球从静止开始竖直下落，初始线速度和角速度都为零。仅在篮球第二次触碰桌面时，给篮球一个沿世界坐标 +X 方向的 0.12 N·s 冲量，使它向右滚动。' \
    --samples 512 --draft-only --out outputs/vlm_cpu_example
```

结果位于 `outputs/vlm_cpu_example/`。检查 `program.py` 是否同时将球的初始线速度和角速度设为零。场景自带的自旋会在第一次碰撞时引起横移。再检查 `program.events.json`，冲量应在 `contacts.json` 第二次触桌后的一个物理子步触发。

若已有相机坐标系的重建，将 `--sam3d-cloud` 中的文件换成实际的 `raw/object_000.npz`。已有物体局部米制的 3DGS 时，改用 `--asset basketball=/path/to/ball.npz` 或传入同坐标系的 PLY。无外部服务且指定 `--devices ''` 或 `--vlm-python /path/to/python` 时，使用 Transformers 子进程，可用 `--planner-model` 指定本地模型目录。默认超时 900 秒，可用 `--coding-timeout` 修改。

### 检查与读取动态高斯

| 文件 | 内容 |
| --- | --- |
| `program.input.json` | 编程阶段使用的场景、提示词和 `gaussian_bindings`。按 ID 记录点数、平均 RGB、局部米制范围及初始投影框。范围取各高斯沿轴两个标准差的包围盒，投影框按 0–1000 归一化，未扣除遮挡 |
| `program.py`、`program.usage.json` | 通过白名单解析的程序、模型、图像使用情况及请求用量 |
| `program.events.json`、`contacts.json` | 执行过的控制指令和实际碰撞起点 |
| `dynamic_gaussians.npz` | 一份物体局部高斯及每帧刚体位姿。使用程序渲染 `hybrid` 时生成，可独立读取 |

```python
from code2image.dynamic_gaussians import load_dynamic

motion = load_dynamic("outputs/vlm_cpu_example/dynamic_gaussians.npz")
print(motion.ids, motion.fps)
ball = motion.frame(30, "basketball")
print(ball.means.shape, ball.covariances.shape)
world = motion.frame(30)  # 同一帧的全部物体，保留未打光的原始颜色
```

## 用 GPT 生成物理程序

在 Bash 里设置 `OPENAI_API_KEY`。已有环境变量时跳过前两行。使用 [OpenAI Responses API](https://developers.openai.com/api/reference/resources/responses/methods/create)，`gpt6.2-sol-medium` 对应[官方模型](https://developers.openai.com/api/docs/guides/latest-model?model=gpt-6.2-astra) `gpt-6.2-sol` 和 `reasoning.effort=medium`。只写 `--coding-agent` 也会使用这个预设。未开启时沿用原流程。

```bash
read -rsp 'OpenAI API key> ' OPENAI_API_KEY && echo
export OPENAI_API_KEY

bash scripts/run_full_inference.sh --coding-agent gpt6.2-sol-medium --check
bash scripts/run_full_inference.sh --coding-agent gpt6.2-sol-medium \
    --image inputs/ball.jpg \
    --prompt '篮球竖直下落，第二次触桌时才受到一个向右的短促推力。' \
    --out outputs/ball_gpt
```

默认分两次请求。第一次将提示词和原图发给 GPT，生成实例框和初始场景。SAM 3D 重建配准后，第二次发送原图、提示词、配准后的场景与高斯统计，让 GPT 针对实际物体编写程序。不会上传逐点的高斯数组。

- 用 `--scene` 跳过规划，或指定 `--planner-url` / `--planner-model` 让原有 VLM 负责规划。这两种情况下 GPT 写程序时默认不接收图片，传 `--coding-image` 才会将原图一并发给 GPT。使用外部 VLM 时，原图会发往该 VLM。`--masks-only` 在编程前停止。`--draft` 直接复用视频，不能同时指定编程选项。
- 如需兼容网关，设置 `OPENAI_BASE_URL` 或传 `--coding-base-url https://gateway.example/v1`。仅支持 Chat Completions 的网关加 `--coding-api chat`。若网关要求原样发送带档位的模型名，另加 `--coding-model gpt6.2-sol-medium`。出于密钥保护考虑，HTTP 仅可用于本机回环地址。
- 每个生成阶段默认允许一次校验失败后的修正请求。用 `--coding-repairs 0` 关闭，`--coding-timeout` 设置单次请求超时秒数。网络失败不会自动重试。`--check` 仅检查配置和本地依赖，不请求 API，也不验证账号的模型访问权限。

只想验证 GPT 写程序和 CPU 仿真时，可以用已知场景，跳过 SAM、Qwen 和 H3。下例通常只需一次 GPT 请求。

```bash
bash scripts/run_baseline_8gpu.sh --coding-agent --scene examples/bounce.json \
    --prompt '篮球竖直下落，第二次触桌时才受到一个向右的短促推力。' \
    --devices '' --draft-only --out outputs/code_test
```

检查 `outputs/code_test/bounce/program.py` 和 `program.events.json`，分别是通过校验的程序和仿真实际执行的动作。程序调用记录保存在 `program.usage.json`，使用 GPT 规划时另有 `planned.usage.json`。完整入口的这些产物直接位于 `--out`。

### 回放与事件语义

程序使用[受限的 Python 调用语法](code2image/program.py)。解释器只解析允许的指令和字面量，不使用 `exec` 或 `eval`。请把文件交给 `--program` 运行。可覆盖初始线速度、角速度，固定或释放物体，按时间或第 N 次接触施加冲量与持续力。接触开始后一个物理子步执行，持续接触只计一次。接触未发生时不会执行对应动作。语法和物体校验通过后，仍应结合 `contacts.json` 与草稿检查动作是否符合提示词。

```python
initial_velocity("basketball", [0, 0, 0])
initial_angular_velocity("basketball", [0, 0, 0])
on_contact("basketball", "table", 2, impulse("basketball", [0.12, 0, 0]))
```

还可以通过 `at(0.1, torque("basketball", [0, 0.05, 0], 0.2))` 在 0.1 秒时施加持续 0.2 秒的世界坐标力矩，单位 N·m。`force_at("basketball", [1, 0, 0], [0, 0, 0.12], 0.1)` 可作为 `at` 或 `on_contact` 的动作。在质心上方的物体局部点施加世界坐标系中的力，施力点随刚体旋转。

下面的命令无需 API 密钥或 GPU。第一条运行随仓库提供的程序，第二条回放前面 GPT 生成的程序，第三条回放本地 VLM 生成的程序。重放时保持 `--samples` 与原 `manifest.json` 一致。如果原场景使用了重建资产，还应从其中的 `assets` 读取路径并逐项加上 `--asset ID=PATH`。

```bash
.venv/bin/python -m code2image run examples/bounce.json \
    --program examples/second_bounce.phys --out outputs/second_bounce

.venv/bin/python -m code2image run outputs/code_test/bounce/scene.json \
    --program outputs/code_test/bounce/program.py --out outputs/code_replay

.venv/bin/python -m code2image run outputs/vlm_cpu_example/scene.json \
    --program outputs/vlm_cpu_example/program.py --samples 512 \
    --asset basketball=outputs/vlm_cpu_example/registered/object_000.npz --out outputs/vlm_replay
```

## 8 卡批量推理

在单机 8 卡节点的仓库根目录执行。主程序使用 `requirements.txt` 中的依赖，优先使用本仓库的 `.venv/bin/python`，也可通过 `PYTHON` 指定解释器。另需带 MiniMax-H3 支持的 [SGLang Diffusion](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/diffusion/MiniMax/MiniMax-H3.mdx)。如果 `sglang` 不在 PATH 里，把 `SGLANG_BIN` 设成该环境中 `sglang` 的绝对路径。

```bash
bash scripts/run_baseline_8gpu.sh
# 等价入口
bash scripts/run_baseline.sh --h3
```

任选一个入口。默认跑篮球落桌和匀速滚动，先在 CPU 上仿真和渲染两份无字草稿，再起一个 Ref2VA 服务依次生成两条成片。SGLang 负责启动分布式进程，无需再套 torchrun。独立推理不依赖 VideoPhy、评分器或 FL2VA。

| 文件 | 内容 |
| --- | --- |
| `outputs/baseline_h3/bounce/final.mp4` | H3 篮球落桌成片 |
| `outputs/baseline_h3/roll/final.mp4` | H3 滚动成片 |
| 每组的 `hybrid.mp4`、`scene.json`、`trajectory.npz`、`contacts.json` | 本次生成的物理草稿、场景和轨迹 |
| 每组的 `final.request.json` | 提交给 H3 的请求参数 |
| `outputs/baseline_h3/ref2va.log` | 本地 H3 服务日志 |

默认模型目录为 `/mnt/geminihzceph/public/model/MiniMax-H3`，其他节点找不到该目录时使用 `MiniMaxAI/MiniMax-H3`。用 `H3_MODEL` 或 `--model` 指定模型根目录。程序继承 `CUDA_VISIBLE_DEVICES`，未设置时使用 0–7。默认 TP=2，Ulysses=4，50 步，目标 5 秒，24 fps，16:9，短边 768。用 `--devices`、`--tp`、`--steps`、`--seconds`、`--seed` 调整。

### 换成自己的输入

```bash
# 自然语言 → Qwen3-VL → 场景 → 物理草稿 → H3
bash scripts/run_baseline_8gpu.sh --prompt '固定镜头，一颗红球从斜坡滚下，撞倒一排蓝色多米诺骨牌。' \
    --out outputs/domino

# 已有场景 JSON，可加 --asset ID=局部坐标系下的外观文件
bash scripts/run_baseline_8gpu.sh --scene examples/bounce.json --out outputs/custom

# 复用之前 CPU 脚本的 MP4，跳过场景规划、仿真和渲染
bash scripts/run_baseline_8gpu.sh --draft outputs/bounce/hybrid.mp4 \
    --draft outputs/roll/hybrid.mp4 --out outputs/refined
```

两个入口的本地规划器依次查找共享盘上有配置和权重的 `Qwen3-VL-8B-Instruct`、`Qwen3-VL-30B-A3B-Instruct`，未找到时使用 8B 的 Hugging Face 模型 ID。8B 默认用第一张可见卡，30B 在至少两张卡可用时默认用前两张。可用 `--planner-model`、`--planner-tp` 和 `--planner-sglang` 单独指定。规划结束后释放本地服务。批量入口用 `--prompt` 规划时，场景保存在 `--out` 下的 `planned.json`，最终视频为 `prompt/final.mp4`。

传入 `--image` 后，规划器可以看到图片，H3 同时接收原图作为外观参考、草稿作为运动参考。只在显式加 `--sam3d` 时执行重建。`--scene` 或 `--draft` 跳过规划，同样可以给 H3 传 `--image`。使用外部服务时请确保服务能读取对应的参考文件。

传 `--scene` 或 `--draft` 时，`--prompt` 覆盖 H3 描述。使用 `--scene --coding-agent` 时同一提示词也会用于编写运动程序。省略该参数会读取场景的 `prompt` 或草稿旁的 `manifest.json`。可重复指定同类输入，每条成片写入以文件名命名的子目录，`hybrid.mp4` 使用其父目录名。重复运行会重新生成同名文件，比较不同配置时请换 `--out`。

新生成的参考视频使用 512×288，5 秒档为 124 帧。内置示例按时长调整初速度，滚动球保持 (v = rω)。显式传入 JSON 时保留其物理参数，按目标时长重新模拟，需留意运动物体是否出画。传入现有 MP4 时直接使用源文件。H3 可能改变镜头、动作或接触时刻，尤其当原草稿较短时。

本地 H3 使用 HTTP 端口 30010，另占用基准端口加 100 和 200，规划器默认端口 30020。若使用已有的 Ref2VA 服务，请传 `--ref2va-url http://127.0.0.1:30010`，不带 `/v1`。服务必须能读取参考文件的绝对路径。

## 桌面小球反事实视频对

`scripts/run_counterfactual_pairs_8gpu.sh` 用两条共享的 Genesis 源轨迹构造六组干预。已有 `outputs/counterfactual_pairs/runs` 时，可以直接检查视频或在 CPU 上重放，原批次保持不变。

```bash
.venv/bin/python -m code2image.bench.ball_pair_audit outputs/counterfactual_pairs
bash scripts/run_counterfactual_pairs_8gpu.sh --skip-install \
    --replay-motion outputs/counterfactual_pairs --out outputs/counterfactual_pairs_v2
.venv/bin/python -m code2image.bench.ball_pair_audit outputs/counterfactual_pairs_v2 --active
```

重放针对 `genesis_ball_v2` 的镜头和原图取景。它读取每帧三维位姿，用球面和桌面投影重新渲染，不重新求解物理或生成控制图。每组两侧使用同一相机、背景与光照。另加 `--h3` 可在 GPU 节点生成 `h3_pairs`，原始输出留在 `runs`，发布时按仿真时间轴取前 96 帧。

- `pairs/review.mp4` 和 `manifest.json` 包含完整的 4 秒视频对。
- `pairs/active_review.mp4` 和 `active_manifest.json` 只保留通过筛查的配对。前两组在两侧最后一次触桌后保留约 0.25 秒，其余保留全长。取样时按 `video_frames` 读取，帧号从 1 开始。筛查全部未通过时清单为空，无动作版预览。
- `audit.json` 记录逐帧检测和风险标记。检查基于红蓝色块，坐标统一到 1024×576。它检查触边、缺失、干预前漂移、可见变化和时间轴，不能代替物理正确性评估。

## 仅用 CPU 生成草稿

在仓库根目录用 Python 3.11。已有 `.venv` 和依赖时，直接运行最后一行即可。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
bash scripts/run_baseline.sh
```

| 先看哪个文件 | 可以检查什么 |
| --- | --- |
| `outputs/bounce/hybrid.mp4` | 篮球下落、触桌、反弹和自旋，64 帧 |
| `outputs/bounce/contacts.json` | 子步级的接触开始时间、物体 ID 和接触点 |
| `outputs/roll/comparison.mp4` | 左列纯滚动，右列无自旋滑动，48 帧 |
| `outputs/roll/manifest.json` | 相机画幅、随机种子、各模式视频、高斯数量、配对实验结果 |
| `outputs/roll/marker_scores.json` | 从编码后的 MP4 检测浅色标记，比较实际和预期的屏幕方位角 |

只跑一个场景可用以下命令。默认只渲染 `hybrid`。减小 `--samples` 可以更快地调试构图。

```bash
.venv/bin/python -m code2image run examples/bounce.json --out outputs/quick --samples 1024
```

## 如何比较

[篮球落桌](examples/bounce.json) 用 1 个球和 5 个盒子作为碰撞代理。球心初始高度 2 m，半径 0.14 m，桌面高度 0.842 m。解析首次接触时间为 `sqrt(2 × (2 − 0.14 − 0.842) / 9.81) ≈ 0.45557 s`。本机仿真为 0.45521 s，整个片段记录到 4 次接触。接触时间来自仿真，视频只有 24 fps。

[滚动对照](examples/roll.json) 将摩擦设为 0，球速 0.48 m/s，半径 0.16 m。有自旋组初始角速度为绕 +Y 轴 3 rad/s，满足纯滚动条件。对照组仅把初始角速度改成 0，重新仿真。两组共用几何、镜头、外观和种子。若任一物体的中心轨迹偏差超过 1e-8 m，或对照球产生明显自旋，程序会拒绝计算配对指标。

```bash
.venv/bin/python -m code2image run examples/roll.json --out outputs/roll \
    --modes gray sparse mesh hybrid --compare-spin basketball
.venv/bin/python -m code2image score outputs/roll --out outputs/roll/marker_scores.json
```

![滚动和滑动在四种表示下的对照帧](docs/roll.png)

| 模式 | 表示 | 滚动与滑动的 RGB MAE | 标记检出 | 平均方位角误差 |
| --- | --- | ---: | ---: | ---: |
| `gray` | PyBullet TinyRenderer 灰色三角网格 | 0 | 0/48 | — |
| `sparse` | 每个物理高斯直接渲染一个椭球 | 0 | 0/48 | — |
| `mesh` | 同一三角网格，加上局部坐标纹理 | 0.157 | 48/48 | 0.25° |
| `hybrid` | 稀疏代理的完整刚体变换驱动稠密高斯 | 0.142 | 48/48 | 1.18° |
| `translation` | 保留稠密外观和中心轨迹，锁定初始朝向 | 仅落桌示例 | — | — |

表中数值来自默认种子 7 的滚动示例。固定稠密点云和完整刚体位姿时，直接渲染该点云与 `hybrid` 的结果相同，因此这里选择去掉旋转传播作为消融。灰模和纹理网格均使用 TinyRenderer，未依赖 Blender。

- **自旋可见性**。对每帧投影球心周围 0.8 倍投影半径内的 RGB 做绝对差，先对像素和通道平均，再跨帧平均。取值 0–1，统计在编码前完成，逐帧值见 `spin_mae.json`。数值大表示两组画面容易区分，不能直接推出旋转更准确。纹理 Mesh 也能传递自旋线索。
- **标记跟踪**。`score` 从解码后的图像独立提取浅色标记质心。以仿真投影球心为原点，将标记的屏幕方位角与局部标记随刚体旋转后的投影比较，报告最短角差的平均绝对值及检出帧数。未检出时误差为 `null`。这个基于颜色的检查仅适用于示例的橙色球、浅色标记和对齐的固定机位，不估计完整 3D 姿态。
- **控制变量**。两种网格使用同一套几何和照明，球的旋转只影响物体局部纹理。程序生成的稠密高斯与网格共用纹理函数和照明。高斯投影线性化、有限采样和网格栅格化仍会带来差异。

## 换场景或绑定真实高斯

直接改 `examples/*.json`。坐标使用米，+Z 向上，四元数顺序为 `[x,y,z,w]`，线速度为 m/s，角速度为 rad/s。没有隐式地面。

- 每个物体有唯一字符串 `id` 和 1–16 个 `gaussians`。显式给出物体 `position` 时，它是世界坐标质心，子高斯的位置和旋转均相对该刚体。省略物体位置时，以各高斯位置的平均值为旋转中心，兼容单个高斯直接给世界坐标的写法。
- `scale` 是三个物理半轴。默认等轴为球，其他为盒子，可用 `shape` 指定 `sphere` 或 `box`。稀疏渲染的标准差取半轴的一半。碰撞由有限代理计算。颜色和峰值不透明度在 0–1 之间，网格对照按不透明表面渲染，跳过完全透明的部件。
- `material` 的近似默认质量、摩擦系数和恢复系数见 [scene.py](code2image/scene.py)，数值字段可覆盖。接触对的摩擦和恢复系数分别按两物体参数相乘。`static: true` 或质量 0 固定物体。`gravity: false` 可关闭单个物体的重力。
- 默认每视频帧 40 个物理子步。小而快的物体可以调大 `substeps` 减少穿透。复合刚体的转动惯量由 PyBullet 近似。当前仅支持刚体和固定相机。
- 稠密外观默认在球面和盒子表面采样，`--samples` 控制每个物体最大部件的目标数量，其他部件按表面积分配。每帧更新 `μ = R μ₀ + p`、`Σ = R Σ₀ Rᵀ`，统一按相机中心深度排序。大范围高斯的遮挡可能不准确。

用 `--asset` 为指定物体替换稠密外观，可重复指定。碰撞几何仍由 JSON 提供。此选项接收已按物体分割、对齐局部原点与轴向、换算到米的资产。要自动配准相机坐标系下的点云，请用 [`baseline --sam3d --sam3d-cloud`](docs/sam3d.md)。

```bash
.venv/bin/python -m code2image run examples/bounce.json --out outputs/custom \
    --asset basketball=/path/to/ball.ply --modes sparse hybrid
```

- 3DGS PLY 读取 `x/y/z`、对数尺度 `scale_0..2`、WXYZ 四元数 `rot_0..3`、logit `opacity` 和 `f_dc_0..2`。忽略高阶球谐。
- NPZ 读取 `means[N,3]`、正定 `covariances[N,3,3]`、`colors[N,3]`、`opacities[N]`，使用 0–1 RGB 和不透明度。外部资产使用自带颜色。CPU 路径适合小规模验证。

## 可选的 VLM 与下游视频模型

`plan` 请求兼容 Chat Completions 的服务，默认地址为 `http://127.0.0.1:8000/v1`。需要认证时设环境变量 `CODE2IMAGE_API_KEY`。指定 `--image` 会将图片随提示词发到所选端点。模型回复只按 JSON 解析和校验，服务返回的 token 用量写入同名的 `.usage.json`。

```bash
.venv/bin/python -m code2image plan --model YOUR_VLM \
    --prompt '一颗篮球从半空落在木桌上，弹起两次，固定镜头' \
    --out outputs/predicted.json
.venv/bin/python -m code2image run outputs/predicted.json --out outputs/predicted
```

添加 `--template examples/bounce.json` 可固定相机和物体几何，让模型只更新指定物体的动力学参数。更换材质时采用新材质的默认物理参数，同一次返回中的显式数值优先。默认沿用模板种子。

`manifest.json` 记录提示词、种子、帧率、画幅和各模式的纯视频路径。请使用单路 MP4，带文字的 `comparison.mp4` 仅供查看。完整入口调用外部安装的 SGLang，仓库不含 H3 权重和单图重建模型。若下游成片保留滚动示例的标记、帧数、帧率和画幅，可以用同一轨迹单独评分。

```bash
.venv/bin/python -m code2image score outputs/roll --video /path/to/refined.mp4
```

`scene.json` 保存归一化初始场景。`trajectory.npz` 保存 `ids`、秒单位 `times`、世界到相机矩阵 `view`、内参 `K`，以及按帧和物体索引的 `positions`、`rotations`、`velocities`、`angular_velocities`。投影采用相机 +Z 向前、+Y 向下的约定。无自旋组的轨迹与视频保存在 `no_spin/`。

## 测试

```bash
.venv/bin/python -m pip install pytest==8.4.2
.venv/bin/python -m pytest -q
```
