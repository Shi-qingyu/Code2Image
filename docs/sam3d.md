# 从一张图生成刚体运动草稿

推荐使用[单图完整推理入口](../README.md#一张图和提示词生成视频) `bash scripts/run_full_inference.sh`，默认开启单图重建，直接将文件写入 `--out`。本页也展示兼容的批量入口 `bash scripts/run_baseline_8gpu.sh --sam3d`，它会为场景创建子目录。两个入口都支持 `--draft-only`，去掉这个开关后会继续启动 MiniMax-H3 Ref2VA。

```bash
bash scripts/run_baseline_8gpu.sh --sam3d \
    --image inputs/ball.jpg --prompt '固定机位，篮球从空中落到木桌上，反弹后向右滚动。' \
    --out outputs/ball --draft-only
```

VLM 使用前 `--planner-tp` 张卡，默认 8B 用一张，30B 在有多张卡时用两张。SAM 3 分割和 SAM 3D Objects 重建依次使用第一张指定的 GPU。每个本地模型都在独立进程里运行，结束后释放显存。使用外部规划服务时传 `--planner-url` 和 `--planner-model`。同一张图里的所有物体共用一次分割模型加载和一次重建模型加载。H3 使用 `--devices` 指定的整组 GPU。

[篮球示例图](../inputs/ball.jpg) 取自本项目刚体草稿的第一帧。配套的[场景文件](../examples/sam3d_ball.json)已经给出球的检测框和物理参数。以下命令只验证主程序和分割环境，不需要启动 SGLang 或加载 SAM 3D。

```bash
bash scripts/run_baseline_8gpu.sh --sam3d --image inputs/ball.jpg \
    --scene examples/sam3d_ball.json --masks-only --out outputs/ball
```

掩码保存在 `outputs/ball/sam3d_ball/masks/mask_000.png`。配置好 `SAM3D_PYTHON` 后，将 `--masks-only` 改为 `--draft-only` 即可运行重建和仿真。换成其他图片时请重新规划或更新场景里的框。

## 准备模型

沿用[主程序环境](../README.md)和 SGLang 的配置。分割和重建使用独立的 Python 解释器，避免不同版本的 torch 相互影响。已有源码和权重时，按 [GPU 节点安装说明](sam3d_gpu_setup.md)准备重建环境。需要本地部署规划器或 H3 时，可用 `bash scripts/setup_sglang_gpu.sh` 准备服务环境。

本工作区的主程序 `.venv` 使用共享盘 `.python-runtime/` 下的 Python 3.11，分割环境 `.venv-sam3` 和 `.venv-sam3-gpu` 使用 Python 3.12。启动脚本优先采用显式设置的 `PYTHON`。如果提示缺少 Pillow，先确认 `PYTHON` 没有指向其他环境。可用 `PYTHON="$PWD/.venv/bin/python" bash scripts/run_baseline_8gpu.sh --help` 检查主程序。需要单独指定 SGLang 时请设置 `SGLANG_BIN`，无需更换主程序解释器。

| 阶段 | 命令行或环境变量 | 默认值 |
| --- | --- | --- |
| SAM 3 分割 | `--sam3-python` / `SAM3_PYTHON` | NVIDIA 节点优先用 `.venv-sam3-gpu/bin/python`，CPU 节点优先用 `.venv-sam3/bin/python`。两者都不可用时用主程序解释器 |
| SAM 3 权重 | `--sam3-model` / `SAM3_MODEL` | `/mnt/geminihzceph/public/model/SegModel/sam3` |
| SAM 3D 源码 | `--sam3d-repo` / `SAM3D_REPO` | `third_party/sam-3d-objects` |
| SAM 3D 环境 | `--sam3d-python` / `SAM3D_PYTHON` | `$SAM3D_ENV/bin/python` 或 `.venv-sam3d/bin/python`，未配置且没有默认环境时使用主程序解释器 |
| SAM 3D 权重 | `--sam3d-config` / `SAM3D_CONFIG` | 源码目录下的 `checkpoints/hf/pipeline.yaml` |

**SAM 3** 使用 [Transformers 的 Sam3TrackerModel](https://huggingface.co/docs/transformers/model_doc/sam3_tracker)，一次输入多个实例框。已有每个目标的掩码时可以跳过这一步。在新环境安装时可使用以下版本，根据机器选择对应的 PyTorch 构建。

```bash
python3.12 -m venv .venv-sam3
.venv-sam3/bin/python -m pip install torch==2.10.0 torchvision==0.25.0 transformers==5.15.0 pillow==11.3.0
```

本工作区的 H20 节点已在独立的 CUDA 13.0 环境跑通篮球示例。仅在新建该环境时执行以下命令。

```bash
uv venv --python 3.12 .venv-sam3-gpu
uv pip install --python .venv-sam3-gpu/bin/python \
    torch==2.14.1 torchvision==0.29.2 transformers==5.19.0 pillow==11.3.0
```

分割日志中的 `device=cuda` 表示使用 GPU，同时会显示卡名、可见设备、PyTorch 版本和解释器。即使通过八卡脚本启动，`--masks-only` 配合 `--scene` 也只用第一张指定的卡。用 `--devices ''` 可以在同一节点做 CPU 对照。分割子进程会从 `LD_LIBRARY_PATH` 排除继承的 `torch/lib` 目录，避免容器里的 PyTorch 动态库与分割环境混用。父进程和其他模型环境不受影响。

**SAM 3D Objects** 使用 [Meta 官方的安装和权重说明](https://github.com/facebookresearch/sam-3d-objects/blob/f91db411c50efee93d8db7aeb323885650f6f722/doc/setup.md)。官方要求至少 32 GB 显存，权重需在 [Hugging Face 模型页](https://huggingface.co/facebook/sam-3d-objects) 申请访问。已有 checkout 和环境时设置上表路径即可。新机器上先准备源码，然后在该目录按官方说明创建环境、安装依赖并下载权重。

```bash
git clone https://github.com/facebookresearch/sam-3d-objects.git third_party/sam-3d-objects
git -C third_party/sam-3d-objects checkout f91db411c50efee93d8db7aeb323885650f6f722

# 完成官方安装后，指定包含 PyTorch3D 和 Kaolin 的解释器
export SAM3D_PYTHON=/path/to/envs/sam3d-objects/bin/python
# 如果权重不在默认目录，指定包含模型相对路径的原始配置
export SAM3D_CONFIG=/path/to/checkpoints/hf/pipeline.yaml
```

### GPU 节点离线加载

本工作区的默认 `third_party/sam-3d-objects/checkpoints/hf/pipeline.yaml` 使用本地文件。将 `SAM3D_PYTHON` 指向安装好官方依赖的环境即可选择该配置。单图重建阶段不必在计算节点重新下载权重。VLM、分割模型和 H3 仍需分别提供各自的本地路径或服务。

如需在新机器重建相同配置，在联网节点准备以下文件。先按官方说明取得 SAM 3D 权限并登录 Hugging Face。以下命令在项目根目录运行，使用全新的 `checkpoints/hf` 目标目录，保留 `hf-download` 中的原始文件。

```bash
ckpts=third_party/sam-3d-objects/checkpoints
hf download facebook/sam-3d-objects --revision 2e73555018d2741ccd486e56c24fac41155a1dc6 \
    --local-dir "$ckpts/hf-download" --include 'checkpoints/*.yaml' 'checkpoints/*.ckpt'
hf download Ruicheng/moge-vitl model.pt --revision ad326bfb61facd6c52b5a825bc1e34d7c97d9672 \
    --local-dir "$ckpts/moge-vitl"
git clone https://github.com/facebookresearch/dinov2.git "$ckpts/dinov2"
git -C "$ckpts/dinov2" checkout 7764ea0f912e53c92e82eb78a2a1631e92725fc8
.venv-sam3/bin/python scripts/prepare_sam3d_offline.py
```

脚本用相对软链接复用权重，改写配置副本里的 [MoGe 深度模型](https://huggingface.co/Ruicheng/moge-vitl)和 [DINOv2 源码](https://github.com/facebookresearch/dinov2)路径。两个生成器的检查点中均带有 DINOv2 参数，初始化时关闭 Torch Hub 的额外权重下载。工作进程从官方源码目录启动，移动到其他节点时请保留整个 `checkpoints` 目录及其相对链接。

## 自带真实图片的示例

[音箱场景](../examples/sam3d_speaker.json) 对应 Meta 仓库自带的街景图片和第 0 个实例掩码。场景给出了近似尺寸、初速度和摩擦系数。只模拟音箱和水平地面，其他场景内容由 H3 参考原图生成。

在还没有 SAM 3D 权重时，可以先用 SAM 3 生成实例掩码。只需要主程序、分割环境和示例图片。

```bash
sample=third_party/sam-3d-objects/notebook/images/edited_id15_shutterstock_1105318669_processed
bash scripts/run_baseline_8gpu.sh --sam3d --image "$sample/image.png" \
    --scene examples/sam3d_speaker.json --masks-only --out outputs/segmentation
```

以下命令使用官方提供的掩码，跳过 VLM、SAM 3 和 H3，单独验证重建与刚体仿真。也可以把掩码路径替换为上一步得到的 `outputs/segmentation/sam3d_speaker/masks/mask_000.png`。

```bash
bash scripts/run_baseline_8gpu.sh --sam3d --image "$sample/image.png" \
    --scene examples/sam3d_speaker.json --mask "speaker=$sample/0.png" \
    --out outputs/speaker --draft-only
```

去掉 `--mask` 会用场景里的 `bbox_2d` 调用 SAM 3。掩码必须与原图同尺寸，按文件存储方向匹配。接受前景为白色的二值图或用透明度表示前景的 PNG。多物体时可重复指定不同 ID 的掩码。

### 复用中间结果

- 改动作或物理参数时，可把保存的 `planned.json` 传给 `--scene`，保留原始框和相机。
- `--sam3d-cloud ID=PATH` 接收已旋转到 OpenCV 相机轴向的 NPZ 或 3DGS PLY，按场景尺寸和位置重新配准。官方 `demo.py` 直接导出的物体局部 PLY 尚未应用预测姿态，需要先变换朝向。
- `--asset ID=PATH` 接收已配准的物体局部米制资产。此时应配合配准后的 `scene.json` 使用，不再为这个 ID 重跑 SAM。
- 同一 ID 只能选择一种显式输入。部分复用多个物体的缓存时，使用新的输出目录，避免覆盖输入。

以下命令接续音箱示例。第一条用原始重建在 CPU 上重新配准和渲染，第二条只调用 H3。

```bash
shot=outputs/speaker/sam3d_speaker
bash scripts/run_baseline_8gpu.sh --sam3d --image "$sample/image.png" \
    --scene examples/sam3d_speaker.json --sam3d-cloud "speaker=$shot/raw/object_000.npz" \
    --out outputs/speaker_replay --draft-only

bash scripts/run_baseline_8gpu.sh --image "$sample/image.png" --draft "$shot/hybrid.mp4" \
    --out outputs/speaker_final
```

## 如何检查结果

`scripts/run_full_inference.sh` 将下列产物和 `inference.json` 直接写入 `<out>/`。用批量入口 `scripts/run_baseline_8gpu.sh` 时，场景目录是 `<out>/prompt/` 或 `<out>/<场景文件名去掉扩展名>/`，规划原文和用量保存在上一级。

| 文件 | 检查内容 |
| --- | --- |
| `masks/*.png` | 实例是否分对，有没有丢掉被遮挡的部分 |
| `raw/reconstruction.json`、`raw/*.npz` | 每个 ID 的掩码、原始姿态、相机轴向的高斯资产 |
| `registration.json`、`registered/*.npz` | 尺度、轴向和偏移量，绑定到刚体的局部米制资产 |
| `scene.json`、`trajectory.npz`、`contacts.json` | 实际使用的碰撞体、初始位置、逐帧位姿和接触时间 |
| `hybrid.mp4` | 固定相机的物理运动草稿 |
| `final.request.json` | H3 的原图、草稿和提示词，草稿模式只写请求文件 |
| `final.mp4` | 完整推理完成后生成的 H3 视频 |

## 场景约定和限制

- 场景沿用[原有 JSON 契约](../README.md#换场景或绑定真实高斯)。扩展字段在 `full` 或 `baseline --sam3d` 入口解析。每个运动物体须有 `bbox_2d`、掩码、缓存重建或预配准资产。静态支撑面可仅用程序生成的代理。未提供重建结果时不会悄悄用程序球体替代重建目标。
- `bbox_2d` 为原图上的 `[左, 上, 右, 下]`，两个轴分别归一化到 0–1000。按原图等比居中放入 16:9 画幅，用框中心和规划的相机深度反投影。手工给掩码或缓存但未给框时保留规划位置。
- 重建朝向和协方差一起变换。单张图的绝对尺度和深度存在歧义。以规划的碰撞体最长边校准米制尺度，用可见高斯中心各轴的 0.5%–99.5% 分位估计外形。单盒按重建比例调整三个半轴，球和复合碰撞体保留原有几何。当前没有用网格做精确碰撞。
- `resting_on` 填初始接触的水平支撑物 ID。按支撑关系从下向上修正高度，再用 PyBullet 检查接触和运动物体的初始穿透。空中物体省略该字段。若有初始重叠或支撑缺失，检查 `planned.json` 中的相机、深度、支撑面范围和尺度。
- 目前只支持刚体。草稿用程序背景，原图单独传给 H3。H3 的参考输入不能保证逐帧复现碰撞和运动时序。
