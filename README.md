# Code2Image · 稀疏物理高斯驱动视频草稿

这个免训练 baseline 用少量带语义的三维高斯描述物体。PyBullet 用对应的球或盒子做刚体仿真，NumPy 将同一物体的位姿传给稠密外观高斯，合成 RGB 草稿。完整推理用 MiniMax-H3 Ref2VA 根据提示词和草稿生成最终视频。

**[MiniMax-H3 × VideoPhy-1 八卡对照实验](docs/videophy.md)** 用同一批提示词比较 H3 直出、Gaussian 草稿、H3 静态参考和 H3 动态草稿参考，输出物理常识分、语义一致性分及配对差值。入口为 `bash run_videophy_8gpu.sh`。

## 8 卡完整推理

在单机 8 卡节点的仓库根目录执行。主程序使用 `requirements.txt` 中的依赖，优先使用本仓库的 `.venv/bin/python`，也可通过 `PYTHON` 指定解释器。另需带 MiniMax-H3 支持的 [SGLang Diffusion](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/diffusion/MiniMax/MiniMax-H3.mdx)。如果 `sglang` 不在 PATH 里，把 `SGLANG_BIN` 设成该环境中 `sglang` 的绝对路径。

```bash
bash run_baseline_8gpu.sh
# 等价入口
bash run_baseline.sh --h3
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
bash run_baseline_8gpu.sh --prompt '固定镜头，一颗红球从斜坡滚下，撞倒一排蓝色多米诺骨牌。' \
    --out outputs/domino

# 已有场景 JSON，可加 --asset ID=局部坐标系下的外观文件
bash run_baseline_8gpu.sh --scene examples/bounce.json --out outputs/custom

# 复用之前 CPU 脚本的 MP4，跳过场景规划、仿真和渲染
bash run_baseline_8gpu.sh --draft outputs/bounce/hybrid.mp4 \
    --draft outputs/roll/hybrid.mp4 --out outputs/refined
```

只给 `--prompt` 时，先在第一张可见 GPU 上用 SGLang 加载共享盘的 `Qwen3-VL-8B-Instruct`，缺少本地目录时使用对应的 Hugging Face 模型 ID。可传 `--image` 作为规划参考。规划完成后释放该服务，再开始分布式视频推理。生成的场景保存在 `--out` 下的 `planned.json`，最终视频为 `prompt/final.mp4`。如有现成模型服务，使用 `--planner-url http://127.0.0.1:8000/v1 --planner-model YOUR_VLM`。

传 `--scene` 或 `--draft` 时，`--prompt` 只覆盖 H3 描述。省略该参数会读取场景的 `prompt` 或草稿旁的 `manifest.json`。可重复指定同类输入，每条成片写入以文件名命名的子目录，`hybrid.mp4` 使用其父目录名。重复运行会重新生成同名文件，比较不同配置时请换 `--out`。

新生成的参考视频使用 512×288，5 秒档为 124 帧。内置示例按时长调整初速度，滚动球保持 (v = rω)。显式传入 JSON 时保留其物理参数，按目标时长重新模拟，需留意运动物体是否出画。传入现有 MP4 时直接使用源文件。H3 可能改变镜头、动作或接触时刻，尤其当原草稿较短时。

本地 H3 使用 HTTP 端口 30010，另占用基准端口加 100 和 200，规划器默认端口 30020。若使用已有的 Ref2VA 服务，请传 `--ref2va-url http://127.0.0.1:30010`，不带 `/v1`。服务必须能读取参考文件的绝对路径。

## 仅用 CPU 生成草稿

在仓库根目录用 Python 3.11。已有 `.venv` 和依赖时，直接运行最后一行即可。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
bash run_baseline.sh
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

用 `--asset` 为指定物体替换稠密外观，可重复指定。碰撞几何仍由 JSON 提供。文件需要按物体分割、对齐局部原点与轴向、换算到米。程序不自动重建或配准资产。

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
