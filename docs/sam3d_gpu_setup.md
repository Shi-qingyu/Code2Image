# 在 GPU 节点准备 SAM 3D Objects

在项目根目录执行。按 [Meta 安装说明](https://github.com/facebookresearch/sam-3d-objects/blob/f91db411c50efee93d8db7aeb323885650f6f722/doc/setup.md)，使用 Linux x86-64、至少一张显存 32 GB 的 NVIDIA GPU，并确保编译期间 GPU 可见。需要 Conda 和 Git。脚本使用已有的 `third_party/sam-3d-objects` 源码和 `checkpoints/hf/pipeline.yaml`，不会下载模型。新机器先按照[模型准备说明](sam3d.md#gpu-节点离线加载)准备源码和本地权重。

```bash
bash scripts/setup_sam3d_gpu.sh
bash scripts/setup_sam3d_gpu.sh --check
```

第一次安装需要联网获取 Conda 包、PyTorch CUDA 12.1 包、GitHub 源码、[Kaolin 二进制包](https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.5.1_cu121.html)和官方 Hydra 补丁。脚本根据上游 `environments/default.yml` 创建独立环境，从上游依赖表选取推理所需的包，并在该环境运行 `patching/hydra`。模型从源码目录直接导入。PyTorch3D、FlashAttention 等扩展编译时默认使用 4 个并行任务，主机内存紧张时可设置 `MAX_JOBS=1`。安装成功后再次执行只做检查。

默认环境为项目下的 `.venv-sam3d`，启动器会查找其中的 `bin/python`。设置 `SAM3D_ENV` 可在其他目录创建专用环境。若指定已有 Conda 环境，安装会修改其中的依赖及 Hydra 文件。已有可用解释器时，只执行下列检查即可，无需重新安装。

```bash
export SAM3D_PYTHON=/path/to/envs/sam3d-objects/bin/python
bash scripts/setup_sam3d_gpu.sh --check
```

`SAM3D_PYTHON` 对检查和推理生效，安装目标始终由 `SAM3D_ENV` 决定。需要指定 Conda 可执行文件、源码或配置时分别设置 `CONDA_EXE`、`SAM3D_REPO`、`SAM3D_CONFIG`。推荐使用绝对路径。

`--check` 会检查推理依赖、配置中引用的本地文件，并在 GPU 上实际调用 PyTorch3D 的近邻查询。它不会加载模型权重。主程序和 SAM 3 分割环境准备好后，用配套场景测试重建和草稿生成。

```bash
bash scripts/run_baseline_8gpu.sh --sam3d --image inputs/ball.jpg \
    --scene examples/sam3d_ball.json --draft-only --out outputs/sam3d_smoke
```
