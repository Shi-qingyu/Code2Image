# 用 VideoPhy-1 比较 MiniMax-H3 和物理草稿

## 在 8 卡节点运行

主程序沿用本仓库的 Python 3.11 环境和 `requirements.txt`。把支持 MiniMax-H3 的 SGLang Diffusion 放在 PATH 中，或者将 `SGLANG_BIN` 设为其可执行文件的绝对路径。H3 和评分器适合放在两个独立的环境里。部署参考 [MiniMax-H3 的 SGLang 文档](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/diffusion/MiniMax/MiniMax-H3.mdx)。

默认优先使用共享盘 `/mnt/geminihzceph/public/model/MiniMax-H3`，它包含 FL2VA 和 Ref2VA 两个子目录。其他机器上默认使用 `MiniMaxAI/MiniMax-H3`。可用 `H3_MODEL` 覆盖根目录。

```bash
# 只生成，不加载评分器。默认 8 条提示，每条 3 个 H3 视频和 1 个原始草稿
bash scripts/run_videophy_8gpu.sh infer

# 安装好下文的 VideoCon-Physics 后，直接给已有视频评分
bash scripts/run_videophy_8gpu.sh score

# 从准备草稿到输出评分，全流程
bash scripts/run_videophy_8gpu.sh all
```

首次调试可用单条提示和独立目录。默认 50 步，5 秒，24 fps，16:9，短边 768。H3 的 5 秒档使用 124 帧，草稿也按 124 帧生成。

```bash
bash scripts/run_videophy_8gpu.sh plan --limit 1 --out outputs/vp_debug
bash scripts/run_videophy_8gpu.sh infer --limit 1 --out outputs/vp_debug
bash scripts/run_videophy_8gpu.sh score --out outputs/vp_debug
```

- `plan` 打印服务启动命令、任务与请求 JSON。缺少缓存时会下载官方测试 CSV。
- `prepare` 只在 CPU 上渲染参考视频，可用 `--workers 8 --samples 2048` 控制并行数和点数。默认 4 个 CPU 进程，最大部件约 1536 个外观高斯。
- `infer` 自动包含 `prepare`。先用全部 8 张卡起 FL2VA 服务跑 T2VA，释放后用全部 8 张卡起 Ref2VA 跑动态和静态参考。默认 TP=2、Ulysses=4。通过 `CUDA_VISIBLE_DEVICES` 或 `--devices 0,1,2,3,4,5,6,7` 指定分配，`--tp` 调整张量并行度。单次只对当前服务提交一个请求。主服务日志见输出目录中的 `fl2va.log` 和 `ref2va.log`，默认本地端口为 30010、30110、30210。
- 已有服务可加 `--t2va-url http://127.0.0.1:30010 --ref2va-url http://127.0.0.1:30011`，地址不带 `/v1`。参考视频使用 `file://`，服务必须能读到相同绝对路径。外部服务由调用方管理，评分时需另行释放或分配 GPU。
- `score` 读取已有 `plan.json`，只需指定同一个 `--out`。它把视频均匀分给可见 GPU，每卡一个独立评分进程，默认 `--batch-size 1`。
- 生成中断后用原命令继续。已完成的 MP4 会跳过，下载中的 `.part.mp4` 不计入结果。变更种子、场景、模型或实验配置时请换新目录。修改同路径的权重、场景文件或渲染代码也要换目录。

## 数据和对照设计

[VideoPhy-1 官方测试集](https://huggingface.co/datasets/videophysics/videophy_test_public) 里同一提示有多家模型的视频和标注。程序仅使用原始 caption 和物质类别，按首次出现顺序去重，得到 344 条，其中 143 条为 `solid_solid`。不使用数据里的其他模型视频和人工分数。CSV 默认缓存在 `outputs/videophy_test_public.csv`，也可用 `--csv` 指定原文件。

默认 `rigid8` 是本仓库预选的刚体小样本，按去重后从 0 开始的序号取 11、64、99、227、265、307、314、321。对应瓶子倒出桌面、书本滑动、砖块坠落、球反弹、糖果滚动、苹果跌落、书本落地、多米诺骨牌。使用 [手写场景](../code2image/bench/rigid.py) 隔离物理草稿的作用。这 8 条不能作为官方全测试集成绩，也不衡量 VLM 规划能力。

| 组别 | 送给评分器的视频 | 用途 |
| --- | --- | --- |
| `h3` | FL2VA 分区下的 T2VA 直出 | 直接生成基线 |
| `draft` | 刚体驱动的稠密 Gaussian 草稿 | 观察草稿本身的物理和语义表现，每个提示只计一次 |
| `static` | Ref2VA，参考视频重复草稿首帧 | 保留参考分区、构图与对象外观 |
| `guided` | Ref2VA，参考视频为动态草稿 | 完整的物理引导方案 |

同一提示下的三路 H3 共享 seed、步数、画幅和目标时长。两路 Ref2VA 还共享同一条 `<Video 1>` 引导前缀。评分一律使用原始 caption。根据 [H3 的参考视频说明](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/diffusion/MiniMax/MiniMax-H3.mdx)，Ref2VA 可能重新生成动作和时序。

优先看 `guided - h3` 的整体差值，再看 `guided - static` 的运动参考增益。前一项包含 H3 权重分区和参考提示的差异。后一项也可能受冻结视频抑制动作的影响，不能单独证明物理仿真优于其他运动参考。可用 `--no-static` 省掉控制组的推理成本。

## 官方自动评分器

使用 [VideoPhy-1 官方仓库](https://github.com/Hritikbansal/videophy#videocon-physics) 的模板与推理脚本、[VideoCon-Physics 权重](https://huggingface.co/videophysics/videocon_physics)。以下是独立环境示例，按 GPU 节点的 CUDA 和 PyTorch 版本调整。需要预装 git、Python 3.10 和 Hugging Face CLI。已有仓库和权重时直接用下方环境变量。

```bash
git clone https://github.com/Hritikbansal/videophy.git third_party/videophy
git -C third_party/videophy checkout 01d366c979e4a82875852adbf427ccc036e7373a
hf download videophysics/videocon_physics \
  --revision 2b908dfc044350a1441efc785235c0dc110f14e1 \
  --local-dir models/videocon_physics

python3.10 -m venv .venv-videophy
.venv-videophy/bin/python -m pip install torch torchvision
.venv-videophy/bin/python -m pip install 'numpy<2' 'pandas<3' transformers==4.28.1 \
  peft==0.4.0 accelerate==0.25.0 huggingface-hub==0.25.2 'protobuf<4' \
  sentencepiece==0.1.99 einops icecream h5py pillow decord==0.6.0 tqdm
```

```bash
export VIDEOPHY_REPO="$PWD/third_party/videophy"
export VIDEOPHY_CKPT="$PWD/models/videocon_physics"
export VIDEOPHY_PYTHON="$PWD/.venv-videophy/bin/python"
bash scripts/run_videophy_8gpu.sh score
```

评分器输出连续值。按照[作者的计分说明](https://github.com/Hritikbansal/videophy/issues/5)，不做二值化。先在同一提示内平均多个 seed，再跨提示等权平均，将均值乘 100。PC 衡量物理常识，SA 衡量语义一致性，Avg 为两者均值。分数属于模型自动评估，不能解读为真实物理定律的通过率。

结果默认写到 `outputs/videophy_rigid8/`。每个 `vpNNN/` 子目录包含场景、轨迹、接触记录、参考视频和生成结果。根目录中的 `scores.csv` 是逐视频原始分，`summary.json` 给出各组均分、配对差值、PC 胜平次数和按提示词重采样 5000 次的 95% 区间。单提示不报区间。8 个提示的区间仅供探索，增加 seed 无法替代增加独立提示。

## 扩展到更多提示

```bash
# 多个 H3 随机种子，共用同一份物理草稿
bash scripts/run_videophy_8gpu.sh all --seeds 42 43 44 --out outputs/vp_three_seeds

# 已有场景文件，命名如 vp011.json，编号沿用完整去重列表
bash scripts/run_videophy_8gpu.sh all --subset solid --scene-dir data/scenes --out outputs/vp_solid

# 也可以在 CPU 准备阶段请求一个单独部署的场景规划服务
bash scripts/run_videophy_8gpu.sh all --subset solid --planner-model YOUR_VLM \
  --planner-url http://127.0.0.1:8000/v1 --out outputs/vp_planned
```

`--subset test` 可枚举 344 条完整提示。非 `rigid8` 集合需要提供规划模型或场景目录。现有仿真仅支持球和盒子组成的刚体，无法准确表示流体、布料、破碎和复杂的人体交互。遇到失败会中断，避免混入替代场景或丢弃失败的对照样本。建议先在相同 8 条上比较手工规划与模型规划，再决定是否扩展。
