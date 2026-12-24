# PhyCoVE 双视频渲染实验

当编辑后的运动已知时，MiniMax-H3 能否保留源视频外观，同时遵循草稿里的碰撞、轨迹和物体出现时刻？这个实验先隔离渲染环节。它使用 [PhyCoVE](https://github.com/Hammour-steak/PhyCoVE) 的编辑后物理状态，属于 **Oracle 条件实验**。请和只给源视频与编辑指令的官方任务分开报告。

## 先看一条

在仓库根目录运行。默认数据目录为 `outputs/PhyCoVE`，结果写入 `outputs/phycove_render`，已有单源 H3 结果只读。

```bash
.venv/bin/python -m code2image.bench.phycove_render prepare \
    --case ball_box_rebound/edit_remove_football_at_2s
```

打开 `outputs/phycove_render/cases/ball_box_rebound/edit_remove_football_at_2s/preview.mp4`。检查第 48 和 49 帧。足球应在第 49 帧（2 秒）消失，红色玩具球应继续运动。各列依次为原视频、运动草稿、已有的 H3 单源结果（若有）、目标视频。预览不含新模型结果，带标题的拼接视频始终只用于检查。

## 运行

```bash
# CPU 准备六个样例及预览
.venv/bin/python -m code2image.bench.phycove_render prepare

# GPU 第一次先跑一条双视频编辑
bash scripts/run_phycove_render_8gpu.sh --case ball_box_rebound/edit_remove_football_at_2s

# 使用已有 M5 草稿，在 H3 生成后只拼接 Source、Target 和 Output 三栏
bash scripts/run_phycove_render_8gpu.sh --data data/PhyCoVE \
  --draft-root outputs/code2video_editing/pilot/predicted/simulation/drafts \
  --out outputs/phycove_external --arms dual --triptych \
  --case ball_box_rebound/edit_fast_initial_velocity \
  --case ball_box_rebound/edit_remove_football_at_2s

# 六条样例，每条各跑三组。已有且请求匹配的结果会复用
bash scripts/run_phycove_render_8gpu.sh --arms source draft_text dual

# CPU 准备 40 个刚体场景、236 条编辑，跳过预览
.venv/bin/python -m code2image.bench.phycove_render prepare --suite rigid --no-preview

# GPU 扩展到刚体子集，默认只跑 dual
bash scripts/run_phycove_render_8gpu.sh --suite rigid
```

默认六例覆盖降低恢复系数、定时删除足球、添加中间球、定时改变反弹、加快木球碰撞和移除第三块多米诺骨牌。可以重复指定 `--case 场景/编辑` 或用 `--limit N`。采用定量英文指令、4 秒、24 fps、种子 42、50 步、短边 768、16:9。用 `--seed` 改变种子可复用 PE。更换输入、模型或推理设置时建议单独指定 `--out`。

主程序使用 `.venv` 中的依赖。默认 PE 由 `.venv-qwen-image/bin/python` 加载 `../../reward_model/VideoReward/checkpoints/Qwen/Qwen3.8-27B`，可用 `--pe-python`、`--pe-model`、`--pe-devices 0,1` 指定。只加载一次，处理完待生成的提示词后退出，默认释放前两张可见卡供 H3 使用。

H3 沿用仓库的 SGLang Diffusion 环境，默认使用八卡、TP=2。节点需要可用的 CUDA、ffmpeg 和 ffprobe，可运行 `bash scripts/setup_sglang_gpu.sh --check` 检查。用 `--model` 指定 MiniMax-H3 根目录。如果 H3 服务已启动，传 `--ref2va-url http://127.0.0.1:30010`，保证服务能读取两路视频绝对路径，PE 使用空闲的 GPU。也可分节点执行 `.venv/bin/python -m code2image.bench.phycove_render` 的 `enhance`、`generate`、`compare` 三个阶段，共享输出目录并保持样本、PE 选项和实验组一致。请求超时后先核查服务端任务，客户端不会自动重发。

## 实验组

| 组别 | Qwen3.8-27B 看什么 | H3 收到的视频 |
| --- | --- | --- |
| `source` | 源视频抽帧和指令 | 源视频 |
| `draft_text` | 源视频与草稿的配对帧和指令 | 源视频 |
| `dual`（默认） | 与 `draft_text` 共用同一份 PE 输出 | 源视频和编辑后草稿 |

比较 `source` 和 `draft_text`，看运动信息通过文本能传递多少。比较 `draft_text` 和 `dual`，看额外的视频参考及对应角色说明的增益。后两组的场景和运动描述完全相同，H3 参考标签和参考说明随输入数量调整。已有的 `outputs/h3_phycove/simulation` 成片使用另一套固定提示词，适合直观对照。正式比较时固定样本、种子和采样设置，用相同 PE 流程的 `source` 组作为基线。

[Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) 默认每路均匀抽 12 帧（含首尾），每一对帧都有角色、帧号和时间。用 `--pe-samples` 调整。程序把 Qwen 的场景和运动描述、原始定量指令与固定角色说明组合成 [H3 Ref2VA 提示词](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md)。在双视频组中，`<Video 1>` 提供相机、身份、材质和背景，`<Video 2>` 决定编辑后的运动、接触及可见性。[MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) 接收两段完整 MP4。当前实现采用参考视频条件，未对草稿 latent 加噪或修改采样器。

## 草稿与评估

- 内置渲染器读取 `ground_truth_transforms.json`，按相机和每帧的 `matrix_world`、`present` 投影并处理遮挡。输出为 640×360 的静音草稿。球体表面加了旋转标记。球体和有向盒只是物体几何的近似。复杂网格、绳子、车轮等会有形状误差，未提供尺寸的静态树干会省略。目标 RGB 只用于生成后的对照和评估。
- 已有其他渲染器的草稿时传 `--draft-root DIR --out outputs/phycove_external`，按 `DIR/<scene>/<case_id>.mp4` 放置 16:9、24 fps、96 帧的草稿。用 `--case` 可测试非刚体仿真样本。自备草稿需确保与源片相机、时间轴一致且不含目标 RGB。程序会拦截已知目标和源视频的相同文件，无法识别从目标视频转码得到的内容。
- 完整套件会在输出根目录保存 `pilot.jsonl` 或 `rigid.jsonl`。每例 `cases/<scene>/<case_id>/` 保存 `inputs.json`、内置 `draft.mp4`、`pe_dual.json` 或 `pe_source.json`、各组对照视频。输入记录包含哈希、时长和几何近似，PE 记录保存使用的零基帧索引。
- H3 原始成片与请求写到 `predictions/PhyCoVE/quantitative_en/<model>/videos/<scene>/<case_id>.mp4` 和同名 `.request.json`。仅对照视频使用前 96 帧，额外尾帧不压缩进 4 秒。按[官方评估流程](https://github.com/Hammour-steak/PhyCoVE/tree/main/eval)另算 CF、Mask IoU 和外观指标。试跑时优先检查事件是否发生、发生帧偏差、接触后轨迹，以及相机和未编辑区域是否稳定。删除导致的静止也是有效结果。
