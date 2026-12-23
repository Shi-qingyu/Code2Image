# 视频编辑 M1 使用说明

入口为 `python -m code2image.video_edit run`。它从 PhyCoVE 源片生成观测、每条指令的候选对象、逐帧掩码、跟踪视频和一份共享的物理场景计划。范围对应 [实施计划第 5 节](../code2video_editing.md)。场景计划描述建模假设，后续还需要物体重建、物理重放和编辑仿真。

## 运行

在仓库根目录运行。默认使用 `data/PhyCoVE` 和 `outputs/code2video_editing/pilot`。仿真默认选择 `ball_box_rebound/edit_fast_initial_velocity` 和 `ball_box_rebound/edit_remove_football_at_2s`。可重复指定 `--case 场景/编辑`。

```bash
# 只读检查清单、缓存和缺失依赖
.venv/bin/python -m code2image.video_edit run --dry-run

# 两条指令共享观测和跟踪，不调用 GPT
.venv/bin/python -m code2image.video_edit run --stop-after track

# 在已配置 CODEX_API 和 GPT_MODEL 的 shell 中续跑
.venv/bin/python -m code2image.video_edit run --resume \
  --gpt-model "$GPT_MODEL" --gpt-effort medium --stop-after scene

# 实拍晚入画样例
.venv/bin/python -m code2image.video_edit run --split real \
  --case cup_two_bottle_collision/edit_remove_right_bottle \
  --qwen-devices 1 --sam3-devices 1 --stop-after track
```

- `prepare` 验证视频的实际 PTS、画幅和帧数，输出原始分辨率 PNG。帧索引 `i` 从 0 开始，时间为 `i/24` 秒，指令第 49 帧对应 `i=48`。不合格输入直接报错。
- `observe` 在 `.venv-qwen-image` 内加载本地 Qwen3.8-27B。按均匀采样、帧差与边缘运动挑选源帧，以原帧率复查候选区间。入画区域变化明显时额外在分离后的单帧独立检测，结合边缘颜色和外观关联。Qwen 的框为每轴 0–1000 的 xyxy。单独的指令请求只定位候选、保留原文和歧义。
- `track` 在 `.venv-sam3-gpu` 中加载 SAM 3，通过框提示、位置预测、掩码重叠、颜色和前景变化双向关联。首帧差分和边缘入画判断面向固定机位，强反光、长遮挡和剧烈运动模糊可能造成漏检或串 ID。跟踪置信度是启发式分数。可见性与物理存在性分开，未观测时 `present=null`，不填造位姿。
- `scene` 在主进程通过独立的 `gpt.Client` 请求源片规划。仅发送匿名拼图、视觉观测及像素轨迹。检查 ID 集合、支撑图、接触引用、角色、形状、证据帧及置信度。格式修复和补看源帧各有独立预算，默认 `--repairs 1 --reviews 2`。服务不可用时该阶段失败。没有自动替代模型。

默认两种视觉模型依次使用首张可见 GPU，适用于单卡能容纳 Qwen 权重和上下文的环境。可传 `--qwen-devices 0,1` 分配多卡，SAM 3 使用 `--sam3-devices 0`。权重和独立解释器可用 `--qwen-model`、`--sam3-model`、`--qwen-python`、`--sam3-python` 指定。GPT 使用部署提供的真实模型 ID，凭证优先从 `CODEX_API` 读取，也兼容 `OPENAI_API_KEY`。可用 `OPENAI_BASE_URL` 或 `--gpt-base-url` 指定兼容网关，默认使用 Responses API，Chat Completions 网关可传 `--gpt-api chat`。本地 worker 不继承 GPT 密钥。

## 查看与复跑

在 `<out>/predicted/<split>/` 中查看以下产物。

| 路径 | 内容 |
| --- | --- |
| `sources/<scene>/frames.json`、`frames/` | 原始 PTS、时基、采样位置和解码帧 |
| `sources/<scene>/inventory.json` | Qwen 对可见物体的描述和候选框，运动描述需要对照轨迹核实 |
| `cases/<scene>/<case_id>/intent.json` | 原始指令、候选 ID、提及原文、时间原文及歧义 |
| `sources/<scene>/tracks.json`、`masks/<id>/<i>.png`、`tracks.mp4` | 跟踪记录、五位零基编号的原尺寸掩码、带帧号及轨迹的检查视频 |
| `sources/<scene>/attempts/scene/<轮次>/` | 实际提交给规划器的证据、请求摘要、响应或错误 |
| `sources/<scene>/scene_plan.json` | 正式 GPT 请求成功且校验通过后发布的场景计划 |
| `manifest.jsonl`、各目录下的 `.stages/` | 阶段日志、依赖签名和按文件校验的 SHA-256 清单 |

默认复用依赖匹配且产物完整的阶段。改变一条指令只会更新其意图。修改模型、代码或输入，以及丢失掩码，都会触发相应检查。使用 `--start-at scene` 可要求已有上游产物全部有效，使用 `--no-resume` 可重算指定范围。若同目录存在不同版本的结果，以本次清单状态为准。独立辅助评审结果单列于 `<out>/assisted/`，不会命中正式缓存。

## 测试

```bash
.venv/bin/python -m pytest -q -m 'not gpu' tests/test_phycove_video_edit_*.py \
  tests/test_phycove_media.py tests/test_phycove_pe.py tests/test_phycove_render.py
SAM3_TEST_GPU=0 .venv/bin/python -m pytest -q -m gpu tests/test_phycove_video_edit_tracking.py
PATH="$PWD/.codingdino-web/node/bin:$PATH" .venv/bin/python -m pytest -q -m 'not gpu' tests
```
