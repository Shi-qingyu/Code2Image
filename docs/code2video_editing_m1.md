# 视频编辑 M1 使用说明

如果目标是从源片生成物理编辑草稿，配置本页的环境变量后请继续看 [M2–M5 运行指南](code2video_editing_m2_m5.md)。

入口为 `python -m code2image.video_edit run`。它从 PhyCoVE 源片生成观测、每条指令的候选对象、逐帧掩码、跟踪视频和一份共享的物理场景计划。范围对应 [实施计划第 5 节](../code2video_editing.md)。场景计划描述建模假设，后续还需要物体重建、物理重放和编辑仿真。

## 启动指令

### 1. 进入仓库并检查缓存

在 Bash 中运行。默认仿真样例为玩具球加速和第 49 帧删除足球。`--dry-run` 只检查计划、缓存和缺失依赖，不加载模型或发送请求。

```bash
cd /mnt/geminihzceph/qingyushi/projects/code2video/Code2Image
.venv/bin/python -m code2image.video_edit run --dry-run
```

### 2. 配置环境变量

只跑到 `track` 可以跳过 GPT 配置。运行 `scene` 时，在同一终端中设置部署提供的模型 ID 和密钥。以下命令在变量缺失时交互读取，密钥输入不会回显。

```bash
if [[ -z "${CODEX_API:-}" && -z "${OPENAI_API_KEY:-}" ]]; then
  read -rsp '请输入 GPT API 密钥 ' CODEX_API
  echo
  export CODEX_API
fi
if [[ -z "${GPT_MODEL:-}" ]]; then
  read -rp '请输入部署的 GPT 模型 ID ' GPT_MODEL
  export GPT_MODEL
fi

# 使用自定义网关时，取消下一行注释并填入实际地址
# export OPENAI_BASE_URL="https://gateway.example.com/v1"
```

| 环境变量 | 使用条件 | 默认值或用途 |
| --- | --- | --- |
| `CODEX_API` / `OPENAI_API_KEY` | 请求 GPT 时二选一 | 优先使用 `CODEX_API`，本地模型进程不继承密钥 |
| `GPT_MODEL` | 请求 GPT 时提供 | 可直接用 `--gpt-model` 指定部署 ID，推理强度单独传 `--gpt-effort medium` |
| `OPENAI_BASE_URL` | 自定义网关 | 默认 `https://api.openai.com/v1`，可用 `--gpt-base-url` 覆盖 |
| `CUDA_VISIBLE_DEVICES` | 可选 | 默认选第一张可见 GPU，未设置时选 0 |
| `VLM_MODEL` / `VLM_PYTHON` | 可选 | `../../reward_model/VideoReward/checkpoints/Qwen/Qwen3.8-27B` 和 `.venv-qwen-image/bin/python` |
| `SAM3_MODEL` / `SAM3_PYTHON` | 可选 | `/mnt/geminihzceph/public/model/SegModel/sam3` 和 `.venv-sam3-gpu/bin/python` |

默认使用 Responses API。若网关只支持 Chat Completions，在下方调用 GPT 的命令末尾加上 `--gpt-api chat`。

### 3. 选择启动方式

**已有跟踪结果时，直接续跑场景规划。** 如果上游缓存缺失或过期，这条命令会停止并提示缺失阶段。此时使用下面的完整命令。

```bash
.venv/bin/python -m code2image.video_edit run \
  --start-at scene --stop-after scene --resume \
  --gpt-model "$GPT_MODEL" --gpt-effort medium
```

**首次运行或需要补齐缓存时，执行完整 M1。** 两条指令共享源片观测、跟踪和场景计划。示例依次使用 GPU 0 运行 Qwen 和 SAM 3。按实际分配的卡号修改两个设备参数，Qwen 多卡可用 `--qwen-devices 0,1`。续跑时保持设备参数一致。

```bash
.venv/bin/python -m code2image.video_edit run \
  --data data/PhyCoVE --out outputs/code2video_editing/pilot \
  --mode predicted --split simulation \
  --case ball_box_rebound/edit_fast_initial_velocity \
  --case ball_box_rebound/edit_remove_football_at_2s \
  --qwen-devices 0 --sam3-devices 0 \
  --gpt-model "$GPT_MODEL" --gpt-effort medium \
  --resume --stop-after scene
```

成功后查看 `outputs/code2video_editing/pilot/predicted/simulation/sources/ball_box_rebound/scene_plan.json`。

**只运行视觉跟踪，无需 GPT 密钥。**

```bash
# 默认仿真样例
.venv/bin/python -m code2image.video_edit run --stop-after track

# 实拍晚入画样例
.venv/bin/python -m code2image.video_edit run --split real \
  --case cup_two_bottle_collision/edit_remove_right_bottle \
  --qwen-devices 1 --sam3-devices 1 --stop-after track
```

## 阶段说明

- `prepare` 验证视频的实际 PTS、画幅和帧数，输出原始分辨率 PNG。帧索引 `i` 从 0 开始，时间为 `i/24` 秒，指令第 49 帧对应 `i=48`。不合格输入直接报错。
- `observe` 在 `.venv-qwen-image` 内加载本地 Qwen3.8-27B。按均匀采样、帧差与边缘运动挑选源帧，以原帧率复查候选区间。入画区域变化明显时额外在分离后的单帧独立检测，结合边缘颜色和外观关联。Qwen 的框为每轴 0–1000 的 xyxy。单独的指令请求只定位候选、保留原文和歧义。
- `track` 在 `.venv-sam3-gpu` 中加载 SAM 3，通过框提示、位置预测、掩码重叠、颜色和前景变化双向关联。首帧差分和边缘入画判断面向固定机位，强反光、长遮挡和剧烈运动模糊可能造成漏检或串 ID。跟踪置信度是启发式分数。可见性与物理存在性分开，未观测时 `present=null`，不填造位姿。
- `scene` 在主进程通过独立的 `gpt.Client` 请求源片规划。仅发送匿名拼图、视觉观测及像素轨迹。检查 ID 集合、支撑图、接触引用、角色、形状、证据帧及置信度。格式修复和补看源帧各有独立预算，默认 `--repairs 1 --reviews 2`。服务不可用时该阶段失败。没有自动替代模型。
- 若 Qwen 漏掉独立物体，GPT 可在同一次规划的 `additions` 中提供新 ID、已展示的源帧、归一化定位框和外观、运动描述，并在 `objects` 中定义其物理角色。清单更新后会重算指令匹配和跟踪，日志记录 `objects_added`。这一过程只根据源片补录，不读取编辑指令或目标视频来决定源物体。补录不消耗回放复核轮次。
- 观测明确提到容器内有液体或沙粒时，规划器需单独登记内容物并用 `fill` 关联容器，或在 `unresolved_contents` 中说明为何无法确定初始填充状态。仅在 `open_questions` 里指出缺少内容物 ID 不能通过这项校验。

权重和独立解释器可用 `--qwen-model`、`--sam3-model`、`--qwen-python`、`--sam3-python` 指定。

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
