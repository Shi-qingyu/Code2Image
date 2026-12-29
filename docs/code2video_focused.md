# 局部仿真与 H3 推理

从仓库根目录运行 [scripts/run_code2video_focused.sh](../scripts/run_code2video_focused.sh)。它选择 `--workflow focused`。原来的 Direct 和 Fitted 路径保持原有参数默认值。

## 固定 53 例批量推理与评分

[批量脚本](../scripts/run_phycove_bottom53_focused.sh) 使用[同一份清单](../examples/phycove_bottom53.csv)，覆盖 48 条仿真编辑和 5 条实拍编辑。默认从源片开始，保留卡车和鱼缸两套校准，精修采用精确的 `t=0.8`。本轮不依赖 Direct 已成功的案例。请在 GPU 节点配置 `CODEX_API` 或 `OPENAI_API_KEY`。生成会调用 GPT，可能产生费用。默认使用 `CUDA_VISIBLE_DEVICES` 指定的卡，未设置时使用 0–7 号卡，也可传 `--devices 0,1`。

```bash
# 核对清单、路径和推理计划，不调用模型
bash scripts/run_phycove_bottom53_focused.sh --dry-run
# 完整运行，重复执行可复用本实验中校验通过的缓存
bash scripts/run_phycove_bottom53_focused.sh
# 可选，只生成草稿
bash scripts/run_phycove_bottom53_focused.sh --stop-after render
# 可选，只对上次完整运行登记的成片重新评分
bash scripts/run_phycove_bottom53_focused.sh --score-only
```

默认输出在 `outputs/code2video_editing/bottom53_focused_full/`。每次生成后，`generation.csv` 逐条列出本次阶段状态及报错，`generation_summary.json` 汇总覆盖率。共享场景的失败会计入所有受影响的编辑，缺少结束记录的任务标为 `incomplete`。完整运行结束后，查看 `scores/comparison.csv` 和 `scores/paired_summary.json` 对照 H3 基线。评分只使用本轮完成或命中缓存的成片，失败时返回非零退出码。有关指标定义见[评分说明](phycove_score.md)。

单独评估通用流程时，可追加 `--no-calibrated-presets --out outputs/code2video_editing/bottom53_focused_generic`。

## 批量推理和模型复用

默认的 `--worker-mode auto` 会在多源 Focused 批次中启用模型常驻。53 例脚本把 28 个仿真场景和 4 个实拍场景交给同一个调度器，缓存、生成日志和评分索引仍按 split 隔离。每个源场景的多个编辑共用一次重建。默认全局加噪模式会在所有草稿任务结束后关闭常驻进程、释放显存，再为需精修的草稿启动一次 H3 服务。评分使用独立的模型进程。

| 8 卡批量脚本默认分配 | 工作 |
|---|---|
| GPU 0、1 | 一份 Qwen，跨场景复用 |
| GPU 2 | 一份 SAM 3，每个视频单独创建特征缓存 |
| GPU 3、4 | 每卡一份 SAM 3D，由空闲实例接收下一场景 |
| GPU 5、6、7 | 按卡分配物理仿真和合成，CPU 刚体仍用 CPU |

卡号按 `--devices` 的顺序分配。可以显式指定 `--qwen-devices`、`--sam3-devices`、`--sam3d-device` 和 `--genesis-device`。常驻模式下，GPU 合成与物理仿真共用分配到的渲染卡。多阶段共用同一张卡时，调度器按阶段集中运行，先释放旧模型再交给下一阶段。补充观察、进程异常退出和显存互斥都可能引起额外加载。单场景默认沿用独立进程。

```bash
# 使用 8 张卡，最多 6 个场景同时推进，复用默认目录里校验通过的阶段
bash scripts/run_phycove_bottom53_focused.sh --devices 0,1,2,3,4,5,6,7

# 可调整同时推进的场景数，限制内存、临时文件和并发 GPT 请求
bash scripts/run_phycove_bottom53_focused.sh --worker-mode resident --scene-workers 3

# 需要逐场景排查时关闭常驻，改用独立进程
bash scripts/run_phycove_bottom53_focused.sh --worker-mode isolated
```

`--scene-workers 0` 表示自动选择，最多 6 个场景。启动时的 `[batch]` 行列出设备分配及等待前一阶段完成的位置。`[resident] started` 记录新进程的 PID 和设备。结束时的 `starts`、`completed` 分别统计进程启动次数和成功的模型任务数，包含额外跟踪和补充观察。SAM 3D 针对每个物体输出的采样信息属于同一实例中的多次推理。

GPT 补充物体后，优先保留已有轨迹，仅为新增 ID 运行 SAM 3。存在晚入场、旧记录不完整或新旧掩码竞争时，改为联合跟踪。GPT 请求重新检查画面时也会更新完整跟踪。每个场景只在本地临时目录保留当前感知阶段的匿名帧和掩码，阶段结束后清除。修改模型、种子、输入或算法可能使相关缓存失效。

升级时先等旧进程结束或在任务平台停止旧进程，再对同一个输出目录运行脚本。请避免两个调度器同时写入一个实验目录。共享盘配额不足会导致结果无法发布，应为持久化资产和视频预留空间。

## 用已生成的草稿运行 H3

以下三条草稿已完成 CPU 推理。GPU 节点挂载同一工作目录后可直接从精修开始。此命令无需 GPT 密钥、SAM 3D 或物理仿真环境。默认使用可见 CUDA 设备，TP 为 2，可通过 `--devices` 和 `--tp` 调整。

```bash
bash scripts/run_code2video_focused.sh --start-at refine \
  --out outputs/code2video_editing/bottom53_focused \
  --case flatbed_speed_bump/edit_slippery_cargo \
  --case fish_tank_toy/edit_delete_water \
  --case curling_collision/edit_blue_mass_x3
```

使用本地 MiniMax-H3 Ref2VA、`.venv-sglang` 中的 SGLang 1.0.0 和项目的草稿初始化扩展。源片是唯一的外观参考。H3 另行编码草稿，把草稿的目标视频 latent 与固定种子的噪声混合。

```text
z_start = 0.2 * z_draft + 0.8 * noise
```

新路径默认为 `--noise-mode global --noise-strength 0.8 --noise-schedule exact --steps 200`。视频调度的起点 σ 与加噪系数相同，后续沿原生网格下降到 0。H3 的网络内部使用 1−σ 表示时间。当前视频 flow shift 为 12，起点索引为 150，实际去噪 50 次。音频按对应的音频调度截断，最终视频静音。服务器会核验草稿哈希并写出采样回执，驱动程序检查起点与请求一致后才发布成片。

## 复用 Direct 上游

下列命令从既有源帧、掩码、场景、初态和编辑补丁生成草稿。使用 `--request-only` 可以在本地完成草稿与 H3 请求验证，跳过模型服务启动。去掉该选项即可执行精修。用 `--stop-after render` 替代 `--request-only` 则仅生成草稿。

```bash
bash scripts/run_code2video_focused.sh \
  --reuse-direct-run outputs/code2video_editing/bottom53_direct/predicted/simulation \
  --out outputs/code2video_editing/bottom53_focused \
  --case flatbed_speed_bump/edit_slippery_cargo \
  --case fish_tank_toy/edit_delete_water \
  --case curling_collision/edit_blue_mass_x3 \
  --request-only
```

输入目录指向包含 `sources/` 和 `cases/` 的 split 目录。输出使用独立的实验根目录。源视频、指令、已冻结初态、编辑补丁及其回执必须一致。复用原实验的相机和草稿分辨率，依赖场景文件引用的原资产路径。大型帧、掩码和资产目录使用原阶段回执中的内容哈希，请保留对应的原始文件。普通刚体使用 `.venv-genesis` 中的 MuJoCo、NumPy、SciPy、Pillow、OpenCV 和 imageio-ffmpeg，依赖见 [requirements-genesis.txt](../requirements-genesis.txt)。可用 `--genesis-python` 指定环境。流体、需要形变的弹性体、依赖历史状态的定时干预和事件仍需 Genesis 与支持 CUDA 的 gsplat 渲染环境。

## 删除遮挡物与输送带运动

复用已有 Focused 实验中的源帧、分割、物理初态和编辑补丁，可在 CPU 上重跑下面两条安检机草稿。输出目录与原实验分开。命令中没有使用目标视频。

```bash
bash scripts/run_code2video_focused.sh \
  --reuse-direct-run outputs/code2video_editing/bottom53_focused_full/predicted/simulation \
  --out outputs/code2video_editing/bottom53_focused_v2 \
  --case metro_security_bag_curtain/edit_delete_curtain_at_frame_12 \
  --case metro_security_bag_curtain/edit_delete_curtain \
  --request-only
```

- **跟踪修正**。对固定机位下的悬挂遮挡物，检查原位置的外观是否重新出现，以及错归的掩码能否连续追溯到唯一一个清晰的运动物体。证据不足时保留原跟踪。发生重分配时，混合掩码只用于清除残影，固定轮廓只近似帘子关闭时的位置。从头运行时，修正结果保存在 `sources/<scene>/focused_tracks/`，供 SAM 3D 选帧、运动估计和 GPT 使用。复用旧实验时在临时目录修正跟踪，保留原资产和 GPT 输出。
- **支撑检查**。对明确声明支撑关系的物体，从实际 OBJ 三角形检查中心投影下方是否有支撑。如果原高度合理、附近有平坦区域、移动不会增加与邻居的重叠，可以小幅水平修正。跳过空腔、倾斜、堆叠的下层物体及显式编辑的位姿。通过 `plan.json` 中的 `support_checks` 和 `applied_to_edit` 区分初态诊断与编辑实际使用的修正。
- **定时删除**。同一时刻删除物体时，若剩余动态主体均是有固定支撑且观测充分的平移刚体，可用编辑前最多 6 帧拟合位置和速度，从删除时刻重启。缺失观测、姿态不明、混合事件等情况保留原求解时间线。重启时前缀直接取源帧，首个编辑帧对应求解器的初始状态。
- **驱动输送带**。当已修正的跟踪显示唯一载荷穿过挂帘，且场景中有固定带面、下坡和接收台时，尝试从源片轮廓和相机拟合纵向剖面。用源片中行李已经显露、仍在平带上的观测估计速度和初态。这些观测可能晚于删除时刻，适用于离线视频编辑。几何或观测校验不通过时回到通用流程。该分支根据场景和编辑内容选择，不依赖样例名或人工预设。
- **求解与外观**。MuJoCo 从编辑帧开始积分，驱动带面提供切向速度，载荷在纵向、竖直方向和俯仰角上自由运动。滑坡和接收台轨迹由接触求解。源片中无遮挡的抠图随投影位置、尺度和俯仰角合成。机内不可见部分使用近似暗色填充，保留出口边框。此分支将软包简化为刚体，无法模拟布料形变、侧向翻滚或新的可见表面。

安检机的第 12 帧对应索引 11。上述复用实验中，前 11 帧保留源画面，外观取索引 60，带速由索引 44–59 估计。行李能到达接收台，末帧相对目标仍略偏左。目标视频仅用于事后对照。

## 从新视频开始

输入要求固定机位、16:9、24 fps、96 帧。完整推理复用 [Direct 的上游模型环境](code2video_editing_m2_m5.md)，需要可用的 GPT 模型配置与 API 密钥、本地 Qwen、SAM 3、SAM 3D、物理和 H3 环境。每条 `--instruction` 独立生成一个编辑。多个编辑共享源片重建。

```bash
bash scripts/run_code2video_focused.sh \
  --source-video /path/to/source.mp4 \
  --instruction "Double the mass of the blue stone." \
  --out outputs/code2video_editing/my_focused_run
```

源片经观测、跟踪、场景规划和 SAM 3D 关键帧重建后，GPT 根据画面和几何先验估计初态。GPT 再生成结构化编辑补丁，程序校验并编译编辑场景。局部流程将求解和合成合并在 `render` 阶段。可以从 `edit` 或 `render` 续跑，只有精修参数变化时可直接从 `refine` 续跑。

## 合成与诊断

- 从编辑物体、GPT 建议检查的接触对、支撑关系和容器关系选择相关物体。静态支撑只参与碰撞。共享地面的其他物体不会仅因共享地面而被拉入求解。重力编辑覆盖全部动态物体。
- 固定机位下按帧清除待删、替换和重绘物体的掩码。在其他帧找无遮挡像素，永久遮挡的区域用空间插值修补。背景的其余运动保留。弱分割会留下残影，长期遮挡区域可能模糊。
- 普通刚体用球、盒、平面等基本几何体，复杂物体由 SAM 3D 表面点生成简化凸包。有容器空腔时使用独立底面和壁面。物体外观来自带颜色的重建表面点，深度缓冲用于物体间遮挡。对被编辑的摩擦或恢复系数，在编辑前后显式设定接触对的参数。通用刚体求解器会做一次无编辑回放，记录中心投影误差、接触和最大穿入。回放误差用于诊断，超限会提示。原场景依赖 MPM 或事件时会注明跳过刚体回放。
- 卡车和鱼缸有两套源片专用的人工校准，按来源、尺寸和编辑匹配，可用 `--no-calibrated-presets` 关闭。卡车保留真实车身，使用估计车板运动驱动两只箱子。源片中有一只箱子掉落，当前无编辑回放未复现该事件。鱼缸保留边缘高光、估计去水后的背景，玻璃未模拟真实折射。两套校准均从源片及物理参数重新计算草稿。冰壶使用通用流程。

结果位于 `<out>/predicted/<split>/`。单独视频的 split 为 `custom`。

| 文件 | 内容 |
|---|---|
| `drafts/<scene>/<case>.mp4` | 合成草稿 |
| `cases/<scene>/<case>/focused/plan.json` | 选取的物体、物理引擎和校准信息 |
| `cases/<scene>/<case>/focused/metrics.json` | 物理与回放诊断 |
| `cases/<scene>/<case>/focused/transport.json` | 输送带分支的投影位姿和求解诊断，起始帧之前的外推值不参与渲染 |
| `requests/<scene>/<case>/output.request.json` | 离线构建的 H3 请求，仅在 request-only 模式生成 |
| `cases/<scene>/<case>/draft_init.json` | 实际采样的起点和去噪步数 |
| `cases/<scene>/<case>/output.mp4` | H3 成片 |
| `cases/<scene>/<case>/comparison.mp4` | 生成后制作的对比视频 |

离线请求与真实采样使用独立缓存。运行线上精修时会从当前草稿重建请求。评测数据中的目标视频仅用于生成后的对比，不进入物理估计或 H3 的参考条件。
