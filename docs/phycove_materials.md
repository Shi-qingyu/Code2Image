# PhyCoVE 物理材质与约束

**优先补薄壳、挂点和关节约束。** 在 192 条涉及弹性体的仿真编辑中，99 条来自布料、条带、网或膜场景，35 条来自螺旋弹簧场景。即使杨氏模量正确，缺少弯曲、固定端或导轨也会改变运动。

## 官方标注

每格为**源场景数 / 编辑数**。每条编辑沿用源场景的交互类别，删除物体后也按原类别统计。

| 交互类别 | 仿真 | 实拍 | 合计 |
|---|---:|---:|---:|
| 刚体与刚体 | 40 / 236 | 10 / 13 | 50 / 249 |
| 刚体与弹性体 | 28 / 160 | 4 / 4 | 32 / 164 |
| 刚体与流体 | 16 / 80 | 4 / 5 | 20 / 85 |
| 弹性体与弹性体 | 2 / 11 | 2 / 3 | 4 / 14 |
| 弹性体与流体 | 4 / 21 | 0 / 0 | 4 / 21 |
| **合计** | **90 / 508** | **20 / 25** | **110 / 533** |

共 334 条修改、178 条删除、21 条新增。仿真源片的 264 条对象记录（含缺席对象）中仅 4 条填写了 `material`，例如棉针织布和镀镍钥匙。应结合 `kind`、物体形状与接触方式选择物理模型。19 个仿真场景含液体，另一个归入流体的场景 `wind_flag` 使用规定风场。

## 模型缺口与建议顺序

当前 `primitive` 和 `compound` 支持刚体及 MPM 弹性体、弹塑性体、沙和液体，可编辑物性参数。组合体可用多个部件构造同一材质的体积，空心容器与初始填充物分开建模。

| 优先级 | 需要补充的能力 | 依据与代表场景 |
|---|---|---|
| 1 | 薄壳弯曲、拉伸、自接触、挂点与接触摩擦 | 布料 26 条、条带和薄壳 52 条、网 12 条、受水压的膜 4 条、风中旗帜 5 条。围巾要能滑落，球网要保持边界张力。 |
| 1 | 弹簧、绳长限制、铰链和导轨 | 螺旋弹簧 35 条。另有 34 条刚体编辑涉及门、摆和牛顿摆。`metal_pendulum_horizontal_spring` 将钢丝杨氏模量换算为轴向刚度，需区分 Pa 和 N/m。 |
| 2 | 持续入流、外场和液固耦合 | 24 条直接改流量或入流速度，含 1 条实拍。`faucet_sink` 需要持续供水，`wind_flag` 需要风力，`metro_security_bag_curtain` 需要传送带驱动。 |
| 2 | 体积黏弹性和阻尼 | `silicone_block_chain` 修改泡沫剪切和体积黏度。16 条黏度编辑中，另有 14 条液体运动黏度、1 条液体动力黏度。 |

**人工归类**仅覆盖 34 个含弹性体的仿真场景，按[各场景说明](../../PhyCoVE/scripts/scene_registry.json)中的主要弹性机制每场归一类。除上述 99 和 35 条外，还有软体体积 41 条、两端固定的吊床 5 条、橡皮鸭与水耦合 12 条。表中的入流和黏度按编辑属性另计，可与场景分组重叠。

## 旧版 Bottom53 对照

[旧版 Direct](../outputs/code2video_editing/bottom53_direct/scores/summary.json) 有 30/53 条成片。对同一批有初态的 23 个场景，按物体 ID 对齐 `scene_plan.json` 和 `initial/program.json`，19 个计划为弹性体的物体中，9 个保留弹性、6 个转为固定刚体、4 个转为可动刚体。吊床和沙发坐垫被固定，直接影响形变。该批按原 H3 低分筛选，尚不能用于判断新材质实现的收益。

**核对口径**见[逐场景 CSV](../outputs/code2video_editing/direct_diagnostics/phycove_materials.csv)。编辑数取自[仿真清单](../data/PhyCoVE/benchmark_manifest.json)和[实拍清单](../data/PhyCoVE/real/benchmark_manifest.json)。`set_properties` 只统计 SET。`source_physics_kinds` 读取源片 `ground_truth_transforms.json` 的 `objects`，排除明确标为 `present=false` 的对象，缺少类别记为 `unknown`。实拍未标定物性。

**其他基准单列。** [NRVBench 主集](../data/NRVBench/NR_Benchmark_data_v1/metadata.csv) 按 `material_type` 前缀统计，布料和丝状物各 30 条。[PhyEditBench](../data/PhyEditBench/bench) 还有脆裂 20 例和相变 22 例，未合入上述统计。
