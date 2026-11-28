# A → B 实验协议与解释边界

本轮日期：2026-11-07。目标是保留已提交的 0.73796，固定 Tam 肌束模型，先修改几何测量，再替换腱膜模型。新文件由用户自行提交。

## 固定不变

- 309 张 Kaggle 测试图片及 image_id。
- Tam epoch 22 权重，512 输入、0.25 阈值；直接复用已验证的原分辨率输出掩膜。没有继续训练、调整阈值或修改网络。
- 原有本地肌束备用模型、原始提交最后兜底值。
- `baseline_0.73796/calibration_final.json` 的每图 mm/pixel，保留自动刻度识别和原有校准假设。
- PA 5–45°、FL 30–200 mm、MT 10–50 mm 的原有公开范围及 FL ≥ MT 检查。
- 腱膜训练划分：245 train / 71 validation；不把图像/掩膜尺寸不匹配的样本硬拉伸加入。

## A：只修改测量算法

原先腱膜配对主要看两条线长度及重叠宽度，长而错误的边界可能胜出。新方案结合：水平共同覆盖、夹层内肌束支持、方向一致性、是否跨越中间另一条连续腱膜，以及固定生理厚度范围的弱约束。不能把这个启发式分数当作真实概率或专家判断。

每条候选腱膜沿 x 方向取 41 个位置，从预测掩膜中寻找朝肌肉内部的边缘，以 Welsch 稳健直线拟合减少少量离群像素的影响。PA、FL 和 MT 都使用这些内边缘。保留直线近似，没有声称实现曲线肌束重建、完整设备分割或自动识别具体肌肉类别。

肌束先选主方向，再从左/中/右区域选择较长、可用的代表线计算平均值。PA 相对深层腱膜；FL 为直线与上下腱膜的交点距离；MT 为三处竖直列距离的平均值。公式均在原图坐标中计算，最后乘冻结的 mm/pixel。

若 Tam 几何失败，尝试固定本地肌束备用掩膜；仍缺失某项时，回退到该图片原始 0.73796 提交中的该项数值。逐图 CSV 明确记录回退，不能把完整 309 行误认为每张图都成功识别了正确解剖结构。

A 的启发式常数在首次查看公开测量误差之前写定；本轮不根据榜单或单张测试图手工修改。合成图检查验证已知角度、长度、厚度、伪浅层带及空掩膜处理。

## B：替换腱膜模型，再接同一 A 测量算法

- SMP U-Net，ResNet34 编码器；torchvision 官方 ImageNet1K V1 预训练权重。灰度卷积的初始权重由 RGB 三通道求和。
- 输入由 256 改成 384 正方形；预测概率映射回原图再阈值化。只在原图坐标测量，避免拉伸图上的角度失真。
- 灰度 1/99 百分位截断、uint8、PIL 双线性缩放，归一化后 `(x - 0.449) / 0.226`。这是灰度适配方案，不是逐 RGB 通道的完全等价预处理。
- 40 epoch，batch 8，seed 2026；AdamW，encoder LR 3e-5、decoder LR 3e-4、weight decay 1e-4，余弦学习率；BCE + soft Dice，水平翻转概率 0.5。
- 固定阈值 0.5，按 71 张 validation 的 384 网格平均 Dice 选择 checkpoint。未用公开专家测量值选择 epoch，也未用 Kaggle 分数调参。
- B 同时改变了预训练、网络、输入分辨率和优化器。因此这是“改进训练方案整体”的比较，不能把全部差异归因于 ResNet34 或预训练单独一项。

## 三层验证，不能混为一个分数

1. **71 张分割验证图**：回到原图尺寸计算 Dice、IoU、对称轮廓平均距离和 HD95。这个验证集参与 checkpoint 选择；不是独立测试集。轮廓误差是像素单位，与人工 PA/FL/MT 不同。
2. **OSF 35 张公开人工测量图**：采用 R1–R7 的均值，排除 SMA、DLTrack 自动模型列。标尺用表格提供的 pixel/cm，换算为 `10 / pixel_per_cm` mm/pixel。它隔离测量链误差，**没有验证 Kaggle 自动标尺模块**。该数据的人工流程与比赛最新流程并非完全相同，存在肌束弯曲/分段线与直线外推差别。
3. **309 张正式测试图**：检查格式、有限值、单位、回退及变化量；没有隐藏真值，无法本地算出新的 Kaggle 分数。

公开数据与训练/验证图片有重叠。提供 exact hash、感知近邻、局部特征配准审计。配准排除重复后仍缺少受试者 ID，不能宣称严格独立；“没有匹配到”不等于确定无泄漏。

基准表同时报告预测覆盖率、同一有效图片交集上的误差，以及剔除已发现重叠后的敏感性分析。不用真值填补失败图片，不用减少样本数量来隐瞒失败。公开 MAE 不是官方综合评分；角度、mm 不能随意相加或用来推算新的排行榜分数。

## 来源

- 比赛：https://www.kaggle.com/competitions/umud-challenge-muscle-architecture-in-ultrasound-data
- MT 澄清：https://www.kaggle.com/competitions/umud-challenge-muscle-architecture-in-ultrasound-data/discussion/753815
- 原图坐标讨论：https://www.kaggle.com/competitions/umud-challenge-muscle-architecture-in-ultrasound-data/discussion/755167
- 公开 benchmark：https://osf.io/xbawc/；数据文件 https://osf.io/download/hb5xj/ 。OSF 元数据授权 CC BY 4.0；附原始 Readme 和授权元数据。该文件 Readme 提到六位专家，实际工作表有 R1–R7 七组；本轮以实际七组数值为准。
- SMP：https://github.com/qubvel-org/segmentation_models.pytorch
- torchvision ResNet34：https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet34.html
- 预训练文件：https://download.pytorch.org/models/resnet34-b627a593.pth

任何报告中的“提高”应指出在哪个样本、哪个指标、什么验证层面提高；不得称新文件已经击败 0.73796，直到用户提交并取得实际分数。
