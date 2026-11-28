# UMUD 本地备用模型与几何计算

本文件夹用于避免模型交付缺失阻塞后续整合。主要交付是 Member 4 对应的**腱膜 U-Net**；由于无法取得 Member 3 原训练权重，也独立训练了一个**肌束 U-Net 备用版本**。

两者均为 Han 授权在本地重新训练的模型，不是其他组员原始模型，不代表其他组员已完成交付。没有修改旧的 `UMUD_Member2_OpenCV` 文件夹或共享 GitHub/Overleaf。

## 先看哪些文件

1. `results/RESULTS_中文.md`：本次实际训练和评估结果，正式运行结束后生成。
2. `results/summary.json`：机器可读的完整汇总，包括样本数、评估范围和局限。
3. `results/aponeurosis_validation_examples.jpg`、`fascicle_validation_examples.jpg`：按验证 Dice 选择的低分、中位数、高分例子，避免只展示好结果。橙色是真实标签，青色是模型预测。
4. `results/training_curves.png`：两模型的验证曲线。
5. `results/test/geometry_candidates.csv`：每张测试图的候选几何计算值和质量标记。
6. `results/test/overlays/`：309 张测试图的双模型预测叠加图。

## 我们实际在比较什么

原方案有两个可比较的流程：

- 原 OpenCV 分割 → 几何计算。
- 本地肌束 U-Net + 本地腱膜 U-Net → 同一张图的两种预测 → 几何计算。

训练时，肌束和腱膜可以使用不同的标注数据。推理时，必须把**同一张待测超声图同时送入两个网络**，将输出恢复至同一原图坐标，之后再计算角度、长度和厚度。不能把不同图片的两种预测拼在一起。

这里没有假定肌束标注图同时具有腱膜标签。两种分割指标分别在各自的验证集上计算。309 张测试图没有这里可用的目标几何数值，因此对测试图输出的是**预测与候选测量值**，不是有真值支持的准确率，也不是 Kaggle 成绩。

## 数据范围与标签处理

沿用 Member 1 的 `baseline_segmentation_manifest_v2.csv`，不重新随机切分。完整副本为 `manifests/source_member1.csv`。准备程序检查像素哈希和现有候选组在训练/验证之间不交叉。这不能证明受试者级独立，因为缺少可靠受试者标识。

表中计数是图像—标注记录，不全是独立原图：腱膜 71 条验证记录对应 70 个唯一像素哈希；肌束 239 条对应 155 个。主指标沿用逐条记录平均，另在 `summary.json` 提供每个唯一像素哈希组等权的补充 Dice，减少重复图权重影响。详见 `results/cohort_details.json`。

首次本地备用训练采用原图与标签**高度和宽度一致**的候选集：

| 任务 | 训练 | 验证 | 因尺寸不一致暂时排除 |
|---|---:|---:|---:|
| 腱膜 | 245 | 71 | 732 |
| 肌束 | 806 | 239 | 1711 |

肌束数量与 Member 3 README 报告的 327/75 不同。本地 Pillow 解码后得到的可用队列更大；尚未拿到对方实际训练样本清单，不能声称已解释全部差异，也不能称为对原结果的严格复现。

Pillow 读取 TIFF 的**存储标签值**，保留调色板索引；根据清单中的前景值 0 或 255 生成二值标签，不根据显示颜色猜测前景。原图有 RGB 通道时取前三个通道的均值。每图取 1%–99% 分位数归一化，图像双线性缩放至 256×256，标签用最近邻缩放。训练仅随机水平翻转，图像与标签一起翻转。

每个任务固定抽取训练 8 张、验证 8 张，生成 `*_alignment_screen.jpg`，检查是否存在明显错位。检查属于非专家的抽样筛查；**尺寸一致和抽查通过都不能证明全部标签解剖正确**。未验证的尺寸不一致样本没有强行缩放后加入训练。`data_preparation.json` 保存筛查文件名、样本数、排除原因和前景比例。

## 模型和训练

网络结构参考 Member 3 在团队仓库公开的实验笔记，提交 `6cc61071011d9b0b43d3bb492e7ce5ead8f35189`。代码出处和结构片段保存在 `docs/member3_architecture_reference.txt`。这是 1 通道输入、1 通道二值分割输出的 U-Net，编码层通道数为 32、64、128、256，使用 BatchNorm 和转置卷积上采样。

训练采用 Adam、学习率 0.0003、batch size 8、随机种子 2026，两个正式实验各运行 40 轮。模型在苹果 MPS 上运行。固定种子帮助复现，但不保证不同平台的浮点计算逐位一致。

- 腱膜：BCE + soft Dice 损失。
- 肌束：前景权重为 20 的 BCE + soft Dice。早期未加权试跑出现全背景预测，完成 4 轮后中止，记录保存在 `results/fascicle_unweighted_pilot/`。这是未完成的诊断试跑，不是与正式训练同预算的性能对照。

不搜索阈值；固定概率阈值为 0.5。每轮在验证集计算每图 Dice 后取平均，选择最高者保存为 `*_best.pt`，最后一轮另存 `*_last.pt`。验证集参与模型选择，因此最终验证成绩不是未接触的测试集成绩。肌束损失调整也参考了早期诊断，须视为探索性开发。

## 三种数字不要混用

1. **训练日志中的 Dice**：在 256×256 网络输入网格计算，用于选模型。
2. **正式比较表中的 Dice/IoU**：概率图先双线性恢复到原图尺寸，再以 0.5 二值化，与未经缩放的原始标签计算。每图计算后取平均。
3. **Kaggle UMUD Score**：需要合法格式的实际提交和官方评分。本文件夹没有生成官方分数。

`*_validation_comparison.csv` 对每一张图同时记录本地 U-Net 与原 OpenCV v2 的结果，两者使用**同一图片、同一原始标签、同一坐标和指标公式**。OpenCV 预测从旧包读取，不重新调参。这改善了比较口径，但两种方法的开发历史仍不同，不是严格独立的最终测试。

汇总中的 bootstrap 先对相同像素哈希的记录取平均，再以哈希组重采样；仍只是描述性区间。近似重复帧和未知受试者关联可能使独立性假设不成立，不能当作受试者级统计显著性结论。

## 几何计算的含义与边界

`src/geometry.py` 从模型掩膜提取线段，筛选腱膜候选对及其之间的肌束线段。计算：

腱膜候选同时来自长连通带和 Hough 线段；共线短段合并时保留覆盖范围，避免丢弃短段后误判两条边界没有足够重叠。最初只保留单条最长 Hough 段的版本误拒了部分可见边界，其输出保存在 `results/geometry_initial/`。该目录仅作开发追溯，最终交付以 `results/test/` 为准。修正没有重新训练模型或调整分割阈值，不能解读为分割准确率提升。

- `pa_image_deg`：肌束线与深层腱膜线在原图像坐标中的锐角。
- `fl_px`：直线肌束外推到上下腱膜交点后的长度中位数，单位像素。
- `mt_px`：沿深层腱膜法线测得的上下边界间距，在边界重叠范围采样后取中位数，单位像素。

模型输出为二值腱膜区域，没有自动区分每条腱膜的解剖归属。若同图有多个肌肉层或多个候选边界对，程序标记 `multiple_boundary_pair_candidates`。所有几何结果保留 `requires_review` 含义；输出数字不意味着目标肌肉选对了。

近平行导致无法求交、过度外推、缺少腱膜对、缺少肌束等情况保留空值和原因。超过两倍图宽或交点离图像过远的肌束外推被拒绝。`accepted_fascicles` 只是通过算法几何检查的数量，不表示临床接受。

`opencv_vs_dual_unet_geometry.csv` 中的 `opencv_common_*` 与 `unet_common_*` 都用本包同一套线段筛选、外推和质量检查规则，从各自的分割掩膜重新计算；`opencv_legacy_*` 另外保留旧 OpenCV 包原本的几何值。共同后处理使分割输出的比较更清楚，但没有几何真值时，数值不同仍不能证明谁更准确。

没有可靠的每图 x/y 毫米间距，就不生成 `fl_mm`、`mt_mm`。文件中的 72 DPI 属于通用显示/文件元数据，不等于超声组织比例尺。若像素各向异性，真实物理角度也需要先按 x/y 间距变换。详见 `results/calibration_audit.json`。这里的候选 CSV **不能直接当 Kaggle 提交文件**。

## 目录说明

| 目录或文件 | 内容 |
|---|---|
| `src/model.py` | 两个任务共用的网络结构 |
| `src/geometry.py` | 像素坐标几何和质量筛查 |
| `scripts/prepare.py` | 数据检查、队列选择、缓存及抽样图 |
| `scripts/train.py` | 单任务训练与最佳模型选择 |
| `scripts/evaluate.py` | 原图分割指标、OpenCV 配对比较、309 张图联合推理 |
| `scripts/predict.py` | 无需标签或旧包，直接对一张新图推理 |
| `scripts/check_geometry.py` | 已知几何、平行线、空掩膜、过度外推的软件检查 |
| `configs/` | 实际训练参数与数据源指纹 |
| `manifests/` | 原始清单、实际使用和排除的样本、测试清单 |
| `checkpoints/` | 可实际加载并推理的最佳和末轮权重 |
| `results/` | 日志、曲线、逐图指标、汇总和图示 |
| `results/test/masks/` | 原始分辨率预测，0=背景、255=前景 |
| `results/test/probabilities_256/` | 两模型 256×256 概率图，float16，仅用于存储 |
| `results/test/predictions.jsonl` | 每图结构化输出，含原始尺寸、线段、测量和警告 |
| `docs/` | 代码出处、环境与结果解释 |
| `cache/`、`.venv/` | 本地缓存和运行环境，不属于分享包 |

## 如何重新运行

默认文件布局：本文件夹与 `UMUD_Member2_OpenCV` 并列。原始数据位于后者的 `data/raw/`，OpenCV 历史输出位于后者的 `results/final_validation/`、`results/final_test/`。本包不重复分发竞赛原始数据；接收者需要自行取得有权使用的数据。

在本文件夹打开终端，创建环境并安装依赖：

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/prepare.py
.venv/bin/python scripts/train.py --task aponeurosis --epochs 40 --lr 0.0003
.venv/bin/python scripts/train.py --task fascicle --epochs 40 --lr 0.0003 --pos-weight 20
.venv/bin/python scripts/check_geometry.py
.venv/bin/python scripts/evaluate.py
```

已有本包权重时无需重新训练，准备好原数据和 OpenCV 输出后可直接运行评估。只验证腱膜可用 `scripts/evaluate.py --validation-only --task aponeurosis`。重新运行会覆盖同名输出，若要保留实验对照请先复制该文件夹或另存结果。

如果只想把训练好的模型用于一张新图，不需要旧 OpenCV 包或训练标签：

```sh
.venv/bin/python scripts/predict.py --image /path/to/image.tif --output results/my_image
```

输出包含原图尺寸的两个二值掩膜、叠加图和候选几何 JSON。附加 `--task aponeurosis` 可以只运行腱膜模型，此时没有肌束相关角度和长度。

## 哪些上传 GitHub

上传代码、README、依赖、配置、清单、逐图指标、汇总和少量必要示例；通过分支和 PR 清楚注明这是本地备用实验。模型权重应放团队约定的模型存储位置或 Release，再在 README 链接精确版本和校验值。不要冒用原组员身份提交。

不上传原始竞赛数据、`.venv/`、`cache/`、大量预测图、所有概率图或账号凭据。检查示例图的竞赛分享权限后再决定是否公开。当前操作只在本地，尚未上传 GitHub、发布论文、修改共享幻灯片或提交 Kaggle。

后续如果取得原 Member 3/4 权重，作为单独模型加入相同的图像/坐标/阈值评估流程，保留这里的备用结果用于对照。不要用原组员 README 的成绩替代本次实际测量结果。
