# UMUD：Tam 新模型复核与第一次提交包

更新日期：2026-11-06。**当前状态：提交文件已生成并验证，交由 Han 手动提交。尚无 Kaggle 成绩或排名。** 最后查看 Kaggle Submissions 页面显示 `No submissions found`。

## 现在应该用哪个文件

**只向 Kaggle 上传本文件夹根目录的 `submission.csv`。** 它包含 309 行预测，列顺序为 `image_id,pa_deg,fl_mm,mt_mm`。不要上传整个文件夹、模型权重、预测掩膜或验证集结果。

文件 SHA-256：`d6ae63d1229cfa2c4f4eefb9aefc810a32e8d33263488185e691c10a306b9866`。

Kaggle 页面当前队伍名为 **Han Zhang**，成员仅 Han 一人，账号显示 `hanzhang0101`。本次准备没有更改队名、邀请其他人或合并队伍。GitHub organization 的五人小组不会自动成为 Kaggle 队伍。此文件是首个可评分 baseline，不代表最终最优模型。

## 手动提交步骤

1. 打开 [UMUD 比赛](https://www.kaggle.com/competitions/umud-challenge-muscle-architecture-in-ultrasound-data)。
2. 点击 **Submit Prediction**，再点击 **Browse Files**。
3. 选择本文件夹的 `submission.csv`。
4. 可在描述中填写下方英文记录，然后点击 **Submit**。
5. 在 **Submissions** 等待处理完成，确认出现数值成绩；失败或只上传成功均不算得到排名。
6. 打开 **Leaderboard** 查看自己的位置。保存成绩、排名和提交时间的截图。public 排名会随其他队伍提交变化，也不等于最终 private 排名。

可复制的提交描述：

> First frozen baseline: Tam fascicle U-Net (epoch 22, threshold 0.25) + local aponeurosis U-Net, automatic ruler calibration and line geometry. Local U-Net/OpenCV fallbacks for failures; fixed published physiological bounds. 309 images; no leaderboard tuning.

本次已通过系统文件选择框成功将文件载入 Kaggle 上传表单；没有得到正式提交记录。按 Han 后续指示，最终提交由本人完成。手动上传不需要修改浏览器扩展权限。

## Tam 更新了什么，结果怎么样

来源：[Member 3 分支](https://github.com/cs8850-umud-2026/UMUD-Muscle-Architecture/tree/member3/fascicle-U-Net)，README commit `a27091153772b0b2c6f119d333b2ee5981446f41`，模型包提交 `7bb0e6f02b56c85f81896dcf132d4a2f7764c154`，更新于 2026-11-01。本次没有修改或合并该分支。

已下载并检查她上传的 Notebook、模型权重、30 个 epoch 的训练日志、阈值搜索、逐图验证结果、图表，以及 309 张测试图的原始尺寸肌束 mask。可加载权重现在确实存在，之前“缺少 Member 3 权重”的阻碍已解决。

- 模型：约 193 万参数的灰度 U-Net。
- 训练：806 张；验证：239 张。1,711 个尺寸不匹配的图像/标签对排除，不能把随意缩放当成配准成功。
- 最佳 checkpoint：epoch 22；配置尺寸 512×512；最终二值阈值 0.25。
- 她报告的 512 网格 Dice 为 0.284970，IoU 为 0.168575。
- 本地重新加载权重，在同一批图上复现网格均值 Dice 0.284984，IoU 0.168581。逐图 Dice 平均绝对差 0.000146；硬件和浮点计算造成的阈值边缘差异可见，结果高度接近，并非逐位相同。
- 这支持实际使用 512 预处理的可复现性。README 中关于“512 是否确实生效仍需确认”的疑虑，本次通过权重、配置和复算得到进一步验证。

### 统一到原始图像尺寸后的公平比较

三者都使用同一批 239 张验证图及相同原尺寸标签，先恢复预测概率图到原图尺寸再二值化。这里比较的是各自已有、已选定配置，没有为本次 leaderboard 调阈值。

| 肌束分割方法 | 原尺寸平均 Dice | 原尺寸平均 IoU |
|---|---:|---:|
| Tam 新 U-Net | **0.277451** | **0.163183** |
| 本地旧肌束 U-Net | 0.258883 | 0.150783 |
| 本地 OpenCV | 0.064059 | 0.033815 |

Tam 比本地旧 U-Net 提升约 **0.01857 Dice，即 1.86 个百分点**；239 张中 200 张更好。可以作为当前更好的肌束分割 baseline，但 0.277 的重叠质量仍然有限，不能称为高精度或成熟模型。

以前约 0.317 的结果只来自 75 张验证图；这次扩大到 239 张，不能用均值直接判断“退步”。512 网格得分也不能直接和原尺寸得分混用。

另外，用 checkpoint 在 CPU 上重新推理了间隔抽取的 8 张测试图，与 Tam 已导出的 mask 比较，mask Dice 全部超过 0.9993。这是**交付一致性检查**，不是测试准确率，因为测试真值不可见。

### 评价的边界

重新检查了尺寸匹配子集：训练 806、验证 239，manifest 的 pixel hash 和 candidate group 在训练/验证间均无重叠。但尚未证明病人/视频独立；尺寸一致不保证解剖位置对齐；验证集已用于挑 checkpoint 和阈值，因此不属于独立最终测试集。

## 本次三指标计算用什么

主要流水线：测试原图 → Tam 肌束 mask + 本地备份腱膜 U-Net mask → 自动直线/边界选择 → 几何测量 → 图中标尺换算 → CSV。

腱膜使用的是我们此前在本地独立训练、已有可用权重的备份模型，**不是 taharry 的模型权重**。没有把随机测试权重用于预测。OpenCV 在这里既参与几何处理，也负责部分失败样本的回退。

最终预测来源：

| PA / FL 来源 | 张数 |
|---|---:|
| Tam 新肌束 U-Net + 本地腱膜模型 | 290 |
| 本地旧肌束 U-Net + 本地腱膜模型 | 9 |
| OpenCV 原有测量流程回退 | 9 |
| OpenCV 共用几何流程回退 | 1 |
| 合计 | **309** |

MT 在可用时仍使用本地腱膜模型；1 张缺少可用腱膜配对的图回退到 OpenCV 边界。

### 几何定义及主办方的新澄清

- PA：肌束直线与深层腱膜直线的夹角，以度为单位。
- FL：肌束直线外推至两条腱膜的交点距离，再换算毫米。
- MT：本次按最新明确答复，取三个分布位置的**竖直列距离**平均值，并尽可能从预测腱膜带的内侧边界测量。

竞赛简介原先写 perpendicular distance；主办方在 [讨论 753815](https://www.kaggle.com/competitions/umud-challenge-muscle-architecture-in-ultrasound-data/discussion/753815) 明确答复实际使用 column distance、三个位置及 inner borders。因此本次 MT 与本地旧的垂直于腱膜算法有所不同。旧算法文件保留在 `geometry_baseline.py`；新计算在 `integrate_geometry.py`。

目前仍用简单直线近似，并对可接受肌束取稳健汇总；它不是人工选取三根肌束的精确复制。边界选择和肌束方向比继续增加训练轮数更值得优先改进。

### 毫米标定如何完成

没有将 TIFF 的 DPI 当作组织尺度，也没有把像素数直接写成毫米。

- Siemens：检测右侧刻度，OCR 读取总深度标签，再除以刻度跨度。小刻度单位可能变化，不一律假设 5 mm。
- Lumify：读取左侧深度标尺。通常用总深度与刻度跨度；对于裁掉底部的情况，用可见数字刻度相对于零点求比例，不强行用设备面板的总深度对应最后一格。
- Telemed：根据可见 0–50 mm 标尺的 10 mm 大刻度间隔换算。
- 20 张仅保留底部标尺的裁剪图：依照主办方 [讨论 689019](https://www.kaggle.com/competitions/umud-challenge-muscle-architecture-in-ultrasound-data/discussion/689019)，按每格 10 mm 处理。
- `IMG_00201.tif`、`IMG_00202.tif` 的深度文字无法可靠 OCR：依据与多张已 OCR 标定图完全一致的可见刻度坐标/间距自动匹配。该推断及参考图已逐图记录，值得后续独立核查。
- x/y 使用同一比例，依据主办方对比赛人工标注采用等比例假设的明确说明，参见 [讨论 755167](https://www.kaggle.com/competitions/umud-challenge-muscle-architecture-in-ultrasound-data/discussion/755167)。这是匹配比赛测量口径，不代表证明所有导出图的真实声学像素都是正方形。

309 张图全部有标定记录。只应使用 `calibration_final.json`；`calibration.json` 是刻度检测中间结果，部分物理比例故意留空。

### 回退、限幅及已知弱点

所有处理均由代码执行，没有人工给测试图画肌束/腱膜或填写测试答案。规则在看到任何 leaderboard 成绩前冻结。

按照官方 Data 页公开的范围，对 PA 限制到 5–45°，FL 到 30–200 mm，MT 到 10–50 mm。触发次数分别为 3、5、5；可能是同一张图触发多项，不能相加当成独立图数。限幅是粗糙的失败防护，不证明测量正确。10 张需 OpenCV 回退，162 张存在多组候选腱膜配对，说明边界选择仍是明显风险。

完整来源、原始未限幅数值、比例和异常标记见 `prediction_audit.csv`。这次的目标是建立第一条真实可评分 baseline，不是靠分割 Dice 预测排名。

## 文件导航

| 文件 / 目录 | 用途 |
|---|---|
| `submission.csv` | 唯一要上传 Kaggle 的文件，309 行 |
| `README_中文.md` | 本说明，结果、步骤、限制和文件导航 |
| `prediction_audit.csv` | 每张图最终值、原始值、来源、回退和限幅 |
| `submission_validation.json` | CSV 列、行数、ID 集合、有限数检查及 SHA-256；当前未提交 |
| `tam_validation_summary.json` | Tam 与本地模型统一比较的汇总 |
| `tam_validation_recomputed.csv` | 239 张验证图的逐图复算结果 |
| `verification.json` | 重复/分组检查、8 张推理一致性及权重哈希 |
| `calibration_final.json` | 309 张最终毫米比例及证据 |
| `geometry_raw.json` | 未换算毫米/未限幅前的线段和几何候选 |
| `geometry_overlays/` | 抽样及失败图的自动线段可视化，用于诊断 |
| `tam_original/` | Tam 原始 Notebook、README 快照、模型包内容、权重和 309 张 mask |
| `official_*.txt` | 主办方标尺和测量协议答复的本地查阅快照；网页更新时应重新核对 |
| `ruler_ocr*.json` | macOS Vision 对标尺文字的 OCR 记录 |
| `ruler_ocr_inputs/`、`ruler_ocr_retry/` | 标尺 OCR 输入，仅供本地复核，包含测试图裁剪 |
| `*.py`、`ocr_rulers.swift` | 复算、标尺检测、几何整合、生成 CSV 和检查代码 |
| 其他 `IMG_*`、contact 图片 | 检查时使用的原图转换/缩略图，属于诊断材料，不是提交文件 |

## 本地复现及依赖

本文件夹不是独立数据集分发包。它引用相邻的 `UMUD_Member2_OpenCV`（原始竞赛数据、manifest）和 `UMUD_Member4_Aponeurosis`（备份模型及已导出的 mask）。移动文件夹时必须保留这些相邻目录，或修改脚本中的路径。

使用现有 `UMUD_Member4_Aponeurosis/.venv/bin/python`，需要 PyTorch、NumPy、Pillow、OpenCV。OCR 使用 macOS 自带 Vision 与 Swift；不要求再训练模型。

从 `Fall 2026` 目录运行：

```bash
UMUD_Member4_Aponeurosis/.venv/bin/python UMUD_Competition_Submission_2026-11-06/audit_tam.py
UMUD_Member4_Aponeurosis/.venv/bin/python UMUD_Competition_Submission_2026-11-06/calibrate.py
UMUD_Member4_Aponeurosis/.venv/bin/python UMUD_Competition_Submission_2026-11-06/finalize_calibration.py
UMUD_Member4_Aponeurosis/.venv/bin/python UMUD_Competition_Submission_2026-11-06/integrate_geometry.py
UMUD_Member4_Aponeurosis/.venv/bin/python UMUD_Competition_Submission_2026-11-06/build_submission.py
UMUD_Member4_Aponeurosis/.venv/bin/python UMUD_Competition_Submission_2026-11-06/verify_delivery.py
```

以上标定复算使用包中已保存的 OCR 记录。重新执行已有 OCR 输入可运行：

```bash
swift UMUD_Competition_Submission_2026-11-06/ocr_rulers.swift UMUD_Competition_Submission_2026-11-06/ruler_ocr_inputs UMUD_Competition_Submission_2026-11-06/ruler_ocr.json
swift UMUD_Competition_Submission_2026-11-06/ocr_rulers.swift UMUD_Competition_Submission_2026-11-06/ruler_ocr_retry UMUD_Competition_Submission_2026-11-06/ruler_ocr_retry.json
```

当前标尺识别支持本批测试图里的设备界面和图像尺寸，并非任意设备通用 OCR。新数据需增加界面识别与失败检测，不能直接按图像大小臆造尺度。模型推理恢复原尺寸，再进行几何，不能在 512×512 拉伸坐标中直接量角度或长度。

复算 `build_submission.py` 会重新生成本地 CSV；脚本不执行网络上传。建议把每次正式提交保留到单独日期/版本文件夹，避免覆盖已有评分对应的文件。

## 下一步值得优先改进

1. 先记录这次 public 分数和排名，形成真正的端到端起点。
2. 用有测量真值的独立公开 benchmark 检查 PA/FL/MT 误差，优先改腱膜配对、肌束方向和失败样本；不要依靠反复查询排行榜选择逐图答案。
3. 核实标签对齐，并建立病人/视频分组验证；之后再比较预训练 U-Net 等更强分割方案。
4. 将可复现代码、配置、精简结果和方法说明通过 PR 合并到 GitHub。不要把原始比赛数据、OCR 原图裁剪、整个虚拟环境或全部中间文件直接提交到仓库；权重按团队约定单独提供。后续整理发布版时应替换脚本对旧目录的依赖。

本地旧模型和旧结果目录均保留；本次新增内容全部放在独立的日期文件夹中。
