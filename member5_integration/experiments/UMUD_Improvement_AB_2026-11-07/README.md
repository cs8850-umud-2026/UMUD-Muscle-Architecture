# UMUD：A / B 改进实验完整交付

日期：2026-11-07。**A、B 都已实际运行完成，309 张正式测试图的结果均已生成。Tam 模型未修改。原始 0.73796 版本完整保留。新文件未上传 Kaggle。**

## 先看结论

本轮有局部提升，但**没有证据证明新版本已经全面优于 0.73796**。

- **A：改善腱膜配对与几何测量。** 全部公开诊断样本上的 FL、MT 平均误差明显下降，PA 稍差；排除发现的重复图片后，优势明显减弱。因此适合作为一个新对照提交，不能直接宣称更好的最终模型。
- **B：ImageNet 预训练 ResNet34 编码器 U-Net 腱膜模型 + A 几何。** 分割 Dice 小幅提高，但最终测量不如 A 稳定，不能因为模型更大就优先替换主版本。
- **正式排行榜仍只有已知旧分数 0.73796。** A、B 的分数留空，必须由你提交后取得。若要先测试一个新文件，建议先试 A；这是检验测量改动的实验，不是保证分数下降。
- 原始版本不要删除，也不要用本轮结果改写 Tam 自己的肌束模型报告。B 是本地新增的腱膜实验，不是 taharry 提交的训练权重。

## 你现在需要打开哪些文件

| 想做什么 | 文件 / 文件夹 | 怎么用 |
|---|---|---|
| 看总体结果 | 本 README | 从结论和对比表开始 |
| 提交 A | `submissions/submission_A.csv` | Kaggle 上传这一份 CSV，不上传 ZIP |
| 提交 B | `submissions/submission_B.csv` | 独立实验；目前不建议优先于 A |
| 找回 0.73796 | `baseline_0.73796/submission.csv` | 原 CSV 字节未改，附校验值 |
| 看改了什么及为什么 | `EXPERIMENT_PROTOCOL.md` | A/B 设计、边界、数据来源、固定项 |
| 看每张测试图改了多少 | `reports/test_prediction_changes.csv` | 旧值、A、B 及逐项差值 |
| 看测量误差 | `reports/expert_measurement_summary.csv` | 完整公开数据与剔除重叠后的两组统计 |
| 看直观比较 | `reports/measurement_comparison.png` | 上排全部诊断图，下排排除发现的重叠图 |
| 看训练曲线 | `reports/B_training_curve.png` | 40 epoch 的验证 Dice |
| 看好坏样例 | `reports/validation_worst_best_deltas.jpg` | 按 B 相对旧模型最差 / 最好的变化选图，不是只挑漂亮图片 |
| 看每张图几何 / 回退 | `A_geometry/`、`B_resnet34/` | 掩膜、逐图审计、线坐标、示例叠加图 |
| 取模型权重 | `checkpoints/` | 原本地腱膜、原本地肌束、冻结 Tam、新 B 共四个文件 |
| 看公开数据重叠检查 | `external_benchmark/` | 原表、图片、授权、预测、exact / 配准审计 |
| 复现计算 | `code/`、`requirements.txt` | 见下方命令 |
| 决定哪些上传 GitHub | `GITHUB_UPLOAD_GUIDE.md` | 区分代码、结果、权重、原始数据 |
| 检查文件有无变动 | `artifact_checksums.json`、`reports/delivery_verification.json` | 文件哈希和最终一致性检查 |

## 1. 三个版本究竟有什么区别

| 项目 | 原始 0.73796 | A | B |
|---|---|---|---|
| 肌束主模型 | Tam epoch 22，512，阈值 0.25 | 完全不变 | 完全不变 |
| 腱膜主模型 | 本地小型 U-Net，256 | 完全不变 | ResNet34 编码器 U-Net，384，ImageNet 初始化 |
| 测量算法 | 原始长度优先配对，原有直线测量 | 肌束支持配对、内边缘稳健拟合、空间代表肌束 | 与 A 一样 |
| mm/pixel | 原始自动校准 | 完全不变 | 完全不变 |
| 失败处理 | 本地肌束 / OpenCV | 本地肌束后按缺失项使用冻结旧提交 | 与 A 一样 |
| 公开榜分数 | **0.73796** | **未知，未提交** | **未知，未提交** |

“Tam 不动”包括权重、512 输入流程、0.25 阈值和正式测试集导出的 309 张肌束掩膜。几何计算改变，所以同一 Tam 掩膜产生的 PA / FL 数值可以改变，这不代表修改了 Tam 网络。

## 2. B 的分割验证结果

同一 71 张原图、同一掩膜真值、原图尺寸计算。A 没有改变分割模型，因此分割指标与旧版一致。

| 指标 | 原本地腱膜模型 / A | B | 方向 |
|---|---:|---:|---|
| Dice | 0.780014 | 0.790275 | 越大越好 |
| IoU | 0.655201 | 0.666680 | 越大越好 |
| 对称轮廓平均距离（px） | 10.0320 | 8.6059 | 越小越好 |
| HD95（px） | 82.8834 | 70.8386 | 越小越好 |

B 在 39/71 张图上 Dice 提高。平均提高 0.010261，即约 **1.03 个百分点**，不是提高 10%。按候选相似图片组进行描述性重采样，差值 95% 区间约 **[-0.00283, 0.02587]**，跨过 0；不能把这称为已证实的统计显著提升。验证集还用于选择 checkpoint，也不是最终独立测试集。

B 训练 40 epoch，选择第 **26** 个 epoch；384 网格最佳 Dice 为 **0.794820**。它与上表原图 Dice 0.790275 计算尺寸不同，不应互相替代。M4 Pro 本地本次实际训练耗时 **286.7 秒，约 4.8 分钟**，不包括依赖安装、数据准备、分析和文档；重新训练耗时会随设备变化。

## 3. 最终 PA / FL / MT 测量结果

### 全部公开数据：用于诊断，不是独立泛化证明

来源为 OSF UMUD benchmark，共 35 张图，取实际工作表中 R1–R7 七组人工测量均值。**不用 SMA、DLTrack 模型结果当真值。** 已知标尺由表格提供，故这个比较不检验正式测试集的自动刻度校准。

三个方案各有 34/35 张有效输出，但失败图片不同，三者共同有效为 **33 张**。下面全部使用相同的 33 张；MAE 是“平均绝对误差”，越小越好。

| 指标 | 旧版测量链 | A | B |
|---|---:|---:|---:|
| PA MAE（°） | 1.6936 | 1.9971 | 1.9568 |
| FL MAE（mm） | 12.1520 | 6.1663 | 6.7798 |
| MT MAE（mm） | 2.1194 | 0.5026 | 0.7355 |

这张表显示 A/B 在部分原来严重失败的图片上纠正了长度、厚度，但角度没有同步提高。此前 A 单独对比采用 34 张共同有效图，数值略有不同；它保存在 `A_geometry/benchmark_summary.json`。加入 B 后改用三方共同 33 张，不能把样本变化误认为重新调参后的提升。

### 排除已经发现的重复图片：结论明显更谨慎

像素哈希发现 1 张完全重复；对缩放、翻转、裁剪使用局部特征配准后，**20/35 张**与现有训练/验证素材有强匹配。只看 exact hash 会漏掉大量重复。

排除这 20 张后剩 15 张；每个方案输出 14 张，三者共同有效 **13 张**：

| 指标 | 旧版测量链 | A | B |
|---|---:|---:|---:|
| PA MAE（°） | **1.2422** | 2.2497 | 2.5320 |
| FL MAE（mm） | **5.0372** | 5.3240 | 6.6715 |
| MT MAE（mm） | 0.2685 | **0.2477** | 0.6009 |

**不能只引用上一张比较漂亮的表。** 在这个较保守但很小的子集上，旧版的 PA / FL 更好，A 只有 MT 略好，B 没有优势。剩余图片仍没有受试者 ID，未匹配到的同源图片也可能存在，所以该子集也不能称为严格独立测试。

其他限制：外部 benchmark 的人工肌束流程包含分段线，与本轮直线外推不完全相同；没有对失败图用专家均值兜底。此处“旧版测量链”复用了旧模型、Tam、本地肌束备份和旧几何；外部图没有现成的原 Kaggle/OpenCV 输出，因此没有复刻正式旧提交里的最后 OpenCV 兜底。这影响覆盖范围，报告已明确使用共同有效样本。

## 4. 309 张比赛测试图已全部跑完

| 检查 | A | B |
|---|---:|---:|
| 提交行数 | 309 | 309 |
| 至少一项相对旧版变化 | 308 | 308 |
| PA / FL 最后回退到旧值的图片 | 5 | 8 |
| MT 最后回退到旧值的图片 | 1 | 1 |
| PA 触及范围裁剪 | 1 | 0 |
| FL 触及范围裁剪 | 0 | 0 |
| MT 触及范围裁剪 | 3 | 0 |

所有图片 ID、四列格式和有限数值都已核对。309 行完整是格式上的完整，**不能说明 309 张图的解剖定位全部正确**。A/B 仍有两条腱膜判断歧义、直线近似、失败回退等限制。

`prediction_audit.csv` 中：

- `raw_*`：边界裁剪前的测量值；空值表示当前模型几何失败。
- `*_frozen_baseline_fallback`：该项直接沿用旧提交对应图片的最终值。
- `*_bounded`：应用固定公开范围，不是读取隐藏标签。
- `fascicle_source`：尝试成功的肌束网络来源；必须与 flags 一起看，出现最终兜底时实际数值来源以 flags 为准。
- `pair_score` / `pair_margin`：启发式配对分数及领先幅度，不是校准过的置信概率。

## 5. 提交建议

**保留 0.73796 作为当前已验证榜单基线，不默认把 B 升级为主模型。**

若希望验证这一轮在正式比赛上是否改善：

1. 先上传 `submissions/submission_A.csv`，记录实际分数。A 主要测试测量算法改动。
2. B 文件也已准备好；如果要做完整模型对照，再单独提交 B。不要因为 B 的 Dice 更高，就假定它的 PA / FL / MT 更准。
3. 记录 CSV 的 SHA256、提交时间、Public Score。新分数取得前，文档中的 A/B Public Score 保持空白。
4. 不把公开榜单当作训练标签，也不根据单张测试图片手动改解剖数值。本轮没有做这些操作。

可用的英文描述：

**A:** Frozen Tam fascicle U-Net (epoch 22, threshold 0.25) and original local aponeurosis U-Net; revised automatic boundary-pair selection and robust inner-border geometry. Original ruler calibration retained, with local fascicle and frozen-baseline fallbacks. 309 images; no leaderboard tuning.

**B:** Frozen Tam fascicle U-Net plus an ImageNet-pretrained ResNet34-encoder U-Net for aponeurosis segmentation, using the same revised geometry as A. Original calibration and bounds retained. 309 images; no leaderboard tuning. Public OSF expert benchmark used for post-training diagnostic evaluation.

公开 benchmark 和预训练来源应在项目论文 / README 中披露。B 不是“完全不用 U-Net”：它仍是 U-Net 解码框架，只是编码器和训练方案更新。

## 6. 如何复现

### 只看结果或提交

不需要安装 Python。直接读 README、PNG、CSV；将 CSV 交给 Kaggle。权重、训练日志、逐图结果已保存在包里。

### 在目前这台电脑重算两个提交 CSV

在本文件夹打开终端：

```bash
.venv/bin/python code/run_geometry.py --variant A --no-overlays
.venv/bin/python code/run_geometry.py --variant B --no-overlays
```

这一步使用包内冻结的掩膜、标尺和原始兜底值，**不需要 Kaggle 原图，不会重新训练模型**。它会重新写入 A/B CSV 及审计；原始 baseline 文件不修改。

### 其他电脑建立运行环境

Python 3.12；虚拟环境不能直接跨电脑复制，ZIP 中不包含 `.venv`。在文件夹内运行：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python code/verify_geometry.py
.venv/bin/python code/run_geometry.py --variant A --no-overlays
.venv/bin/python code/run_geometry.py --variant B --no-overlays
```

Windows 将 `.venv/bin/python` 换成 `.venv\Scripts\python.exe`。不同 PyTorch / OpenCV 或硬件版本可能带来小数值差异；这不是跨平台逐字节完全相同的承诺。本机使用包内固定版本，复算提交哈希已检查。

### 从原图重新训练 B、推理和评估

需要先自行获得有权限使用的 Kaggle 数据。`UMUD_DATA_ROOT` 指向包含 `apo_imgs_v1`、`apo_masks_v1`、`fasc_imgs_v1`、`fasc_masks_v1`、`test_images_v2` 的 raw 文件夹。默认会寻找本包旁边的 `UMUD_Member2_OpenCV/data/raw`。路径含空格时必须加引号。

```bash
export UMUD_DATA_ROOT='/your/path/to/data/raw'
.venv/bin/python code/train_b.py
.venv/bin/python code/evaluate_b.py
.venv/bin/python code/run_geometry.py --variant B
.venv/bin/python code/benchmark.py --include-b
.venv/bin/python code/check_overlap.py
.venv/bin/python code/check_registered_overlap.py
.venv/bin/python code/summarize.py
```

第一次训练会下载 torchvision 官方 ResNet34 ImageNet 权重。`train_b.py` 会重写 B 的 checkpoint 和训练日志；如果想保留本次结果，请先复制整个实验文件夹再训练。已经保存的 checkpoint 可直接用 `evaluate_b.py` 推理，无需再训练或下载预训练初始化权重。

目前训练优先使用 Apple MPS，其次 CUDA，再次 CPU；评价脚本使用 MPS 或 CPU。本次 MPS 实测可行。训练固定随机种子，GPU 算法和软件变化仍可能导致数值差异。

### 代码入口说明

| 文件 | 功能 |
|---|---|
| `common.py` | 路径、原图预处理、读取冻结模型 |
| `geometry_baseline.py` | 原几何算法，只读对照副本 |
| `geometry_improved.py` | A 的配对、内边缘与测量 |
| `run_geometry.py` | A/B 的 309 图测量、失败兜底、最终 CSV |
| `train_b.py` | B 模型和 40 epoch 训练 |
| `evaluate_b.py` | 71 图原分辨率评估与 309 图 B 腱膜预测 |
| `benchmark.py` | 公开 35 图人工测量比较 |
| `check_overlap.py` | 像素哈希和感知近邻筛查 |
| `check_registered_overlap.py` | 局部特征配准检查缩放 / 翻转同图 |
| `summarize.py` | 两种样本范围的汇总、图表与逐图变化 |
| `verify_geometry.py` | 已知几何的合成样例检查 |
| `verify_delivery.py` | 最终交付文件完整性、冻结项、CSV 检查 |

## 7. 固定版本和已知局限

原始提交 SHA256：`d6ae63d1229cfa2c4f4eefb9aefc810a32e8d33263488185e691c10a306b9866`。

Tam 权重 SHA256：`9a4945ab89fbd8c2575d96bb6ecd091d5b3cea6f5783c2759a55827c97df941f`。

B checkpoint SHA256：`8bf8fa957e0a7d9602a4ef5bca98932db38842d1b76a4c41dd5d8ba8316cb043`。

完整哈希见 `artifact_checksums.json`。文件夹里的 archived 原始 README / 脚本保留历史内容；其中旧的“尚未提交”描述是当时状态，当前状态以本 README 和 `frozen_metadata.json` 为准。

`verify_delivery.py` 校验的是本次交付冻结版本。若重新训练产生不同权重，应另存为新实验并建立新的校验记录；不能期待新模型仍通过本次固定 SHA256 检查。用于转发的 ZIP 与本文件夹内容对应，但不含 `.venv`、Python 缓存和系统缩略图缓存。

本次没有解决：732 张腱膜图像 / 掩膜尺寸不匹配的正确配准、完整的受试者级数据划分、实际肌肉类别自动识别、曲线肌束、独立临床标注验证、标尺真实物理准确性。没有新增人为测试集标注。它们都是后续可能影响成绩的方向，但本轮没有将未完成工作包装成已完成。

## 8. 交给组员时怎么解释

“这是在已提交 0.73796 基线上的 A/B 实验包。A 改测量，B 换成预训练腱膜 U-Net，Tam 不动。代码、权重、所有预测和详细审计都在；Kaggle 原始训练 / 测试数据与 Python 环境需要自己准备。B 的分割稍好，但没有证明最终三个指标更好，所以保留旧版本，由新的实际提交来验证。”

来源、具体方法和数据授权见 [EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md)。下一步应优先建立真正独立的测量验证和检查角度退化、错误腱膜配对；不宜仅凭网络名称继续更换更大的模型。
