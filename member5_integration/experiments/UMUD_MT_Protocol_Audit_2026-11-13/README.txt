UMUD：MT 测量协议核对与原版复现
核对日期：2026-11-13（America/New_York）

一、先看结论

当前两个最佳已提交版本：
1. submission_02_A2_aponeurosis_ensemble.csv：公开分数 0.51346。
2. submission_03_A2_flip_TTA.csv：公开分数 0.51675。

本次没有改变 Kaggle 上这两份提交的选择状态，也没有上传任何文件。
两份主流程都已经使用“腱膜内边界之间、三个横向位置的竖直列距离取平均”计算 MT。
没有发现最终导出误用垂直于腱膜的距离公式，因此没有理由把现有算法改成另一种距离。
我们实际重新运行了二者的 309 张预测掩膜，同时重跑其依赖的 A2 consensus 兜底版本。
三份重生成 CSV 均与各自原文件逐字节一致，PA、FL、MT 的最大数值变化都是 0。

submissions/ 下的 CSV 是核对后重生成的文件，不是提升分数的新候选。
无需重复上传相同文件，也不能把本次核对称为新的排行榜成绩。
本包包含旧代码、旧提交、重跑脚本、逐图审计和全部重跑所需的预测掩膜。
不需要重新训练模型，不需要 GPU；这是从冻结掩膜到提交 CSV 的完整复现，不是从原始图像重新运行神经网络。

二、主办方说明及其边界

本次对话中于 2026-11-13 实际读取的公开讨论：
https://www.kaggle.com/competitions/umud-challenge-muscle-architecture-in-ultrasound-data/discussion/753815
标题：Clarification on standard annotation protocol for MT, PA, and FL
回复者：Paul Ritsche，Competition Host。

与 MT 有关的答复要点（中文转述）：
- 沿图像列方向量距离。
- 在三个离散位置测量。
- 使用朝向肌肉内部的腱膜内边界。

相关标尺答复：
https://www.kaggle.com/competitions/umud-challenge-muscle-architecture-in-ultrasound-data/discussion/755167
标题：Measurement protocol: image frame, Lumify scaling and FL/PA
主办方说明三个指标在同一图像上测量，使用竖直标尺；人工标注时假定横纵像素物理间距相同。
本次未修改原来的标尺估计，也未独立证明其精度。

比赛 Overview 中仍有“垂直于腱膜”的措辞，和上述具体回复不完全一致。
本次依据具体回复核对代码，不宣称所有官方文字已经统一。
回复没有给出每幅图的精确三个取样横坐标。我们的 25%、50%、75% 是统一自动化选点规则，
不能声称与标注者在每一幅图上手工选点完全相同。

三、代码实际如何计算 MT

以下位置指 source_snapshots/ 中保留的原代码；也可在原 Optimization Suite 的 code/ 中找到。

1. 找内边界：geometry_suite.py，第 74–85 行。
   对上方腱膜取局部预测带的下边缘，对下方腱膜取局部预测带的上边缘。
   两者都朝向两条腱膜之间的肌肉区域。

2. 拟合边界：geometry_suite.py，第 88–96、143–144 行。
   对内边缘样本进行稳健直线拟合；样本不足或方向变化过大时会保留原线。
   本次对两个最佳版本各 308 张可测图实际检查：上下两侧拟合均被接受，
   没有发生未记录的“拟合失败但保留原线”情况。
   拟合被接受只说明满足算法检查，不等于专家确认边界解剖位置准确。

3. 三个竖直距离：geometry_suite.py，第 145、157–158 行。
   取上下线共同支持区间 [left, right] 的 25%、50%、75% 三个位置。
   每个位置：gap_i = y_deep(x_i) - y_superficial(x_i)。
   MT_pixels = (gap_1 + gap_2 + gap_3) / 3。
   这里没有除以斜率相关的平方根，没有把距离转成腱膜法向距离。

4. 换算毫米：sweep_geometry.py，第 16 行。
   mt_mm = mt_column_inner_px × mm_per_pixel。
   run_test_suite.py 的 finalize 调用上述 values，再执行原有固定范围与兜底逻辑。

5. 容易误读的旧字段：geometry_baseline.py，第 51–70 行。
   measure() 仍返回旧的 mt_px，涉及垂直方向几何。
   当前两个最佳版本的 CSV 导出读取的是 mt_column_inner_px，不读取 mt_px。
   字段同时出现在 geometry.json 不表示两者都参与最终提交。
   本次新增斜腱膜测试，使两种距离明显不同，并验证导出只使用列距离字段。

四、逐图结论与一个不能忽略的例外

版本                        重新计算   三点列距离＋内边界拟合   MT 历史兜底   与原 CSV 一致
0.51346 腱膜集成             309 张    308 张                 1 张         是
0.51675 翻转 TTA             309 张    308 张                 1 张         是
依赖的 A2 consensus         309 张    308 张                 1 张         是

例外是 IMG_00307.png：
- 三个版本均没有找到可接受的腱膜对。
- 兜底链为：当前版本 -> A2 consensus -> A -> 初始 OpenCV 结果。
- 初始 OpenCV 结果也是三个位置的竖直距离均值，不是旧 mt_px 的法向距离。
- 但该路径没有可靠的内边缘带厚度修正，因此不能称为完整的内边界测量。
- 原始 MT 约 9.1004712231 mm，按已经冻结的 10–50 mm 范围处理后为 10.0 mm。
- 用各版本的预测掩膜重新检查该 OpenCV 上边界附近，支持内边缘的采样点均为 0。
  下边界在 consensus/ensemble/TTA 中分别有 17/22/9 个支持点。
- 本次只在上下两侧均有有效拟合时才允许形成替代估计；该条件不满足。
  没有用缺失的上边界强行生成“已修正”数值，没有手工改这幅测试图。

这是一项已定位的自动检测失败，不是发现了全体图像 MT 计算方向错误。
本次不能在没有可靠边界证据的情况下修复它；保留原值并明确记录限制。
具体证据：reports/fallback_audit.json。

原有范围处理也保留：
- 集成版本 308 张直接 MT 测量均未触及范围截断；另外 1 张沿用已截断的历史兜底值。
- TTA 版本另有 3 张直接测量触及原有 MT 范围截断。
本次未根据测试分布改范围、选区域、改阈值或重新调标尺。

五、本次新增了什么，为什么没有“改好后变分”的版本

新增：
- 独立的重跑和审计程序，读取冻结输入，不向原文件夹写入。
- 每幅图三个取样横坐标、三个列距离、毫米比例、两侧内边缘拟合状态和最终输出记录。
- 对历史 OpenCV 兜底链的追踪，以及双边界支持检查。
- 倾斜/非平行腱膜测试，和“列距离缺失时不能悄悄使用旧 mt_px”检查。
- 两份最佳版本及其 consensus 依赖的全量重生成 CSV，与原版哈希和逐行数值对比。

没有修改有效预测的计算公式，也没有删除旧字段，以保持已得分版本可复现。
由于没有发现可直接纠正的方向公式错误，本包不把相同结果包装成新的改进模型。
若继续改进，应针对缺失边界识别或经独立验证的测量误差另做实验，不能凭空修改测试答案。

六、文件夹导览

original/
  原始三份 CSV、A 版本兜底 CSV、原几何结果、标尺、初始 OpenCV 来源及审计。
  这部分是比较基准。

source_snapshots/
  原 Optimization Suite 的 Python 源码快照。
  geometry_suite.py / geometry_baseline.py / sweep_geometry.py / run_test_suite.py 是本次核心核对对象。
  其他训练脚本仅作来源存档，不能用本小包直接重新训练全部模型。

frozen_inputs/
  Tam 肌束掩膜、本地肌束兜底掩膜、原腱膜掩膜、集成及 TTA 腱膜掩膜。
  都是在之前实验中已经生成的预测，不是本次重新标注的真值。

code/audit_and_reproduce.py
  使用原函数定义重新执行 calculate、values、bounded、finalize。
  用 AST 仅载入这些函数，避免触发原项目训练导入或向原目录写文件的 main。
  实际执行原 geometry_suite.from_masks 并记录内边缘拟合。
  依赖 consensus 的两份提交使用本次重新生成的 consensus 结果作为兜底。

code/audit_fallbacks.py
  自动遍历缺失 MT 的图，核对 OpenCV 历史列距离与内边缘证据。
  没有按图片编号硬编码修正值，不会修改 CSV。

submissions/
  reproduced_submission_02_A2_aponeurosis_ensemble.csv：重生成的 0.51346 文件。
  reproduced_submission_03_A2_flip_TTA.csv：重生成的 0.51675 文件。
  reproduced_submission_01_A2_consensus.csv：用于兜底链验证的依赖文件。
  三份格式都可供 Kaggle 使用，但与原版完全相同，不建议重复提交。

reports/
  reproduction_summary.json：每份文件的条数、哈希、变化数和异常清单。
  mt_per_image_audit.csv：927 行逐图审计（3 个版本 × 309 张）。
  ensemble_difference.csv / tta_difference.csv：逐行 PA、FL、MT 差异，全部为 0。
  *_geometry.json：完整几何与新增拟合记录。
  fallback_audit.json：唯一 MT 兜底图的来源及不能可靠修正的原因。
  synthetic_tests.json：斜线、非平行线和缺失字段测试。
  frozen_input_hashes.json：冻结代码和输入的原始校验值。
  package_verification.json：打包前检查，以及旧文件夹保持不变的核对。
  reproduction.log / fallback_audit.log：真实执行日志。

七、如何复现

本次实际环境：Python 3.12.14，NumPy 2.5.4，Pillow 13.0.0，opencv-python-headless 5.0.0.93。
requirements.txt 记录本次版本。OpenCV 的几何提取可能受版本影响；要复现同一字节输出请优先使用同一环境。

在本文件夹里运行：
  python code/audit_and_reproduce.py
  python code/audit_fallbacks.py

本机已有环境的完整命令：
  "/path/to/umud_workspace/UMUD_Improvement_AB_2026-11-07/.venv/bin/python" "/path/to/umud_workspace/UMUD_MT_Protocol_Audit_2026-11-13/code/audit_and_reproduce.py"
  "/path/to/umud_workspace/UMUD_Improvement_AB_2026-11-07/.venv/bin/python" "/path/to/umud_workspace/UMUD_MT_Protocol_Audit_2026-11-13/code/audit_fallbacks.py"

程序会更新本包内的 reports/ 和 submissions/，不会更新 original/ 或旧实验文件夹。
若原文件/输出哈希不一致或数值检查失败，程序会停止报错，不会假称复现成功。

八、分享和成绩说明

可向有比赛数据访问权限的组员提供本包用于复核；不要直接把包含预测掩膜的整包公开推送到 GitHub。
GitHub 可酌情放审计代码、简化报告、说明和依赖，数据衍生文件按比赛规则处理。
0.51346、0.51675 是原已提交文件的公开分数；本次没有新增提交或新增成绩。
协议核对通过不代表预测边界一定正确，也不保证最终隐藏集分数或排名。

