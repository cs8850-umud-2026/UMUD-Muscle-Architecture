UMUD 截止前最后一轮：方向和测量方法对照
日期：2026-11-13，美东时间

一、这轮实际做了什么

继续保留已提交且已选中的两个版本：0.51346（腱膜集成）和 0.51675（翻转 TTA）。
本次没有操作 Kaggle 的选择框，没有上传、删除或替换任何提交。

实际新增测试了三种测量方法：
1. 多个肌束阈值之间的方向一致性。
2. 不依赖 Tam 肌束方向的原图纹理方向估计（结构张量）。
3. 原图纹理方向与 Tam 方向之间的保守结合。

三种方法都完成了 34 张公开诊断图和 309 张竞赛测试图的计算。
新方法均未通过事先设定的本地改进门槛，不建议用它们替换已有最佳提交。
本次没有重新训练 U-Net 或 SegFormer；权重、腱膜模型、标尺和已有范围都保持冻结。
这是一轮新的后处理实验，并非又训练了一组网络。

我们另外从概率缓存和冻结掩膜重新计算了上轮两个 threshold=0.15 候选，
结果与上轮文件逐字节一致。它们仍是当前最值得由用户手动试提交的两个候选。
本包没有把旧候选伪装成这轮新方法的成果。

二、是不是 Tam 的部分太弱

现有证据不能支持这个判断。
Tam 负责提供肌束分割，最后的 PA、FL、MT 还依赖腱膜定位、区域选择、标尺和线段几何。
分割 Dice、最终测量误差、公开排行榜分数是不同指标，不能用某个 Dice 数值给成员表现下结论。
之前新训练的 SegFormer 和其他网络没有胜过原来的完整流程；本轮不依赖 Tam 方向的纹理方法也明显变差。
这些结果支持保留目前经过测试的有效部分，但不能证明 U-Net 普遍优于 Transformer。
之前的新旧网络比较还受训练图像重复、历史模型见过部分验证数据、初始化和训练条件差异影响。

我们对本地误差作了分解：
34 张诊断集上，原流程的 PA MAE=1.46334 度，FL MAE=4.37759 mm，MT MAE=0.49884 mm。
按官方公式的主要项，PA、FL、MT 对本地总分的贡献约为 0.08130、0.12160、0.05543。
FL 在这组数据上贡献最大（约 47%）；在筛掉已知重叠的 14 张中，PA 和 FL 贡献接近。
这只是局部诊断，不是对隐藏测试集错误来源的判断；用户报告的第 393 名也不能单独解释哪个模型有问题。

三、方法定义与冻结的实验规则

实验参数在读取这轮新方法的诊断结果前保存到 inputs/experiment_plan.json，
其哈希记录在 reports/plan_lock.json；没有根据新方法成绩继续改阈值、融合权重或取样位置。

A. threshold_consensus
  对同一个冻结 Tam 概率图使用 0.10/0.15/0.25/0.35 四个阈值。
  在原来选定的腱膜对之间提取方向一致的肌束线。
  至少三个阈值的方向在 8 度内相互支持，才采用一致方向的中位数。
  使用 0.15 阈值的肌束线中心重新求上下腱膜交点。
  无法形成有效新测量时保留上轮 0.15 固定腱膜对候选的输出。

B. image_tensor
  使用原图的局部梯度和其空间平均，估计纹理延伸方向；不训练新网络。
  灰度归一化、等比例缩至最长边最多 768 像素，纠正取整后的横纵缩放比例。
  导数预平滑 sigma=1.2，结构张量平均 sigma=4，最低方向一致性为 0.35。
  在固定腱膜共同区间内部 80% 宽度、15%–85% 肌肉厚度范围内统计方向。
  方向直方图步长 1 度，峰周围 5 度的支持质量至少占 20%。
  使用三个肌肉中间位置作为线段锚点，求与上下腱膜的交点来得到 PA/FL。
  这是本轮对“换一种非 U-Net 方法”的具体对照；仍依赖冻结腱膜定位和物理标尺。

C. guarded_tensor_hybrid
  仅当纹理方向和 0.15 肌束方向相差不超过 6 度、峰支持不低于 30%、
  且至少两个空间分区方向相符时，使用 75% 肌束方向 + 25% 纹理方向。
  使用同一组肌束中心求交点，其余条件不满足时保留原候选。
  即使这种结合比较保守，本轮最终测量仍然退步。

所有三个新方法的 MT 在 309 张测试图上都与 0.51346 原版逐项相同。
新方法可能改变 PA/FL，不能把方向更平滑等同于长度更准确。

预先设定的进入建议提交目录条件：
  同时优于原版的 34 张、14 张诊断分数，且均衡分比上轮固定腱膜对候选改善至少 2%。
  三种新方法均未满足。选择结果在计算测试图新方法输出之前锁定。
  测试集没有真值，不能利用测试图差异大小来重新挑选胜者。

四、实际本地结果（越低越好；不是 Kaggle 分数）

方法                         34 张分数    14 张分数    两组均衡分
已得分 0.51346 的原流程       0.258323     0.163603     0.210963
上轮阈值 0.15，自动腱膜配对   0.229110     0.145391     0.187251
上轮阈值 0.15，固定原腱膜对   0.232249     0.145391     0.188820
本轮跨阈值方向一致性         0.268543     0.162000     0.215272
本轮保守纹理方向结合         0.351678     0.217204     0.284441
本轮纯图像纹理方向估计       0.865415     0.708559     0.786987

均衡分是 34 张与 14 张分数的等权平均；14 张是 34 张的子集，二者不是两个独立验证集。
沿用之前的候选比较规则，不能把该均衡分当作新的独立统计估计。
完整每项 MAE 在 reports/benchmark_metrics.csv，图在 figures/local_comparison.png。

上轮两个 0.15 候选相对原流程的均衡分改善约 11.24% 和 10.50%。
这不等于公开分数会按相同比例下降。
14 张数据上的配对重采样区间仍跨过零；我们已重复使用这些诊断数据，
还存在多候选选择和未知受试者相关性，因此这些区间只能描述样本，不能证明泛化提升。
本轮没有新增独立的专家标注集，也没有取得隐藏测试真值。

五、最值得尝试的两个提交文件

01：submissions/submission_01_prior_threshold015_free.csv
  与上轮 candidate_01_frozen_tam_threshold_frozen.csv 完全相同。
  保留 Tam 权重，将阈值从 0.25 改为已由本地开发诊断选定的 0.15。
  腱膜模型不变，但几何配对可随着肌束支持变化。
  相对 0.51346：280 张 PA、298 张 FL、8 张 MT 变化。
  MT 最大变化约 2.8418 mm；FL 最大变化约 42.7660 mm。
  本地均衡分较优，但不同肌肉层的自动选择仍有不确定性。

02：submissions/submission_02_prior_threshold015_locked.csv
  与上轮 candidate_10_frozen_tam_threshold_locked_pair.csv 完全相同。
  同样使用 Tam 阈值 0.15，并沿用旧腱膜配对；309 张 MT 与 0.51346 逐项相同。
  相对 0.51346：283 张 PA、303 张 FL 变化，MT 无变化。
  本地分数略逊于 01，但可以更单独地观察肌束方向/长度改进的作用。

两份都重新从冻结概率与掩膜运行过，见 reports/prior_candidates_recheck.json。
每份均有 309 个不重复且顺序一致的 image_id，列为 image_id,pa_deg,fl_mm,mt_mm，数值有限并符合原范围。
这两份是既有候选的重新核验，并非本轮三种新方法生成的优胜者。
刚才读取的 Kaggle 提交列表只显示较早的六份文件，没有显示这两个候选；
如果你已经在别的时间提交过相同文件，请不要重复提交。可用 SHA256 确认文件身份。

01 SHA256：282092b4c5131b169dce0f342f3dafdd6506e399af1a6d32c4bbafa3c2628feb
02 SHA256：53dfa5435b257892561b1d8a70497ab69de72d964a97103140ff9097afb2e02d

六、临近截止时怎么使用

1. 保持当前已选中的 0.51346、0.51675 不动。
2. 如果上述两份没有提交过，且页面还有当天提交次数，可以由你手动先提交 01，再提交 02。
3. 等实际成绩出来再决定是否调整最终选择；本次没有替你改变任何选择。
4. 不建议提交 research_outputs/ 下这轮表现较差的三个新方法。
5. 截止前再次查看 Submissions 的两份勾选和 2/2 状态。

本次对话页面显示比赛截止为 2026-11-14 18:00 美东时间；以 Kaggle 实时页面为准。
当前公开分数用于参考，最终隐藏集仍可能重新排序。
我们没有证据保证能达到 0.4，也不能因为名次是 393 就断言某个组员的工作不合格。

七、可复制的提交说明

01：
Frozen Tam fascicle U-Net at threshold 0.15 with the existing aponeurosis ensemble, automatic ruler calibration, and consensus line geometry. Threshold selected using local development diagnostics. Automatic boundary pairing and existing fallbacks retained. All 309 images; no test labels or manual per-image edits.

02：
Frozen Tam fascicle U-Net at threshold 0.15 with the existing aponeurosis ensemble and retained baseline boundary pairing. All 309 muscle-thickness predictions match the frozen baseline; pennation angle and fascicle length use the updated fascicle threshold. Automatic calibration and existing fallbacks retained; no test labels or manual per-image edits.

八、文件夹结构

reference/：原来两份最佳提交，以及上轮两个 0.15 候选的原文件，保持不变。
submissions/：仅放两份本次建议考虑提交的文件，均为重新核验过的上轮候选。
research_outputs/：三种新方法及对照的全部输出；未通过本地门槛的新方法仅用于研究记录。
inputs/：预先冻结的实验计划、局部专家真值与标尺、上下腱膜线、原版对照。
features/：从真实图像和冻结概率图提取的阈值肌束线和纹理方向，供离线重放。
reports/：完整指标、逐图预测差异、选择锁定记录、输入哈希、真实运行日志、合成测试和交付核验。
figures/：本地指标和误差贡献的 PNG/PDF 图。
code/：新方法、完整实验流程、原候选复算、合成测试和图表程序。

本包不包含原始 Kaggle 图像、神经网络权重或大概率缓存。
从随包提取特征重放计算不需要上述外部文件；从原图完整提取特征或复算旧候选，
需要本机已有的 UMUD_RoadTo040_2026-11-09、UMUD_Optimization_Suite_2026-11-08、UMUD_Member2_OpenCV 数据目录。
这些依赖是明确保留的，不应声称本包单独包含从原始图像运行所有神经网络的完整环境。

九、复现命令

使用现有环境：
  /path/to/umud_workspace/UMUD_Improvement_AB_2026-11-07/.venv/bin/python
目录名包含空格，实际命令需将 Python 路径及脚本路径放在双引号里。

在本包目录下，以该 Python 运行：
  python code/check_methods.py
  python code/run_round.py replay

完整重新提取（需要上述本地依赖）：
  python code/run_round.py prepare
  python code/run_round.py benchmark
  python code/run_round.py test
  python code/recheck_prior_candidates.py
  python code/make_report.py

所有输出写入本包目录，不覆盖旧实验目录；replay 会重写本包的报告和提交文件。
从特征重放会确定性地重新进行同样的本地排名和导出，没有新的参数搜索。
requirements.txt 记录本次核心环境；完整旧候选复算依赖原神经网络实验环境中的包。

十、方法来源与解释边界

结构张量定义参考官方文档：
https://scikit-image.org/docs/stable/api/skimage.feature.html#skimage.feature.structure_tensor
本轮用 OpenCV/NumPy 自行实现局部梯度外积和方向统计，没有复制网页实现或下载新模型。
该文档只说明数学工具，不证明它适合本比赛；有效性由本轮实验检查，结果为未胜出。

比赛评分公式来源：
https://www.kaggle.com/code/paulritsche/umud-score
沿用已核验的 v9：PA/FL/MT 以 6 度/12 mm/3 mm 归一化后等权平均，另有极小次级项。
本地真值来自公开专家诊断数据，不能据此推算真实排行榜分数。

本次没有新模型或方法显示可靠胜出；最合理的临近截止行动是验证已有两个候选的真实成绩，
同时保留已得分版本，而不是把更复杂的方法默认当成提升。
