from project import *
import html,platform
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def table(records,fields):
    out='<table><thead><tr>'+''.join('<th>'+html.escape(label)+'</th>' for key,label in fields)+'</tr></thead><tbody>'
    for r in records:
        out+='<tr>'+''.join('<td>'+html.escape(str(r.get(key,'')))+'</td>' for key,label in fields)+'</tr>'
    return out+'</tbody></table>'
def main():
    registry=json.loads((R/'submissions/candidates.json').read_text());ranking=json.loads((R/'experiments/measurement_selection_locked.json').read_text());audit=rows(R/'reports/audit_summary.csv');dev=rows(R/'reports/development_thresholds.csv');data=json.loads((R/'reports/data_audit.json').read_text());summaries=[json.loads((R/'experiments'/s['name']/'summary.json').read_text()) for s in PLAN['models']];ref=next(x for x in ranking if x['policy']=='reference_0.51346');top=registry[0];winner=top['local_diagnostic'];gain=(ref['balanced_diagnostic_objective']-winner['balanced_diagnostic_objective'])/ref['balanced_diagnostic_objective']
    from family_summary import summarize
    families=summarize();new_names={s['name'] for s in PLAN['models']};new_best=max((f for f in families if f['family'] in new_names),key=lambda f:f['local_gain_percent']);architecture_conclusion=f"新训练模型中，本地测量最好的是 {new_best['family']}；相对旧参考的改善率为 {new_best['local_gain_percent']:+.2f}%（负数表示更差）。新模型表格按每组最好的几何/TTA 设置比较，仍是重复使用的本地诊断数据。"
    refit=json.loads((R/'reports/refit_decision.json').read_text()) if (R/'reports/refit_decision.json').exists() else {}
    if refit.get('status')=='complete':summaries.append(json.loads((R/'experiments'/refit['refit_name']/'summary.json').read_text()))
    total_epochs=sum(s['actual_epochs'] for s in summaries);train_minutes=sum(s['seconds'] for s in summaries)/60
    conclusion=(f'本地诊断综合比较中，第一候选比冻结参考降低约 {gain*100:.2f}%。这不是排行榜改善幅度。' if gain>0 else f'本地诊断综合比较中，最优新候选仍未超过冻结参考（相对变化 {gain*100:.2f}%）。新模型不能作为已验证升级版。')
    header=f'''UMUD 冲刺 0.4：本地实验与提交候选｜2026-11-09

完成状态：六组主实验及实际执行的追加训练合计完成 {total_epochs} 个 epoch，总训练耗时约 {train_minutes:.1f} 分钟（不含推理、诊断、准备）。已生成 {len(registry)} 份完整 309 行新候选。没有向 Kaggle 提交。
现有已知 Public Score：0.51346，来源为 Han 此前提交截图；本次没有再次查询排行榜。目标 0.4 是研究目标，不是本次已经达到的成绩。新候选 Public/Private Score 均未知。
{conclusion}
{architecture_conclusion}
优先查看的实验候选：{top['file']}。它按事先固定的本地开发诊断规则选择，使用 {top['policy']['name']}，阈值 {top['policy']['threshold']}，几何方法 {top['geometry']}。

一、你拿到文件夹以后先看什么
1. START_HERE.html：可点击的结果入口、候选与指标表。
2. README.txt：完整方法、限制和复现说明。
3. submissions/：只把 candidate_*.csv 上传到 Kaggle；不要上传权重、图像、报告或 candidates.json。reference_0.51346.csv 是保存的旧参考，不需要重复提交。
4. 六组训练、未成功的方向、全部开发/审计结果都保留；结果不好的 SegFormer 也不会被隐藏。
5. 文件夹含本地实验材料；不是已经发布到 GitHub，也没有修改 Tam 的仓库。

二、先保护旧版本
旧参考 CSV 的 SHA256：010de4c7aca0d0c57a640e80525352ff0ffd0bc09651423c76e1f7c7391dde7a。
reference/ 中保留生成参考所需的冻结掩膜、标尺、原代码、模型权重、A2 兜底与公开诊断集。导出候选前从冻结输入重算了全部 309 行，逐值核对与旧参考一致。此前 UMUD_Optimization_Suite_2026-11-08 与 UMUD_Tam_Update_Review_2026-11-09 保持原样。
所有新候选维持原腱膜融合、标尺与生理界限。肌束模型与几何改进单独记录。比例为 0.5 原小型腱膜 U-Net 翻转 TTA + 0.5 ResNet34 腱膜 U-Net 翻转 TTA，概率阈值 0.5。

三、数据分组与泄漏检查
可用肌束数据 1045 对，重新合并原 candidate_group、相同像素哈希、连续编号每 50 张的分组，整个连通组一起分配。最终训练 {data['counts']['train']}、开发 {data['counts']['development']}、审计 {data['counts']['audit']}；三者的像素哈希、原相似组、新保守组交集均为零。
注意：这是来源信息缺失下的保守代理分组，不是经过确认的受试者分组。共有 8 个连通组，最大的 755 条记录组用于训练（实际 412 幅不同的解码图像）；独立组数量很少，不能把 145 张审计图理解为 145 个独立受试者。
新模型仅用训练组更新权重；开发组选择 checkpoint 和阈值。先锁定概率融合和测量候选，再评估审计组；audit_selection_lock.json 记录锁定文件哈希。没有据审计表现重新调参数。
历史 Tam 模型训练时见过新开发组中的 {data['old_tam_training_exposure']['development']} 张、审计组中的 {data['old_tam_training_exposure']['audit']} 张。因此与历史 .51346 的比较是历史参照；用于公平架构对照的是本轮相同分组重新训练的 unet_control。历史数据本身也曾用于项目开发，不能称为真正全新外部测试。
原始肌束数据共 2761 对：其中 5 对为空标注，已独立核对并记录 raw_manifest_omissions.json；1045 对进入本轮分组；另外 1711 对图像和标注尺寸不一致，已经逐个盘点并按尺寸模式保存。没有找到足够可靠的原始坐标变换证据，恢复数量为 0。没有用任意缩放、对着模型输出配准或手工修改测试答案来增加数据。

四、实际训练的六组模型
unet_control：与 Tam 相同的小型 U-Net，从随机初始化训练；0.5 BCE + soft Dice。
unet_topology_direction：同类 U-Net，加软骨架连续性损失和方向辅助输出。
resnet34_topology_direction：ImageNet 初始化的 ResNet34 编码器 U-Net，使用同样增强目标。
segformer_b0_topology_direction：Hugging Face Transformers 的 Apache-2.0 SegFormer 实现，MiT-B0 结构，从随机初始化训练；解码通道 128，输出插值回 512。最终训练与提交候选未使用 NVIDIA 受非商业条款限制的实现或预训练权重；早期环境探测不计入正式训练。
segformer_pvtv2_b0_topology_direction：Apache-2.0 的 ImageNet PVTv2-B0 编码器 + SMP SegFormer 解码器，解码通道 128。它是预训练 Transformer 分割对照，但编码器不是原论文 MiT，不能把两者混称为同一模型。
resnet34_imagebalanced_topology_direction：与 ResNet34 增强模型相同设置，但训练按图像哈希出现次数的倒数加权抽样，每轮有放回抽取 755 条。755 条训练记录实际对应 412 幅不同的解码图像；保留不同标注，仅减少高频重复图的权重。这组在分割开发阶段追加，未使用最终 benchmark 或审计选择。
公共训练设置：512×512；batch 4；seed 42；AdamW，weight_decay 1e-4；梯度范数上限 5；余弦学习率调度。小 U-Net 初始学习率 1e-3，其他模型 3e-4。最多 30 epoch，最少 20 epoch 后连续 8 轮无改善可早停。
预处理：灰度通道平均、1/99 分位归一化、uint8、PIL 双线性 512×512；掩膜最近邻。非小型 U-Net 模型额外用 (x−0.449)/0.226 标准化。训练增强为随机水平翻转、gamma 0.85–1.15 和标准差 0.01 噪声。
增强损失：0.5 BCE + soft Dice + 0.15 连续性项 + 0.1 方向项。连续性项通过软骨架计算；方向标注由训练掩膜的细长连通块 PCA 派生，输出 cos(2θ)、sin(2θ)，只在可靠标注像素监督。翻转时正弦分量变号。方向是辅助目标，并非新的专家 PA 标签。
为了保持一次比较可解释，增强模型同时改变了训练目标和输出头；不同架构还有不同初始化，不能把所有差异归因于单一因素。本轮未做多随机种子重复训练。训练结果支持这组具体协议，不代表任何架构的理论上限。

五、如何选模型、阈值与融合
训练期间用开发集在 0.25/0.45 两个阈值的平均网格 Dice 选择 checkpoint。训练完成后在原尺寸开发图上初始扫描 0.15/0.25/0.35/0.45/0.55；由于新模型的最佳阈值集中在下边界、旧模型 TTA 最佳值在上边界，在任何新模型最终测量 benchmark 和审计之前扩展一次为 0.05/0.10/0.15/0.25/0.35/0.45/0.55/0.65/0.75。窄范围初始开发结果单独保留；最终阈值按方向代理误差 + 5×(1−Dice) 选择。方向代理使用标注连通块 PCA 与预测 Hough 主方向；缺失方向记 30° 惩罚，误差截断 30°。它不是专家羽状角真值。
对照包含历史 Tam、Tam half-BCE、旧模型翻转 TTA、旧模型仅调阈值以及固定 0.25 的旧模型 TTA（在最终测量 benchmark 前加入，区分阈值变化与翻转效果；均不改旧权重）、六个新模型及各自翻转 TTA。再测试：旧模型 75% + 开发集新胜者 25%；各 50%；六新模型等权；旧模型 50% + 六新模型均分剩余 50%。另外比较开发集前两/前三种不同模型等权融合，以及旧模型 50% + 最好两种新模型各 25%；每种模型先固定自己的 TTA 选择，再按开发目标排序。比例预先固定，没有通过排行榜拟合。
另对开发集选出的最好新模型运行 512/768 两种分辨率的等权概率融合，沿用该模型的 TTA 选择，仅在开发集重新选择阈值；不使用方向头进行混合尺度修正，不根据测试图单独改尺度。记录见 experiments/inference_variants.json。
每个策略再经过以下几何对照：frozen（原共识方法）、probability_refine（概率脊线精修）、locked_pair（沿用冻结基线选择的腱膜对）、locked_probability_refine（两者结合）。有方向头的非翻转单模型额外测试 aux_direction；没有把未翻转方向头混进翻转预测。
概率精修在原检测线周围的窄带内按概率计算中心，稳健拟合直线，角度变化超过 5° 则保留原线。方向头转换回原图时校正长宽缩放；方向偏离原线超过 8° 时保留原线。所有规则统一作用于图像，没有按测试 ID 特判。
初始概率缓存曾用 float16，发现阈值边缘变化会影响 Hough 后，已切换为 float32 并重跑。cache/probabilities_fp16_pilot 是停用的早期缓存，最终结果不使用它。本次新增肌束概率缓存为 float32；reference/cache/ 中旧腱膜概率缓存保持原版精度不变，以复现旧参考。冻结 Tam 对照在诊断集和测试集直接使用原始掩膜，以避免数值抖动被算作改进。

六、官方公式与本地分数的区别
已在浏览器核对主办方 UMUD_score 第 9 版（kernel version 307798454）：
主分数 = (MAE_PA / 6 + MAE_FL / 12 + MAE_MT / 3) / 3。
完整分数另加 1e-6×同样归一化的 MedAE 均值，以及 1e-9×同样归一化的 RMSE 均值；按图像评估。
code/official_metric.py 独立实现该公式，并检查零误差、单位容差和单目标缩放案例。公式来源：https://www.kaggle.com/code/paulritsche/umud-score。
本地使用公开 benchmark 的专家均值作真值。原数据 35 张，其中 1 张固定基线缺少完整结果，不纳入相同比较；报告全部 34 张与剔除 20 张已知重叠后的 14 张。两组都是此前反复使用的开发诊断，不是未见过的外部测试，也不能代表 Kaggle 隐藏数据。
最终本地排序取 34 张与 14 张官方公式诊断分数的等权平均。保留原 PA/FL/MT MAE、兜底次数及旧相对误差列，防止一个综合值掩盖局部退步。这个等权平均是候选选择规则，不是 Kaggle 评估单位。
首选相对参考的主分数差，34 图配对重采样区间约为 [-0.0542, -0.0065]；14 图约为 [-0.0490, +0.0101]，后者跨过零。加上数据重复使用、组间相关和多候选选择，不能据此宣称已证明泛化提升，更不能当作 Kaggle 置信区间。
0.51346 → 0.4 需要主分数降低约 0.11346。若只改善一个指标，约等价于 PA MAE 减少 2.04°，或 FL MAE 减少 4.08 mm，或 MT MAE 减少 1.02 mm；这只是公式换算，不是对隐藏误差或可达性的估计。

七、边界、兜底与标尺
PA 固定范围 5–45°，FL 30–200 mm，MT 10–50 mm；FL 不小于 MT。无可用主肌束时尝试冻结局部肌束模型；仍缺失时使用同图冻结 A2 数值。每个候选均保存 audit.csv，记录原始值、最终值和兜底来源。
腱膜模型和掩膜冻结，不意味着自动选择的腱膜线对永远相同：肌束变化可能影响几何配对。首选在测试图中有 8 张 MT 发生变化；保留 locked_pair 备选用于比较沿用旧边界的结果；本次核验备选的 309 张 MT 与旧参考全部一致。没有针对这 8 张图手工覆盖数值。
毫米标尺完全冻结。此前检查发现数值拟合变化接近零，不构成修改物理单位的证据。裁剪标尺、供体标尺和像素各向同性假设仍有限制，不能因重复拟合就宣称标尺已完全正确。
外推在狭窄超声视野中很常见，标记外推不等于发现错误。所有改进均为统一算法，不手工修改某张测试图，也未使用隐藏测试标签。
冻结数值兜底和标尺表使本包可重现当前 309 图结果。推广到新数据时需要重新自动标定并运行冻结基线生成兜底，不能把这里的 image_id 表直接当成通用推理方法。

八、结果文件导航
submissions/candidates.json：每个 CSV 的模型、阈值、几何配置、哈希、角色、本地结果及公开成绩 null。
experiments/<模型>/history.csv 与 summary.json：实际 epoch、开发指标、耗时、权重校验和。
checkpoints/：六个新模型及 Tam half-BCE 权重；reference/checkpoints/：冻结模型权重。
reports/development_thresholds.csv：开发集阈值选择；development_per_image.csv：逐图证据。
reports/audit_summary.csv 与 audit_per_image.csv：锁定后审计结果，不据此重调参数。
reports/model_family_best_measurements.csv：每组模型在最终测量上的最好配置及与旧参考的差距。
reports/benchmark_all_measurements.csv 与 benchmark_ranking.csv：全部几何/模型组合的测量结果和本地官方公式分数。
reports/baseline_geometry_diagnosis.csv、test_failure_risk_audit.json：旧版本坏例及测试风险标记。
reports/diagnostic_paired_uncertainty.csv：同图配对的 5000 次图像重采样区间，候选减参考，负数表示更好。仅用于描述；由于候选在同批诊断数据上选择、受试者相关性未知，它不代表排行榜置信区间，也未用于重新排序。
reports/data_audit.json、excluded_alignment_inventory.csv：分组、泄漏检查和尺寸不匹配盘点。
experiments/test/<候选>/：逐图几何与兜底记录；masks/<候选>/：原图尺寸预测掩膜。
figures/：训练曲线、结果比较与坏例示意。图中涉及比赛图像的材料仅供比赛参与团队内部使用。
cache/：可重新生成的训练缓存和概率图，体积较大；ZIP 不包含顶层 cache/ 中这些可重建缓存。reference/cache/ 中的冻结腱膜诊断概率是复现依赖，随包保留；两者不要混淆。
reference/：冻结对照所需材料；code/：本轮独立代码；logs/：运行记录。
requirements.txt、reports/runtime.json：实测环境版本。

九、如何本地重现
完整文件夹的默认数据位置为同级 UMUD_Member2_OpenCV/data/raw。其他位置请设置环境变量 UMUD_DATA_ROOT。
使用 Python 3.12 和 requirements.txt 建立环境；Mac 可使用 MPS，CPU 也可运行但训练慢。本次使用现有 UMUD_Improvement_AB_2026-11-07/.venv/bin/python；不要把 .venv 拷贝到另一台机器。
从头或继续：python code/run_all.py。它依次盘点数据、检查几何、训练、推理、开发选择、诊断排序、审计和导出。已完成且有 summary.json 的训练会跳过；没有完整 summary 的中断模型会从头训练。
仅按已保存权重重新推理：python code/infer.py --device cpu。后续建议使用 run_all.py 完成依赖顺序；它会跳过已完成训练。单独重做选择会覆盖锁定文件，务必先复制整个实验包作为新实验，不要把重调结果混入本次审计。
用于本轮并行调度的 pipeline.py 只等待训练并顺序执行有限任务，不是定时服务。不要单独运行它而不启动训练，否则会等待缺失的训练结果。
预测精度与软硬件可能导致极少量边界像素变化，Hough 对此敏感；提交文件已固定并附哈希。需要严格重现本次输出时保留当前概率缓存、掩膜和版本环境；ZIP 省略可重建缓存，重新推理不承诺跨硬件逐字节一致。

十、提交和 GitHub
Kaggle 提交由 Han 自己完成。规则页面本次显示每天最多 5 次提交，最终可选 2 份；没有必要把所有较差实验都上传。先保留 0.51346 的已知成绩，再依据本地证据决定是否测试优先候选。达到 0.4 只能由真实提交成绩确认。
比赛规则允许符合公开可获取条件的外部数据与模型；本轮部分模型使用公开 ImageNet 编码器初始化。SegFormer 使用 Apache-2.0 实现从头训练；另增 Apache-2.0 PVTv2 预训练 Transformer，避开原 NVIDIA MiT 代码/权重的非商业限制。来源和许可文本保存在 licenses/，核对记录见 reports/model_licenses.json。没有下载收费/私有外部训练数据，没有使用其他参赛者的测试答案。
GitHub 可整理 code/、reference/code/（几何工具依赖）、requirements.txt、实验计划、简化指标表、README 与权重下载说明。不要直接把整个实验目录公开推送：其中有比赛数据衍生图、掩膜、缓存、大权重和内部审查材料。Kaggle 原始数据不在本 ZIP 中；原始比赛数据访问与共享仍受比赛规则约束。
规则原文：https://www.kaggle.com/competitions/umud-challenge-muscle-architecture-in-ultrasound-data/rules。
模型实现文档：https://smp.readthedocs.io/en/latest/models.html。
SegFormer 论文：https://arxiv.org/abs/2105.15203；连续性损失参考：https://arxiv.org/abs/2003.07311。
本轮连续性实现为本地实现，训练方向标签来自现有标注；引用原方法不意味着它已经在 UMUD 上证明更优。
'''
    header+='\n十一、补充的双标注诊断\n还通过图像像素哈希找到 78 张同时有肌束和腱膜标注的图，逐像素确认两数据集图像相同（33 开发、45 审计）。以标注连通块 PCA 和腱膜边界生成 PA 与像素单位 FL/MT 目标，锁定候选后进行补充评估；没有据此改参数。结果见 reports/paired_mask_summary.csv，逐图见 paired_mask_measurements.csv。没有毫米标尺，因此报告长度相对误差，不能称官方 UMUD 分数。目标也是标注派生几何，并非新的专家直接测量；腱膜冻结模型和历史 Tam 可能训练见过这些图，不能称独立端到端测试。缺少有效几何时报告覆盖率，条件误差不隐藏失败率。\n'
    header+='\n条件追加训练：'+str(refit.get('status','未执行'))+'。只有新单模型本地诊断综合优于参考至少 2% 才追加 900 条训练记录固定 10 轮微调（包含原开发集；若父模型采用重复图降权，则延续该抽样方式）；决策在审计前，沿用父模型阈值，不用审计调参。详细记录见 reports/refit_decision.json。若未通过门槛则跳过。\n'
    header+='\n十二、从输入到三个数字，用简单的话说明\n原图先经过肌束模型，得到每个像素属于肌束的概率；腱膜模型寻找上下两条边界。几何算法在这些概率和边界之间拟合方向、交点与距离，最后用标尺把像素换成毫米。PA 是肌束与腱膜的夹角；FL 是肌束在两条边界之间的长度；MT 是上下边界的距离。模型画线更好，并不保证最后三个数都更好。\nDice 衡量预测区域和标注区域的重合程度，越高越好；Kaggle 的分数是三个测量误差经不同容差归一化后的平均，越低越好。对很细的线，位置略偏可能明显降低 Dice，但方向仍准确；相反，局部重合好也可能选错整体方向。因此本包同时报告分割、方向代理和最终测量。\n本轮首选在分割 Dice 上并非最高，但 PA/FL 测量和方向漏检更好，说明不能单凭掩膜重合度挑选比赛方案。降低阈值会保留更多较弱预测，是否有帮助必须用测量结果验证。\n本轮是界定范围内的六组模型与固定融合/几何试验，并不是穷尽所有可能架构。模型没在这次协议下获胜，不代表进一步训练、更多可靠标注或更好的来源划分也不会获胜。\n'
    header+='\n十三、这轮之后真正值得优先解决的事\n先由 Han 提交首选和固定腱膜对备选，确认真实排行榜变化。本轮大模型替换没有自动胜出，因此不建议仅因为名字更新就优先提交较差模型。\n需要更多经过核验的 PA/FL/MT 专家真值、毫米标尺和肌肉层次对应关系，建立按来源/受试者划分的验证集；现有小公开诊断集已被多次使用。\n测试变化图可看到不同方向的肌束层：阈值变化可能让算法换到另一组线，个别 FL 改变约 40 mm。这是通用几何配对的风险信号，不能在没有真值时直接判定哪组正确；本次未据此手工改答案。\n1711 对坐标不一致数据若能取得可靠裁剪/缩放记录，可能比继续盲目换架构更有价值。未取得坐标证据前不强行配准标签。\n'
    (R/'README.txt').write_text(header)
    quick=f'''先看 START_HERE.html，再看 README.txt。
旧版 reference_0.51346.csv 已原样保存，不需要重复提交。
本轮优先审阅的实验候选：{top['file']}
{conclusion}
这些新 CSV 尚未提交，真实成绩未知。不要把本地分数当排行榜分数。
每份候选都覆盖相同 309 张图。只上传 submissions/ 内选定的 CSV。
可优先比较同阈值且沿用旧腱膜对的备选（文件名以 frozen_tam_threshold_locked_pair.csv 结尾）。
不要一次把所有实验都提交；不同架构的对照文件可能明显更差。identical_predictions_to 非空的文件无须重复提交。
submissions/candidates.json 记录选择理由、权重比例、阈值、校验和及重复预测。
有任何真实提交成绩后，将它与 0.51346 比较，再决定是否替换。
ZIP 包含代码、权重、冻结对照、结果、提交 CSV 和说明；不含外部原始比赛数据和顶层可重建 cache/。
'''
    (R/'先看这里.txt').write_text(quick)
    for c in registry:
        description=f"Local research candidate: {c['policy']['name']}, threshold {c['policy']['threshold']}, geometry {c['geometry']}. Frozen A2 aponeurosis ensemble and ruler calibration; automatic line geometry and recorded fallbacks. Selected using local development/diagnostic labels; 309 images, no manual test-image edits. Public score not yet known."
        (R/'submissions'/c['file'].replace('.csv','.description.txt')).write_text(description+'\n')
    trs=[]
    for s in summaries:
        h=rows(R/'experiments'/s['spec']['name']/'history.csv');trs.append(dict(model=s['spec']['name'],epochs=s['actual_epochs'],minutes=f"{s['seconds']/60:.1f}",best_dev=f"{s['best_checkpoint_metric']:.4f}" if 'best_checkpoint_metric' in s else 'fixed last epoch'))
    role_labels={'best_local_diagnostic_candidate':'本地优先候选','geometry_or_TTA_only_control':'仅几何或翻转对照','ensemble_candidate':'融合对照','SegFormer_architecture_comparison':'SegFormer 对照','pretrained_Transformer_comparison':'预训练 Transformer 对照','pretrained_CNN_comparison':'ResNet34 U-Net 对照','duplicate_balanced_training_comparison':'重复图平衡训练','topology_direction_comparison':'连续性与方向训练','matched_split_UNet_control':'相同分组 U-Net 基准','multiscale_inference_comparison':'512/768 分辨率融合','standard_sampling_ResNet_control':'普通采样 ResNet34 对照','strong_local_alternative_locked_pair':'优先备选：沿用旧腱膜对'}
    candidate_rows=[]
    for c in registry:
        z=c['local_diagnostic'];candidate_rows.append(dict(file=c['file'],role=role_labels.get(c['role'],c['role']),score34=f"{z['all34']['official_formula_local_score']:.5f}",score14=f"{z['screened14']['official_formula_local_score']:.5f}",public='未提交 / 未知'))
    def section(t,b):return '<section><h2>'+html.escape(t)+'</h2>'+b+'</section>'
    preferred=[registry[0]]+[c for c in registry[1:] if c['role']=='strong_local_alternative_locked_pair']
    links='<p>优先考虑下面两份。其余文件主要用于研究对照，不建议把所有较差方案都提交。</p><ul>'+''.join('<li><a href="submissions/'+html.escape(c['file'])+'">'+html.escape(c['file'])+'</a> — '+html.escape(role_labels.get(c['role'],c['role']))+'</li>' for c in preferred)+'</ul>'
    links+='<details><summary>展开全部研究对照 CSV</summary><ul>'+''.join('<li><a href="submissions/'+html.escape(c['file'])+'">'+html.escape(c['file'])+'</a></li>' for c in registry if c not in preferred)+'</ul></details>'
    body=section('先看结论',f'<p>{html.escape(conclusion)}</p><p>目标 0.4；新候选真实排行榜成绩未知。旧参考 0.51346 已保留。</p>')
    body+=section('候选下载：提交由你完成',links+table(candidate_rows,[('file','文件'),('role','用途'),('score34','本地 34 图'),('score14','本地 14 图'),('public','Kaggle')]))
    body+=section('实际完成的训练',table(trs,[('model','模型'),('epochs','实际 epoch'),('minutes','训练分钟'),('best_dev','开发 checkpoint 指标')])+'<img src="figures/training_curves.png" alt="训练曲线">')
    fr=[dict(model=f['family'],score34=f"{f['local_score34']:.5f}",score14=f"{f['local_score14']:.5f}",gain=f"{f['local_gain_percent']:+.2f}%") for f in families]
    body+=section('各模型最终测量表现','<p>'+html.escape(architecture_conclusion)+'</p><p>正的改善率表示更好，负数表示更差。全部为本地诊断，不是 Kaggle 成绩。</p>'+table(fr,[('model','模型或方法'),('score34','本地 34 图'),('score14','本地 14 图'),('gain','相对参考改善')]))
    body+=section('测量比较','<p>使用官方公式，但真值来自公开诊断集。低于 0.4 的本地分数不代表 Kaggle 已达到 0.4。</p><img src="figures/measurement_comparison.png" alt="测量结果">')
    body+=section('开发集可视化','<p>各开发分组按清单顺序取首张，展示真值与预测；没有按好看的结果挑选。</p><img src="figures/development_examples.png" alt="开发集预测示例">')
    body+=section('测试图变化检查','<p>按第一候选相对旧版变化最大的六张图展示，不代表已知错误，也没有据此手动修改预测。</p><img src="figures/test_largest_changes.png" alt="测试预测变化">')
    body+=section('完整说明','<p><a href="先看这里.txt">简短入口</a> · <a href="README.txt">打开纯文本详细说明</a> · <a href="GITHUB_UPLOAD_GUIDE.txt">GitHub 整理指南</a> · <a href="reports/benchmark_ranking.csv">全部实验结果</a> · <a href="reports/audit_summary.csv">锁定后审计结果</a> · <a href="submissions/candidates.json">候选配置与校验和</a></p><details><summary>展开完整方法、限制与复现说明</summary><pre>'+html.escape(header)+'</pre></details>')
    (R/'START_HERE.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>UMUD 0.4 冲刺结果</title><style>body{font:16px/1.75 system-ui;background:#f4f6fa;color:#172b42;max-width:1200px;margin:35px auto;padding:0 20px}h1{font-size:30px}h2{font-size:22px}section{padding:20px 26px;background:white;border-radius:12px;margin:20px 0;overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px}td,th{padding:10px;border:1px solid #dfe5ed;text-align:left;overflow-wrap:anywhere}th{background:#eaf0f7}a{color:#1563b5}img{width:100%;height:auto}pre{white-space:pre-wrap;font:15px/1.8 system-ui}summary{cursor:pointer;font-weight:600}</style><h1>UMUD 本地实验：目标 0.4</h1><p>冻结参考 0.51346 · 新模型 / 几何 / 融合对照 · 未自动提交</p>'+body+'</html>')
    fig,axs=plt.subplots(3,2,figsize=(14,11))
    for ax,s in zip(axs.flat,summaries[:len(PLAN['models'])]):
        hist=rows(R/'experiments'/s['spec']['name']/'history.csv');xx=[int(r['epoch']) for r in hist];ax.plot(xx,[float(r['dev_dice25']) for r in hist],label='Dev Dice @.25');ax.plot(xx,[float(r['dev_dice45']) for r in hist],label='Dev Dice @.45');ax.set_title(s['spec']['name']);ax.set_xlabel('Epoch');ax.grid(alpha=.25);ax.legend(fontsize=8)
    for ax in axs.flat[len(PLAN['models']):]:ax.set_visible(False)
    fig.tight_layout();fig.savefig(R/'figures/training_curves.png',dpi=140);plt.close(fig)
    plotted=[ref]+[c['local_diagnostic'] for c in registry];short_names={'frozen_tam_threshold':'Tam threshold .15','blend_old50_all_new':'Old + new ensemble','segformer_b0_topology_direction':'SegFormer B0','segformer_pvtv2_b0_topology_direction':'Pretrained PVTv2 + SegFormer','resnet34_imagebalanced_topology_direction':'ResNet34, image-balanced','unet_topology_direction':'U-Net, connectivity/direction','unet_control':'U-Net, matched split','multiscale_segformer_pvtv2_b0_topology_direction':'PVTv2, 512/768 blend','resnet34_topology_direction':'ResNet34, standard sampling'};labels=['Frozen reference (public .51346)']+[f"{i+1}: {short_names.get(c['policy']['name'],c['policy']['name'])}"+(' (fixed pair)' if c['role']=='strong_local_alternative_locked_pair' else '') for i,c in enumerate(registry)];fig,axs=plt.subplots(1,2,figsize=(15,5))
    for ax,key,title in zip(axs,['all34','screened14'],['34 diagnostic images','14 screened diagnostic images']):
        v=[r[key]['official_formula_local_score'] for r in plotted];ax.barh(np.arange(len(v)),v,color=['#63758b']+['#2d8b92']*len(registry));ax.set_yticks(np.arange(len(v)),labels,fontsize=8);ax.invert_yaxis();ax.set_title(title);ax.set_xlabel('Official formula on LOCAL labels (lower better)');ax.grid(axis='x',alpha=.2)
    fig.tight_layout();fig.savefig(R/'figures/measurement_comparison.png',dpi=140);plt.close(fig)
    dump(R/'reports/final_summary.json',{'target_public_score':.4,'actual_new_public_score':None,'frozen_public_score':.51346,'training_epochs':total_epochs,'training_minutes':train_minutes,'best_local_candidate':top['file'],'local_balanced_relative_gain':gain,'candidate_count':len(registry),'submitted':False,'conclusion':conclusion})
    print('REPORT_COMPLETE',flush=True)
if __name__=='__main__':main()
