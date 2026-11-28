from pathlib import Path
import json,csv,html,hashlib
R=Path(__file__).resolve().parents[1]
v=json.loads((R/'reports/verification.json').read_text())
def tab(path,cols):
 rs=list(csv.DictReader((R/path).open())); out='<table><tr>'+''.join('<th>'+html.escape(label)+'</th>' for _,label in cols)+'</tr>'
 for r in rs:
  out+='<tr>'+''.join('<td>'+html.escape(f'{float(r[k]):.5f}' if k not in ['variant','cohort','n'] else r[k])+'</td>' for k,_ in cols)+'</tr>'
 return out+'</table>'
intro='''Tam 更新核查与固定流程对照｜2026-11-09

结论：Tam 确实完成了新的训练和多项对比实验。新权重可用，README 的验证 Dice 可以在本地基本复现；但提升很小，最终 PA/FL 测量出现退步，不建议直接替换现有公开榜 0.51346 主版本。

1. 实际交付
GitHub member3/fascicle-U-Net 分支；新权重包提交 525f26eebb326a2ad412d0078a6c0d009a315ff5（网页显示 Nov 8, 2026 6:07 PM EST），新版 notebook 提交 84939db49cd9c60989d285c4ef893a054bf5b62d。
模型结构仍为原小型 U-Net，512×512 输入；损失改成 0.5×BCE + soft Dice。保存权重：epoch 25，checkpoint_threshold 0.30。训练历史共 30 轮。交付含权重、309 张原尺寸 0/255 掩膜、训练历史、原尺寸阈值扫描、逐图指标、预测清单；所以不是仅更新 README。
训练沿用 806 张，验证 239 张；另外 1711 对尺寸不匹配数据仍待核实，不能称为已解决对齐问题。本次确认逐图验证文件与本地既有 239 张名单一致；没有新训练 manifest 或独立受试者信息可证明新的受试者级隔离，本次没有重新审计所有训练图像的重复关系。

2. 本地复核分割指标
旧模型 epoch 22 / threshold 0.25（现有比赛版本）：Dice 0.27745096，IoU 0.16318318。
旧模型 epoch 22 / threshold 0.40（与 README 公平比较）：Dice 0.28297512，IoU 0.16720233。
新模型 epoch 25 / threshold 0.25：Dice 0.27659451，IoU 0.16260528。
新模型 epoch 25 / threshold 0.40：Dice 0.28347395，IoU 0.16753117。
新模型 epoch 25 / threshold 0.45（README 推荐）：Dice 0.28383203，IoU 0.16784760。
均在同一组 239 张原始分辨率图像上计算；Dice/IoU 逐图平均。新模型 .45 的像素汇总 precision=19.7673%，recall=48.6302%；旧模型 .40 分别 19.6760%、48.8645%。这不是图像分类准确率。
新 .45 比旧 .40 的 Dice 只增加 0.0008569，125 张改善、114 张变差。图像级配对 bootstrap 95% 描述性区间约 [-0.00215, 0.00390]，包含零；帧之间可能相关，并且该验证集用于选模型和阈值，不能当独立显著性证明。
新 .45 比比赛旧 .25 提升 0.00638，但其中包含阈值变化；不能全部归功于训练改进。
本次没有在排行榜上选择或调整参数；仅复核已交付 .25 与 README .45，两者提前固定。GPU 数值误差使本地结果与 Tam 的记录有很小差别。

3. 交接发现的问题（保留原文件，未改她的仓库）
A. README 推荐 threshold 0.45，但 fascicle_threshold.json 为 0.25；其 checkpoint 字段还指向 crop512_20261108_204558，而非 half-BCE。
B. 309 张包内掩膜与新权重 .25 重算输出：平均前景 Dice 0.999676；与 .45 的前景 Dice 仅 0.841736。这是掩膜之间的一致性，不是相对真实标注的质量，强烈支持包内掩膜实际使用 .25。若要评估 README 推荐模型，必须重新导出，不能直接用包内掩膜。
C. original_size_results.csv 和 baseline_comparison.csv 是 threshold .40；original_size_threshold_sweep.csv 才包含 .45。validation_per_image.csv 和 threshold_results.csv 是 512×512 网格指标，不能与原尺寸指标混用。
D. UMUD_UNet_Complete2.ipynb 的训练曲线单元留有 val_iou 列不存在的 AttributeError；训练历史确实无该列。这不否定 checkpoint 有效，但 notebook 还不是从头到尾无错误的交付。
E. notebook 复用 OUT、CHECKPOINT_PATH、model 等状态，路径记录已经不一致；README 的启动说明仍指向旧 UMUD_UNet_Complete.ipynb。建议用明确的 checkpoint/threshold/export 清单交接，最后在干净会话运行一次。
F. 裁剪、细化和 max pooling 实验是有价值的负结果；README 自述裁剪总改善很小，细化损害 Dice。本次没有下载裁剪包重新训练/核查全部裁剪结果，因此这些仍标为作者报告。

4. 固定其余流程后的端到端对照
固定公开榜 .51346 使用的腱膜融合掩膜、自动标尺、consensus 几何、局部肌束兜底、原始 A2 数值兜底和生理边界。只更换 Tam 肌束权重及声明的阈值。
先从冻结输入重算旧版本全部 309 行，逐值与原始 .51346 CSV 一致，再产生新候选。没有覆盖、修改或删除旧版本。
公共 benchmark 原有 35 张，其中 1 张固定基线缺少完整值，不进入比较；剩余 34 张使用相同样本集合和兜底规则。因存在 20 张已知训练重叠，再报告排除它们后的 14 张。14 张仍是小型开发诊断集，不保证无其他重叠、受试者独立或代表 Kaggle 测试分布。
34 张：旧 .25 的 PA/FL/MT MAE = 1.46334° / 4.37759 mm / 0.49884 mm；新 .45 = 1.42517° / 5.05950 mm / 0.49884 mm。角度略好，长度变差。
14 张：旧 .25 = 1.20474° / 2.42633 mm / 0.26348 mm；新 .45 = 1.54198° / 4.68762 mm / 0.26348 mm；新 .25 = 1.43243° / 5.23002 mm / 0.26348 mm。两种新阈值都没有全面优于旧版。
这里的度/mm MAE 不是 Kaggle 官方综合分数。不得由这些结果推算新 public score，也不能保证新模型一定在 Kaggle 更差。现有证据不足以把它升级为主版本。
本轮静态 benchmark 的新模型预测全部重新推理，没有把旧 Tam 缓存当新结果；腱膜概率缓存保持冻结。本轮没有重跑动态视频诊断集。

5. 测试输出及如何使用
submissions/reference_public_0.51346.csv：已有成绩的冻结参考；成绩来自此前用户截图，本轮没有重新查询排行榜。
submissions/candidate_Tam_epoch25_threshold0.45.csv：按照新 README 推荐参数重新推理、合成的 309 行候选；尚未提交，没有排行榜成绩。
submissions/candidate_Tam_epoch25_threshold0.25.csv：与包内导出参数对应的审计对照；尚未提交。
不建议把新 .45 当成已确认更好的版本。若只做一次补充排行榜验证，.45 是与她推荐方法一致的候选；提交由 Han 自己决定和操作，不需要为了本地审查把两个文件都提交。
新 .45 相对旧参考：PA 294 行变化、FL 298 行变化、MT 7 行变化。测试图没有真实标签，这只是变化，不能解释成改善。MT 也可能变化，因为既有腱膜对选择使用肌束支持度；腱膜掩膜固定并不保证被选中的腱膜对总相同。

6. 文件夹导航
README.html / README.txt：本报告。
source/：从 GitHub 下载的原始 ZIP、README、notebook 及解压结果；notebook_inspection.txt 是提取供阅读的代码文本，没有执行下载的 notebook。
code/review.py：本次本地复核脚本，安全加载 checkpoint，复用已检查的模型定义与冻结测量代码。
code/make_report.py：生成本报告。
masks/new_0.25、masks/new_0.45：两组重新推理的 309 张原尺寸掩膜。
reports/validation_per_image.csv、validation_summary.csv：239 张原尺寸分割复算及汇总。
reports/benchmark_measurements.csv、benchmark_summary.csv：35 张逐图测量及 34/14 张可比较集合汇总。
reports/shipped_mask_verification.csv：包内掩膜与重新推理的对照。
reports/test_audit.csv：每张测试图的预测、肌束来源及兜底记录。
reports/verification.json：权重元数据、校验、分割配对差异、候选校验和。
reports/provenance.json：来源与固定对照协议；run.log：实际运行记录。
submissions/：旧参考与两个新候选；均为 image_id,pa_deg,fl_mm,mt_mm 的完整 309 行。
checksums.json：生成报告时本文件夹各文件 SHA256。

7. 如何复现
这个文件夹是审查与对照结果包，不是脱离既有项目的独立训练包。代码依赖同级 UMUD_Optimization_Suite_2026-11-08（冻结代码、掩膜、checkpoint、公开诊断集和概率缓存）及 UMUD_Member2_OpenCV/data/raw（比赛数据）。使用现有 UMUD_Improvement_AB_2026-11-07/.venv/bin/python 运行 code/review.py；无需训练，Mac MPS 已实测可运行。UMUD_DATA_ROOT 可指定原始数据目录。不要在其他电脑复制 .venv，应按既有项目 requirements 重建环境。若通过源码包交接，不要将 Kaggle 原始数据或未确认授权的内容公开上传。

8. 给后续训练的具体方向
保留此次实验为可复现的对照和论文消融。先统一交接配置并修好完整运行流程，再让下一轮模型同时报告原尺寸 Dice 与固定几何流程的 PA/FL 误差。当前最明显问题是肌束长度测量退步，需要看坏例的方向、连续性和与腱膜交点，而不是仅以 Dice 高 0.0008 选主模型。没有证据要求现在立即更换整个 U-Net 架构。
'''
(R/'README.txt').write_text(intro)
sections=intro.split('\n\n')
body=''.join('<section><p>'+html.escape(s).replace('\n','<br>')+'</p></section>' for s in sections)
tables='<h2>复算分割指标（越大越好）</h2>'+tab('reports/validation_summary.csv',[('variant','模型/阈值'),('n','图数'),('dice','Dice'),('iou','IoU'),('precision','Precision'),('recall','Recall')])
tables+='<h2>最终测量误差（越小越好）</h2>'+tab('reports/benchmark_summary.csv',[('cohort','样本集合'),('variant','模型/阈值'),('n','图数'),('pa_mae_deg','PA °'),('fl_mae_mm','FL mm'),('mt_mae_mm','MT mm')])
links='<p><a href="submissions/candidate_Tam_epoch25_threshold0.45.csv">下载 .45 候选（未提交）</a> · <a href="submissions/reference_public_0.51346.csv">冻结 .51346 参考</a> · <a href="reports/verification.json">核查记录</a></p>'
(R/'README.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Tam 更新审查</title><style>body{max-width:1050px;margin:40px auto;padding:0 24px;font:16px/1.8 system-ui;color:#182737;background:#f7f9fc}h1{font-size:30px}table{width:100%;border-collapse:collapse;background:white;font-size:14px}td,th{padding:10px;border:1px solid #d9e1e9;text-align:left}th{background:#eaf0f8}section{background:white;padding:2px 20px;margin:15px 0;border-radius:8px;overflow-wrap:anywhere}a{color:#165aab}</style><h1>Tam 新模型：已复核，暂不替换主版本</h1>'+links+tables+body+'</html>')
files={str(f.relative_to(R)):hashlib.sha256(f.read_bytes()).hexdigest() for f in R.rglob('*') if f.is_file() and f.name!='checksums.json'}
(R/'checksums.json').write_text(json.dumps(files,indent=2,ensure_ascii=False))
print('Report generated;',len(files),'files checksummed.')
