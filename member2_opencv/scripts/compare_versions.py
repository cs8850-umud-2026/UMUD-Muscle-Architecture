"""Paired v1/v2 evaluation on the SAME reviewed records; no parameter selection."""
import argparse,html,importlib.util,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from PIL import Image,ImageDraw
from umud_cv.data import Resolver,aligned_target,digest,key,load_mask,load_reviews,metrics,read_csv,write_csv
from umud_cv.pipeline import load_gray


def render(prediction,dataset,shape,width=3):
    mask=np.zeros(shape,np.uint8)
    if dataset=='Aponeurosis' and prediction.get('aponeurosis_polylines'):
        for path in prediction['aponeurosis_polylines']:cv2.polylines(mask,[np.rint(path).astype(np.int32)],False,255,width)
    else:
        lines=prediction['aponeuroses'] if dataset=='Aponeurosis' else prediction['fascicles']
        for x1,y1,x2,y2 in lines:cv2.line(mask,(round(x1),round(y1)),(round(x2),round(y2)),255,width)
    return mask>0


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results-prefix',default='results/final_');p.add_argument('--output',default='results/version_comparison');a=p.parse_args()
    out=Path(a.output)
    if out.exists():raise SystemExit('Choose a new output folder')
    out.mkdir();(out/'images').mkdir();cv2.setNumThreads(1)
    spec=importlib.util.spec_from_file_location('frozen_umud_v1',Path('versions/v1/umud_cv/pipeline.py'))
    legacy=importlib.util.module_from_spec(spec);sys.modules[spec.name]=legacy;spec.loader.exec_module(legacy)
    old_cfg=json.loads(Path('versions/v1/configs/selected.json').read_text());reviews=load_reviews('manifests/alignment_verified.csv')
    resolver=Resolver('data/raw');records=[];cards=[];reproduction_errors=[]
    for split in ['train','validation']:
        root=Path(a.results_prefix+split);samples={key(r):r for r in read_csv(root/'samples_used.csv')}
        new_metrics={key(r):r for r in read_csv(root/'metrics.csv')}
        historical={key(r):r for r in read_csv(f'versions/v1/reference_metrics/{split}_metrics.csv')}
        predictions={}
        for line in (root/'predictions.jsonl').read_text().splitlines():
            r=json.loads(line)
            if key(r) in reviews:predictions[key(r)]=r
        for k,review in reviews.items():
            if k not in samples:continue
            sample=samples[k];gray=load_gray(resolver.get(sample['image_path']))
            target=aligned_target(load_mask(resolver.get(sample['mask_path'])),gray.shape,review)
            old,images=legacy.predict(gray,old_cfg);new=predictions[k];row=new_metrics[k]
            oldmask=images[sample['dataset'].lower()]>0
            newmask=cv2.imread(str(root/'masks'/sample['dataset'].lower()/f"{row['sample_id']}.png"),cv2.IMREAD_GRAYSCALE)>0
            m1=metrics(oldmask,target);m2=metrics(newmask,target)
            c1=metrics(render(old,sample['dataset'],gray.shape),target);c2=metrics(render(new,sample['dataset'],gray.shape),target)
            cohort='training' if split=='train' else ('additional_validation' if review['review_id'].startswith('new_') else 'original_validation')
            record=dict(dataset=sample['dataset'],filename=sample['filename'],sample_id=row['sample_id'],split=split,cohort=cohort,v1_status=old['status'],v2_status=new['status'],
                        v1_dice=m1['dice'],v2_dice=m2['dice'],dice_change=m2['dice']-m1['dice'],v1_iou=m1['iou'],v2_iou=m2['iou'],
                        v1_tolerant_precision=m1['tolerant_precision'],v2_tolerant_precision=m2['tolerant_precision'],v1_tolerant_recall=m1['tolerant_recall'],v2_tolerant_recall=m2['tolerant_recall'],
                        common_original_3px_v1_dice=c1['dice'],common_original_3px_v2_dice=c2['dice'])
            records.append(record)
            if historical.get(k,{}).get('dice'):reproduction_errors.append(abs(float(historical[k]['dice'])-m1['dice']))
            assert abs(float(row['dice'])-m2['dice'])<1e-12
            rgb=cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB);panels=[]
            for mask,color in [(None,None),(target,(255,30,30)),(oldmask,(245,180,0)),(newmask,(30,235,80))]:
                image=rgb.copy()
                if mask is not None:
                    visible=cv2.dilate(mask.astype(np.uint8),np.ones((3,3),np.uint8))>0 if mask is target and sample['dataset']=='Fascicle' else mask
                    image[visible]=(image[visible]*.3+np.array(color)*.7).astype(np.uint8)
                panels.append(image)
            canvas=Image.new('RGB',(1800,680),'white');draw=ImageDraw.Draw(canvas)
            titles=['Original','Target (red)',f"v1 Dice {m1['dice']:.4f}",f"v2 Dice {m2['dice']:.4f}"]
            for i,(image,title) in enumerate(zip(panels,titles)):
                im=Image.fromarray(image);im.thumbnail((440,620));canvas.paste(im,(450*i,40));draw.text((450*i+5,8),title,fill='black')
            name=f"{row['sample_id']}.jpg";canvas.save(out/'images'/name,quality=88)
            cards.append((cohort,f'<figure><img src="images/{name}"><figcaption>{html.escape(cohort+" / "+sample["dataset"]+" / "+sample["filename"])} · ΔDice {record["dice_change"]:+.4f}</figcaption></figure>'))
    assert len(records)==72 and max(reproduction_errors)<1e-12
    summary=[]
    for cohort in ['training','original_validation','additional_validation','all_validation']:
        for dataset in ['Aponeurosis','Fascicle']:
            group=[r for r in records if r['dataset']==dataset and (r['cohort']==cohort or cohort=='all_validation' and r['split']=='validation')]
            fields=['v1_dice','v2_dice','dice_change','v1_iou','v2_iou','common_original_3px_v1_dice','common_original_3px_v2_dice']
            summary.append(dict(cohort=cohort,dataset=dataset,n=len(group),**{k:float(np.mean([r[k] for r in group])) for k in fields},improved=sum(r['dice_change']>1e-12 for r in group),worsened=sum(r['dice_change']< -1e-12 for r in group),tied=sum(abs(r['dice_change'])<=1e-12 for r in group)))
    write_csv(out/'paired_metrics.csv',records);write_csv(out/'summary.csv',summary)
    (out/'summary.json').write_text(json.dumps({'groups':summary,'historical_v1_reproduction_max_abs_difference':max(reproduction_errors),'review_count':72,'frozen_config_sha256':digest('configs/selected.json'),'v1_source_sha256':digest('versions/v1/umud_cv/pipeline.py'),'limitations':['Exploratory, non-expert alignment review.','Historical validation informed development goals; not an untouched final holdout.','Additional validation labels reviewed after config freeze; no prediction-based sample selection.','No official score, no subject-level generalization claim.']},indent=2)+'\n')
    header='''<!doctype html><meta charset="utf-8"><title>UMUD v1 vs v2</title><style>body{font:16px/1.6 system-ui;margin:35px auto;max-width:1800px;padding:20px;color:#193041}table{border-collapse:collapse;width:100%}td,th{padding:10px;border-bottom:1px solid #ccd}img{width:100%}figure{margin:30px 0}aside{background:#fff5df;padding:20px}</style><h1>旧版 v1 与改进版 v2：同一样本配对比较</h1><aside>训练 24 个样本；验证原子集 24 个 + 新增子集 24 个。均为 Codex 有限目视对齐检查，并非专家认证。旧验证结果曾被观察，因此是开发期对比，不是全量、独立最终精度证明。所有已评分样本均展示，包含下降的例子。</aside>'''
    table='<table><tr><th>子集</th><th>结构</th><th>N</th><th>v1 Dice</th><th>v2 Dice</th><th>变化</th><th>改善 / 下降 / 持平</th></tr>'
    for r in summary:table+=f'<tr><td>{r["cohort"]}</td><td>{r["dataset"]}</td><td>{r["n"]}</td><td>{r["v1_dice"]:.4f}</td><td>{r["v2_dice"]:.4f}</td><td>{r["dice_change"]:+.4f}</td><td>{r["improved"]} / {r["worsened"]} / {r["tied"]}</td></tr>'
    table+='</table><p>同为工作分辨率 3 像素线宽，原图宽度仍受 ROI 缩放影响。summary.csv 另外报告双方统一为原图 3 像素时的控制比较。Fascicle 红色标签仅为便于观看加粗；评分使用原始标签。</p>'
    body=''
    for cohort in ['original_validation','additional_validation','training']:body+=f'<h2>{cohort}</h2>'+''.join(card for c,card in cards if c==cohort)
    (out/'report.html').write_text(header+table+body,encoding='utf-8')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
