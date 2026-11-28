"""Generate 309-row predictions for every declared geometry/model experiment.
No leaderboard labels; missing values use the exact frozen A output per image.
"""
import argparse
from collections import Counter
from common import *
from geometry_suite import from_masks
from sweep_geometry import CONFIGS,values,bounded
from evaluate_model_suite import probability
def calculate(apo,tam,local,scale,cfg,image):
    r=from_masks(apo,tam,scale,cfg,image);r['fascicle_source']='tam'
    if r['pa_image_deg'] is None:
        alt=from_masks(apo,local,scale,cfg,image)
        if alt['pa_image_deg'] is not None:r=alt;r['fascicle_source']='local_backup'
    return r
def finalize(r,scale,reference):
    raw=values(r,scale);v=bounded(raw);flags=[]
    for k in v:
        if v[k] is None:v[k]=float(reference[k]);flags.append(k+'_A_fallback')
        elif v[k]!=raw[k]:flags.append(k+'_bounded')
    if v['fl_mm']<v['mt_mm']:v['fl_mm']=v['mt_mm'];flags.append('fl_at_least_mt')
    return v,raw,flags
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--family',choices=['geometry','model'],required=True);args=ap.parse_args();cv2.setNumThreads(2)
    configs=CONFIGS if args.family=='geometry' else json.loads((P/'experiments/model_policies.json').read_text());base={r['image_id']:r for r in rows(P/'reference_A/submission.csv')};scales={r['image_id']:r['mm_per_pixel'] for r in json.loads((P/'baseline_0.73796/calibration_final.json').read_text())};summaries=[]
    for name,cfg in configs.items():
        out=P/f'experiments/test_{args.family}/{name}';out.mkdir(parents=True,exist_ok=True);records=[];audit=[];geometry=[]
        fallback_lookup=base if args.family=='geometry' else {r['image_id']:r for r in rows(P/'experiments/test_geometry/consensus_angle/submission.csv')}
        for n,reference in base.items():
            stem=Path(n).stem;image=gray(RAW/'test_images_v2/test_set_v2'/n);tam=np.asarray(Image.open(P/'frozen_inputs/tam_test_masks'/(n+'_mask.png')))>0;local=np.asarray(Image.open(P/'frozen_inputs/local_fascicle_test_masks'/(stem+'.png')))>0
            if args.family=='geometry':apo=np.asarray(Image.open(P/'frozen_inputs/local_aponeurosis_test_masks'/(stem+'.png')))>0;geo_cfg=cfg
            else:apo=probability(cfg['policy'],'test',stem,image.shape)>=cfg['threshold'];geo_cfg={'aggregation':'consensus'}
            r=calculate(apo,tam,local,scales[n],geo_cfg,image);v,raw,flags=finalize(r,scales[n],fallback_lookup[n])
            if args.family=='model':flags=[f.replace('_A_fallback','_A2_fallback') for f in flags]
            records.append({'image_id':n,**v});audit.append({'image_id':n,'source':r['fascicle_source'],**{'raw_'+k:x for k,x in raw.items()},**v,'flags':';'.join(flags),'pair_score_margin':r.get('pair_score_margin')});geometry.append({'image_id':n,**r})
        writecsv(out/'submission.csv',records);writecsv(out/'audit.csv',audit);dump(out/'geometry.json',geometry)
        summary={'family':args.family,'variant':name,'n':len(records),'sha256':sha(out/'submission.csv'),'flags':dict(Counter(f for r in audit for f in r['flags'].split(';') if f)),'changed_vs_A':sum(any(abs(float(base[r['image_id']][k])-r[k])>1e-8 for k in ['pa_deg','fl_mm','mt_mm']) for r in records),'public_score':None};summaries.append(summary);print(name,summary['changed_vs_A'],summary['flags'],flush=True)
    dump(P/f'reports/test_{args.family}_summary.json',summaries)
if __name__=='__main__':main()
