"""Run A or B on all competition images; exact frozen baseline is last-resort fallback."""
import argparse
from collections import Counter
import numpy as np
from PIL import Image,ImageDraw
from common import *
from geometry_improved import from_masks
BOUNDS={'pa_deg':(5,45),'fl_mm':(30,200),'mt_mm':(10,50)}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--variant',choices=['A','B'],required=True);ap.add_argument('--no-overlays',action='store_true');args=ap.parse_args()
    out=P/('A_geometry' if args.variant=='A' else 'B_resnet34');out.mkdir(exist_ok=True);(out/'overlays').mkdir(exist_ok=True)
    scales={r['image_id']:r for r in json.loads((P/'baseline_0.73796/calibration_final.json').read_text())}
    base={r['image_id']:r for r in rows(P/'baseline_0.73796/submission.csv')};records=[];audit=[];submission=[]
    apodir=P/'frozen_inputs/local_aponeurosis_test_masks' if args.variant=='A' else P/'B_resnet34/test_masks'
    for i,n in enumerate(base):
        path=RAW/'test_images_v2/test_set_v2'/n
        apo=np.asarray(Image.open(apodir/(Path(n).stem+'.png')))>0
        fasc=np.asarray(Image.open(P/'frozen_inputs/tam_test_masks'/(n+'_mask.png')))>0
        scale=scales[n]['mm_per_pixel'];r=from_masks(apo,fasc,scale);source='tam_frozen'
        if r['pa_image_deg'] is None:
            local=np.asarray(Image.open(P/'frozen_inputs/local_fascicle_test_masks'/(Path(n).stem+'.png')))>0
            fallback=from_masks(apo,local,scale)
            if fallback['pa_image_deg'] is not None:r=fallback;source='local_fascicle_backup'
        raw={'pa_deg':r.get('pa_image_deg'),'fl_mm':None if r.get('fl_px') is None else r['fl_px']*scale,'mt_mm':None if r.get('mt_column_inner_px') is None else r['mt_column_inner_px']*scale}
        result={'image_id':n};flags=[]
        for k,v in raw.items():
            if v is None or not np.isfinite(v) or v<=0:v=float(base[n][k]);flags.append(k+'_frozen_baseline_fallback')
            result[k]=float(np.clip(v,*BOUNDS[k]))
            if result[k]!=v:flags.append(k+'_bounded')
        if result['fl_mm']<result['mt_mm']:result['fl_mm']=result['mt_mm'];flags.append('fl_at_least_mt')
        submission.append(result);audit.append({'image_id':n,'fascicle_source':source,'mm_per_pixel':scale,**{'raw_'+k:v for k,v in raw.items()},**{k:v for k,v in result.items() if k!='image_id'},'flags':';'.join(flags),'pair_score':r.get('pair_score'),'pair_margin':r.get('pair_score_margin'),'pair_candidates':r['valid_pair_candidates']})
        r.update(image_id=n,fascicle_source=source);records.append(r)
        if not args.no_overlays and (i%15==0 or flags):
            im=Image.open(path).convert('RGB');draw=ImageDraw.Draw(im)
            for l in r['aponeuroses']:draw.line(l,fill='orange',width=4)
            for l in r['fascicles']:draw.line(l,fill='cyan',width=3)
            im.thumbnail((900,650));im.save(out/'overlays'/f'{Path(n).stem}.jpg')
        if (i+1)%75==0:print(args.variant,i+1,flush=True)
    assert len(submission)==309 and len({r['image_id'] for r in submission})==309
    for r in submission:
        assert all(np.isfinite(r[k]) and lo<=r[k]<=hi for k,(lo,hi) in BOUNDS.items())
    writecsv(out/'submission.csv',submission);writecsv(out/'prediction_audit.csv',audit);dump(out/'geometry_raw.json',records)
    summary={'variant':args.variant,'n':309,'public_score':None,'submitted':False,'tam_unchanged':True,'calibration_unchanged':True,'sources':dict(Counter(r['fascicle_source'] for r in audit)),'flags':dict(Counter(f for r in audit for f in r['flags'].split(';') if f)),'changed_rows_vs_baseline':sum(any(abs(r[k]-float(base[r['image_id']][k]))>1e-8 for k in BOUNDS) for r in submission),'sha256':sha(out/'submission.csv')}
    dump(out/'submission_validation.json',summary);print(json.dumps(summary),flush=True)
    import shutil
    shutil.copy2(out/'submission.csv',P/f'submissions/submission_{args.variant}.csv')
if __name__=='__main__':main()
