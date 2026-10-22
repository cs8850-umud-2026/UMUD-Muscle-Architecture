"""Entry points: audit, run, demo. python -m umud_cv.cli --help."""
import argparse
from collections import Counter,defaultdict
from datetime import datetime,timezone
import hashlib
import html
import json
from pathlib import Path
import platform
import random
import time
import cv2
import numpy as np
from .data import Resolver,aligned_target,check_manifest,digest,key,load_reviews,metrics,read_csv,write_csv,load_mask
from .pipeline import Line,geometry,load_gray,predict

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST=ROOT/'manifests/member1/baseline_segmentation_manifest_v2.csv'
DEFAULT_CONFIG=ROOT/'configs/baseline.json'


def save_json(path,obj):Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def safe_id(row):
    token=f'{row["dataset"]}/{row["filename"]}'
    return ''.join(c if c.isalnum() or c in '-_' else '_' for c in Path(row['filename']).stem)+'_'+hashlib.sha256(token.encode()).hexdigest()[:10]


def new_output(path):
    p=Path(path)
    if p.exists() and any(p.iterdir()):raise ValueError(f'Output is not empty; use a new run directory: {p}')
    p.mkdir(parents=True,exist_ok=True)
    return p


def choose_rows(rows,split,limit,seed,dataset):
    selected=[r for r in rows if r['split']==split and r.get('use_for_baseline','True').lower()=='true'
              and (dataset=='all' or r['dataset']==dataset)]
    # Randomize within each dataset and interleave for representative smoke timings.
    groups=defaultdict(list)
    for row in selected:groups[row['dataset']].append(row)
    rng=random.Random(seed)
    for group in groups.values():rng.shuffle(group)
    selected=[]
    while any(groups.values()):
        for name in sorted(groups):
            if groups[name]:selected.append(groups[name].pop())
    if limit:selected=selected[:limit]
    if not selected:raise ValueError('No eligible samples for selected split/dataset')
    return selected


def report(out,summary,rows):
    cards=[]
    for row in rows:
        rel=f'overlays/{row["sample_id"]}.jpg'
        if (out/rel).exists():cards.append(f'<figure><img src="{rel}"><figcaption>{html.escape(row["dataset"]+" / "+row["filename"])} — {html.escape(row["status"])} — Dice: {row.get("dice", "not evaluated")}</figcaption></figure>')
    doc='''<!doctype html><meta charset="utf-8"><title>UMUD OpenCV run report</title>
<style>body{font:16px system-ui;max-width:1100px;margin:40px auto;padding:0 20px;background:#f6f7f9;color:#172338}pre{white-space:pre-wrap;background:white;padding:20px}figure{margin:20px 0;background:white;padding:15px}img{max-width:100%;max-height:620px}h1{font-size:28px}</style>
<h1>UMUD · Member 2 OpenCV</h1><p>Yellow: candidate aponeuroses. Green: detected fascicle segments. Blue: ROI. Detection success is not evidence of anatomical accuracy.</p>
<p>Dice/IoU compare rasterized candidate lines with masks only after explicit alignment/foreground verification. This is not the official UMUD Score. Synthetic demos are not real-data validation.</p>'''
    doc+='<pre>'+html.escape(json.dumps(summary,indent=2,ensure_ascii=False))+'</pre>'+''.join(cards)
    (out/'report.html').write_text(doc,encoding='utf-8')


def run(args):
    cfg=json.loads(Path(args.config).read_text())
    if not 0<=cfg['roi'][0]<cfg['roi'][2]<=1 or not 0<=cfg['roi'][1]<cfg['roi'][3]<=1:raise ValueError('Invalid normalized ROI')
    cv2.setNumThreads(args.threads)
    all_rows=read_csv(args.manifest);check_manifest(all_rows)
    rows=choose_rows(all_rows,args.split,args.limit,cfg['seed'],args.dataset)
    resolver=Resolver(args.data_root)
    # Fail early for absent data before constructing an apparently successful run.
    resolver.get(rows[0]['image_path'])
    reviews=load_reviews(args.reviews)
    calibration={key(r):r for r in read_csv(args.calibration)} if args.calibration else {}
    out=new_output(args.output)
    for folder in ['overlays','masks/aponeurosis','masks/fascicle','debug']:(out/folder).mkdir(parents=True,exist_ok=True)
    save_json(out/'config_used.json',cfg)
    write_csv(out/'samples_used.csv',rows)
    provenance={'started_at_utc':datetime.now(timezone.utc).isoformat(),'python':platform.python_version(),
        'opencv':cv2.__version__,'numpy':np.__version__,'platform':platform.platform(),'config_sha256':digest(args.config),
        'manifest_sha256':digest(args.manifest),'reviews_sha256':digest(args.reviews) if args.reviews else None,
        'calibration_sha256':digest(args.calibration) if args.calibration else None,
        'split':args.split,'threads':args.threads,'data_root':str(Path(args.data_root).resolve()),
        'source_sha256':{p.name:digest(p) for p in (ROOT/'umud_cv').glob('*.py')}}
    save_json(out/'provenance.json',provenance)
    records=[];start=time.perf_counter()
    with (out/'predictions.jsonl').open('w') as jf:
        for idx,row in enumerate(rows):
            tick=time.perf_counter();sid=safe_id(row)
            record={'sample_id':sid,'dataset':row['dataset'],'filename':row['filename'],'split':row['split'],
                    'pixel_hash':row.get('pixel_hash',''),'candidate_group':row.get('candidate_group','')}
            try:
                gray=load_gray(resolver.get(row['image_path']))
                prediction,images=predict(gray,cfg)
                record.update({k:prediction[k] for k in ['status','pa_image_deg','fl_px','mt_px']})
                record['fascicle_count']=len(prediction['fascicles'])
                record['evaluation_status']='skipped:no_test_labels' if row['split']=='test' else 'skipped:alignment_or_foreground_unverified'
                if row['dataset'] in ['Aponeurosis','Fascicle']:
                    try:
                        review=reviews.get(key(row))
                        if not review or review.get('verified','').lower()!='true':raise ValueError('alignment_or_foreground_unverified')
                        mask=load_mask(resolver.get(row['mask_path']))
                        if mask is None:raise ValueError('mask_decode_error')
                        target=aligned_target(mask,gray.shape,review)
                        record.update(metrics(images[row['dataset'].lower()]>0,target,args.tolerance))
                        record['evaluation_status']='evaluated_verified_alignment'
                    except (ValueError,FileNotFoundError) as error:record['evaluation_status']='skipped:'+str(error)
                cal=calibration.get(key(row))
                if cal and cal.get('verified','').lower()=='true' and cal.get('source','').strip() and len(prediction['aponeuroses'])==2:
                    spacing=(float(cal['mm_per_pixel_x']),float(cal['mm_per_pixel_y']))
                    if not all(np.isfinite(v) and v>0 for v in spacing):raise ValueError('Invalid calibration')
                    physical=geometry(*(Line(*l) for l in prediction['aponeuroses']),[Line(*l) for l in prediction['fascicles']],gray.shape[1],spacing)
                    prediction['physical_reference_geometry']=physical
                    record.update({k:v for k,v in physical.items() if k in ['pa_deg','fl_mm','mt_mm']})
                if args.save_masks:
                    for task in ['aponeurosis','fascicle']:cv2.imwrite(str(out/'masks'/task/f'{sid}.png'),images[task])
                if idx<args.overlays:
                    cv2.imwrite(str(out/'overlays'/f'{sid}.jpg'),images['overlay'],[cv2.IMWRITE_JPEG_QUALITY,90])
                    if args.debug:
                        for name in ['enhanced','edges']:cv2.imwrite(str(out/'debug'/f'{sid}_{name}.png'),images[name])
                prediction.update({k:record[k] for k in ['sample_id','dataset','filename','split']})
                jf.write(json.dumps(prediction,allow_nan=False)+'\n')
            except Exception as error:
                record.update(status='error',error=f'{type(error).__name__}: {error}',evaluation_status='skipped:prediction_error')
                jf.write(json.dumps(record)+'\n')
            record['elapsed_seconds']=time.perf_counter()-tick
            records.append(record)
            if (idx+1)%25==0 or idx+1==len(rows):print(f'Processed {idx+1}/{len(rows)}',flush=True)
    elapsed=time.perf_counter()-start
    summary={'run_type':args.run_type,'split':args.split,'images_requested':len(rows),'status_counts':dict(Counter(r['status'] for r in records)),
             'evaluation_status_counts':dict(Counter(r['evaluation_status'] for r in records)),
             'wall_seconds':elapsed,'mean_seconds_per_image':elapsed/len(rows),
             'median_seconds_per_image':float(np.median([r['elapsed_seconds'] for r in records])),
             'p95_seconds_per_image':float(np.percentile([r['elapsed_seconds'] for r in records],95)),
             'configuration_tuned_on_real_data':bool(cfg.get('_selection',{}).get('verified_train_samples',0)),'metrics':{},
             'limitations':['Candidate detection rate is not anatomical accuracy.','No official UMUD Score is computed.','Unverified alignment/foreground is excluded from scoring, not silently resized.','Line raster width affects overlap metrics.','No mm values without supplied verified calibration.']}
    for dataset in sorted(set(r['dataset'] for r in records)):
        eligible=[r for r in records if r['dataset']==dataset and r.get('dice') is not None]
        by_hash=defaultdict(list)
        for r in eligible:by_hash[r['pixel_hash'] or r['sample_id']].append(r)
        summary['metrics'][dataset]={'evaluated_images':len(eligible),'requested_images':sum(r['dataset']==dataset for r in records),
            'dice_mean_per_record':float(np.mean([r['dice'] for r in eligible])) if eligible else None,
            'dice_mean_per_unique_image_hash':float(np.mean([np.mean([r['dice'] for r in group]) for group in by_hash.values()])) if by_hash else None,
            'iou_mean_per_record':float(np.mean([r['iou'] for r in eligible])) if eligible else None}
    write_csv(out/'metrics.csv',records);save_json(out/'summary.json',summary);report(out,summary,records)
    print(json.dumps(summary,indent=2))
    if summary['status_counts'].get('error',0)==len(rows):raise ValueError('All predictions failed; inspect metrics.csv error column')
    return summary


def audit(args):
    rows=read_csv(args.manifest);check_manifest(rows);resolver=Resolver(args.data_root)
    out=new_output(args.output);records=[];reviews=[]
    for row in rows:
        record={k:row[k] for k in ['dataset','filename','image_path','mask_path','split']}
        try:
            image=load_gray(resolver.get(row['image_path']))
            mask=load_mask(resolver.get(row['mask_path']))
            if mask is None:raise ValueError('Mask decode failed')
            vals=np.unique(mask)
            record.update(image_height=image.shape[0],image_width=image.shape[1],mask_shape=str(mask.shape),
                same_height_width=mask.shape[:2]==image.shape,mask_values=str(vals.tolist()),empty_or_constant=len(vals)==1,
                decoded_grayscale_sha256=hashlib.sha256(str(image.shape).encode()+image.tobytes()).hexdigest(),status='readable')
        except Exception as error:record.update(status='error',error=str(error))
        records.append(record)
        reviews.append({'dataset':row['dataset'],'filename':row['filename'],'verified':'False','foreground_value':row.get('candidate_foreground_value',''),
                        'alignment_mode':'','mask_to_image_affine':'','evidence':''})
    write_csv(out/'audit.csv',records);write_csv(out/'alignment_review_template.csv',reviews)
    summary={'samples':len(rows),'status_counts':dict(Counter(r['status'] for r in records)),
             'different_dimensions':sum(r.get('same_height_width') is False for r in records),
             'constant_masks':sum(r.get('empty_or_constant') is True for r in records)}
    save_json(out/'summary.json',summary);print(json.dumps(summary,indent=2))


def demo(args):
    dest=new_output(args.data_root);rng=np.random.default_rng(8850);rows=[];reviews=[]
    for i in range(8):
        h,w=480,720
        image=np.clip(rng.normal(40,10,(h,w)),0,255).astype(np.uint8)
        apo=np.zeros_like(image);fasc=np.zeros_like(image)
        slope=0.035 if i%2 else -0.035
        for b in [100,360]:cv2.line(apo,(30,round(b+slope*30)),(690,round(b+slope*690)),255,7)
        for x in range(-500,700,120):
            slope_f=0.5 if i%2 else -0.5
            x_end=x+(350-110)/slope_f
            cv2.line(fasc,(x,110),(round(x_end),350),255,3)
        image[apo>0]=225;image[fasc>0]=180
        # Last demo is a genuine failure case: blank image, no filled-in prediction.
        if i==7:image[:]=0;apo[:]=0;fasc[:]=0
        for name,array in [('image',image),('apo',apo),('fasc',fasc)]:cv2.imwrite(str(dest/f'{name}_{i}.png'),array)
        for dataset,name in [('Aponeurosis','apo'),('Fascicle','fasc')]:
            row={'dataset':dataset,'filename':f'image_{i}.png','image_path':f'image_{i}.png','mask_path':f'{name}_{i}.png','split':'train','use_for_baseline':'True','pixel_hash':str(i),'candidate_group':str(i)}
            rows.append(row);reviews.append({'dataset':dataset,'filename':row['filename'],'verified':'True','foreground_value':'255','alignment_mode':'identity','mask_to_image_affine':'','evidence':'Synthetic construction; not a real ultrasound annotation.'})
    write_csv(dest/'manifest.csv',rows);write_csv(dest/'reviews.csv',reviews)
    args.manifest=dest/'manifest.csv';args.reviews=dest/'reviews.csv';args.run_type='synthetic_demo_only';args.split='train'
    return run(args)


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    for name in ['run','audit','demo']:
        p=sub.add_parser(name)
        p.add_argument('--data-root',required=True);p.add_argument('--output',required=True)
        p.add_argument('--manifest',default=str(DEFAULT_MANIFEST))
        if name!='audit':
            p.add_argument('--config',default=str(DEFAULT_CONFIG));p.add_argument('--split',choices=['train','validation','test'],default='train')
            p.add_argument('--dataset',choices=['all','Aponeurosis','Fascicle','Test'],default='all')
            p.add_argument('--limit',type=int,default=0);p.add_argument('--overlays',type=int,default=30)
            p.add_argument('--threads',type=int,default=2);p.add_argument('--reviews');p.add_argument('--calibration')
            p.add_argument('--tolerance',type=int,default=3);p.add_argument('--save-masks',action='store_true');p.add_argument('--debug',action='store_true')
            p.add_argument('--run-type',default='real_data_unvalidated_baseline')
    args=parser.parse_args()
    try:{'run':run,'audit':audit,'demo':demo}[args.command](args)
    except (ValueError,FileNotFoundError) as e:parser.exit(2,f'ERROR: {e}\n')


if __name__=='__main__':main()
