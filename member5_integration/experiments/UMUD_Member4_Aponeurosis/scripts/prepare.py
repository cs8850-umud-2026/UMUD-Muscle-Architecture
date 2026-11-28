import csv,json,hashlib,shutil
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image,ImageDraw
P=Path(__file__).resolve().parents[1]; OLD=P.parent/'UMUD_Member2_OpenCV'; RAW=OLD/'data/raw'
def read(p):return list(csv.DictReader(p.open()))
manifest=read(OLD/'manifests/member1/baseline_segmentation_manifest_v2.csv')
# Shared grouping/split evidence must remain unchanged, including between tasks.
for col in ('pixel_hash','candidate_group'):
 groups={}
 for r in manifest:
  if r.get(col):groups.setdefault(r[col],set()).add(r['split'])
 assert not any(len(s)>1 for s in groups.values()),f'Cross-split leakage: {col}'
shutil.copy2(OLD/'manifests/member1/baseline_segmentation_manifest_v2.csv',P/'manifests/source_member1.csv')
audit=[]; summary={};(P/'cache').mkdir(exist_ok=True)
for task in ['Aponeurosis','Fascicle']:
 eligible=[]; excluded=[]
 for row in manifest:
  if row['dataset']!=task:continue
  r=dict(row)
  if r['use_for_baseline'].lower()!='true':r['reason']='excluded_by_member1';excluded.append(r);continue
  with Image.open(RAW/r['image_path']) as im:a=np.array(im)
  if a.ndim==3:a=a[...,:3].astype(np.float32).mean(-1)
  with Image.open(RAW/r['mask_path']) as im:m=np.array(im);r['mask_mode']=im.mode
  if a.shape!=m.shape:r['reason']='dimension_mismatch_no_verified_transform';excluded.append(r);continue
  fg=(m==int(r['candidate_foreground_value'])).astype(np.uint8)
  if not 0<fg.mean()<.5:r['reason']='invalid_foreground_fraction';excluded.append(r);continue
  r.update(reason='dimension_matched_preliminary_cohort',height=a.shape[0],width=a.shape[1],foreground_fraction=float(fg.mean()))
  eligible.append(r)
 name=task.lower()
 for suffix,rows in [('selected',eligible),('excluded',excluded)]:
  fields=list(dict.fromkeys(k for r in rows for k in r))
  with (P/f'manifests/{name}_{suffix}.csv').open('w') as f:w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
 xs=[];ys=[]
 for r in eligible:
  with Image.open(RAW/r['image_path']) as im:a=np.array(im)
  if a.ndim==3:a=a[...,:3].astype(np.float32).mean(-1)
  lo,hi=np.percentile(a,[1,99]);a=(np.clip((a-lo)/max(hi-lo,1e-6),0,1)*255).astype(np.uint8)
  with Image.open(RAW/r['mask_path']) as im:fg=(np.array(im)==int(r['candidate_foreground_value'])).astype(np.uint8)
  xs.append(np.array(Image.fromarray(a).resize((256,256),Image.Resampling.BILINEAR)))
  ys.append(np.array(Image.fromarray(fg).resize((256,256),Image.Resampling.NEAREST)))
 np.savez_compressed(P/f'cache/{name}.npz',x=np.stack(xs),y=np.stack(ys))
 # Fixed stratified sample chosen without predictions, for visual alignment screening.
 indices=[]
 for split in ['train','validation']:
  ix=[i for i,r in enumerate(eligible) if r['split']==split]
  indices+=list(np.random.default_rng(2026).choice(ix,min(8,len(ix)),replace=False))
 canvas=Image.new('RGB',(4*320,4*260),'white');d=ImageDraw.Draw(canvas)
 for k,i in enumerate(indices):
  r=eligible[i]
  with Image.open(RAW/r['image_path']) as im:a=np.array(im)
  if a.ndim==3:a=a[...,:3].astype(np.float32).mean(-1)
  lo,hi=np.percentile(a,[1,99]);a=(np.clip((a-lo)/max(hi-lo,1e-6),0,1)*255).astype(np.uint8)
  with Image.open(RAW/r['mask_path']) as im:m=np.array(im)==int(r['candidate_foreground_value'])
  rgb=np.repeat(a[...,None],3,-1);rgb[m]=(rgb[m]*.35+np.array([255,60,40])*.65).astype('uint8')
  pic=Image.fromarray(rgb);pic.thumbnail((315,230));x=k%4*320;y=k//4*260;canvas.paste(pic,(x,y+27));d.text((x+4,y+3),f'{r["filename"]} {r["split"]}',fill='black')
 canvas.save(P/f'results/{name}_alignment_screen.jpg')
 summary[task]={'selected':dict(Counter(r['split'] for r in eligible)),'excluded':dict(Counter(r['reason'] for r in excluded)),'mean_original_foreground_fraction':float(np.mean([r['foreground_fraction'] for r in eligible])),'screened_examples':[eligible[int(i)]['filename'] for i in indices]}
summary['limitations']=['Dimension agreement is not proof of registration or anatomical correctness.','Fixed 16-example visual screen per task is non-expert and does not validate every label.','Subject identities unavailable; shared provisional similarity grouped split retained.']
(P/'results/data_preparation.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
