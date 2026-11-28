"""Freeze an explicitly bounded first competition baseline, no leaderboard tuning."""
from pathlib import Path
import csv,json,hashlib,math
from collections import Counter
import numpy as np
from geometry_baseline import y_at
P=Path(__file__).resolve().parent;W=P.parent
raw=json.loads((P/'geometry_raw.json').read_text());scales={r['image_id']:r for r in json.loads((P/'calibration_final.json').read_text())}
cv={r['filename']:r for r in csv.DictReader((W/'UMUD_Member4_Aponeurosis/results/test/opencv_vs_dual_unet_geometry.csv').open())}
cvgeom={r['filename']:r for r in [json.loads(l) for l in (W/'UMUD_Member4_Aponeurosis/results/test/opencv_common_geometry.jsonl').read_text().splitlines()]}
rows=[];audit=[]
for r in raw:
 n=r['image_id'];scale=scales[n]['mm_per_pixel'];source=r['fascicle_source'];pa=r['pa_image_deg'];fl=r['fl_px'];mt=r['mt_column_inner_px'];flags=[]
 if pa is None or fl is None:
  c=cv[n];kind='opencv_common' if c['opencv_common_pa_image_deg'] and c['opencv_common_fl_px'] else 'opencv_legacy'
  pa=float(c[kind+'_pa_image_deg']);fl=float(c[kind+'_fl_px']);source=kind;flags.append('unet_fascicle_geometry_failed_opencv_fallback')
 if mt is None or mt<=0:
  u,d=cvgeom[n]['aponeuroses'];left=max(u[0],d[0]);right=min(u[2],d[2]);mt=float(np.mean([y_at(d,x)-y_at(u,x) for x in np.linspace(left,right,5)[1:-1]]));flags.append('opencv_boundary_mt_fallback_without_inner_band_correction')
 original={'pa_deg':pa,'fl_mm':fl*scale,'mt_mm':mt*scale}
 # Fixed ranges published by organizer on Data page, not obtained from test labels.
 bounds={'pa_deg':(5.,45.),'fl_mm':(30.,200.),'mt_mm':(10.,50.)}
 result={'image_id':n}
 for k,value in original.items():
  assert math.isfinite(value) and value>0,(n,k,value)
  low,high=bounds[k];result[k]=float(np.clip(value,low,high))
  if result[k]!=value:flags.append(k+'_bounded')
 if result['fl_mm']<result['mt_mm']:result['fl_mm']=result['mt_mm'];flags.append('fl_at_least_mt')
 rows.append(result);audit.append({'image_id':n,'source':source,'mm_per_pixel':scale,'calibration_method':scales[n]['method'],'raw_pa_deg':original['pa_deg'],'raw_fl_mm':original['fl_mm'],'raw_mt_mm':original['mt_mm'],'pa_deg':result['pa_deg'],'fl_mm':result['fl_mm'],'mt_mm':result['mt_mm'],'multiple_boundary_candidates':r['valid_pair_candidates']>1,'flags':';'.join(flags)})
expected={p.name for p in (W/'UMUD_Member2_OpenCV/data/raw/test_images_v2/test_set_v2').iterdir() if p.suffix.lower() in ('.tif','.png')}
assert len(rows)==len(expected)==309 and {r['image_id'] for r in rows}==expected
for name,data in [('submission.csv',rows),('prediction_audit.csv',audit)]:
 with (P/name).open('w',newline='') as f:
  wr=csv.DictWriter(f,fieldnames=list(data[0]));wr.writeheader();wr.writerows(data)
summary={'rows':len(rows),'columns':list(rows[0]),'image_ids_exactly_match_test_files':True,'all_numeric_finite':True,'all_length_units':'mm derived from detected image rulers and official convention','submission_sha256':hashlib.sha256((P/'submission.csv').read_bytes()).hexdigest(),'sources':dict(Counter(r['source'] for r in audit)),'flags':dict(Counter(flag for r in audit for flag in r['flags'].split(';') if flag)),'ambiguous_boundary_images':sum(r['multiple_boundary_candidates'] for r in audit),'ranges':{k:{'min':min(r[k] for r in rows),'median':float(np.median([r[k] for r in rows])),'max':max(r[k] for r in rows)} for k in ('pa_deg','fl_mm','mt_mm')},'status':'ready_for_user_submission','leaderboard_tuning':False}
(P/'submission_validation.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
