"""Resolve tick units from machine-read labels, without anatomical test annotations."""
from pathlib import Path
import re,json,math
import numpy as np
from PIL import Image
from calibrate import runs,regular,D
P=Path(__file__).resolve().parent
rows=json.loads((P/'calibration.json').read_text());ocr={x['file'][:-4]:x['texts'] for x in json.loads((P/'ruler_ocr.json').read_text())};retry={x['file'][:-4]:x['texts'] for x in json.loads((P/'ruler_ocr_retry.json').read_text())}
def labels(texts):
 result=[]
 for x in texts:
  t=x['text'].lower().replace('с','c').replace(',','.');m=re.search(r'(\d+(?:\.\d+)?)\s*cm',t)
  if m and x['y']>.72 and 1<=float(m[1])<=15:result.append((float(m[1])*10,x))
 return result
for r in rows:
 if r['method'].startswith(('telemed','bottom')):r['unit_evidence']='visible Telemed 0 to 50 mm / 5 intervals' if r['method'].startswith('telemed') else 'organizer discussion 689019: bottom ticks 1 cm';continue
 g=np.asarray(Image.open(D/r['image_id']).convert('L'));h,w=g.shape
 if r['method'].startswith('siemens'):
  points=runs((g[:,1146:1158]>50).sum(1)>=2);points=[y for y in points if .07*h<y<.94*h];reg=regular(points,20,170)
 else:reg=(0,r['tick_spacing_px'],r['tick_points'],r['fit_residual_px'])
 assert reg is not None,r
 r.update(tick_points=reg[2],tick_spacing_px=reg[1],fit_residual_px=reg[3],support=len(reg[2]))
 matches=labels(ocr.get(r['image_id'],[])) or labels(retry.get(r['image_id'],[]))
 if matches:
  depth,text=max(matches,key=lambda t:t[1]['y']);span=max(reg[2])-min(reg[2]);r['mm_per_pixel']=depth/span;r['unit_evidence']='OCR visible total depth / ruler extent';r['ocr_depth_mm']=depth;r['ocr_label']=text['text'];r['method']=r['method'].split('_')[0]+'_ocr_depth'
 else:
  # A cropped Lumify ruler may end before the depth indicated on the device panel.
  # Use an intermediate numbered vertical tick rather than forcing the panel depth.
  numeric=[]
  if r['method'].startswith('lumify'):
   for text in ocr.get(r['image_id'],[]):
    s=text['text'].strip(' ._-');
    if re.fullmatch(r'[1-9]',s):
     yc=(text['y']+text['height']/2)*h;tick=min(reg[2],key=lambda y:abs(y-yc))
     if abs(tick-yc)<15 and tick>min(reg[2])+30:numeric.append((10*int(s)/(tick-min(reg[2])),text['text']))
  if numeric:r['mm_per_pixel']=numeric[0][0];r['unit_evidence']='OCR numbered vertical tick relative to zero';r['ocr_label']=numeric[0][1];r['method']='lumify_ocr_numbered_tick'
  else:r['status']='needs_equivalent_ruler_match'
for r in rows:
 if r['status']!='needs_equivalent_ruler_match':continue
 donors=[d for d in rows if d['status']=='detected' and d['method'].startswith(r['method'].split('_')[0]) and d['support']==r['support'] and np.max(np.abs(np.array(d['tick_points'])-r['tick_points']))<1.5]
 scales=[d['mm_per_pixel'] for d in donors]
 if len(scales)>=2 and np.std(scales)/np.mean(scales)<.005:
  r['mm_per_pixel']=float(np.median(scales));r['status']='detected';r['unit_evidence']='Identical visible ruler geometry to multiple OCR-calibrated images';r['equivalent_ruler_references']=[d['image_id'] for d in donors];r['method']='siemens_equivalent_ruler_signature'
 else:raise ValueError(('Unresolved ruler',r,scales))
assert len(rows)==309 and all(r['status']=='detected' and .02<r['mm_per_pixel']<.3 for r in rows)
(P/'calibration_final.json').write_text(json.dumps(rows,indent=2))
print([(r['image_id'],r['method'],round(r['mm_per_pixel'],6),r.get('ocr_label')) for r in rows if r['image_id'] in ['IMG_00013.tif','IMG_00198.tif','IMG_00201.tif','IMG_00275.png','IMG_00307.png']]);print('all 309 calibrated')
