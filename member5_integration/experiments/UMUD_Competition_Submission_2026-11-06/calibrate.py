"""Automatic ruler measurement; assumes isotropic pixels per organizer protocol.
Device tick units are fixed conventions, never inferred from leaderboard scores.
"""
from pathlib import Path
import json,csv
import numpy as np
from PIL import Image
import cv2
P=Path(__file__).resolve().parent
D=P.parent/'UMUD_Member2_OpenCV/data/raw/test_images_v2/test_set_v2'
def runs(v):
 ids=np.flatnonzero(v)
 return [float(np.mean(g)) for g in np.split(ids,np.where(np.diff(ids)>1)[0]+1) if len(g)] if len(ids) else []
def regular(points,min_step,max_step):
 points=np.array(points);best=None
 for gap in np.diff(points):
  if not min_step<=gap<=max_step:continue
  for origin in points:
   k=np.round((points-origin)/gap);res=np.abs(points-origin-k*gap)
   good=(res<=max(2.5,gap*.025))
   chosen=points[good];indices=k[good]
   if len(chosen)<3:continue
   # Each fundamental tick interval must have enough direct observed support.
   direct=np.sum(np.diff(np.sort(indices))==1)
   if direct<1:continue
   coef=np.polyfit(indices,chosen,1)
   for _ in range(3):
    refined_k=np.round((points-coef[1])/coef[0]);refined_res=np.abs(points-np.polyval(coef,refined_k))
    good=refined_res<=max(2.5,coef[0]*.025)
    chosen=points[good];indices=refined_k[good];coef=np.polyfit(indices,chosen,1)
   direct=np.sum(np.diff(np.sort(indices))==1)
   error=float(np.mean(np.abs(np.polyval(coef,indices)-chosen)))
   score=len(chosen)+direct*.4-error*.2
   if best is None or score>best[0]:best=(score,float(coef[0]),chosen.tolist(),error)
 return best

def calibration(path):
 im=np.asarray(Image.open(path).convert('RGB'));g=np.mean(im,axis=2);h,w=g.shape
 candidates=[]
 # Siemens: isolated ticks at far right. Final units must come from OCR depth.
 if (w,h)==(1200,800):
  for x in range(1120,1165):
   region=g[:,x:x+4];neutral=im[:,x:x+4].max(2)-im[:,x:x+4].min(2)<20
   ys=runs(((region>70)&neutral).sum(1)>=3);ys=[v for v in ys if .07*h<v<.94*h]
   reg=regular(ys,20,170)
   if reg:candidates.append((reg[0],5/reg[1],'siemens_right_ticks',x,reg))
  # Lumify: ticks near left edge. Tick units vary; OCR resolves physical scale.
  for x in range(3,9):
   ys=runs((g[:,x:x+3]>110).sum(1)>=2);ys=[v for v in ys if .08*h<v<.94*h]
   reg=regular(ys,40,130)
   if reg:candidates.append((reg[0],5/reg[1],'lumify_left_ticks',x,reg))
 # Telemed visible UI grey, vertical 0..50 mm scale. Tick interval 10 mm.
 if (w,h) in [(1200,800),(1088,644)]:
  for x in (range(66,71) if w==1200 else range(1,5)):
   # Uniform grey background avoids confusing an anatomical line with ruler ticks.
   bg=float(np.median(g[int(h*.1):int(h*.9),x+15]))
   if not 30<bg<85:continue
   ys=runs((g[:,x:x+3]>bg+35).sum(1)>=2);ys=[v for v in ys if .01*h<v<.995*h]
   reg=regular(ys,80,220)
   if reg:candidates.append((reg[0],10/reg[1],'telemed_left_10mm',x,reg))
 # Cropped images retain only bottom ticks. Host explicitly specifies 1 cm.
 if (w,h) not in [(1200,800),(1088,644)]:
  signal=np.mean(g[-6:-1,:],axis=0)
  contrast=signal-(np.roll(signal,5)+np.roll(signal,-5))/2
  for threshold in [35,25,20,15,10]:
   xs=runs((contrast>threshold)&(signal>80))
   reg=regular(xs,w*.1,w*.3)
   if reg and len(reg[2])>=4:
    candidates.append((reg[0],10/reg[1],'bottom_10mm_host_convention',h-4,reg));break
 if not candidates:return {'image_id':path.name,'status':'unresolved','width':w,'height':h}
 if any(c[2]=='telemed_left_10mm' for c in candidates):candidates=[c for c in candidates if c[2]=='telemed_left_10mm']
 score,scale,kind,axis,reg=max(candidates)
 return {'image_id':path.name,'status':'detected','width':w,'height':h,'mm_per_pixel':None if kind.startswith(('siemens','lumify')) else scale,'method':kind,'axis_coordinate':axis,'tick_spacing_px':reg[1],'tick_points':reg[2],'fit_residual_px':reg[3],'support':len(reg[2])}
if __name__=='__main__':
 out=[calibration(p) for p in sorted(D.iterdir()) if p.suffix.lower() in ('.tif','.png')]
 (P/'calibration.json').write_text(json.dumps(out,indent=2))
 from collections import Counter
 print(Counter(r.get('method',r['status']) for r in out));print('unresolved',[r['image_id'] for r in out if r['status']!='detected'])
 print('scales',Counter((r.get('method'),round(r.get('mm_per_pixel') or 0,4)) for r in out))
