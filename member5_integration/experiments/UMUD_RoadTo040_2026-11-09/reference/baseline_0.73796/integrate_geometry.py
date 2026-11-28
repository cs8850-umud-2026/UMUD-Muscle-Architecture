"""Combine Tam's exported original-size fascicles with local aponeurosis predictions.
Uses automated masks only; never manually annotates anatomy in test images.
Latest host clarification uses vertical column MT at inner borders (2026-11-01).
This first baseline approximates inner borders using predicted local band width.
"""
import csv,json,sys,hashlib,math
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image,ImageDraw
from geometry_baseline import from_masks,y_at
P=Path(__file__).resolve().parent;W=P.parent
D=W/'UMUD_Member2_OpenCV/data/raw/test_images_v2/test_set_v2'
A=W/'UMUD_Member4_Aponeurosis/results/test/masks/aponeurosis'
F=P/'tam_original/unet512_20261101_211947/test_fascicle_masks'
L=W/'UMUD_Member4_Aponeurosis/results/test/masks/fascicle'

def inner_border(mask,line,x,side):
 h,w=mask.shape;xi=int(np.clip(round(x),0,w-1));y=int(np.clip(round(y_at(line,x)),0,h-1))
 # Only adjust to foreground connected to the fitted location, within 2% height.
 lo=max(0,y-max(2,int(h*.02)));hi=min(h,y+max(2,int(h*.02))+1)
 indices=np.flatnonzero(mask[lo:hi,max(0,xi-2):min(w,xi+3)].mean(1)>.4)+lo
 if len(indices)==0:return float(y_at(line,x))
 nearest=int(indices[np.argmin(abs(indices-y))]);start=end=nearest
 while start>lo and mask[start-1,max(0,xi-2):min(w,xi+3)].mean()>.4:start-=1
 while end<hi-1 and mask[end+1,max(0,xi-2):min(w,xi+3)].mean()>.4:end+=1
 return float(end if side=='upper' else start)

def main():
 output=[];validation=[];overlays=P/'geometry_overlays';overlays.mkdir(exist_ok=True)
 files=sorted(p for p in D.iterdir() if p.suffix.lower() in ('.tif','.png'))
 for i,p in enumerate(files):
  apo=np.asarray(Image.open(A/(p.stem+'.png')))>0;fasc=np.asarray(Image.open(F/(p.name+'_mask.png')))>0
  assert apo.shape==fasc.shape==np.asarray(Image.open(p)).shape[:2],p.name
  assert set(np.unique(Image.open(F/(p.name+'_mask.png')))).issubset({0,255})
  r=from_masks(apo,fasc);r['fascicle_source']='tam_512_threshold_0.25'
  if r['pa_image_deg'] is None:
   fallback=from_masks(apo,np.asarray(Image.open(L/(p.stem+'.png')))>0)
   if fallback['pa_image_deg'] is not None:r=fallback;r['fascicle_source']='local_backup'
  if len(r['aponeuroses'])==2:
   upper,lower=r['aponeuroses'];left=max(upper[0],lower[0]);right=min(upper[2],lower[2]);xs=np.linspace(left,right,5)[1:-1]
   distances=[inner_border(apo,lower,x,'lower')-inner_border(apo,upper,x,'upper') for x in xs]
   r['mt_column_inner_px']=float(np.mean(distances));r['mt_column_samples_px']=distances
  else:r['mt_column_inner_px']=None
  r.update(image_id=p.name,width=apo.shape[1],height=apo.shape[0]);output.append(r)
  if i%15==0 or r['pa_image_deg'] is None:
   im=Image.open(p).convert('RGB');draw=ImageDraw.Draw(im)
   for line in r['aponeuroses']:draw.line(line,fill='orange',width=4)
   for line in r['fascicles']:draw.line(line,fill='cyan',width=3)
   im.thumbnail((900,650));im.save(overlays/(p.stem+'.jpg'))
 (P/'geometry_raw.json').write_text(json.dumps(output,indent=2))
 print('images',len(output),'status',Counter(r['status'] for r in output),'sources',Counter(r['fascicle_source'] for r in output))
 print('incomplete',[r['image_id'] for r in output if r['pa_image_deg'] is None])
 print('multiple pairs',sum(r['valid_pair_candidates']>1 for r in output))
if __name__=='__main__':main()
