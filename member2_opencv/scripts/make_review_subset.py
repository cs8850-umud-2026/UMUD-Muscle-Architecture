"""Reproducible label-review subset; no prediction quality is used for selection."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from collections import defaultdict
import random
import cv2
import numpy as np
from PIL import Image,ImageDraw
from umud_cv.data import read_csv,write_csv,key,Resolver,load_mask
from umud_cv.pipeline import load_gray
rows=read_csv('manifests/member1/baseline_segmentation_manifest_v2.csv')
audit={key(r):r for r in read_csv('manifests/member1/training_audit.csv')}
rng=random.Random(8850);selected=[]
for split in ['train','validation']:
 for dataset in ['Aponeurosis','Fascicle']:
  eligible=[r for r in rows if r['split']==split and r['dataset']==dataset]
  rng.shuffle(eligible);groups=defaultdict(list)
  for r in eligible:
   ar=audit[key(r)];signature=(ar['image_shape'],ar['mask_shape'],r['candidate_foreground_value']);groups[signature].append(r)
  # Cover common source/dimension types first. Unique source hashes only.
  groups=dict(sorted(groups.items(),key=lambda kv:len(kv[1]),reverse=True));chosen=[];hashes=set()
  while len(chosen)<12 and any(groups.values()):
   for g in groups.values():
    if g:
     r=g.pop()
     if r['pixel_hash'] not in hashes:chosen.append(r);hashes.add(r['pixel_hash'])
    if len(chosen)>=12:break
  selected+=chosen
out=Path('results/label_review_subset');out.mkdir(parents=True,exist_ok=True)
resolver=Resolver('data/raw');review=[]
for i,row in enumerate(selected):
 image=load_gray(resolver.get(row['image_path']));mask=load_mask(resolver.get(row['mask_path']))
 fg=int(row['candidate_foreground_value']);target=(mask==fg).astype(np.uint8)*255
 resized=cv2.resize(target,(image.shape[1],image.shape[0]),interpolation=cv2.INTER_NEAREST)
 display=cv2.dilate(resized,np.ones((3,3),np.uint8)) if row['dataset']=='Fascicle' else resized
 overlay=cv2.cvtColor(image,cv2.COLOR_GRAY2BGR);overlay[display>0]=(overlay[display>0]*.35+np.array([0,0,255])*.65).astype(np.uint8)
 cv2.imwrite(str(out/f'{i:02d}.jpg'),overlay)
 label=f'{i:02d} {row["split"]} {row["dataset"]} {row["filename"]}'
 review.append(dict(dataset=row['dataset'],filename=row['filename'],verified='False',foreground_value=fg,alignment_mode='identity' if mask.shape==image.shape else 'resize',mask_to_image_affine='',evidence='',review_id=i,split=row['split'],display_label=label))
for start in range(0,len(selected),6):
 canvas=Image.new('RGB',(1800,1400),'white');d=ImageDraw.Draw(canvas)
 for j,row in enumerate(selected[start:start+6]):
  i=start+j;im=Image.open(out/f'{i:02d}.jpg');im.thumbnail((590,640));x=(j%3)*600;y=(j//3)*700
  canvas.paste(im,(x,y+36));d.text((x+5,y+8),review[i]['display_label'],fill='black')
 canvas.save(out/f'sheet_{start//6:02d}.jpg')
write_csv(out/'pending_reviews.csv',review);write_csv(out/'samples.csv',selected)
print('48 examples written. No automatic approval.')
