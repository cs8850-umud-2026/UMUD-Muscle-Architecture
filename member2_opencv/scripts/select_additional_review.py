"""Select 24 further validation labels after v2 freeze, without reading predictions."""
import json,random,sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from PIL import Image,ImageDraw
from umud_cv.data import Resolver,digest,key,load_mask,read_csv,write_csv
from umud_cv.pipeline import load_gray
root=Path('results/label_review_additional')
if root.exists():raise SystemExit('Refusing to overwrite review evidence')
assert Path('configs/V2_FROZEN.json').exists()
root.mkdir();allrows=read_csv('manifests/member1/baseline_segmentation_manifest_v2.csv');bykey={key(r):r for r in allrows}
old=read_csv('manifests/train_alignment_reviewed.csv')+read_csv('manifests/validation_original_reviewed.csv');excluded_hashes={bykey[key(r)]['pixel_hash'] for r in old};excluded_groups={bykey[key(r)]['candidate_group'] for r in old}
audit={key(r):r for r in read_csv('manifests/member1/training_audit.csv')};rng=random.Random(20261021);selected=[]
for ds in ['Aponeurosis','Fascicle']:
 eligible=[r for r in allrows if r['split']=='validation' and r['dataset']==ds and r['pixel_hash'] not in excluded_hashes and r['candidate_group'] not in excluded_groups]
 rng.shuffle(eligible);groups=defaultdict(list)
 for r in eligible:
  ar=audit[key(r)];groups[(ar['image_shape'],ar['mask_shape'],r['candidate_foreground_value'])].append(r)
 groups=dict(sorted(groups.items(),key=lambda kv:len(kv[1]),reverse=True));chosen=[];hashes=set()
 while len(chosen)<12 and any(groups.values()):
  for g in groups.values():
   if not g:continue
   r=g.pop()
   if r['pixel_hash'] not in hashes:chosen.append(r);hashes.add(r['pixel_hash'])
   if len(chosen)>=12:break
 selected+=chosen
assert len(selected)==24
resolver=Resolver('data/raw');reviews=[]
for i,r in enumerate(selected):
 gray=load_gray(resolver.get(r['image_path']));mask=load_mask(resolver.get(r['mask_path']));fg=int(r['candidate_foreground_value'])
 target=cv2.resize((mask==fg).astype(np.uint8),(gray.shape[1],gray.shape[0]),interpolation=cv2.INTER_NEAREST)
 display=cv2.dilate(target,np.ones((3,3),np.uint8)) if r['dataset']=='Fascicle' else target
 im=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR);im[display>0]=(im[display>0]*.35+np.array([0,0,255])*.65).astype(np.uint8)
 cv2.imwrite(str(root/f'{i:02d}.jpg'),im)
 reviews.append(dict(dataset=r['dataset'],filename=r['filename'],verified='False',foreground_value=fg,alignment_mode='identity' if mask.shape==gray.shape else 'resize',mask_to_image_affine='',evidence='',review_id=f'new_{i:02d}',split='validation',display_label=f'{i:02d} {r["dataset"]} {r["filename"]}',reviewer='',review_scope=''))
for start in range(0,24,6):
 canvas=Image.new('RGB',(1800,1400),'white');draw=ImageDraw.Draw(canvas)
 for j in range(6):
  i=start+j;im=Image.open(root/f'{i:02d}.jpg');im.thumbnail((590,640));x=j%3*600;y=j//3*700;canvas.paste(im,(x,y+36));draw.text((x+5,y+8),reviews[i]['display_label'],fill='black')
 canvas.save(root/f'sheet_{start//6:02d}.jpg')
write_csv(root/'samples.csv',selected);write_csv(root/'pending_reviews.csv',reviews)
(root/'protocol.json').write_text(json.dumps({'seed':20261021,'selection':'dimension/polarity strata; no predictions read','frozen_config_sha256':digest('configs/selected.json'),'prior_review_hash_groups_excluded':True,'sample_count':24,'expert_review':False},indent=2)+'\n')
