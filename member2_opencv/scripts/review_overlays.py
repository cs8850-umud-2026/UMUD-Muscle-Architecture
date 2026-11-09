"""Generate candidate alignment views; this NEVER approves an alignment automatically."""
import argparse,html,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from umud_cv.data import Resolver,read_csv,load_mask
from umud_cv.pipeline import load_gray
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--data-root',required=True);p.add_argument('--manifest',default='manifests/member1/baseline_segmentation_manifest_v2.csv')
p.add_argument('--output',required=True);p.add_argument('--limit',type=int,default=30)
a=p.parse_args();root=Path(a.output)
if root.exists() and any(root.iterdir()):raise SystemExit('Choose a new empty output folder')
root.mkdir(parents=True,exist_ok=True);resolver=Resolver(a.data_root);cards=[];seen=set();count=0
for row in read_csv(a.manifest):
 if row['split']!='train':continue
 image=load_gray(resolver.get(row['image_path']));mask=load_mask(resolver.get(row['mask_path']))
 if mask is None:continue
 if mask.ndim!=2:continue
 signature=(row['dataset'],image.shape,mask.shape,row['candidate_foreground_value'])
 if signature in seen:continue
 seen.add(signature);fg=int(row['candidate_foreground_value'])
 target=(mask==fg).astype(np.uint8)*255
 resized=cv2.resize(target,(image.shape[1],image.shape[0]),interpolation=cv2.INTER_NEAREST)
 overlay=cv2.cvtColor(image,cv2.COLOR_GRAY2BGR);overlay[resized>0]=(overlay[resized>0]*.4+np.array([0,0,255])*.6).astype(np.uint8)
 filename=f'{count:03d}.jpg';cv2.imwrite(str(root/filename),overlay)
 label=f'{row["dataset"]} / {row["filename"]}: image {image.shape}, mask {mask.shape}, candidate foreground {fg}. '+('IDENTITY candidate' if mask.shape==image.shape else 'UNVERIFIED RESIZE HYPOTHESIS')
 cards.append(f'<figure><img src="{filename}"><figcaption>{html.escape(label)}</figcaption></figure>');count+=1
 if count>=a.limit:break
(root/'review.html').write_text('<!doctype html><meta charset="utf-8"><title>Alignment review — unverified hypotheses</title><style>body{font:17px system-ui;max-width:1100px;margin:auto}img{max-width:100%}figure{margin:30px 0}</style><h1>Review candidates, NOT approved labels</h1><p>Only training samples. Resizing is a visual hypothesis, not proof. Inspect crops, borders, scale and pixel alignment before filling the review CSV.</p>'+''.join(cards))
print(root/'review.html')
