"""Display every reviewed sample in a completed run, without cherry-picking scores."""
import argparse,html,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from PIL import Image,ImageDraw
from umud_cv.data import Resolver,aligned_target,key,load_mask,load_reviews,read_csv
from umud_cv.pipeline import load_gray
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--run',required=True);p.add_argument('--data-root',default='data/raw');p.add_argument('--reviews',default='manifests/alignment_verified.csv');a=p.parse_args()
run=Path(a.run);out=run/'comparisons';out.mkdir(exist_ok=True)
rows=read_csv(run/'metrics.csv');samples={key(r):r for r in read_csv(run/'samples_used.csv')};reviews=load_reviews(a.reviews);resolver=Resolver(a.data_root);cards=[]
for row in rows:
 if not row.get('dice'):continue
 sample=samples[key(row)];gray=load_gray(resolver.get(sample['image_path']))
 target=aligned_target(load_mask(resolver.get(sample['mask_path'])),gray.shape,reviews[key(row)])
 pred=cv2.imread(str(run/'masks'/row['dataset'].lower()/f"{row['sample_id']}.png"),cv2.IMREAD_GRAYSCALE)>0
 base=cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB);truth=base.copy();prediction=base.copy()
 # Display dilates fascicle targets only for visibility; scoring never uses this dilation.
 display=cv2.dilate(target.astype(np.uint8),np.ones((3,3),np.uint8))>0 if row['dataset']=='Fascicle' else target
 truth[display]=(truth[display]*.35+np.array([255,30,30])*.65).astype(np.uint8)
 prediction[pred]=(prediction[pred]*.25+np.array([30,245,70])*.75).astype(np.uint8)
 canvas=Image.new('RGB',(1500,650),'white');draw=ImageDraw.Draw(canvas)
 for i,(array,title) in enumerate([(base,'Original'),(truth,'Target (red)'),(prediction,'Prediction (green)')]):
  im=Image.fromarray(array);im.thumbnail((490,590));canvas.paste(im,(i*500,45));draw.text((i*500+8,10),title,fill='black')
 name=f"{row['sample_id']}.jpg";canvas.save(out/name,quality=90)
 caption=f"{row['dataset']} / {row['filename']} | Dice {float(row['dice']):.4f} | {row['status']}"
 cards.append(f'<figure><img src="comparisons/{name}"><figcaption>{html.escape(caption)}</figcaption></figure>')
(run/'comparison.html').write_text('''<!doctype html><meta charset="utf-8"><title>Reviewed-subset comparisons</title><style>body{font:16px system-ui;margin:30px auto;max-width:1500px;padding:20px}img{width:100%}figure{margin:25px 0;border-bottom:1px solid #ccc}</style><h1>All visually reviewed samples in this run</h1><p>Exploratory subset, reviewed by Codex for approximate label alignment, not expert anatomical certification. Red: label; green: predicted target structure. All reviewed samples are shown, including poor scores. Fascicle labels are thickened only for display. The complete mask is scored even if it contains three boundaries or multiple regions.</p>'''+''.join(cards),encoding='utf-8')
print(f'{len(cards)} comparisons: {run}/comparison.html')
