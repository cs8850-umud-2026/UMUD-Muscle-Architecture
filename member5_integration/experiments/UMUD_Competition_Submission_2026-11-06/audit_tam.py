import ast,csv,json,sys,time,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from PIL import Image,ImageDraw
P=Path(__file__).resolve().parent; W=P.parent; T=P/'tam_original/unet512_20261101_211947'; D=W/'UMUD_Member2_OpenCV/data/raw'
nb=json.loads((P/'tam_original/UMUD_UNet_Complete.ipynb').read_text()); source=next(''.join(c['source']) for c in nb['cells'] if 'class DoubleConv' in ''.join(c.get('source',[])))
classes=ast.Module(body=[x for x in ast.parse(source).body if isinstance(x,ast.ClassDef)],type_ignores=[])
(P/'tam_model.py').write_text('import torch\nfrom torch import nn\n'+ast.unparse(classes)+'\n')
from tam_model import UNet
ck=torch.load(T/'best_fascicle_unet.pt',map_location='cpu',weights_only=True)
print('checkpoint',ck['epoch'],ck['size'],ck['metrics'],flush=True)
device='mps' if torch.backends.mps.is_available() else 'cpu';torch.set_num_threads(4)
m=UNet().to(device);m.load_state_dict(ck['model_state_dict']);m.eval()
rows=list(csv.DictReader((W/'UMUD_Member2_OpenCV/manifests/member1/baseline_segmentation_manifest_v2.csv').open()))
local={r['filename']:r for r in csv.DictReader((W/'UMUD_Member4_Aponeurosis/results/fascicle_validation_comparison.csv').open())}
rows=[r for r in rows if r['dataset']=='Fascicle' and r['filename'] in local]
def gray(path):
 a=np.asarray(Image.open(path))
 if a.ndim==3:a=a[...,:3].astype(np.float32).mean(-1)
 return a
out=[]
for i,r in enumerate(rows):
 a=gray(D/r['image_path']).astype(np.float32);target=gray(D/r['mask_path'])==int(r['candidate_foreground_value']);h,w=a.shape
 low,high=np.percentile(a,[1,99]);a=np.clip((a-low)/max(high-low,1e-6),0,1)
 a=np.asarray(Image.fromarray((a*255).astype('uint8')).resize((512,512),Image.Resampling.BILINEAR),dtype=np.float32)/255
 with torch.inference_mode():prob=torch.sigmoid(m(torch.from_numpy(a.copy())[None,None].to(device)))[0,0].cpu().numpy()
 resized_target=np.asarray(Image.fromarray(target.astype('uint8')).resize((512,512),Image.Resampling.NEAREST))>0
 restored=np.asarray(Image.fromarray(prob).resize((w,h),Image.Resampling.BILINEAR))
 item={'filename':r['filename']}
 for name,pred,gt in [('original',restored>=.25,target),('grid',prob>=.25,resized_target)]:
  inter=int((pred&gt).sum());total=int(pred.sum()+gt.sum());union=int((pred|gt).sum());item['dice_'+name]=(2*inter+1e-6)/(total+1e-6);item['iou_'+name]=(inter+1e-6)/(union+1e-6)
 item['local_dice_original']=float(local[r['filename']]['dice_original']);item['opencv_dice_original']=float(local[r['filename']]['opencv_dice_original']);out.append(item)
 if i%30==0:print('validation',i+1,len(rows),flush=True)
with (P/'tam_validation_recomputed.csv').open('w') as f:
 wr=csv.DictWriter(f,fieldnames=out[0]);wr.writeheader();wr.writerows(out)
summary={k:float(np.mean([r[k] for r in out])) for k in out[0] if k!='filename'};summary.update(n=len(out),epoch=ck['epoch'],declared_size=ck['size'],checkpoint_sha256=hashlib.sha256((T/'best_fascicle_unet.pt').read_bytes()).hexdigest())
(P/'tam_validation_summary.json').write_text(json.dumps(summary,indent=2));print(summary,flush=True)
