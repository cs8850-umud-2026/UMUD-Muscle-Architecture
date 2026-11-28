import csv,json,hashlib
from pathlib import Path
from collections import Counter
import numpy as np,torch
from PIL import Image
from tam_model import UNet
P=Path(__file__).resolve().parent;W=P.parent;D=W/'UMUD_Member2_OpenCV/data/raw';T=P/'tam_original/unet512_20261101_211947'
ck=torch.load(T/'best_fascicle_unet.pt',map_location='cpu',weights_only=True);torch.set_num_threads(4);m=UNet();m.load_state_dict(ck['model_state_dict']);m.eval()
files=sorted(p for p in (D/'test_images_v2/test_set_v2').iterdir() if p.suffix.lower() in ('.tif','.png'));checks=[]
for p in files[::40]:
 a=np.asarray(Image.open(p));
 if a.ndim==3:a=a[...,:3].astype(np.float32).mean(-1)
 h,w=a.shape;lo,hi=np.percentile(a,[1,99]);a=np.clip((a.astype(np.float32)-lo)/max(hi-lo,1e-6),0,1);x=np.asarray(Image.fromarray((a*255).astype('uint8')).resize((512,512),Image.Resampling.BILINEAR),dtype=np.float32)/255
 with torch.inference_mode():prob=m(torch.from_numpy(x.copy())[None,None]).sigmoid()[0,0].numpy()
 pred=np.asarray(Image.fromarray(prob).resize((w,h),Image.Resampling.BILINEAR))>=.25;ref=np.asarray(Image.open(T/'test_fascicle_masks'/(p.name+'_mask.png')))>0
 inter=(pred&ref).sum();dice=float((2*inter+1e-6)/(pred.sum()+ref.sum()+1e-6));checks.append({'image_id':p.name,'mask_dice_vs_tam_export':dice,'pixel_agreement':float((pred==ref).mean())})
 assert dice>.98,(p.name,dice)
manifest=list(csv.DictReader((W/'UMUD_Member2_OpenCV/manifests/member1/baseline_segmentation_manifest_v2.csv').open()));rows=[]
for r in manifest:
 if r['dataset']!='Fascicle':continue
 if Image.open(D/r['image_path']).size==Image.open(D/r['mask_path']).size:rows.append(r)
leakage={key:len({r[key] for r in rows if r['split']=='train'}&{r[key] for r in rows if r['split'] in ('val','validation')}) for key in ('pixel_hash','candidate_group')}
assert not any(leakage.values());assert Counter(r['split'] for r in rows)=={'train':806,'validation':239}
val=list(csv.DictReader((P/'tam_validation_recomputed.csv').open()));reported={r['filename']:r for r in csv.DictReader((T/'validation_per_image.csv').open())}
assert {r['filename'] for r in val}==set(reported)
result={'test_export_reproduction':checks,'training_validation_counts':dict(Counter(r['split'] for r in rows)),'cross_split_overlap_counts':leakage,'patient_independence_confirmed':False,'reported_validation_ids_match':True,'validation_grid_mean_absolute_dice_difference':float(np.mean([abs(float(r['dice_grid'])-float(reported[r['filename']]['dice'])) for r in val])),'better_than_local_images':sum(float(r['dice_original'])>float(r['local_dice_original']) for r in val),'artifact_sha256':{str(p.relative_to(W)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [T/'best_fascicle_unet.pt',W/'UMUD_Member4_Aponeurosis/checkpoints/aponeurosis_best.pt',W/'UMUD_Member4_Aponeurosis/checkpoints/fascicle_best.pt',P/'submission.csv']}}
(P/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
