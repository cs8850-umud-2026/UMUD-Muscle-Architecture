"""Standalone inference on one image; does not require labels or the old OpenCV package."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import cv2,torch
from PIL import Image
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P/'src'))
from model import UNet
from geometry import from_masks
from evaluate import gray,input_tensor,normalized


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--image',required=True);ap.add_argument('--output',required=True)
    ap.add_argument('--task',choices=['both','aponeurosis'],default='both');args=ap.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True);device='mps' if torch.backends.mps.is_available() else 'cpu'
    torch.set_num_threads(4);a=gray(args.image);x=input_tensor(a).to(device);masks={}
    for task in (['aponeurosis','fascicle'] if args.task=='both' else ['aponeurosis']):
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):ck=torch.load(P/f'checkpoints/{task}_best.pt',map_location='cpu',weights_only=True)
        model=UNet().to(device);model.load_state_dict(ck['model_state_dict']);model.eval()
        with torch.inference_mode():prob=model(x).sigmoid()[0,0].cpu().numpy()
        masks[task]=cv2.resize(prob,(a.shape[1],a.shape[0]),interpolation=cv2.INTER_LINEAR)>=.5
        Image.fromarray(masks[task].astype('uint8')*255).save(out/f'{task}_mask.png')
    r=from_masks(masks['aponeurosis'],masks.get('fascicle'))
    r.update(filename=Path(args.image).name,original_shape=list(a.shape),pipeline='local_backup_dual_unet' if args.task=='both' else 'local_backup_aponeurosis_only',physical_calibration_available=False)
    (out/'prediction.json').write_text(json.dumps(r,indent=2))
    rgb=np.repeat(normalized(a)[...,None],3,-1)
    for task,color in [('aponeurosis',[255,160,20]),('fascicle',[20,230,255])]:
        if task in masks:rgb[masks[task]]=(rgb[masks[task]]*.3+np.array(color)*.7).astype('uint8')
    Image.fromarray(rgb).save(out/'overlay.jpg')
    print(json.dumps({k:r.get(k) for k in ['filename','status','pa_image_deg','fl_px','mt_px','warnings']}))


if __name__=='__main__':main()
