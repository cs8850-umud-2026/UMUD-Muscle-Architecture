"""Frozen-threshold evaluation, paired OpenCV comparison, dual-model test inference."""
import argparse,csv,hashlib,json,sys,time
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image,ImageDraw
import cv2,torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parents[1];OLD=P.parent/'UMUD_Member2_OpenCV';RAW=OLD/'data/raw'
sys.path.insert(0,str(P/'src'))
from model import UNet
from geometry import from_masks

def rows(p):return list(csv.DictReader(p.open()))
def write_csv(p,data):
    p.parent.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for r in data for k in r))
    with p.open('w') as f:w=csv.DictWriter(f,keys);w.writeheader();w.writerows(data)
def gray(path):
    with Image.open(path) as im:a=np.array(im)
    if a.ndim==3:a=a[...,:3].astype(np.float32).mean(-1)
    return a
def normalized(a):
    lo,hi=np.percentile(a,[1,99]);return (np.clip((a-lo)/max(hi-lo,1e-6),0,1)*255).astype('uint8')
def input_tensor(a):
    a=normalized(a);a=np.array(Image.fromarray(a).resize((256,256),Image.Resampling.BILINEAR))
    return torch.from_numpy(a.astype(np.float32)/255)[None,None]
def score(p,t):
    inter=np.logical_and(p,t).sum();ps=p.sum();ts=t.sum();u=ps+ts-inter
    return (float(2*inter/(ps+ts)) if ps+ts else 1.,float(inter/u) if u else 1.)
def sheet(items,path,title):
    canvas=Image.new('RGB',(1200,45+len(items)//3*310+(310 if len(items)%3 else 0)),'white');d=ImageDraw.Draw(canvas);d.text((10,10),title,fill='black')
    for k,(label,a,t,p) in enumerate(items):
        a=normalized(a);rgb=np.repeat(a[...,None],3,-1)
        if t is not None:rgb[t]=(rgb[t]*.35+np.array([255,70,30])*.65).astype('uint8')
        rgb[p]=(rgb[p]*.4+np.array([20,235,255])*.6).astype('uint8')
        pic=Image.fromarray(rgb);pic.thumbnail((395,275));x=k%3*400;y=45+k//3*310;canvas.paste(pic,(x,y+24));d.text((x+3,y+2),label,fill='black')
    canvas.save(path)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--validation-only',action='store_true');ap.add_argument('--task',choices=['both','aponeurosis','fascicle'],default='both');args=ap.parse_args()
    if args.task!='both' and not args.validation_only:ap.error('--task requires --validation-only')
    torch.set_num_threads(4);device='mps' if torch.backends.mps.is_available() else 'cpu';models={};summary={};start=time.perf_counter()
    cv_lookup={(r['dataset'],r['filename']):r for r in rows(OLD/'results/final_validation/metrics.csv')}
    for task in (['aponeurosis','fascicle'] if args.task=='both' else [args.task]):
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            ck=torch.load(P/f'checkpoints/{task}_best.pt',map_location='cpu',weights_only=True)
        model=UNet().to(device);model.load_state_dict(ck['model_state_dict']);model.eval();models[task]=model
        manifest=[r for r in rows(P/f'manifests/{task}_selected.csv') if r['split']=='validation'];result=[];draw=[]
        out=P/f'results/validation/{task}';out.mkdir(parents=True,exist_ok=True)
        with torch.inference_mode():
            for r in manifest:
                a=gray(RAW/r['image_path'])
                with Image.open(RAW/r['mask_path']) as im:t=np.array(im)==int(r['candidate_foreground_value'])
                prob=model(input_tensor(a).to(device)).sigmoid()[0,0].cpu().numpy()
                pred=cv2.resize(prob,(a.shape[1],a.shape[0]),interpolation=cv2.INTER_LINEAR)>=.5
                dice,iou=score(pred,t);cvr=cv_lookup[(r['dataset'],r['filename'])]
                cvpath=OLD/f'results/final_validation/masks/{task}/{cvr["sample_id"]}.png'
                with Image.open(cvpath) as im:cvpred=np.array(im)>0
                assert cvpred.shape==pred.shape==t.shape
                cd,ci=score(cvpred,t)
                result.append({'filename':r['filename'],'pixel_hash':r['pixel_hash'],'candidate_group':r['candidate_group'],'split':'validation','dice_original':dice,'iou_original':iou,'opencv_dice_original':cd,'opencv_iou_original':ci,'dice_difference':dice-cd,'target_pixels':int(t.sum()),'predicted_pixels':int(pred.sum()),'height':a.shape[0],'width':a.shape[1]})
                Image.fromarray(pred.astype('uint8')*255).save(out/(Path(r['filename']).stem+'.png'))
        write_csv(P/f'results/{task}_validation_comparison.csv',result)
        order=np.argsort([r['dice_original'] for r in result]);chosen=list(dict.fromkeys([int(order[i]) for i in [0,1,2,len(order)//2-1,len(order)//2,len(order)//2+1,-3,-2,-1]]))
        for i in chosen:
            r=manifest[i];a=gray(RAW/r['image_path'])
            with Image.open(RAW/r['mask_path']) as im:t=np.array(im)==int(r['candidate_foreground_value'])
            with Image.open(out/(Path(r['filename']).stem+'.png')) as im:p=np.array(im)>0
            draw.append((f'{r["filename"]} Dice={result[i]["dice_original"]:.3f}',a,t,p))
        sheet(draw,P/f'results/{task}_validation_examples.jpg',f'{task}: worst / median / best; orange=target, cyan=prediction')
        deltas=np.array([r['dice_difference'] for r in result]);rng=np.random.default_rng(2026)
        # Equal weight per exact pixel-hash group; near-duplicate/subject dependence remains.
        groups={}
        for r in result:groups.setdefault(r['pixel_hash'],[]).append(r)
        grouped=np.array([np.mean([r['dice_difference'] for r in g]) for g in groups.values()])
        boot=np.array([rng.choice(grouped,len(grouped),replace=True).mean() for _ in range(2000)])
        summary[task]={'validation_n':len(result),'unique_validation_pixel_hashes':len(groups),'selected_epoch':ck['epoch'],'network_256_dice':ck['metrics']['val_dice'],'original_resolution_mean_dice':float(np.mean([r['dice_original'] for r in result])),'original_resolution_mean_iou':float(np.mean([r['iou_original'] for r in result])),'opencv_same_images_mean_dice':float(np.mean([r['opencv_dice_original'] for r in result])),'opencv_same_images_mean_iou':float(np.mean([r['opencv_iou_original'] for r in result])),'mean_paired_dice_difference':float(deltas.mean()),'equal_pixel_group_weight_unet_dice':float(np.mean([np.mean([r['dice_original'] for r in g]) for g in groups.values()])),'equal_pixel_group_weight_opencv_dice':float(np.mean([np.mean([r['opencv_dice_original'] for r in g]) for g in groups.values()])),'descriptive_pixel_group_bootstrap_difference_ci95':np.quantile(boot,[.025,.975]).tolist(),'checkpoint_sha256':hashlib.sha256((P/f'checkpoints/{task}_best.pt').read_bytes()).hexdigest()}
        print(task,summary[task],flush=True)
    if args.validation_only:
        (P/f'results/{args.task}_validation_summary.json').write_text(json.dumps(summary,indent=2));return
    test=rows(OLD/'manifests/test.csv');write_csv(P/'manifests/test.csv',test)
    out=P/'results/test';out.mkdir(exist_ok=True);(out/'masks/aponeurosis').mkdir(parents=True,exist_ok=True);(out/'masks/fascicle').mkdir(parents=True,exist_ok=True);(out/'probabilities_256').mkdir(exist_ok=True);(out/'overlays').mkdir(exist_ok=True)
    cv_records=[json.loads(l) for l in (OLD/'results/final_test/predictions.jsonl').read_text().splitlines()]
    cvis={r['filename']:r for r in cv_records};cv_common={}
    records=[];testsheet=[]
    with torch.inference_mode():
        for i,r in enumerate(test):
            a=gray(RAW/r['image_path']);x=input_tensor(a).to(device);masks={};probs={};stem=Path(r['filename']).stem
            for task,model in models.items():
                prob=model(x).sigmoid()[0,0].cpu().numpy();probs[task]=prob.astype('float16')
                masks[task]=cv2.resize(prob,(a.shape[1],a.shape[0]),interpolation=cv2.INTER_LINEAR)>=.5
                Image.fromarray(masks[task].astype('uint8')*255).save(out/f'masks/{task}/{stem}.png')
            np.savez_compressed(out/f'probabilities_256/{stem}.npz',**probs)
            geo=from_masks(masks['aponeurosis'],masks['fascicle'])
            geo.update(filename=r['filename'],original_shape=list(a.shape),pipeline='local_backup_dual_unet',coordinate_system='original_image_pixels_xy_top_left',threshold=.5,physical_calibration_available=False)
            records.append(geo)
            cvm={}
            for task in ['aponeurosis','fascicle']:
                with Image.open(OLD/f'results/final_test/masks/{task}/{cvis[r["filename"]]["sample_id"]}.png') as im:cvm[task]=np.array(im)>0
                assert cvm[task].shape==a.shape
            cv_common[r['filename']]=from_masks(cvm['aponeurosis'],cvm['fascicle'])
            rgb=np.repeat(normalized(a)[...,None],3,-1);rgb[masks['aponeurosis']]=(rgb[masks['aponeurosis']]*.3+np.array([255,160,20])*.7).astype('uint8');rgb[masks['fascicle']]=(rgb[masks['fascicle']]*.3+np.array([20,230,255])*.7).astype('uint8')
            pic=Image.fromarray(rgb);pic.thumbnail((1000,800));pic.save(out/f'overlays/{stem}.jpg',quality=85)
            if i%max(1,len(test)//12)==0 and len(testsheet)<12:testsheet.append((r['filename'],a,masks['aponeurosis'],masks['fascicle']))
            if (i+1)%50==0:print('test',i+1,'/',len(test),flush=True)
    with (out/'predictions.jsonl').open('w') as f:
        for r in records:f.write(json.dumps(r)+'\n')
    keys=['filename','pipeline','status','pa_image_deg','fl_px','mt_px','accepted_fascicles','extrapolated_outside_image','rejected_extrapolations','valid_pair_candidates','physical_calibration_available']
    flat=[{k:r.get(k) for k in keys}|{'warnings':';'.join(r['warnings'])} for r in records];write_csv(out/'geometry_candidates.csv',flat)
    sheet(testsheet,out/'overview.jpg','Test examples: orange=apo, cyan=fascicle; predictions only, not ground truth')
    comparison=[]
    for r in records:
        cv=cvis[r['filename']];common=cv_common[r['filename']]
        comparison.append({'filename':r['filename'],'opencv_common_status':common['status'],'unet_common_status':r['status'],**{f'{method}_{key}':obj.get(key) for method,obj in [('opencv_common',common),('unet_common',r),('opencv_legacy',cv)] for key in ['pa_image_deg','fl_px','mt_px']},'note':'OpenCV common and U-Net common share geometry/QC. Legacy is retained separately. Candidate values only; no geometry ground truth or mm calibration'})
    write_csv(out/'opencv_vs_dual_unet_geometry.csv',comparison)
    with (out/'opencv_common_geometry.jsonl').open('w') as f:
        for name,r in cv_common.items():f.write(json.dumps({'filename':name,**r})+'\n')
    summary['test']={'n':len(records),'status_counts':dict(Counter(r['status'] for r in records)),'multiple_boundary_pair_candidates':sum(r['valid_pair_candidates']>1 for r in records),'with_all_three_candidate_measurements':sum(all(r.get(k) is not None for k in ['pa_image_deg','fl_px','mt_px']) for r in records),'physical_units_available':False,'official_submission_created':False,'official_score':None}
    summary['test']['opencv_common_geometry_status_counts']=dict(Counter(r['status'] for r in cv_common.values()))
    summary['limitations']=['Validation selected checkpoint; not independent final test performance.','Dimension-matched cohort, non-expert sampled alignment screen, unknown subject independence.','Original-resolution metrics and 256x256 metrics differ; compare only matching resolution/cohort.','OpenCV comparison uses the identical original-resolution target and images, but development histories differ.','PA is image-space angle; FL/MT are pixels until spacing is known.','Geometry is heuristic candidate extraction; a numeric output does not establish anatomical correctness.','Test data have no supplied geometry ground truth here; this is not official UMUD evaluation.']
    summary['evaluation_seconds']=time.perf_counter()-start;(P/'results/summary.json').write_text(json.dumps(summary,indent=2))
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for ax,task in zip(axs,['aponeurosis','fascicle']):
        h=rows(P/f'results/{task}_history.csv');ax.plot([int(r['epoch']) for r in h],[float(r['val_dice']) for r in h],label='Validation Dice @ 256');ax.set(title=task,xlabel='Epoch',ylabel='Dice',ylim=(0,1));ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();fig.savefig(P/'results/training_curves.png',dpi=180);plt.close(fig)
    print(json.dumps(summary['test']),flush=True)

if __name__=='__main__':main()
