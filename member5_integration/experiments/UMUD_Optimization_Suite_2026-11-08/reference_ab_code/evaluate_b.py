"""Original-resolution paired evaluation and all-309 B aponeurosis inference."""
import time
from scipy.ndimage import binary_erosion,distance_transform_edt
from common import *
from train_b import make_model,SIZE
def metrics(p,t):
    inter=np.logical_and(p,t).sum();ps=p.sum();ts=t.sum()
    dice=float(2*inter/(ps+ts)) if ps+ts else 1.;iou=float(inter/(ps+ts-inter)) if ps+ts-inter else 1.
    pe=p^binary_erosion(p);te=t^binary_erosion(t)
    if pe.any() and te.any():
        pd=distance_transform_edt(~te)[pe];td=distance_transform_edt(~pe)[te];asd=float((pd.mean()+td.mean())/2);hd95=float(max(np.quantile(pd,.95),np.quantile(td,.95)))
    else:asd=None;hd95=None
    return {'dice':dice,'iou':iou,'symmetric_boundary_distance_px':asd,'hd95_px':hd95}
def main():
    torch.set_num_threads(4);device='mps' if torch.backends.mps.is_available() else 'cpu';m=make_model(False).to(device)
    ck=torch.load(P/'checkpoints/aponeurosis_resnet34_best.pt',map_location='cpu',weights_only=True);m.load_state_dict(ck['model_state_dict']);m.eval()
    out=P/'B_resnet34';(out/'validation_masks').mkdir(exist_ok=True);(out/'test_masks').mkdir(exist_ok=True)
    result=[];start=time.monotonic()
    for r in rows(P/'manifests/aponeurosis_selected.csv'):
        if r['split']!='validation':continue
        a=gray(RAW/r['image_path']);t=np.array(Image.open(RAW/r['mask_path']))==int(r['candidate_foreground_value'])
        pred=predict(m,a,SIZE,.5,device,standardize=True);old=np.array(Image.open(P/'frozen_inputs/local_aponeurosis_validation_masks'/(Path(r['filename']).stem+'.png')))>0
        assert pred.shape==old.shape==t.shape
        Image.fromarray(pred.astype('uint8')*255).save(out/'validation_masks'/(Path(r['filename']).stem+'.png'))
        metrics_old=metrics(old,t);metrics_b=metrics(pred,t)
        result.append({'filename':r['filename'],'pixel_hash':r['pixel_hash'],'candidate_group':r['candidate_group'],**{'baseline_'+k:v for k,v in metrics_old.items()},**{'B_'+k:v for k,v in metrics_b.items()},'dice_delta':metrics_b['dice']-metrics_old['dice']})
    writecsv(out/'validation_comparison.csv',result)
    summary={'n':len(result),'selected_epoch':ck['epoch'],'checkpoint_sha256':sha(P/'checkpoints/aponeurosis_resnet34_best.pt'),'baseline':{},'B':{},'caution':'Same validation set selects checkpoints for both; not an untouched holdout. Boundary errors are mask-outline distances in original pixels, not expert anatomical measurement errors.'}
    for variant in ['baseline','B']:
        for metric in ['dice','iou','symmetric_boundary_distance_px','hd95_px']:
            vals=[r[variant+'_'+metric] for r in result if r[variant+'_'+metric] is not None];summary[variant][metric]=float(np.mean(vals));summary[variant][metric+'_n']=len(vals)
    rng=np.random.default_rng(2026);groups={}
    for r in result:groups.setdefault(r['candidate_group'],[]).append(r['dice_delta'])
    ds=np.array([np.mean(v) for v in groups.values()]);boot=np.array([rng.choice(ds,len(ds),replace=True).mean() for _ in range(3000)])
    summary['paired_dice']={'improved_images':sum(r['dice_delta']>0 for r in result),'mean_delta':float(np.mean([r['dice_delta'] for r in result])),'candidate_groups':len(ds),'group_weighted_delta_ci95':np.quantile(boot,[.025,.975]).tolist(),'interpretation':'Descriptive bootstrap, candidate groups are not verified subject IDs'}
    dump(out/'validation_summary.json',summary);print(json.dumps(summary),flush=True)
    files=sorted((RAW/'test_images_v2/test_set_v2').glob('*'))
    for i,p in enumerate([p for p in files if p.suffix.lower() in ['.tif','.png']]):
        a=gray(p);pred=predict(m,a,SIZE,.5,device,standardize=True);Image.fromarray(pred.astype('uint8')*255).save(out/'test_masks'/(p.stem+'.png'))
        if (i+1)%75==0:print('B test',i+1,flush=True)
    print('evaluation seconds',time.monotonic()-start,flush=True)
if __name__=='__main__':main()
