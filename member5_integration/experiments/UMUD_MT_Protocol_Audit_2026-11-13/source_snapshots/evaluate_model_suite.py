"""45 mask validations (15 probability policies x 3 thresholds), then 15 geometry checks.
Thresholds selected on the fixed 71-image segmentation validation set only.
"""
from common import *
from infer_suite import MODELS,getprob
from sweep_geometry import expert_rows,targets,values,bounded
from geometry_suite import from_masks
VARIANTS={s['name']:[(s['name'],False,1.)] for s in MODELS}
VARIANTS.update({s['name']+'_tta':[(s['name'],True,1.)] for s in MODELS})
for n in ['old_B','local_aug_boundary','resnet_aug_boundary','deeplab_resnet34']:VARIANTS['ensemble_old_'+n]=[('old_local',True,.5),(n,True,.5)]
VARIANTS['ensemble_all']=[(s['name'],True,.2) for s in MODELS]
def probability(policy,subset,stem,shape):return sum(w*getprob(n,subset,stem,shape,tta) for n,tta,w in policy)
def main():
    manifest=[r for r in rows(P/'manifests/aponeurosis_selected.csv') if r['split']=='validation'];val=[];details=[];chosen={}
    for name,policy in VARIANTS.items():
        ds={t:[] for t in [.35,.5,.65]}
        for r in manifest:
            target=np.asarray(Image.open(RAW/r['mask_path']))==int(r['candidate_foreground_value']);prob=probability(policy,'validation',Path(r['filename']).stem,target.shape)
            for t in ds:
                pred=prob>=t;inter=np.logical_and(pred,target).sum();den=pred.sum()+target.sum();dice=float(2*inter/den) if den else 1.;ds[t].append(dice);details.append({'variant':name,'filename':r['filename'],'threshold':t,'dice':dice})
        for t,d in ds.items():val.append({'variant':name,'threshold':t,'mean_dice':float(np.mean(d)),'n':len(d)})
        t=max(ds,key=lambda k:np.mean(ds[k]));chosen[name]={'policy':policy,'threshold':t,'validation_dice':float(np.mean(ds[t]))};print(name,t,chosen[name]['validation_dice'],flush=True)
    writecsv(P/'reports/model_validation_thresholds.csv',val);writecsv(P/'reports/model_validation_per_image.csv',details);dump(P/'experiments/model_policies.json',chosen)
    result=[]
    for name,config in chosen.items():
        for row in expert_rows():
            n=row['ImageID'];a=gray(BENCH/(n+'.tif'));data=np.load(P/'external_benchmark/predictions'/(n+'.npz'));mask=probability(config['policy'],'benchmark',n,a.shape)>=config['threshold'];scale=10/row['Scale_pixel_per_cm'];r=from_masks(mask,data['tam'],scale,{'aggregation':'consensus'},a);source='tam'
            if r['pa_image_deg'] is None:
                alt=from_masks(mask,data['local_fasc'],scale,{'aggregation':'consensus'},a)
                if alt['pa_image_deg'] is not None:r=alt;source='local_backup'
            result.append({'variant':name,'image_id':n,'source':source,'pair_margin':r.get('pair_score_margin'),'accepted_fascicles':r.get('accepted_fascicles',0),**bounded(values(r,scale)),**{'true_'+k:v for k,v in targets(row).items()}})
        print('geometry',name,flush=True)
    writecsv(P/'experiments/model_measurements.csv',result)
if __name__=='__main__':main()
