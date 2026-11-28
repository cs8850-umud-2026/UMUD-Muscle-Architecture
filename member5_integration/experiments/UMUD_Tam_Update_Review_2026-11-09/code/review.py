"""Controlled Tam checkpoint review. Frozen aponeurosis, geometry, scales and fallback.
Uses existing sibling optimization suite; never runs downloaded notebook.
"""
import sys
from pathlib import Path
R=Path(__file__).resolve().parents[1]
S=R.parent/'UMUD_Optimization_Suite_2026-11-08'
sys.path.insert(0,str(S/'code'))
from common import *
from tam_model import UNet
from run_test_suite import calculate,finalize
from evaluate_model_suite import probability
from sweep_geometry import expert_rows,targets,values,bounded
import shutil,time
cv2.setNumThreads(2); torch.set_num_threads(4)
D='mps' if torch.backends.mps.is_available() else 'cpu'
SRC=R/'source/unet512_half_bce_20261108_220830'
ck=torch.load(SRC/'best_fascicle_unet.pt',map_location='cpu',weights_only=True)
m=UNet().to(D);m.load_state_dict(ck['model_state_dict']);m.eval();old=loadtam(D)
def prob(net,a):
    # Exact notebook preprocessing includes float32 before percentile normalization.
    with torch.inference_mode(): p=net(tensor(a.astype(np.float32),512).to(D)).sigmoid()[0,0].cpu().numpy()
    return np.asarray(Image.fromarray(p).resize((a.shape[1],a.shape[0]),Image.Resampling.BILINEAR))
def score(pred,t):
    tp=int((pred&t).sum());fp=int((pred&~t).sum());fn=int((~pred&t).sum());den=2*tp+fp+fn
    return dict(dice=2*tp/den if den else 1.,iou=tp/(tp+fp+fn) if tp+fp+fn else 1.,tp=tp,fp=fp,fn=fn)
manifest=rows(S/'manifests/fascicle_selected.csv'); val=[r for r in manifest if r['split']=='validation']
assert set(r['filename'] for r in val)==set(r['filename'] for r in rows(SRC/'original_size_results.csv'))
checks={'device':D,'checkpoint_sha256':sha(SRC/'best_fascicle_unet.pt'),'checkpoint_metadata':{k:v for k,v in ck.items() if k!='model_state_dict'},'validation_same_239_filenames':True}
vs=[]
for i,r in enumerate(val):
    a=gray(RAW/r['image_path']);t=np.asarray(Image.open(RAW/r['mask_path']))==int(r['candidate_foreground_value'])
    for name,net,ts in [('old',old,[.25,.4]),('new',m,[.25,.4,.45])]:
        p=prob(net,a)
        for th in ts:vs.append({'variant':f'{name}_{th:.2f}','filename':r['filename'],**score(p>=th,t)})
    if (i+1)%40==0: print('validation',i+1,'/',len(val),flush=True)
writecsv(R/'reports/validation_per_image.csv',vs)
sums=[]
for name in dict.fromkeys(r['variant'] for r in vs):
    rr=[r for r in vs if r['variant']==name];tp=sum(r['tp'] for r in rr);fp=sum(r['fp'] for r in rr);fn=sum(r['fn'] for r in rr)
    sums.append(dict(variant=name,n=len(rr),dice=float(np.mean([r['dice'] for r in rr])),iou=float(np.mean([r['iou'] for r in rr])),precision=tp/(tp+fp),recall=tp/(tp+fn)))
writecsv(R/'reports/validation_summary.csv',sums);print('validation summary',sums,flush=True)
# Paired uncertainty descriptive only: frames not guaranteed independent subjects.
rng=np.random.default_rng(42);paired=[]
for oldname in ['old_0.25','old_0.40']:
    b={r['filename']:r['dice'] for r in vs if r['variant']==oldname}
    dif=np.array([r['dice']-b[r['filename']] for r in vs if r['variant']=='new_0.45'])
    boots=np.mean(rng.choice(dif,(10000,len(dif)),replace=True),axis=1)
    paired.append(dict(reference=oldname,mean_difference=float(dif.mean()),improved=int((dif>0).sum()),worsened=int((dif<0).sum()),descriptive_image_bootstrap95=np.quantile(boots,[.025,.975]).tolist()))
checks['paired_dice']=paired
# Recompute test masks; audit shipped masks against both thresholds.
scales={r['image_id']:r['mm_per_pixel'] for r in json.loads((S/'baseline_0.73796/calibration_final.json').read_text())}
base=rows(S/'submissions/submission_02_A2_aponeurosis_ensemble.csv');fallback={r['image_id']:r for r in rows(S/'submissions/submission_01_A2_consensus.csv')}
assert sha(S/'submissions/submission_02_A2_aponeurosis_ensemble.csv')=='010de4c7aca0d0c57a640e80525352ff0ffd0bc09651423c76e1f7c7391dde7a'
shutil.copy2(S/'submissions/submission_02_A2_aponeurosis_ensemble.csv',R/'submissions/reference_public_0.51346.csv')
outs={.25:[],.45:[]}; audits=[];mask_checks=[]
for i,b in enumerate(base):
    n=b['image_id'];stem=Path(n).stem;a=gray(RAW/'test_images_v2/test_set_v2'/n);p=prob(m,a)
    apo=np.asarray(Image.open(S/'candidate_masks/ensemble'/(stem+'.png')))>0;local=np.asarray(Image.open(S/'frozen_inputs/local_fascicle_test_masks'/(stem+'.png')))>0
    shipped=np.asarray(Image.open(SRC/'test_fascicle_masks'/(n+'_mask.png')))
    assert shipped.shape==a.shape and set(np.unique(shipped))<={0,255}
    orig=np.asarray(Image.open(S/'frozen_inputs/tam_test_masks'/(n+'_mask.png')))>0
    # Recheck exact frozen output for all 309 cases.
    rv,_,_=finalize(calculate(apo,orig,local,scales[n],{'aggregation':'consensus'},None),scales[n],fallback[n])
    assert all(abs(rv[k]-float(b[k]))<1e-10 for k in rv),(n,rv,b)
    for th in outs:
        mask=p>=th;dest=R/f'masks/new_{th:.2f}';dest.mkdir(exist_ok=True);Image.fromarray(mask.astype('uint8')*255).save(dest/(n+'_mask.png'))
        mask_checks.append(dict(image_id=n,threshold=th,pixel_agreement=float((mask==(shipped>0)).mean()),foreground_dice=score(mask,shipped>0)['dice']))
        r=calculate(apo,mask,local,scales[n],{'aggregation':'consensus'},None);v,raw,flags=finalize(r,scales[n],fallback[n]);outs[th].append(dict(image_id=n,**v));audits.append(dict(image_id=n,threshold=th,source=r['fascicle_source'],flags=';'.join(f.replace('_A_fallback','_frozen_A2_fallback') for f in flags),**v))
    if (i+1)%40==0:print('test',i+1,'/309',flush=True)
for th,rr in outs.items():writecsv(R/f'submissions/candidate_Tam_epoch25_threshold{th:.2f}.csv',rr)
writecsv(R/'reports/test_audit.csv',audits);writecsv(R/'reports/shipped_mask_verification.csv',mask_checks)
checks['frozen_0.51346_reproduced_all309']=True
checks['shipped_mask_agreement']={str(th):{'mean_pixel_agreement':float(np.mean([r['pixel_agreement'] for r in mask_checks if r['threshold']==th])),'mean_foreground_dice':float(np.mean([r['foreground_dice'] for r in mask_checks if r['threshold']==th]))} for th in outs}
checks['test_changes']={str(th):{k:{'changed':sum(abs(float(b[k])-r[k])>1e-8 for b,r in zip(base,rr)),'mean_absolute_change':float(np.mean([abs(float(b[k])-r[k]) for b,r in zip(base,rr)]))} for k in ['pa_deg','fl_mm','mt_mm']} for th,rr in outs.items()}
# Re-infer new Tam on public benchmark. Same cached ensemble aponeurosis.
policy=[['old_local',True,.5],['resnet_aug_boundary',True,.5]]
br=[]
for row in expert_rows():
    n=row['ImageID'];a=gray(BENCH/(n+'.tif'));p=prob(m,a);data=np.load(S/'external_benchmark/predictions'/(n+'.npz'));apo=probability(policy,'benchmark',n,a.shape)>=.5;scale=10/row['Scale_pixel_per_cm']
    for name,mask in [('old_0.25',data['tam']),('new_0.25',p>=.25),('new_0.45',p>=.45)]:
        r=calculate(apo,mask,data['local_fasc'],scale,{'aggregation':'consensus'},a);br.append(dict(variant=name,image_id=n,source=r['fascicle_source'],**bounded(values(r,scale)),**{'true_'+k:v for k,v in targets(row).items()}))
writecsv(R/'reports/benchmark_measurements.csv',br)
b2={r['image_id']:r for r in rows(S/'experiments/geometry_measurements.csv') if r['variant']=='consensus_angle'}
ex={r['image_id'] for r in json.loads((S/'external_benchmark/registered_overlap.json').read_text())['images'] if r['registered_matches']};ks=['pa_deg','fl_mm','mt_mm'];summary=[]
for cohort in ['all_diagnostic','screened_diagnostic']:
    ids=[n for n in b2 if all(b2[n][k] for k in ks) and (cohort=='all_diagnostic' or n not in ex)]
    for name in ['old_0.25','new_0.25','new_0.45']:
        rs={r['image_id']:r for r in br if r['variant']==name};errs=[];fb=0
        for n in ids:
            r=rs[n];v=[]
            for k in ks:
                if r[k] is None:fb+=1
                v.append(float(b2[n][k]) if r[k] is None else r[k])
            errs.append(np.abs(np.array(v)-[float(b2[n]['true_'+k]) for k in ks]))
        summary.append(dict(cohort=cohort,variant=name,n=len(ids),pa_mae_deg=float(np.mean(errs,axis=0)[0]),fl_mae_mm=float(np.mean(errs,axis=0)[1]),mt_mae_mm=float(np.mean(errs,axis=0)[2]),fallback_values=fb))
writecsv(R/'reports/benchmark_summary.csv',summary);print('benchmark',summary,flush=True)
checks['submissions']={f.name:{'sha256':sha(f),'rows':len(rows(f)),'public_score':.51346 if f.name.startswith('reference') else None} for f in (R/'submissions').glob('*.csv')}
for f in (R/'submissions').glob('*.csv'):
    rr=rows(f);assert len(rr)==309 and [r['image_id'] for r in rr]==[r['image_id'] for r in base]
    assert all(np.isfinite(float(r[k])) for r in rr for k in ks)
dump(R/'reports/verification.json',checks);print('DONE',flush=True)
