from project import *
from orientation_proxy import target_angle
from geometry_baseline import lines_from_mask,angle,length,acute
from geometry_suite import weighted_median
from geometry_experiments import compute
from sweep_geometry import expert_rows,targets,values,bounded
from evaluate_model_suite import probability as apo_probability
from collections import defaultdict
from official_metric import score_errors
import argparse
from datetime import datetime,timezone

KEYS=['pa_deg','fl_mm','mt_mm']
def mask_angle(mask):
    cv2.setRNGSeed(2026);ls=lines_from_mask(mask,'fasc')
    if not ls:return None
    mode=max(ls,key=lambda a:sum(length(b) for b in ls if acute(angle(a),angle(b))<=8));ls=[l for l in ls if acute(angle(l),angle(mode))<=8]
    return weighted_median([angle(l) for l in ls],[length(l) for l in ls])
def pred(policy,subset,stem,shape):
    assert np.isclose(sum(c[2] for c in policy['components']),1.0)
    q=None
    for name,tta,wt in policy['components']:
        with np.load(R/'cache/probabilities'/name/subset/(stem+'.npz')) as d:
            assert tuple(d['original_shape'])==tuple(shape),(name,subset,stem,'original shape mismatch')
            a=restore(d['tta' if tta else 'prob'],shape)
        q=wt*a if q is None else q+wt*a
    return q

def score_policy(policy,subset,thresholds):
    rs=[r for r in rows(R/'manifests/fascicle_split.csv') if r['phase']==subset];detail=[]
    for r in rs:
        y=np.asarray(Image.open(RAW/r['mask_path']))==int(r['candidate_foreground_value']);truth=target_angle(y);p=pred(policy,subset,Path(r['filename']).stem,y.shape)
        for t in thresholds:
            b=p>=t;inter=int((b&y).sum());den=int(b.sum()+y.sum());dice=2*inter/den if den else 1.;aa=mask_angle(b);err=None if truth is None else (30. if aa is None else min(30.,acute(aa,truth)));detail.append(dict(policy=policy['name'],filename=r['filename'],threshold=t,dice=dice,target_angle=truth,predicted_angle=aa,angular_error_penalty=err))
    summary=[]
    for t in thresholds:
        rr=[r for r in detail if r['threshold']==t];angles=[r['angular_error_penalty'] for r in rr if r['angular_error_penalty'] is not None];di=float(np.mean([r['dice'] for r in rr]));ae=float(np.mean(angles)) if angles else 30.;summary.append(dict(policy=policy['name'],threshold=t,n=len(rr),mean_dice=di,angle_proxy_n=len(angles),angle_proxy_error_with_failure_penalty=ae,selection_objective=ae+5*(1-di),missing_predictions=sum(r['predicted_angle'] is None for r in rr)))
    return summary,detail

def development():
    policies=[{'name':'frozen_tam25','components':[['tam_frozen',False,1.]],'fixed_threshold':.25},{'name':'tam_half45','components':[['tam_half_bce',False,1.]],'fixed_threshold':.45},{'name':'frozen_tam_tta','components':[['tam_frozen',True,1.]]}]
    for s in PLAN['models']:
        for tta in [False,True]:policies.append({'name':s['name']+('_tta' if tta else ''),'components':[[s['name'],tta,1.]]})
    sums=[];details=[];chosen=[]
    for p in policies:
        ss,dd=score_policy(p,'development',[p['fixed_threshold']] if 'fixed_threshold' in p else PLAN['thresholds']);sums+=ss;details+=dd;best=min(ss,key=lambda r:r['selection_objective']);chosen.append({**p,'threshold':best['threshold'],'development':best});print('DEV',p['name'],best,flush=True)
    new=[p for p in chosen if p['components'][0][0] not in ['tam_frozen','tam_half_bce']];winner=min(new,key=lambda p:p['development']['selection_objective']);component=winner['components'][0]
    blends=[{'name':'blend_old75_new25','components':[['tam_frozen',False,.75],[component[0],component[1],.25]]},{'name':'blend_old50_new50','components':[['tam_frozen',False,.5],[component[0],component[1],.5]]},{'name':'ensemble_all_new','components':[[s['name'],True,1/len(PLAN['models'])] for s in PLAN['models']]},{'name':'blend_old50_all_new','components':[['tam_frozen',False,.5]]+[[s['name'],True,.5/len(PLAN['models'])] for s in PLAN['models']]}]
    distinct=[]
    for spec in PLAN['models']:
        choices=[p for p in new if p['components'][0][0]==spec['name']]
        distinct.append(min(choices,key=lambda p:p['development']['selection_objective']))
    distinct.sort(key=lambda p:p['development']['selection_objective'])
    for count in [2,3]:
        blends.append({'name':f'ensemble_best{count}','components':[[p['components'][0][0],p['components'][0][1],1/count] for p in distinct[:count]]})
    blends.append({'name':'blend_old50_best2','components':[['tam_frozen',False,.5]]+[[p['components'][0][0],p['components'][0][1],.25] for p in distinct[:2]]})
    for p in blends:
        ss,dd=score_policy(p,'development',PLAN['thresholds']);sums+=ss;details+=dd;best=min(ss,key=lambda r:r['selection_objective']);chosen.append({**p,'threshold':best['threshold'],'development':best});print('DEV',p['name'],best,flush=True)
    from multiscale import generate
    msname=generate(next(s for s in PLAN['models'] if s['name']==component[0]))
    mp={'name':msname,'components':[[msname,component[1],1.]],'source_parent':component[0],'sizes':[512,768]}
    ss,dd=score_policy(mp,'development',PLAN['thresholds']);sums+=ss;details+=dd;best=min(ss,key=lambda r:r['selection_objective']);chosen.append({**mp,'threshold':best['threshold'],'development':best});print('DEV',msname,best,flush=True)
    writecsv(R/'reports/development_thresholds.csv',sums);writecsv(R/'reports/development_per_image.csv',details);dump(R/'experiments/policies_locked_before_audit.json',chosen)

def supplement_old_controls():
    path=R/'experiments/policies_locked_before_audit.json';policies=json.loads(path.read_text());present={p['name'] for p in policies};ss=rows(R/'reports/development_thresholds.csv');dd=rows(R/'reports/development_per_image.csv');changed=False
    controls=[{'name':'frozen_tam_threshold','components':[['tam_frozen',False,1.]]},{'name':'frozen_tam_tta25','components':[['tam_frozen',True,1.]],'fixed_threshold':.25}]
    for p in controls:
        if p['name'] in present:continue
        assert not (R/'reports/audit_selection_lock.json').exists(),'No new controls after audit'
        sums,details=score_policy(p,'development',[p['fixed_threshold']] if 'fixed_threshold' in p else PLAN['thresholds']);best=min(sums,key=lambda v:v['selection_objective']);policies.append({**p,'threshold':best['threshold'],'development':best});ss+=sums;dd+=details;changed=True;print('DEV_CONTROL',p['name'],best,flush=True)
    if changed:writecsv(R/'reports/development_thresholds.csv',ss);writecsv(R/'reports/development_per_image.csv',dd);dump(path,policies)

def benchmark():
    supplement_old_controls()
    policies=json.loads((R/'experiments/policies_locked_before_audit.json').read_text());refgeo={r['image_id']:r for r in json.loads((R/'reports/baseline_geometry_details.json').read_text())};rr=[]
    for row in expert_rows():
        n=row['ImageID'];a=gray(BENCH/(n+'.tif'));data=np.load(REF/'external_benchmark/predictions'/(n+'.npz'));apo=apo_probability([['old_local',True,.5],['resnet_aug_boundary',True,.5]],'benchmark',n,a.shape)>=.5;scale=10/row['Scale_pixel_per_cm']
        for p in policies:
            q=pred(p,'benchmark',n,a.shape);mask=(data['tam'] if p['name'] in ['frozen_tam25','frozen_tam_threshold'] and p['threshold']==.25 else q>=p['threshold']);direction=None
            if len(p['components'])==1:
                path=R/'cache/probabilities'/p['components'][0][0]/'benchmark'/(n+'.npz')
                with np.load(path) as dat:
                    if 'direction' in dat and not p['components'][0][1]:direction=dat['direction'].astype('float32')
            modes=['frozen','probability_refine','locked_pair','locked_probability_refine']+(['aux_direction'] if direction is not None else [])
            for mode in modes:
                r=compute(apo,mask,q,scale,data['local_fasc'],mode,refgeo[n],direction);v=bounded(values(r,scale));rr.append(dict(policy=p['name'],geometry=mode,image_id=n,source=p['name'] if r['fascicle_source']=='tam' else r['fascicle_source'],**v,**{'true_'+k:v for k,v in targets(row).items()}))
        print('BENCH',n,flush=True)
    # Exact frozen reference uses original binary masks, not reduced precision probability cache.
    for row in rows(REF/'experiments/model_measurements.csv'):
        if row['variant']=='ensemble_old_resnet_aug_boundary':rr.append(dict(policy='reference_0.51346',geometry='frozen',image_id=row['image_id'],source=row['source'],**{k:float(row[k]) if row[k] else None for k in KEYS},**{'true_'+k:float(row['true_'+k]) for k in KEYS}))
    writecsv(R/'reports/benchmark_all_measurements.csv',rr);summarize_benchmark(rr)

def summarize_benchmark(rr):
    b2={r['image_id']:r for r in rows(REF/'experiments/geometry_measurements.csv') if r['variant']=='consensus_angle'};ex={r['image_id'] for r in json.loads((REF/'external_benchmark/registered_overlap.json').read_text())['images'] if r['registered_matches']};variants=list(dict.fromkeys((r['policy'],r['geometry']) for r in rr));summary=[]
    for cohort in ['all_diagnostic','screened_diagnostic']:
        ids=[n for n in b2 if all(b2[n][k] for k in KEYS) and (cohort=='all_diagnostic' or n not in ex)]
        for name,mode in variants:
            rs={r['image_id']:r for r in rr if r['policy']==name and r['geometry']==mode};errors=[];rel=[];fb=0
            for n in ids:
                r=rs[n];v=[]
                for k in KEYS:
                    if r[k] is None:fb+=1
                    v.append(float(b2[n][k]) if r[k] is None else r[k])
                t=np.array([float(b2[n]['true_'+k]) for k in KEYS]);err=np.abs(v-t);errors.append(err);rel.append(np.mean(err/t))
            mean=np.mean(errors,axis=0);summary.append(dict(cohort=cohort,policy=name,geometry=mode,n=len(ids),pa_mae_deg=float(mean[0]),fl_mae_mm=float(mean[1]),mt_mae_mm=float(mean[2]),diagnostic_mean_relative_error=float(np.mean(rel)),official_formula_local_score=score_errors(errors),fallback_values=fb))
    summary.sort(key=lambda r:(r['cohort'],r['official_formula_local_score']));writecsv(R/'reports/benchmark_ranking.csv',summary)
    # Aggregate balances all34 and screened14 using verified official metric formula. These are local diagnostic scores, not Kaggle scores.
    ranks=[]
    for name,mode in variants:
        a=next(r for r in summary if r['cohort']=='all_diagnostic' and r['policy']==name and r['geometry']==mode);b=next(r for r in summary if r['cohort']=='screened_diagnostic' and r['policy']==name and r['geometry']==mode);ranks.append(dict(policy=name,geometry=mode,balanced_diagnostic_objective=.5*(a['official_formula_local_score']+b['official_formula_local_score']),all34=a,screened14=b))
    ranks.sort(key=lambda r:r['balanced_diagnostic_objective']);dump(R/'experiments/measurement_selection_locked.json',ranks)
    print('TOP',json.dumps(ranks[:5],indent=2),flush=True)

def audit():
    assert (R/'experiments/measurement_selection_locked.json').exists()
    dump(R/'reports/audit_selection_lock.json',{'audit_started_at':datetime.now(timezone.utc).isoformat(),'policy_sha256':sha(R/'experiments/policies_locked_before_audit.json'),'measurement_selection_sha256':sha(R/'experiments/measurement_selection_locked.json'),'audit_not_used_to_change_parameters':True})
    policies=json.loads((R/'experiments/policies_locked_before_audit.json').read_text());ss=[];dd=[]
    for p in policies:
        s,d=score_policy(p,'audit',[p['threshold']]);ss+=s;dd+=d;print('AUDIT',p['name'],s,flush=True)
    writecsv(R/'reports/audit_summary.csv',ss);writecsv(R/'reports/audit_per_image.csv',dd)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['development','benchmark','audit']);args=ap.parse_args();cv2.setNumThreads(2);torch.set_num_threads(2);globals()[args.stage]()
