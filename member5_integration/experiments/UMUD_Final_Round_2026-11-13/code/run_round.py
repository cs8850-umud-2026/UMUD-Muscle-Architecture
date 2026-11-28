"""Bounded final experiment. Extract features, freeze comparison, then export.

Full feature extraction reads the existing local experiment/data folders.
Replay uses only this package's inputs and extracted feature JSON files.
"""
from pathlib import Path
import argparse,csv,json,hashlib,math,sys
import numpy as np
import cv2
from PIL import Image
from orientation_methods import mask_hypotheses,tensor_direction,run_methods
from official_metric import score_errors

P=Path(__file__).resolve().parents[1]
W=P.parent
R=W/'UMUD_RoadTo040_2026-11-09'
S=W/'UMUD_Optimization_Suite_2026-11-08'
KEYS=['pa_deg','fl_mm','mt_mm']
METHODS=['threshold_consensus','image_tensor','guarded_tensor_hybrid']

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def dump(p,obj):p.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False))
def writecsv(p,rs):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rs for k in r)));w.writeheader();w.writerows(rs)
def keyed(rs):return {r['image_id']:r for r in rs}
def numbers(r):return {k:float(r[k]) for k in KEYS}

def prepare():
    from openpyxl import load_workbook
    bench=S/'external_benchmark/architecture/benchmark_dataset_architecture_v0.1.0'
    vals=iter(load_workbook(bench/'Results_benchmark_architecture_v0.1.0.xlsx',data_only=True).active.values)
    headings=next(vals);expert={r['ImageID']:r for r in (dict(zip(headings,v)) for v in vals)}
    refgeo=keyed(json.loads((R/'reports/baseline_geometry_details.json').read_text()))
    b2=keyed([r for r in rows(S/'experiments/geometry_measurements.csv') if r['variant']=='consensus_angle'])
    excluded={r['image_id'] for r in json.loads((S/'external_benchmark/registered_overlap.json').read_text())['images'] if r['registered_matches']}
    measurements=rows(R/'reports/benchmark_all_measurements.csv')
    mapping={'reference_0.51346':('reference_0.51346','frozen'),
             'prior_threshold015_free':('frozen_tam_threshold','frozen'),
             'prior_threshold015_locked':('frozen_tam_threshold','locked_pair')}
    lookup={name:keyed([r for r in measurements if r['policy']==policy and r['geometry']==geometry]) for name,(policy,geometry) in mapping.items()}
    contexts=[]
    for n in b2:
        if not all(b2[n][k] for k in KEYS):continue
        control={name:{k:float(rs[n][k]) if rs[n][k] else float(b2[n][k]) for k in KEYS} for name,rs in lookup.items()}
        assert control['prior_threshold015_locked']['mt_mm']==control['reference_0.51346']['mt_mm']
        contexts.append({'image_id':n,'image_path':str((bench/(n+'.tif')).relative_to(W)),
                         'probability_path':str((R/'cache/probabilities/tam_frozen/benchmark'/(n+'.npz')).relative_to(W)),
                         'aponeuroses':refgeo[n].get('aponeuroses',[]),'mm_per_pixel':10/float(expert[n]['Scale_pixel_per_cm']),
                         'truth':{k:float(b2[n]['true_'+k]) for k in KEYS},'screened':n not in excluded,'controls':control})
    assert len(contexts)==34 and sum(c['screened'] for c in contexts)==14
    dump(P/'inputs/benchmark_context.json',contexts)
    refs=rows(P/'reference/submission_02_A2_aponeurosis_ensemble.csv')
    controls={'prior_threshold015_free':keyed(rows(P/'reference/candidate_01_frozen_tam_threshold_frozen.csv')),
              'prior_threshold015_locked':keyed(rows(P/'reference/candidate_10_frozen_tam_threshold_locked_pair.csv'))}
    scales={r['image_id']:r['mm_per_pixel'] for r in json.loads((S/'baseline_0.73796/calibration_final.json').read_text())}
    geo=json.loads((R/'reports/frozen_reference_geometry.json').read_text());contexts=[]
    for r in refs:
        n=r['image_id'];control={'reference_0.51346':numbers(r),**{k:numbers(v[n]) for k,v in controls.items()}}
        assert control['prior_threshold015_locked']['mt_mm']==control['reference_0.51346']['mt_mm']
        contexts.append({'image_id':n,'image_path':str(Path('UMUD_Member2_OpenCV/data/raw/test_images_v2/test_set_v2')/n),
                         'probability_path':str((R/'cache/probabilities/tam_frozen/test'/(Path(n).stem+'.npz')).relative_to(W)),
                         'aponeuroses':geo[n].get('aponeuroses',[]),'mm_per_pixel':scales[n],'controls':control})
    assert len(contexts)==309
    dump(P/'inputs/test_context.json',contexts)
    frozen=[f for folder in ['code','reference','inputs'] for f in (P/folder).rglob('*') if f.is_file() and '__pycache__' not in f.parts]
    dump(P/'reports/pre_evaluation_hashes.json',[{'file':str(f.relative_to(P)),'sha256':sha(f)} for f in frozen])

def extract(subset):
    contexts=json.loads((P/'inputs'/f'{subset}_context.json').read_text());out=[];provenance=[]
    for i,c in enumerate(contexts):
        imagepath=W/c['image_path'];a=np.asarray(Image.open(imagepath));a=a[...,:3].astype('float32').mean(-1) if a.ndim==3 else a
        qpath=W/c['probability_path']
        with np.load(qpath) as d:
            assert tuple(d['original_shape'])==tuple(a.shape)
            q=np.asarray(Image.fromarray(d['prob'].astype('float32')).resize((a.shape[1],a.shape[0]),Image.Resampling.BILINEAR))
        feature={'image_id':c['image_id'],'shape':list(a.shape),'aponeuroses':c['aponeuroses'],'mm_per_pixel':c['mm_per_pixel']}
        if len(c['aponeuroses'])==2:
            u,d=c['aponeuroses'];feature['hypotheses']=mask_hypotheses(q,u,d);feature['tensor']=tensor_direction(a,u,d)
        else:feature.update(hypotheses=[],tensor={})
        out.append(feature);provenance.append({'image_id':c['image_id'],'image_sha256':sha(imagepath),'tam_probability_sha256':sha(qpath)})
        if (i+1)%10==0:print('EXTRACT',subset,i+1,flush=True)
    dump(P/'features'/f'{subset}.json',out);dump(P/'reports'/f'{subset}_input_provenance.json',provenance)

def replay(subset):
    contexts=json.loads((P/'inputs'/f'{subset}_context.json').read_text());features=keyed(json.loads((P/'features'/f'{subset}.json').read_text()));rs=[];details=[]
    for c in contexts:
        n=c['image_id'];prior=c['controls']['prior_threshold015_locked']
        for name,v in c['controls'].items():rs.append({'policy':name,'image_id':n,**v})
        candidates=run_methods(features[n],prior)
        for name,r in candidates.items():
            assert r['values']['mt_mm']==c['controls']['reference_0.51346']['mt_mm']
            assert all(math.isfinite(r['values'][k]) for k in KEYS)
            rs.append({'policy':name,'image_id':n,**r['values']});details.append({'policy':name,'image_id':n,**r})
    writecsv(P/'research_outputs'/f'{subset}_predictions.csv',rs);dump(P/'reports'/f'{subset}_method_details.json',details)
    return contexts,rs,details

def evaluate():
    cs,rs,details=replay('benchmark');truth={r['image_id']:r['truth'] for r in cs};policies=list(cs[0]['controls'])+METHODS;summary=[]
    for cohort in ['all34','screened14']:
        ids=[r['image_id'] for r in cs if cohort=='all34' or r['screened']]
        for name in policies:
            by=keyed([r for r in rs if r['policy']==name]);errors=np.array([[abs(by[n][k]-truth[n][k]) for k in KEYS] for n in ids]);mae=errors.mean(0)
            summary.append({'cohort':cohort,'policy':name,'n':len(ids),'score':score_errors(errors),
                            'pa_mae_deg':float(mae[0]),'fl_mae_mm':float(mae[1]),'mt_mae_mm':float(mae[2]),
                            'pa_primary_contribution':float(mae[0]/18),'fl_primary_contribution':float(mae[1]/36),'mt_primary_contribution':float(mae[2]/9)})
    writecsv(P/'reports/benchmark_metrics.csv',summary)
    def metric(n,cohort):return next(r for r in summary if r['policy']==n and r['cohort']==cohort)
    rank=[]
    for n in policies:
        value=float(np.mean([metric(n,c)['score'] for c in ['all34','screened14']]))
        rank.append({'policy':n,'balanced_local_score':value})
    by={r['policy']:r for r in rank};base=by['reference_0.51346']['balanced_local_score'];prior=by['prior_threshold015_locked']['balanced_local_score']
    assert abs(base-.21096325915414113)<1e-12
    assert abs(prior-.1888203772400609)<1e-12
    assert abs(by['prior_threshold015_free']['balanced_local_score']-.1872509803896667)<1e-12
    for r in rank:
        r['relative_gain_vs_frozen_percent']=100*(1-r['balanced_local_score']/base)
        r['relative_gain_vs_prior_locked_percent']=100*(1-r['balanced_local_score']/prior)
        r['passes_predeclared_new_method_gate']=r['policy'] in METHODS and r['balanced_local_score']<=.98*prior and all(metric(r['policy'],c)['score']<metric('reference_0.51346',c)['score'] for c in ['all34','screened14'])
    rank.sort(key=lambda r:r['balanced_local_score']);dump(P/'reports/local_ranking.json',rank)
    # Descriptive only: same reused data, not a new holdout or a leaderboard interval.
    rng=np.random.default_rng(20261113);uncertainty=[]
    for cohort in ['all34','screened14']:
        ids=[r['image_id'] for r in cs if cohort=='all34' or r['screened']];samples=rng.integers(0,len(ids),size=(5000,len(ids)))
        lookup={n:keyed([r for r in rs if r['policy']==n]) for n in policies}
        for n in policies[1:]:
            for reference in ['reference_0.51346','prior_threshold015_locked']:
                delta=np.array([np.mean((np.abs([lookup[n][i][k]-truth[i][k] for k in KEYS])-np.abs([lookup[reference][i][k]-truth[i][k] for k in KEYS]))/[6,12,3]) for i in ids])
                lo,hi=np.quantile(delta[samples].mean(1),[.025,.975]);uncertainty.append({'cohort':cohort,'policy':n,'reference':reference,'mean_primary_delta':float(delta.mean()),'bootstrap_lower95':float(lo),'bootstrap_upper95':float(hi),'selection_reused_data':True})
    writecsv(P/'reports/descriptive_uncertainty.csv',uncertainty)
    accepted=[r['policy'] for r in rank if r['passes_predeclared_new_method_gate']]
    # Keep one prior independently reproducible candidate; at most one new method.
    selected=['prior_threshold015_free',accepted[0] if accepted else 'prior_threshold015_locked']
    lock={'selected':selected,'new_methods_passing_gate':accepted,'benchmark_data_reused':True,'test_not_used_for_selection':True,
          'ranking_sha256':sha(P/'reports/local_ranking.json'),'plan_sha256':sha(P/'inputs/experiment_plan.json'),
          'orientation_code_sha256':sha(P/'code/orientation_methods.py')}
    dump(P/'reports/selection_locked_before_test.json',lock)
    print('RANKING',json.dumps(rank,indent=2),flush=True);print('SELECTED',selected,flush=True)

def export():
    lock=json.loads((P/'reports/selection_locked_before_test.json').read_text())
    assert lock['orientation_code_sha256']==sha(P/'code/orientation_methods.py')
    assert lock['plan_sha256']==sha(P/'inputs/experiment_plan.json')
    cs,rs,details=replay('test');refs=keyed(rows(P/'reference/submission_02_A2_aponeurosis_ensemble.csv'));summaries=[]
    for name in list(cs[0]['controls'])+METHODS:
        predictions=[{'image_id':r['image_id'],**{k:r[k] for k in KEYS}} for r in rs if r['policy']==name]
        assert len(predictions)==309 and len({r['image_id'] for r in predictions})==309
        assert [r['image_id'] for r in predictions]==list(refs)
        assert all(5<=r['pa_deg']<=45 and 30<=r['fl_mm']<=200 and 10<=r['mt_mm']<=50 and r['fl_mm']>=r['mt_mm'] for r in predictions)
        file=P/'research_outputs'/f'{name}.csv';writecsv(file,predictions)
        if name=='reference_0.51346':assert sha(file)==sha(P/'reference/submission_02_A2_aponeurosis_ensemble.csv')
        if name=='prior_threshold015_free':assert sha(file)==sha(P/'reference/candidate_01_frozen_tam_threshold_frozen.csv')
        if name=='prior_threshold015_locked':assert sha(file)==sha(P/'reference/candidate_10_frozen_tam_threshold_locked_pair.csv')
        changes=[]
        for r in predictions:
            changes.append({'image_id':r['image_id'],**{k+'_delta':r[k]-float(refs[r['image_id']][k]) for k in KEYS}})
        writecsv(P/'reports'/f'{name}_test_changes.csv',changes)
        summary={'policy':name,'rows':309,'sha256':sha(file),'changed_rows':sum(any(abs(r[k+'_delta'])>1e-8 for k in KEYS) for r in changes),
                 'changed_counts':{k:sum(abs(r[k+'_delta'])>1e-8 for r in changes) for k in KEYS},
                 'max_absolute_change':{k:max(abs(r[k+'_delta']) for r in changes) for k in KEYS},
                 'applied_on':sum(r['changed_by_method'] for r in details if r['policy']==name) if name in METHODS else None,
                 'new_public_score':None,'submitted':False,'recommended':name in lock['selected']}
        if name in METHODS:assert summary['changed_counts']['mt_mm']==0
        if name in lock['selected']:
            number=lock['selected'].index(name)+1
            dest=P/'submissions'/f'submission_{number:02d}_{name}.csv';dest.write_bytes(file.read_bytes());summary['recommended_file']=dest.name
        summaries.append(summary)
    dump(P/'reports/export_verification.json',summaries)
    print('EXPORT',json.dumps(summaries,indent=2),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','benchmark','test','replay']);args=ap.parse_args();cv2.setNumThreads(2)
    if args.stage=='prepare':prepare()
    elif args.stage=='benchmark':extract('benchmark');evaluate()
    elif args.stage=='test':extract('test');export()
    else:evaluate();export()
