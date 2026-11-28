"""Predeclared three-point local threshold refinement; no leaderboard calls.

Uses the existing frozen RoadTo040 models' probability caches and geometry code.
Never changes an original folder, model, calibration, or selected Kaggle entry.
"""
from pathlib import Path
import sys,json,csv,hashlib,math
OUT=Path(__file__).resolve().parents[1]
ROAD=OUT.parent/'UMUD_RoadTo040_2026-11-09'
sys.path.insert(0,str(ROAD/'code'))
from project import R,REF,BENCH,cv2,np,Image,gray
from evaluate import pred
from evaluate_model_suite import probability as apo_probability
from geometry_experiments import compute
from sweep_geometry import values,bounded
from run_test_suite import finalize
from official_metric import score_errors

KEYS=['pa_deg','fl_mm','mt_mm']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def readcsv(p):
    with p.open() as f:return list(csv.DictReader(f))
def dump(p,obj):p.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False))
def writecsv(p,rs):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rs for k in r)));w.writeheader();w.writerows(rs)

def estimate(threshold,apo,q,local,scale,reference_geo,baseline,fallback,subset):
    r=compute(apo,q>=threshold,q,scale,local,'locked_pair',reference_geo)
    if r.get('aponeuroses',[])!=reference_geo.get('aponeuroses',[]):
        return dict(baseline),{'rejected_changed_pair':True,'numeric_fallback':False}
    if subset=='test':v,raw,flags=finalize(r,scale,fallback)
    else:
        raw=values(r,scale);v=bounded(raw);flags=[]
        for k in KEYS:
            if v[k] is None:v[k]=float(fallback[k]);flags.append(k+'_fallback')
    raw_mt=v['mt_mm'];v['mt_mm']=baseline['mt_mm']
    if subset=='test':v['fl_mm']=max(v['fl_mm'],v['mt_mm'])
    return v,{'rejected_changed_pair':False,'numeric_fallback':any('fallback' in f for f in flags),
              'source':r.get('fascicle_source'),'flags':flags,'mt_preservation_needed':raw_mt!=v['mt_mm']}

def benchmark():
    cv2.setNumThreads(2);plan=json.loads((OUT/'inputs/plan.json').read_text());ts=[.15]+plan['new_thresholds']
    cs=json.loads((OUT/'inputs/benchmark_context.json').read_text())
    geos={r['image_id']:r for r in json.loads((R/'reports/baseline_geometry_details.json').read_text())}
    b2={r['image_id']:r for r in readcsv(REF/'experiments/geometry_measurements.csv') if r['variant']=='consensus_angle'}
    results=[];audit=[]
    for i,c in enumerate(cs):
        n=c['image_id'];a=gray(BENCH/(n+'.tif'));data=np.load(REF/'external_benchmark/predictions'/(n+'.npz'))
        apo=apo_probability([['old_local',True,.5],['resnet_aug_boundary',True,.5]],'benchmark',n,a.shape)>=.5
        q=pred({'components':[['tam_frozen',False,1.]]},'benchmark',n,a.shape)
        baseline=c['controls']['prior_threshold015_locked']
        for t in ts:
            v,d=estimate(t,apo,q,data['local_fasc'],c['mm_per_pixel'],geos[n],baseline,b2[n],'benchmark')
            if t==.15:assert all(abs(v[k]-baseline[k])<1e-10 for k in KEYS),(n,v,baseline)
            results.append({'threshold':t,'image_id':n,**v})
            audit.append({'threshold':t,'image_id':n,**d})
        if (i+1)%10==0:print('BENCH',i+1,flush=True)
    writecsv(OUT/'reports/benchmark_predictions.csv',results);dump(OUT/'reports/benchmark_audit.json',audit)
    metrics=[];rng=np.random.default_rng(20261113);intervals=[]
    for cohort in ['all34','screened14']:
        subset=[c for c in cs if cohort=='all34' or c['screened']];by={t:{r['image_id']:r for r in results if r['threshold']==t} for t in ts}
        errors={t:np.array([[abs(by[t][c['image_id']][k]-c['truth'][k]) for k in KEYS] for c in subset]) for t in ts}
        draws=rng.integers(0,len(subset),size=(5000,len(subset)))
        for t in ts:
            e=errors[t];mae=e.mean(0)
            metrics.append({'cohort':cohort,'threshold':t,'n':len(subset),'score':score_errors(e),'pa_mae_deg':float(mae[0]),'fl_mae_mm':float(mae[1]),'mt_mae_mm':float(mae[2])})
            if t!=.15:
                delta=((e-errors[.15])/[6,12,3]).mean(1);lo,hi=np.quantile(delta[draws].mean(1),[.025,.975]);intervals.append({'cohort':cohort,'threshold':t,'mean_primary_delta':float(delta.mean()),'lower95':float(lo),'upper95':float(hi),'reused_data_not_independent':True})
    writecsv(OUT/'reports/benchmark_metrics.csv',metrics);writecsv(OUT/'reports/descriptive_uncertainty.csv',intervals)
    by={(r['threshold'],r['cohort']):r for r in metrics};base=float(np.mean([by[(.15,c)]['score'] for c in ['all34','screened14']]));assert abs(base-.1888203772400609)<1e-12
    ranking=[]
    for t in ts:
        score=float(np.mean([by[(t,c)]['score'] for c in ['all34','screened14']]))
        ranking.append({'threshold':t,'balanced_local_score':score,'gain_vs_049749_local_percent':100*(1-score/base),
                        'passes_gate':t!=.15 and score<=.98*base and all(by[(t,c)]['score']<=by[(.15,c)]['score'] for c in ['all34','screened14'])})
    ranking.sort(key=lambda r:r['balanced_local_score']);dump(OUT/'reports/ranking.json',ranking)
    selected=next((r['threshold'] for r in ranking if r['passes_gate']),None)
    dump(OUT/'reports/selection_locked.json',{'threshold':selected,'code_sha256':sha(Path(__file__)),'plan_sha256':sha(OUT/'inputs/plan.json'),'ranking_sha256':sha(OUT/'reports/ranking.json'),'locked_before_test':True})
    print(json.dumps(ranking,indent=2),flush=True)

def test():
    cv2.setNumThreads(2);lock=json.loads((OUT/'reports/selection_locked.json').read_text());t=lock['threshold']
    assert lock['code_sha256']==sha(Path(__file__)) and lock['plan_sha256']==sha(OUT/'inputs/plan.json')
    if t is None:
        dump(OUT/'reports/export_verification.json',{'new_candidate_exported':False,'reason':'No threshold passed local gate','submitted_to_kaggle':False});return
    cs=json.loads((OUT/'inputs/test_context.json').read_text());geos=json.loads((R/'reports/frozen_reference_geometry.json').read_text())
    fallback={r['image_id']:r for r in readcsv(REF/'submissions/submission_01_A2_consensus.csv')}
    baseline={r['image_id']:{k:float(r[k]) for k in KEYS} for r in readcsv(OUT/'reference/baseline_0.49749.csv')}
    result=[];control=[];audit=[]
    for i,c in enumerate(cs):
        n=c['image_id'];stem=Path(n).stem;apo=np.asarray(Image.open(REF/'candidate_masks/ensemble'/(stem+'.png')))>0
        local=np.asarray(Image.open(REF/'frozen_inputs/local_fascicle_test_masks'/(stem+'.png')))>0
        q=pred({'components':[['tam_frozen',False,1.]]},'test',stem,apo.shape)
        for threshold,destination in [(.15,control),(t,result)]:
            v,d=estimate(threshold,apo,q,local,c['mm_per_pixel'],geos[n],baseline[n],fallback[n],'test')
            destination.append({'image_id':n,**v})
            if threshold==t:audit.append({'image_id':n,**d,**{k+'_delta':v[k]-baseline[n][k] for k in KEYS}})
        if (i+1)%75==0:print('TEST',i+1,flush=True)
    writecsv(OUT/'research_outputs/reproduced_baseline_0.49749.csv',control)
    assert sha(OUT/'research_outputs/reproduced_baseline_0.49749.csv')==sha(OUT/'reference/baseline_0.49749.csv')
    assert len(result)==309 and len({r['image_id'] for r in result})==309 and [r['image_id'] for r in result]==list(baseline)
    assert all(5<=r['pa_deg']<=45 and 30<=r['fl_mm']<=200 and 10<=r['mt_mm']<=50 and r['fl_mm']>=r['mt_mm'] for r in result)
    assert all(r['mt_mm']==baseline[r['image_id']]['mt_mm'] for r in result)
    filename=f'submission_threshold_{str(t).replace(".","p")}_locked.csv';dest=OUT/'submissions'/filename;writecsv(dest,result);dump(OUT/'reports/test_audit.json',audit)
    stats={'new_candidate_exported':True,'file':filename,'threshold':t,'rows':309,'sha256':sha(dest),'baseline_reproduced_byte_identically':True,
           'changed_counts':{k:sum(abs(r[k+'_delta'])>1e-8 for r in audit) for k in KEYS},
           'max_abs_changes':{k:max(abs(r[k+'_delta']) for r in audit) for k in KEYS},
           'rejected_pair_changes':sum(r['rejected_changed_pair'] for r in audit),'all_309_mt_identical_to_049749':True,
           'public_score':None,'submitted_to_kaggle':False}
    dump(OUT/'reports/export_verification.json',stats);print(json.dumps(stats,indent=2),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='benchmark':benchmark()
    elif sys.argv[1]=='test':test()
    else:raise ValueError('Use benchmark or test')
