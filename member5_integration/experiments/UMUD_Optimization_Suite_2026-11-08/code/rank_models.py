"""Compare model policies using identical consensus geometry and A2 fallback."""
from common import *
KEYS=['pa_deg','fl_mm','mt_mm']
def main():
    rs=rows(P/'experiments/model_measurements.csv');base={r['image_id']:r for r in rows(P/'experiments/geometry_measurements.csv') if r['variant']=='consensus_angle'};ex={r['image_id'] for r in json.loads((P/'external_benchmark/registered_overlap.json').read_text())['images'] if r['registered_matches']};names=list(dict.fromkeys(r['variant'] for r in rs));summary=[]
    for cohort,ids in [('all_diagnostic',list(base)),('screened',[n for n in base if n not in ex])]:
        valid=[n for n in ids if all(base[n][k] for k in KEYS)]
        for name in ['A2_fixed_masks']+names:
            by=base if name=='A2_fixed_masks' else {r['image_id']:r for r in rs if r['variant']==name};err=[];relative=[];fallback=0
            for n in valid:
                r=by[n];t=np.array([float(base[n]['true_'+k]) for k in KEYS]);v=[]
                for k in KEYS:
                    if not r[k]:fallback+=1
                    v.append(float(r[k] or base[n][k]))
                e=abs(np.array(v)-t);err.append(e);relative.append(float(np.mean(e/t)))
            m=np.mean(err,axis=0);summary.append({'cohort':cohort,'variant':name,'n':len(valid),'mean_relative_error':float(np.mean(relative)),'pa_mae_deg':float(m[0]),'fl_mae_mm':float(m[1]),'mt_mae_mm':float(m[2]),'fallback_values_to_A2':fallback})
    summary.sort(key=lambda r:(r['cohort'],r['mean_relative_error']));writecsv(P/'reports/model_geometry_ranking.csv',summary);print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
