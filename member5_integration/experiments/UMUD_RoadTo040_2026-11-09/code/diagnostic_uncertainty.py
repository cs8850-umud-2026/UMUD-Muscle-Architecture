"""Post-selection descriptive paired bootstrap; never used to tune or re-rank."""
from project import *

def main():
    registry=json.loads((R/'submissions/candidates.json').read_text());allrows=rows(R/'reports/benchmark_all_measurements.csv');base={r['image_id']:r for r in allrows if r['policy']=='reference_0.51346'};fallback={r['image_id']:r for r in rows(REF/'experiments/geometry_measurements.csv') if r['variant']=='consensus_angle'};excluded={r['image_id'] for r in json.loads((REF/'external_benchmark/registered_overlap.json').read_text())['images'] if r['registered_matches']};keys=['pa_deg','fl_mm','mt_mm'];out=[]
    def errors(row,n):return np.abs(np.array([float(row[k]) if row[k] else float(fallback[n][k]) for k in keys])-np.array([float(fallback[n]['true_'+k]) for k in keys]))
    for cohort in ['all34','screened14']:
        ids=[n for n in base if all(fallback[n][k] for k in keys) and (cohort=='all34' or n not in excluded)];eb=np.stack([errors(base[n],n) for n in ids]);rng=np.random.default_rng(20261109);draw=rng.integers(len(ids),size=(5000,len(ids)))
        for c in registry:
            rr={r['image_id']:r for r in allrows if r['policy']==c['policy']['name'] and r['geometry']==c['geometry']};ec=np.stack([errors(rr[n],n) for n in ids]);delta=ec-eb;score_delta=(delta/np.array([6.,12.,3.])).mean(1);boot=score_delta[draw].mean(1);ci=np.quantile(boot,[.025,.975]);out.append(dict(candidate=c['file'],cohort=cohort,n=len(ids),primary_score_delta=float(score_delta.mean()),paired_bootstrap_lower95=float(ci[0]),paired_bootstrap_upper95=float(ci[1]),includes_zero=bool(ci[0]<=0<=ci[1]),pa_mae_delta_deg=float(delta[:,0].mean()),fl_mae_delta_mm=float(delta[:,1].mean()),mt_mae_delta_mm=float(delta[:,2].mean())))
    writecsv(R/'reports/diagnostic_paired_uncertainty.csv',out);dump(R/'reports/uncertainty_scope.json',{'resamples':5000,'seed':20261109,'pairing':'same diagnostic images, candidate minus frozen reference; negative better','statistic':'primary official score only, excluding tiny tie breakers','not_inferential_guarantee':'Post-selection reused small diagnostic data. Image bootstrap ignores unknown subject/source dependence and multiple candidate selection. Intervals are descriptive, not Kaggle confidence bounds or evidence of reaching0.4.','selection_use':'none; run after audit and export without modifying candidates'})
    print('PAIRED_BOOTSTRAP_COMPLETE',flush=True)
if __name__=='__main__':main()
