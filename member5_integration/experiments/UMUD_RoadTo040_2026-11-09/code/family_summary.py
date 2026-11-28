from project import *

def summarize():
    ranking=json.loads((R/'experiments/measurement_selection_locked.json').read_text());policies={p['name']:p for p in json.loads((R/'experiments/policies_locked_before_audit.json').read_text())};ref=next(r for r in ranking if r['policy']=='reference_0.51346');groups=[('reference_0.51346',[ref]),('old_Tam_threshold_only',[r for r in ranking if r['policy']=='frozen_tam_threshold']),('Tam_half_BCE',[r for r in ranking if r['policy']=='tam_half45']),('old_Tam_TTA',[r for r in ranking if r['policy'] in ['frozen_tam_tta','frozen_tam_tta25']])]
    for spec in PLAN['models']:
        groups.append((spec['name'],[r for r in ranking if r['policy'] in policies and len(policies[r['policy']]['components'])==1 and policies[r['policy']]['components'][0][0]==spec['name']]))
    groups.extend([('multiscale',[r for r in ranking if r['policy'].startswith('multiscale_')]),('best_fixed_blend',[r for r in ranking if r['policy'].startswith(('blend_','ensemble_'))])]);out=[]
    for name,items in groups:
        if not items:continue
        best=min(items,key=lambda r:r['balanced_diagnostic_objective']);out.append({'family':name,'policy':best['policy'],'geometry':best['geometry'],'threshold':policies[best['policy']]['threshold'] if best['policy'] in policies else .25,'local_score34':best['all34']['official_formula_local_score'],'local_score14':best['screened14']['official_formula_local_score'],'balanced_local_score':best['balanced_diagnostic_objective'],'local_gain_percent':100*(1-best['balanced_diagnostic_objective']/ref['balanced_diagnostic_objective']),**{f'{cohort}_{k}':best[cohort][k] for cohort in ['all34','screened14'] for k in ['pa_mae_deg','fl_mae_mm','mt_mae_mm']}})
    writecsv(R/'reports/model_family_best_measurements.csv',out);return out
if __name__=='__main__':summarize()
