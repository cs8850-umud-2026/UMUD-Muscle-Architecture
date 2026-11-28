"""Rebuild model outputs from saved raw geometry, matching validation's A2 fallback.
No inference or geometry changes. Used to verify/finalize a shared fallback convention.
"""
from common import *
from run_test_suite import finalize
from collections import Counter
def main():
    fallback={r['image_id']:r for r in rows(P/'experiments/test_geometry/consensus_angle/submission.csv')};reference={r['image_id']:r for r in rows(P/'reference_A/submission.csv')};scales={r['image_id']:r['mm_per_pixel'] for r in json.loads((P/'baseline_0.73796/calibration_final.json').read_text())};summaries=[]
    for out in sorted((P/'experiments/test_model').iterdir()):
        if not out.is_dir():continue
        records=[];audit=[]
        for r in json.loads((out/'geometry.json').read_text()):
            n=r['image_id'];v,raw,flags=finalize(r,scales[n],fallback[n]);flags=[f.replace('_A_fallback','_A2_fallback') for f in flags];records.append({'image_id':n,**v});audit.append({'image_id':n,'source':r['fascicle_source'],**{'raw_'+k:x for k,x in raw.items()},**v,'flags':';'.join(flags),'pair_score_margin':r.get('pair_score_margin')})
        writecsv(out/'submission.csv',records);writecsv(out/'audit.csv',audit);summaries.append({'family':'model','variant':out.name,'n':len(records),'sha256':sha(out/'submission.csv'),'flags':dict(Counter(f for r in audit for f in r['flags'].split(';') if f)),'changed_vs_A':sum(any(abs(float(reference[r['image_id']][k])-r[k])>1e-8 for k in ['pa_deg','fl_mm','mt_mm']) for r in records),'public_score':None,'fallback_reference':'A2 consensus'})
    dump(P/'reports/test_model_summary.json',summaries);print('Refreshed',len(summaries),'model policies using A2 fallback',flush=True)
if __name__=='__main__':main()
