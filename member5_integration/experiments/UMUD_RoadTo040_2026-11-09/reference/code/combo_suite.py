"""Four prespecified ways to use the best screened non-A2 model policy.
Model choice is local development selection, not a claim of independent performance.
"""
from common import *
KEYS=['pa_deg','fl_mm','mt_mm'];POLICIES=['failure_only','weak_pair_gate','agree_blend50','blend25']
def num(v):return None if v is None or v=='' else float(v)
def combine(base,alt,bmeta,ameta,policy):
    bv={k:num(base.get(k)) for k in KEYS};av={k:num(alt.get(k)) for k in KEYS};complete=all(av[k] is not None for k in KEYS);bmissing=bmeta.get('missing_geometry',any(v is None for v in bv.values()));margin=num(bmeta.get('pair_margin'));altmargin=num(ameta.get('pair_margin'));accepted=num(ameta.get('accepted_fascicles')) or 0
    gate=complete and (bmissing or (policy=='weak_pair_gate' and margin is not None and margin<.1 and altmargin is not None and altmargin>.2 and accepted>=2))
    agree=complete and all(bv[k] is not None and abs(av[k]-bv[k])<lim for k,lim in [('pa_deg',3),('fl_mm',15),('mt_mm',3)])
    chosen={};used=False
    for k in KEYS:
        b=bv[k];a=av[k]
        if b is None:chosen[k]=a;used|=a is not None
        elif a is None:chosen[k]=b
        elif policy in ['failure_only','weak_pair_gate']:chosen[k]=a if gate else b;used|=gate
        elif policy=='agree_blend50':chosen[k]=.5*(a+b) if agree else b;used|=agree
        elif policy=='blend25':chosen[k]=.75*b+.25*a;used=True
    return chosen,used
def main():
    ranking=rows(P/'reports/model_geometry_ranking.csv');best=next(r['variant'] for r in ranking if r['cohort']=='screened' and r['variant']!='A2_fixed_masks');dump(P/'experiments/combo_plan.json',{'selected_model_policy':best,'combination_policies':POLICIES,'selection_basis':'Lowest screened 14-image relative-error development result among non-A2 policies; not leaderboard','weak_pair_gate':'A2 missing, or A2 margin<.1 and alternative margin>.2 with >=2 accepted fascicles','agreement_gate':'PA<3deg, FL<15mm, MT<3mm disagreement'})
    base={r['image_id']:r for r in rows(P/'experiments/geometry_measurements.csv') if r['variant']=='consensus_angle'};alt={r['image_id']:r for r in rows(P/'experiments/model_measurements.csv') if r['variant']==best};bm={r['image_id']:r for r in json.loads((P/'experiments/geometry_details.json').read_text()) if r['variant']=='consensus_angle'};measurements=[]
    for policy in POLICIES:
        for n,b in base.items():
            v,used=combine(b,alt[n],{'pair_margin':bm[n].get('pair_score_margin')},alt[n],policy);measurements.append({'variant':policy,'image_id':n,'used_alternative':used,**v,**{'true_'+k:b['true_'+k] for k in KEYS}})
    writecsv(P/'experiments/combo_measurements.csv',measurements)
    base_test={r['image_id']:r for r in rows(P/'experiments/test_geometry/consensus_angle/submission.csv')};alt_test={r['image_id']:r for r in rows(P/f'experiments/test_model/{best}/submission.csv')};bm_test={r['image_id']:r for r in json.loads((P/'experiments/test_geometry/consensus_angle/geometry.json').read_text())};am_test={r['image_id']:r for r in json.loads((P/f'experiments/test_model/{best}/geometry.json').read_text())};summaries=[]
    for policy in POLICIES:
        out=P/'experiments/test_combo'/policy;out.mkdir(parents=True,exist_ok=True);test=[];aud=[]
        for n,b in base_test.items():
            bmeta={'pair_margin':bm_test[n].get('pair_score_margin'),'missing_geometry':bm_test[n]['pa_image_deg'] is None};ameta={'pair_margin':am_test[n].get('pair_score_margin'),'accepted_fascicles':am_test[n].get('accepted_fascicles',0)};ar=dict(alt_test[n])
            # A model's numerical A fallback is not independent model evidence.
            for k,rawkey in [('pa_deg','pa_image_deg'),('fl_mm','fl_px'),('mt_mm','mt_column_inner_px')]:
                if am_test[n].get(rawkey) is None:ar[k]=None
            v,used=combine(b,ar,bmeta,ameta,policy)
            for k,(lo,hi) in {'pa_deg':(5,45),'fl_mm':(30,200),'mt_mm':(10,50)}.items():v[k]=float(np.clip(v[k] if v[k] is not None else float(b[k]),lo,hi))
            v['fl_mm']=max(v['fl_mm'],v['mt_mm']);test.append({'image_id':n,**v});aud.append({'image_id':n,'used_alternative':used})
        writecsv(out/'submission.csv',test);writecsv(out/'audit.csv',aud);summaries.append({'variant':policy,'selected_model_policy':best,'n':309,'used_alternative_images':sum(r['used_alternative'] for r in aud),'sha256':sha(out/'submission.csv'),'public_score':None})
    dump(P/'reports/test_combo_summary.json',summaries);print(json.dumps(summaries,indent=2),flush=True)
if __name__=='__main__':main()
