"""Recompute both inherited .15 candidates from frozen probability/mask inputs.

Requires the existing RoadTo040 package next to this directory. Does not change it.
"""
from pathlib import Path
import sys,csv,json,hashlib
P=Path(__file__).resolve().parents[1]
R=P.parent/'UMUD_RoadTo040_2026-11-09'
sys.path.insert(0,str(R/'code'))
from project import REF,cv2,np,Image
from evaluate import pred
from geometry_experiments import compute
from run_test_suite import finalize

def load_csv(p):
    with p.open() as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    cv2.setNumThreads(2)
    base=load_csv(P/'reference/submission_02_A2_aponeurosis_ensemble.csv')
    fallback={r['image_id']:r for r in load_csv(REF/'submissions/submission_01_A2_consensus.csv')}
    scales={r['image_id']:r['mm_per_pixel'] for r in json.loads((REF/'baseline_0.73796/calibration_final.json').read_text())}
    geos=json.loads((R/'reports/frozen_reference_geometry.json').read_text())
    outputs={'frozen':[],'locked_pair':[]};policy={'components':[['tam_frozen',False,1.]],'threshold':.15}
    for i,b in enumerate(base):
        n=b['image_id'];stem=Path(n).stem
        apo=np.asarray(Image.open(REF/'candidate_masks/ensemble'/(stem+'.png')))>0
        local=np.asarray(Image.open(REF/'frozen_inputs/local_fascicle_test_masks'/(stem+'.png')))>0
        q=pred(policy,'test',stem,apo.shape);mask=q>=.15
        for mode in outputs:
            r=compute(apo,mask,q,scales[n],local,mode,geos[n]);v,_,_=finalize(r,scales[n],fallback[n]);outputs[mode].append({'image_id':n,**v})
        if (i+1)%75==0:print('PRIOR_RECHECK',i+1,flush=True)
    dest=P/'reports/prior_candidates_rerun';dest.mkdir(exist_ok=True);checked=[]
    for mode,old in [('frozen','candidate_01_frozen_tam_threshold_frozen.csv'),('locked_pair','candidate_10_frozen_tam_threshold_locked_pair.csv')]:
        path=dest/old
        with path.open('w',newline='') as f:
            writer=csv.DictWriter(f,['image_id','pa_deg','fl_mm','mt_mm']);writer.writeheader();writer.writerows(outputs[mode])
        assert sha(path)==sha(P/'reference'/old),(old,'reproduction mismatch')
        checked.append({'file':old,'rows':len(outputs[mode]),'sha256':sha(path),'recomputed_from_probability_and_masks':True,'byte_identical':True})
    (P/'reports/prior_candidates_recheck.json').write_text(json.dumps(checked,indent=2))
    print(json.dumps(checked,indent=2),flush=True)

if __name__=='__main__':main()
