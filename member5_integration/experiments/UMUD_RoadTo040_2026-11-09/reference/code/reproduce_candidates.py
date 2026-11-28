"""Recompute selected CSVs from bundled binary masks. No raw images or GPU needed."""
from common import *
from run_test_suite import calculate,finalize
def main():
    cv2.setNumThreads(2);candidates=json.loads((P/'submissions/candidates.json').read_text());scales={r['image_id']:r['mm_per_pixel'] for r in json.loads((P/'baseline_0.73796/calibration_final.json').read_text())};out=P/'reproduced';out.mkdir(exist_ok=True);verified=[]
    for c in candidates:
        fallback=P/c['fallback']
        if 'submissions/' in c['fallback']:fallback=out/Path(c['fallback']).name
        base=rows(fallback);result=[]
        for b in base:
            n=b['image_id'];stem=Path(n).stem;apo=np.asarray(Image.open(P/c['mask_dir']/(stem+'.png')))>0;tam=np.asarray(Image.open(P/'frozen_inputs/tam_test_masks'/(n+'_mask.png')))>0;local=np.asarray(Image.open(P/'frozen_inputs/local_fascicle_test_masks'/(stem+'.png')))>0
            r=calculate(apo,tam,local,scales[n],c['geometry'],None);v,_,_=finalize(r,scales[n],b);result.append({'image_id':n,**v})
        dest=out/c['file'];writecsv(dest,result);assert sha(dest)==c['sha256'],(c['id'],sha(dest),c['sha256']);verified.append({'candidate':c['id'],'rows':len(result),'byte_identical':True,'sha256':sha(dest)})
    dump(P/'reports/reproduction_verification.json',verified);print(json.dumps(verified,indent=2),flush=True)
if __name__=='__main__':main()
