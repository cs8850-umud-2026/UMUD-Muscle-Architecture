"""Screen six spread-out frames against training/validation images; one-video level."""
from common import *
from check_overlap import signature
from check_registered_overlap import prep,match
def main():
    cv2.setNumThreads(2);refs=[]
    for task in ['aponeurosis','fascicle']:
        for r in rows(P/f'manifests/{task}_selected.csv'):refs.append({'path':r['image_path'],'split':r['split'],'task':task,'sig':signature(gray(RAW/r['image_path']))})
    out=[];cache={}
    for i in [0,32,64,96,128,166]:
        path=P/f'external_benchmark/dynamic_eval/frames/frame_{i:05d}.png';a,ka,da=prep(path);sig=signature(gray(path));flipsig=signature(np.fliplr(gray(path)));near=sorted(refs,key=lambda r:min(np.count_nonzero(sig!=r['sig']),np.count_nonzero(flipsig!=r['sig'])))[:12];matches=[]
        for r in near:
            if r['path'] not in cache:cache[r['path']]=prep(RAW/r['path'])
            b,kb,db=cache[r['path']]
            for flip in [False,True]:
                aa,kk,dd=a,ka,da
                if flip:aa=np.fliplr(a).copy();kk,dd=cv2.SIFT_create(nfeatures=500).detectAndCompute(aa,None)
                m=match(aa,kk,dd,b,kb,db)
                if m and m['strong_match']:matches.append({k:v for k,v in r.items() if k!='sig'}|m|{'horizontal_flip':flip})
        out.append({'frame':i,'matches':matches})
    dump(P/'external_benchmark/dynamic_eval/overlap_audit.json',{'frames_screened':6,'frames_with_matches':sum(bool(r['matches']) for r in out),'one_video_group_has_detected_overlap':any(r['matches'] for r in out),'records':out,'limitation':'Limited perceptual candidate search; no subject IDs. No match does not establish independence. Any strong matching frame flags the entire video group.'});print(out,flush=True)
if __name__=='__main__':main()
