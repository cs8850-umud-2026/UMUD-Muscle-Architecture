"""Second-stage local-feature registration of benchmark nearest-image candidates.
Checks flipped views too. A strong pixel registration indicates image reuse;
failure to match does not prove subject independence.
"""
from common import *
from check_overlap import signature
def prep(path):
    a=norm(gray(path));s=min(1,640/max(a.shape));a=cv2.resize(a,None,fx=s,fy=s);mask=np.zeros_like(a);h,w=a.shape;mask[int(.08*h):int(.92*h),int(.12*w):int(.88*w)]=255
    kp,des=cv2.SIFT_create(nfeatures=500).detectAndCompute(a,mask)
    return a,kp,des
def match(a,ka,da,b,kb,db):
    if da is None or db is None:return None
    good=[m for pair in cv2.BFMatcher().knnMatch(da,db,k=2) if len(pair)==2 for m,n in [pair] if m.distance<.7*n.distance]
    if len(good)<8:return None
    x=np.float32([ka[m.queryIdx].pt for m in good]);y=np.float32([kb[m.trainIdx].pt for m in good]);aff,inliers=cv2.estimateAffinePartial2D(x,y,method=cv2.RANSAC,ransacReprojThreshold=3)
    if aff is None:return None
    count=int(inliers.sum());pts=x[inliers.ravel()>0];span=(np.ptp(pts[:,0])*np.ptp(pts[:,1]))/(a.shape[0]*a.shape[1]) if count else 0
    return {'inliers':count,'inlier_ratio':count/len(good),'source_coverage':float(span),'strong_match':bool(count>=15 and count/len(good)>=.6 and span>=.08)}
def main():
    audit=json.loads((P/'external_benchmark/overlap_audit.json').read_text());refrows=[]
    for task in ['aponeurosis','fascicle']:
        for r in rows(P/f'manifests/{task}_selected.csv'):refrows.append({'path':r['image_path'],'split':r['split'],'task':task,'sig':signature(gray(RAW/r['image_path']))})
    results=[];cache={}
    for p in sorted(BENCH.glob('*.tif')):
        a,ka,da=prep(p);sig=signature(gray(p));flipsig=signature(np.fliplr(gray(p)))
        candidates=sorted(refrows,key=lambda r:min(np.count_nonzero(sig!=r['sig']),np.count_nonzero(flipsig!=r['sig'])))[:12];matches=[]
        for r in candidates:
            if r['path'] not in cache:cache[r['path']]=prep(RAW/r['path'])
            b,kb,db=cache[r['path']]
            for flip in [False,True]:
                aa,kk,dd=a,ka,da
                if flip:
                    aa=np.fliplr(a).copy();kk,dd=cv2.SIFT_create(nfeatures=500).detectAndCompute(aa,None)
                result=match(aa,kk,dd,b,kb,db)
                if result and result['strong_match']:matches.append({k:v for k,v in r.items() if k!='sig'}|result|{'horizontal_flip':flip})
        results.append({'image_id':p.stem,'registered_matches':matches});print(p.stem,len(matches),flush=True)
    dump(P/'external_benchmark/registered_overlap.json',{'method':'Top 12 original/flip perceptual candidates; SIFT ratio .7; RANSAC affine; >=15 inliers, >=.6 ratio, >=.08 source area','limitation':'Screen only; unknown subjects and crops can evade screening. Not a proof of independence.','images':results})
if __name__=='__main__':main()
