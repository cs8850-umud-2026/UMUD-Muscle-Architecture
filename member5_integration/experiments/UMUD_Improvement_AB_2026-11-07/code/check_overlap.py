"""Exact decoded-pixel matching and coarse perceptual screening; not subject verification."""
from common import *
def exact(a):return hashlib.sha256(str(a.shape).encode()+np.asarray(a,dtype='float32').tobytes()).hexdigest()
def signature(a):
    x=cv2.resize(norm(a),(32,32),interpolation=cv2.INTER_AREA).astype('float32');d=cv2.dct(x)[:8,:8].ravel()[1:];return d>np.median(d)
def main():
    refs=[];seen=set()
    for task in ['aponeurosis','fascicle']:
        for r in rows(P/f'manifests/{task}_selected.csv'):
            key=(r['image_path'],r['split'],task)
            if key not in seen:seen.add(key);refs.append((r['image_path'],r['split'],task))
    for p in (RAW/'test_images_v2/test_set_v2').iterdir():
        if p.suffix.lower() in ['.tif','.png']:refs.append((str(p.relative_to(RAW)),'competition_test','test'))
    db=[]
    for path,split,task in refs:
        a=gray(RAW/path);db.append((path,split,task,exact(a),signature(a)))
    out=[]
    for p in sorted(BENCH.glob('*.tif')):
        a=gray(p);sig=signature(a);h=exact(a);matches=[r for r in db if r[3]==h];best=sorted(db,key=lambda r:int(np.count_nonzero(sig!=r[4])))[:3]
        out.append({'image_id':p.stem,'exact_matches':[{'path':r[0],'split':r[1],'task':r[2]} for r in matches],'nearest_phash':[{'path':r[0],'split':r[1],'task':r[2],'hamming63':int(np.count_nonzero(sig!=r[4]))} for r in best]})
    dump(P/'external_benchmark/overlap_audit.json',{'method':'decoded grayscale float32 exact hash + 63-bit DCT perceptual nearest neighbors','limitation':'No subject IDs. Different crops/rotations/adjacent frames can evade this audit. Perceptual similarity is not proof of identity.','images':out})
    print('Exact overlap images',sum(bool(r['exact_matches']) for r in out));print('Near <= 5',[(r['image_id'],r['nearest_phash'][0]) for r in out if r['nearest_phash'][0]['hamming63']<=5],flush=True)
if __name__=='__main__':main()
