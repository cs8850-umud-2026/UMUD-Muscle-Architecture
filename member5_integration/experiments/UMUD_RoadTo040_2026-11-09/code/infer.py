import argparse,gc,time
from project import *
import project

def entries(subset):
    if subset in ['development','audit']:
        return [(Path(r['filename']).stem,RAW/r['image_path']) for r in rows(R/'manifests/fascicle_split.csv') if r['phase']==subset]
    if subset=='benchmark':return [(f.stem,f) for f in sorted(BENCH.glob('*.tif'))]
    return [(f.stem,f) for f in sorted((RAW/'test_images_v2/test_set_v2').iterdir()) if f.suffix.lower() in ['.tif','.png']]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--models',default='all');ap.add_argument('--device',default=DEVICE);ap.add_argument('--subsets',default='development,benchmark,test,audit');args=ap.parse_args();project.DEVICE=args.device;torch.set_num_threads(2);cv2.setNumThreads(2)
    specs=[dict(name='tam_frozen',kind='tam',enhanced=False),dict(name='tam_half_bce',kind='tam',enhanced=False)]+PLAN['models']+(json.loads((R/'experiments/extra_models.json').read_text()) if (R/'experiments/extra_models.json').exists() else [])
    for spec in specs:
        if args.models!='all' and spec['name'] not in args.models.split(','):continue
        cp=REF/'checkpoints/tam_fascicle_frozen.pt' if spec['name']=='tam_frozen' else R/'checkpoints'/(spec['name']+'.pt')
        if not cp.exists():raise FileNotFoundError(cp)
        cphash=sha(cp);ck=torch.load(cp,map_location='cpu',weights_only=True);m=checkpoint_model(spec).to(args.device);m.load_state_dict(ck['model_state_dict']);m.eval()
        for subset in args.subsets.split(','):
            out=R/'cache/probabilities'/spec['name']/subset;out.mkdir(parents=True,exist_ok=True);tt=time.monotonic()
            for i,(stem,path) in enumerate(entries(subset)):
                f=out/(stem+'.npz')
                if f.exists():
                    with np.load(f) as existing:
                        if str(existing['checkpoint_sha256'])==cphash and existing['prob'].dtype==np.float32:continue
                    raise RuntimeError('Stale or non-float32 probability cache: '+str(f))
                a=gray(path);x=normalize_input(tensor(a.astype(np.float32),512),spec).to(args.device)
                with torch.inference_mode():
                    z=m(x);zf=m(x.flip(-1));p=z[0,0].sigmoid();q=zf[0,0].sigmoid().flip(-1);qt=(p+q)/2
                    kw=dict(prob=p.cpu().numpy().astype('float32'),tta=qt.cpu().numpy().astype('float32'),original_shape=np.array(a.shape),checkpoint_sha256=cphash)
                    if spec['enhanced']:kw['direction']=z[0,1:3].tanh().cpu().numpy().astype('float32')
                    np.savez_compressed(f,**kw)
                if (i+1)%50==0:print(spec['name'],subset,i+1,flush=True)
            print('DONE',spec['name'],subset,'seconds',round(time.monotonic()-tt,1),flush=True)
        del m;gc.collect()
        if args.device=='mps':torch.mps.empty_cache()
if __name__=='__main__':main()
