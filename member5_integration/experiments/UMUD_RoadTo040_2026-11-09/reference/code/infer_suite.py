"""Cache probability grids for aponeurosis variants, with horizontal-flip TTA.
Models and images never include competition labels. Float16 cache is upcast before resize.
"""
import argparse,gc
from common import *
from train_suite import make_model,SPECS
MODELS=[{'name':'old_local','kind':'local','file':'aponeurosis_best.pt','size':256}, {'name':'old_B','kind':'unet','file':'aponeurosis_resnet34_best.pt','size':384}]+[{'name':s['name'],'kind':s['kind'],'file':s['name']+'.pt','size':384} for s in SPECS]
def entries(subset):
    if subset=='validation':return [(Path(r['filename']).stem,RAW/r['image_path']) for r in rows(P/'manifests/aponeurosis_selected.csv') if r['split']=='validation']
    if subset=='benchmark':return [(p.stem,p) for p in sorted(BENCH.glob('*.tif'))]
    if subset=='test':return [(p.stem,p) for p in sorted((RAW/'test_images_v2/test_set_v2').glob('*')) if p.suffix.lower() in ['.tif','.png']]
def getprob(name,subset,stem,shape,tta=False):
    data=np.load(P/f'cache/probabilities/{name}/{subset}/{stem}.npz');q=data['tta' if tta else 'prob'].astype('float32');return cv2.resize(q,(shape[1],shape[0]),interpolation=cv2.INTER_LINEAR)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--subset',choices=['validation','benchmark','test','dev'],default='dev');ap.add_argument('--models',default='all');args=ap.parse_args();torch.set_num_threads(4);device='mps' if torch.backends.mps.is_available() else 'cpu'
    subsets=['validation','benchmark'] if args.subset=='dev' else [args.subset]
    for spec in MODELS:
        if args.models!='all' and spec['name'] not in args.models.split(','):continue
        m=make_model(spec['kind']).to(device)
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):ck=torch.load(P/'checkpoints'/spec['file'],map_location='cpu',weights_only=True)
        m.load_state_dict(ck['model_state_dict']);m.eval()
        for subset in subsets:
            out=P/f'cache/probabilities/{spec["name"]}/{subset}';out.mkdir(parents=True,exist_ok=True)
            for i,(stem,path) in enumerate(entries(subset)):
                dest=out/(stem+'.npz')
                if dest.exists():continue
                x=tensor(gray(path),spec['size']).to(device)
                if spec['kind']!='local':x=(x-.449)/.226
                with torch.inference_mode():
                    q=m(x).sigmoid()[0,0];qf=m(torch.flip(x,[-1])).sigmoid()[0,0];qt=(q+torch.flip(qf,[-1]))/2
                    np.savez_compressed(dest,prob=q.cpu().numpy().astype('float16'),tta=qt.cpu().numpy().astype('float16'))
            print(spec['name'],subset,'complete',flush=True)
        del m;gc.collect()
        if device=='mps':torch.mps.empty_cache()
if __name__=='__main__':main()
