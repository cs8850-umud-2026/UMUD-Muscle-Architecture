"""Fixed 512/768 probability average on the development-selected new model.
No retraining, no audit labels, no test-specific edits. CPU fp32 inference.
"""
from project import *
from infer import entries
import time

def generate(spec):
    torch.set_num_threads(2);cv2.setNumThreads(2);name='multiscale_'+spec['name'];cp=R/'checkpoints'/(spec['name']+'.pt');digest=sha(cp);m=checkpoint_model(spec);m.load_state_dict(torch.load(cp,map_location='cpu',weights_only=True)['model_state_dict']);m.eval();started=time.monotonic();computed=0
    for subset in ['development','benchmark','test','audit']:
        out=R/'cache/probabilities'/name/subset;out.mkdir(parents=True,exist_ok=True)
        for i,(stem,path) in enumerate(entries(subset)):
            dest=out/(stem+'.npz')
            if dest.exists():
                with np.load(dest) as d:assert str(d['checkpoint_sha256'])==digest and d['prob'].dtype==np.float32
                continue
            im=gray(path);x=normalize_input(tensor(im.astype(np.float32),768),spec)
            with torch.inference_mode():
                p=m(x)[0,0].sigmoid().numpy();f=m(x.flip(-1))[0,0].sigmoid().flip(-1).numpy();t=(p+f)/2
            with np.load(R/'cache/probabilities'/spec['name']/subset/(stem+'.npz')) as low:
                p=(p+restore(low['prob'],(768,768)))/2;t=(t+restore(low['tta'],(768,768)))/2
            computed+=1
            np.savez_compressed(dest,prob=p.astype('float32'),tta=t.astype('float32'),original_shape=np.array(im.shape),checkpoint_sha256=digest)
            if (i+1)%50==0:print('MULTISCALE',name,subset,i+1,flush=True)
    metadata=R/'experiments/inference_variants.json';prior=json.loads(metadata.read_text()) if metadata.exists() else [];old=next((v for v in prior if v['name']==name),{});elapsed=time.monotonic()-started
    dump(metadata,[{'name':name,'parent':spec['name'],'parent_checkpoint_sha256':digest,'sizes':[512,768],'weights':[.5,.5],'device':'cpu','seconds':old.get('seconds',elapsed) if computed==0 else elapsed,'new_images_computed':computed,'latest_cache_check_seconds':elapsed,'direction_head_used':False}]);return name
