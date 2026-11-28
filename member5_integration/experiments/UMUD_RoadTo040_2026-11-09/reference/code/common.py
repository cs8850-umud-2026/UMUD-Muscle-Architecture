"""Shared paths and frozen preprocessing. Raw Kaggle data stay outside this package."""
from pathlib import Path
import os,csv,json,hashlib
import numpy as np
from PIL import Image
import torch,cv2
P=Path(__file__).resolve().parents[1]
W=P.parent
RAW=Path(os.environ.get('UMUD_DATA_ROOT',W/'UMUD_Member2_OpenCV/data/raw'))
OLD=W/'UMUD_Competition_Submission_2026-11-06'
M4=W/'UMUD_Member4_Aponeurosis'
BENCH=P/'external_benchmark/architecture/benchmark_dataset_architecture_v0.1.0'
def rows(p):return list(csv.DictReader(Path(p).open()))
def writecsv(p,rs):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rs for k in r)));w.writeheader();w.writerows(rs)
def dump(p,obj):Path(p).write_text(json.dumps(obj,indent=2,ensure_ascii=False))
def gray(p):
    a=np.array(Image.open(p))
    return a[...,:3].astype(np.float32).mean(-1) if a.ndim==3 else a
def norm(a):
    lo,hi=np.percentile(a,[1,99]);return (np.clip((a-lo)/max(hi-lo,1e-6),0,1)*255).astype('uint8')
def tensor(a,size):return torch.from_numpy(np.array(Image.fromarray(norm(a)).resize((size,size),Image.Resampling.BILINEAR)).astype('float32')/255)[None,None]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def loadlocal(task,device):
    from local_model import UNet
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):ck=torch.load(P/f'checkpoints/{task}_best.pt',map_location='cpu',weights_only=True)
    m=UNet().to(device);m.load_state_dict(ck['model_state_dict']);return m.eval()
def loadtam(device):
    from tam_model import UNet
    ck=torch.load(P/'checkpoints/tam_fascicle_frozen.pt',map_location='cpu',weights_only=True)
    m=UNet().to(device);m.load_state_dict(ck['model_state_dict']);return m.eval()
def predict(m,a,size,threshold,device,pil_resize=False,standardize=False):
    x=tensor(a,size).to(device)
    if standardize:x=(x-.449)/.226
    with torch.inference_mode():prob=m(x).sigmoid()[0,0].cpu().numpy()
    if pil_resize:prob=np.asarray(Image.fromarray(prob).resize((a.shape[1],a.shape[0]),Image.Resampling.BILINEAR))
    else:prob=cv2.resize(prob,(a.shape[1],a.shape[0]),interpolation=cv2.INTER_LINEAR)
    return prob>=threshold
