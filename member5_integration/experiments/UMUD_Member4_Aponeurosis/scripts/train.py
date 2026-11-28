"""Train one independently seeded backup, selecting epoch on validation Dice@0.5."""
import argparse, csv, hashlib, json, random, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
P = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P/'src'))
from model import UNet


class Cached(Dataset):
    def __init__(self, x, y, indices, augment=False):
        self.x=x; self.y=y; self.indices=indices; self.augment=augment
    def __len__(self): return len(self.indices)
    def __getitem__(self, i):
        k=self.indices[i]; x=self.x[k].astype(np.float32)/255.; y=self.y[k].astype(np.float32)
        if self.augment and random.random()<.5: x=np.fliplr(x); y=np.fliplr(y)
        return torch.from_numpy(x.copy())[None],torch.from_numpy(y.copy())[None]


def loss_fn(z,y,pos_weight=None):
    p=torch.sigmoid(z); dims=(1,2,3)
    d=(2*(p*y).sum(dims)+1)/((p+y).sum(dims)+1)
    return nn.functional.binary_cross_entropy_with_logits(z,y,pos_weight=pos_weight)+(1-d).mean()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--task',choices=['aponeurosis','fascicle'],required=True)
    ap.add_argument('--epochs',type=int,default=40);ap.add_argument('--lr',type=float,default=1e-4)
    ap.add_argument('--batch',type=int,default=8);ap.add_argument('--seed',type=int,default=2026)
    ap.add_argument('--pos-weight',type=float,default=1.)
    args=ap.parse_args(); random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device='mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
    rows=list(csv.DictReader((P/f'manifests/{args.task}_selected.csv').open()))
    data=np.load(P/f'cache/{args.task}.npz');x=data['x'];y=data['y']
    tr=[i for i,r in enumerate(rows) if r['split']=='train'];va=[i for i,r in enumerate(rows) if r['split']=='validation']
    train=DataLoader(Cached(x,y,tr,True),batch_size=args.batch,shuffle=True,num_workers=0)
    val=DataLoader(Cached(x,y,va),batch_size=args.batch,shuffle=False,num_workers=0)
    config=vars(args)|{'device':device,'torch':torch.__version__,'size':256,'architecture':'UNet_32_64_128_256','loss':'BCE + soft Dice','augmentation':'horizontal flip p=0.5','threshold':.5,'selection':'maximum validation mean per-image Dice@0.5','train_n':len(tr),'validation_n':len(va),'source_manifest_sha256':hashlib.sha256((P/'manifests/source_member1.csv').read_bytes()).hexdigest(),'validation_scope':'dimension-matched preliminary cohort, used for checkpoint selection; not untouched test'}
    (P/f'configs/{args.task}.json').write_text(json.dumps(config,indent=2))
    model=UNet().to(device);opt=torch.optim.Adam(model.parameters(),lr=args.lr)
    pos_weight=torch.tensor(args.pos_weight,device=device)
    best=-1.;history=[];start=time.perf_counter()
    print(json.dumps(config),flush=True)
    for epoch in range(1,args.epochs+1):
        t=time.perf_counter();model.train();total=0.
        for a,b in train:
            a=a.to(device);b=b.to(device);opt.zero_grad(set_to_none=True);z=model(a);loss=loss_fn(z,b,pos_weight)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
            loss.backward();opt.step();total+=float(loss.item())*len(a)
        model.eval();v_loss=0.;dice=[];iou=[];pred_fg=0.;true_fg=0.;pixels=0
        with torch.inference_mode():
            for a,b in val:
                a=a.to(device);b=b.to(device);z=model(a);v_loss+=float(loss_fn(z,b,pos_weight).item())*len(a)
                pred=(z.sigmoid()>=.5).float();inter=(pred*b).sum((1,2,3));ps=pred.sum((1,2,3));ts=b.sum((1,2,3))
                dice.extend(((2*inter+1e-6)/(ps+ts+1e-6)).cpu().tolist())
                iou.extend(((inter+1e-6)/(ps+ts-inter+1e-6)).cpu().tolist())
                pred_fg+=float(ps.sum());true_fg+=float(ts.sum());pixels+=b.numel()
        row={'epoch':epoch,'train_loss':total/len(tr),'val_loss':v_loss/len(va),'val_dice':float(np.mean(dice)),'val_iou':float(np.mean(iou)),'pred_fg_fraction':pred_fg/pixels,'actual_fg_fraction':true_fg/pixels,'seconds':time.perf_counter()-t}
        history.append(row)
        if row['val_dice']>best:
            best=row['val_dice'];torch.save({'model_state_dict':model.state_dict(),'epoch':epoch,'metrics':row,'config':config},P/f'checkpoints/{args.task}_best.pt')
        with (P/f'results/{args.task}_history.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(history)
        print(json.dumps(row),flush=True)
    torch.save({'model_state_dict':model.state_dict(),'epoch':args.epochs,'config':config},P/f'checkpoints/{args.task}_last.pt')
    (P/f'results/{args.task}_training_summary.json').write_text(json.dumps({'best_validation_dice':best,'elapsed_seconds':time.perf_counter()-start,'epochs_completed':args.epochs,'config':config},indent=2))


if __name__=='__main__':main()
