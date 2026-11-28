from project import *
import random,time,gc
from torch.utils.data import Dataset,DataLoader,WeightedRandomSampler
from collections import Counter
import torch.nn.functional as F
cv2.setNumThreads(2);torch.set_num_threads(4)
def direction_map(y):
    n,lab,stats,_=cv2.connectedComponentsWithStats(y,8);v=np.zeros((2,*y.shape),np.float32)
    for k in range(1,n):
        if stats[k,cv2.CC_STAT_AREA]<10:continue
        yy,xx=np.where(lab==k);cov=np.cov(np.c_[xx,yy].T);val,vec=np.linalg.eigh(cov)
        if val[-1]/max(val[0],.1)<4:continue
        ang=np.arctan2(vec[1,-1],vec[0,-1]);v[0,yy,xx]=np.cos(2*ang);v[1,yy,xx]=np.sin(2*ang)
    return v

def cached():
    path=R/'cache/train512.npz'
    if path.exists():d=np.load(path);return d['x'],d['y'],d['direction']
    xs=[];ys=[];ds=[]
    for i,r in enumerate(rows(R/'manifests/fascicle_split.csv')):
        a=norm(gray(RAW/r['image_path']).astype(np.float32));x=np.asarray(Image.fromarray(a).resize((512,512),Image.Resampling.BILINEAR));t=(np.asarray(Image.open(RAW/r['mask_path']))==int(r['candidate_foreground_value'])).astype('uint8');y=np.asarray(Image.fromarray(t).resize((512,512),Image.Resampling.NEAREST));xs.append(x);ys.append(y);ds.append(direction_map(y).astype('float16'))
        if (i+1)%200==0:print('CACHE',i+1,flush=True)
    x=np.stack(xs);y=np.stack(ys);d=np.stack(ds);np.savez_compressed(path,x=x,y=y,direction=d);return x,y,d
class Data(Dataset):
    def __init__(self,x,y,d,ids,aug,spec):self.x=x;self.y=y;self.d=d;self.ids=ids;self.aug=aug;self.spec=spec
    def __len__(self):return len(self.ids)
    def __getitem__(self,i):
        j=self.ids[i];x=self.x[j].astype('float32')/255;y=self.y[j].astype('float32');d=self.d[j].astype('float32')
        if self.aug:
            if random.random()<.5:x=np.fliplr(x).copy();y=np.fliplr(y).copy();d=d[:,:,::-1].copy();d[1]*=-1
            x=np.clip(x**random.uniform(.85,1.15)+np.random.normal(0,.01,x.shape),0,1).astype('float32')
        return normalize_input(torch.from_numpy(x.copy())[None],self.spec),torch.from_numpy(y.copy())[None],torch.from_numpy(d.copy())
def erode(x):return torch.minimum(-F.max_pool2d(-x,(3,1),1,(1,0)),-F.max_pool2d(-x,(1,3),1,(0,1)))
def skel(x):
    opened=F.max_pool2d(erode(x),3,1,1);s=F.relu(x-opened)
    for _ in range(3):x=erode(x);delta=F.relu(x-F.max_pool2d(erode(x),3,1,1));s=s+F.relu(delta-s*delta)
    return s

def lossfn(z,y,d,enhanced):
    p=z[:,:1].sigmoid();axes=(1,2,3);dice=(2*(p*y).sum(axes)+1)/((p+y).sum(axes)+1);loss=.5*F.binary_cross_entropy_with_logits(z[:,:1],y)+(1-dice).mean()
    if enhanced:
        sp=skel(p);sy=skel(y);precision=((sp*y).sum(axes)+1)/(sp.sum(axes)+1);recall=((sy*p).sum(axes)+1)/(sy.sum(axes)+1);cl=1-(2*precision*recall+1e-6)/(precision+recall+1e-6)
        w=(d.square().sum(1,keepdim=True)>.1).float();dl=(F.smooth_l1_loss(z[:,1:3].tanh(),d,reduction='none')*w).sum()/(2*w.sum()+1)
        loss=loss+.15*cl.mean()+.1*dl
    return loss

def main():
    x,y,d=cached();rs=rows(R/'manifests/fascicle_split.csv');tr=[i for i,r in enumerate(rs) if r['phase']=='train'];va=[i for i,r in enumerate(rs) if r['phase']=='development']
    for spec in PLAN['models']:
        out=R/'experiments'/spec['name'];out.mkdir(exist_ok=True)
        if (out/'summary.json').exists():continue
        random.seed(spec['seed']);np.random.seed(spec['seed']);torch.manual_seed(spec['seed']);m=checkpoint_model(spec,True).to(DEVICE)
        freq=Counter(rs[i]['pixel_hash'] for i in tr);sampler=WeightedRandomSampler([1/freq[rs[i]['pixel_hash']] for i in tr],len(tr),replacement=True) if spec.get('sampler') else None
        train=DataLoader(Data(x,y,d,tr,True,spec),batch_size=4,shuffle=sampler is None,sampler=sampler);dev=DataLoader(Data(x,y,d,va,False,spec),batch_size=4)
        opt=torch.optim.AdamW(m.parameters(),lr=1e-3 if spec['kind']=='tam' else 3e-4,weight_decay=1e-4);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,30,eta_min=1e-6);hist=[];best=-1;bad=0;start=time.monotonic()
        print('START',spec['name'],'params',sum(p.numel() for p in m.parameters()),flush=True)
        for epoch in range(1,31):
            t=time.monotonic();m.train();losses=[]
            for a,b,c in train:
                a=a.to(DEVICE);b=b.to(DEVICE);c=c.to(DEVICE);opt.zero_grad(set_to_none=True);loss=lossfn(m(a),b,c,spec['enhanced']);assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();losses.append(loss.item())
            m.eval();scores={.25:[],.45:[]}
            with torch.inference_mode():
                for a,b,c in dev:
                    p=m(a.to(DEVICE))[:,:1].sigmoid();b=b.to(DEVICE)
                    for th in scores:
                        pr=(p>=th).float();scores[th].extend(((2*(pr*b).sum((1,2,3))+1e-6)/(pr.sum((1,2,3))+b.sum((1,2,3))+1e-6)).cpu().tolist())
            metric=float(np.mean([np.mean(v) for v in scores.values()]));record=dict(epoch=epoch,train_loss=float(np.mean(losses)),dev_dice25=float(np.mean(scores[.25])),dev_dice45=float(np.mean(scores[.45])),checkpoint_metric=metric,seconds=time.monotonic()-t);hist.append(record)
            if metric>best:
                best=metric;bad=0;torch.save({'model_state_dict':{k:v.detach().cpu() for k,v in m.state_dict().items()},'spec':spec,'epoch':epoch,'metrics':record,'input_size':512,'preprocessing':'grayscale mean; percentile1/99 uint8 PIL bilinear; divide255; non-Tam standardize (.449,.226)','training_ids':[rs[i]['filename'] for i in tr],'development_ids':[rs[i]['filename'] for i in va]},R/'checkpoints'/(spec['name']+'.pt'))
            else:bad+=1
            writecsv(out/'history.csv',hist);sched.step();print(spec['name'],json.dumps(record),flush=True)
            if epoch>=20 and bad>=8:break
        dump(out/'summary.json',{'spec':spec,'actual_epochs':epoch,'seconds':time.monotonic()-start,'best_checkpoint_metric':best,'checkpoint_sha256':sha(R/'checkpoints'/(spec['name']+'.pt')),'device':DEVICE,'audit_used_for_training_selection':False})
        del m,opt,sched;gc.collect()
        if DEVICE=='mps':torch.mps.empty_cache()
if __name__=='__main__':main()
