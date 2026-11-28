"""Three predeclared aponeurosis training experiments; Tam is never trained.
Uses the same 245/71 split. 71 images select epochs; not independent testing.
"""
import random,time,gc
from torch.utils.data import Dataset,DataLoader
import segmentation_models_pytorch as smp
from common import *
SIZE=384
SPECS=[
 {'name':'local_aug_boundary','kind':'local','initialize':'aponeurosis_best.pt','lr':1e-4,'seed':2026},
 {'name':'resnet_aug_boundary','kind':'unet','initialize':'aponeurosis_resnet34_best.pt','lr':1e-4,'seed':2027},
 {'name':'deeplab_resnet34','kind':'deeplab','initialize':'imagenet','lr':3e-4,'seed':2026},
]
def make_model(kind,pretrained=False):
    if kind=='local':
        from local_model import UNet
        return UNet()
    cls=smp.Unet if kind=='unet' else smp.DeepLabV3Plus
    m=cls(encoder_name='resnet34',encoder_weights=None,in_channels=1,classes=1)
    if pretrained:
        from torchvision.models import resnet34,ResNet34_Weights
        state=resnet34(weights=ResNet34_Weights.IMAGENET1K_V1).state_dict();state['conv1.weight']=state['conv1.weight'].sum(1,keepdim=True);state.pop('fc.weight');state.pop('fc.bias');m.encoder.load_state_dict(state)
    return m
def cached():
    file=P/'cache/apo384.npz'
    if file.exists():d=np.load(file);return d['x'],d['y']
    xs=[];ys=[]
    for r in rows(P/'manifests/aponeurosis_selected.csv'):
        xs.append(np.array(Image.fromarray(norm(gray(RAW/r['image_path']))).resize((SIZE,SIZE),Image.Resampling.BILINEAR)))
        t=(np.asarray(Image.open(RAW/r['mask_path']))==int(r['candidate_foreground_value'])).astype('uint8');ys.append(cv2.resize(t,(SIZE,SIZE),interpolation=cv2.INTER_NEAREST))
    x=np.stack(xs);y=np.stack(ys);np.savez_compressed(file,x=x,y=y);return x,y
class Cached(Dataset):
    def __init__(self,x,y,idx,aug,standard):self.x=x;self.y=y;self.idx=idx;self.aug=aug;self.standard=standard
    def __len__(self):return len(self.idx)
    def __getitem__(self,i):
        k=self.idx[i];x=self.x[k].astype('float32')/255.;y=self.y[k].astype('float32')
        if self.aug:
            if random.random()<.5:x=np.fliplr(x).copy();y=np.fliplr(y).copy()
            if random.random()<.7:
                mat=cv2.getRotationMatrix2D((SIZE/2,SIZE/2),random.uniform(-5,5),random.uniform(.93,1.07));mat[:,2]+=np.random.uniform(-.035,.035,2)*SIZE
                x=cv2.warpAffine(x,mat,(SIZE,SIZE),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
                y=cv2.warpAffine(y,mat,(SIZE,SIZE),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
            x=np.clip(x**random.uniform(.8,1.2)+np.random.normal(0,.015,x.shape),0,1).astype('float32')
        if self.standard:x=(x-.449)/.226
        return torch.from_numpy(x.copy())[None],torch.from_numpy(y.copy())[None]
def lossfn(z,y):
    p=z.sigmoid();d=(2*(p*y).sum((1,2,3))+1)/((p+y).sum((1,2,3))+1)
    dil=torch.nn.functional.max_pool2d(y,5,1,2);ero=-torch.nn.functional.max_pool2d(-y,5,1,2);weight=1+3*(dil-ero)
    bce=torch.nn.functional.binary_cross_entropy_with_logits(z,y,reduction='none')
    return (bce*weight).sum()/weight.sum()+(1-d).mean()
def main():
    torch.set_num_threads(4);device='mps' if torch.backends.mps.is_available() else 'cpu';x,y=cached();rs=rows(P/'manifests/aponeurosis_selected.csv');tr=[i for i,r in enumerate(rs) if r['split']=='train'];va=[i for i,r in enumerate(rs) if r['split']=='validation']
    dump(P/'experiments/training_plan.json',{'specs':SPECS,'epochs':40,'input_size':SIZE,'batch':8,'split':[len(tr),len(va)],'augmentation':'hflip .5; affine .7: rotation +/-5deg, scale .93-1.07, shift +/-3.5%; gamma .8-1.2, Gaussian noise .015','loss':'BCE weighted 4x on 5-pixel mask contour + soft Dice','selection':'best mean validation Dice@.5; training protocol experiment, not pure architecture ablation'})
    for spec in SPECS:
        name=spec['name'];out=P/'experiments'/name;out.mkdir(exist_ok=True)
        if (out/'training_summary.json').exists():continue
        random.seed(spec['seed']);np.random.seed(spec['seed']);torch.manual_seed(spec['seed']);m=make_model(spec['kind'],spec['initialize']=='imagenet').to(device)
        if spec['initialize']!='imagenet':
            with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):ck=torch.load(P/'checkpoints'/spec['initialize'],map_location='cpu',weights_only=True)
            m.load_state_dict(ck['model_state_dict'])
        standard=spec['kind']!='local';train=DataLoader(Cached(x,y,tr,True,standard),batch_size=8,shuffle=True);val=DataLoader(Cached(x,y,va,False,standard),batch_size=8)
        opt=torch.optim.AdamW(m.parameters(),lr=spec['lr'],weight_decay=1e-4);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,40,eta_min=1e-6);history=[];best=-1;start=time.monotonic()
        print('START',name,flush=True)
        for epoch in range(1,41):
            t=time.monotonic();m.train();total=0
            for a,b in train:
                a=a.to(device);b=b.to(device);opt.zero_grad(set_to_none=True);z=m(a);loss=lossfn(z,b);assert torch.isfinite(loss);loss.backward();opt.step();total+=loss.item()*len(a)
            m.eval();ds=[]
            with torch.inference_mode():
                for a,b in val:
                    a=a.to(device);b=b.to(device);pred=(m(a).sigmoid()>=.5).float();inter=(pred*b).sum((1,2,3));ds.extend(((2*inter+1e-6)/(pred.sum((1,2,3))+b.sum((1,2,3))+1e-6)).cpu().tolist())
            row={'epoch':epoch,'train_loss':total/len(tr),'val_dice':float(np.mean(ds)),'seconds':time.monotonic()-t};history.append(row)
            if row['val_dice']>best:
                best=row['val_dice'];torch.save({'model_state_dict':m.state_dict(),'epoch':epoch,'spec':spec,'metrics':row,'input_size':SIZE},P/'checkpoints'/(name+'.pt'))
            writecsv(out/'history.csv',history);sched.step();print(name,json.dumps(row),flush=True)
        dump(out/'training_summary.json',{'spec':spec,'best_grid_dice':best,'epochs':40,'elapsed_seconds':time.monotonic()-start,'checkpoint_sha256':sha(P/'checkpoints'/(name+'.pt'))})
        del m,opt,sched;gc.collect()
        if device=='mps':torch.mps.empty_cache()
if __name__=='__main__':main()
