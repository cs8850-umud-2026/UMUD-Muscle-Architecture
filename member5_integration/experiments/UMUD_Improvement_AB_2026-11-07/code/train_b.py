"""B: ImageNet-initialized ResNet34 encoder U-Net, fixed 245/71 split.
Validation selects checkpoint. External benchmark/test labels are never training inputs.
"""
import random,time,math
import segmentation_models_pytorch as smp
from torch.utils.data import Dataset,DataLoader
from common import *
SIZE=384
def make_model(pretrained):
    # Download official torchvision weights, hash-checked by torch.hub, avoiding
    # an opaque external training checkpoint. Adapt RGB stem by channel summation.
    m=smp.Unet(encoder_name='resnet34',encoder_weights=None,in_channels=1,classes=1)
    if pretrained:
        from torchvision.models import resnet34,ResNet34_Weights
        state=resnet34(weights=ResNet34_Weights.IMAGENET1K_V1).state_dict()
        state['conv1.weight']=state['conv1.weight'].sum(1,keepdim=True)
        state.pop('fc.weight');state.pop('fc.bias');m.encoder.load_state_dict(state,strict=True)
    return m
class Cached(Dataset):
    def __init__(self,x,y,idx,augment):self.x=x;self.y=y;self.idx=idx;self.augment=augment
    def __len__(self):return len(self.idx)
    def __getitem__(self,i):
        k=self.idx[i];x=self.x[k].astype('float32')/255;y=self.y[k].astype('float32')
        if self.augment and random.random()<.5:x=np.fliplr(x);y=np.fliplr(y)
        return torch.from_numpy(((x-.449)/.226).copy())[None],torch.from_numpy(y.copy())[None]
def lossfn(z,y):
    p=z.sigmoid();d=(2*(p*y).sum((1,2,3))+1)/((p+y).sum((1,2,3))+1)
    return torch.nn.functional.binary_cross_entropy_with_logits(z,y)+(1-d).mean()
def main():
    random.seed(2026);np.random.seed(2026);torch.manual_seed(2026);torch.set_num_threads(4)
    device='mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
    manifest=rows(P/'manifests/aponeurosis_selected.csv');x=[];y=[]
    for r in manifest:
        x.append(np.array(Image.fromarray(norm(gray(RAW/r['image_path']))).resize((SIZE,SIZE),Image.Resampling.BILINEAR)))
        t=(np.asarray(Image.open(RAW/r['mask_path']))==int(r['candidate_foreground_value'])).astype('uint8')
        y.append(cv2.resize(t,(SIZE,SIZE),interpolation=cv2.INTER_NEAREST))
    x=np.stack(x);y=np.stack(y);tr=[i for i,r in enumerate(manifest) if r['split']=='train'];va=[i for i,r in enumerate(manifest) if r['split']=='validation']
    train=DataLoader(Cached(x,y,tr,True),batch_size=8,shuffle=True,num_workers=0);val=DataLoader(Cached(x,y,va,False),batch_size=8,num_workers=0)
    config={'seed':2026,'architecture':'SMP Unet / ResNet34','encoder_pretrained':'torchvision ResNet34 IMAGENET1K_V1, conv1 channel sum','train_n':len(tr),'validation_n':len(va),'input_size':SIZE,'epochs':40,'batch':8,'device':device,'encoder_lr':3e-5,'decoder_lr':3e-4,'optimizer':'AdamW weight_decay=0.0001','loss':'BCE + soft Dice','augmentation':'horizontal flip probability 0.5','normalization':'percentile1/99 uint8, resize384 square, /255 then (x-.449)/.226','threshold':.5,'checkpoint_selection':'max validation mean per-image Dice at 384 grid','manifest_sha256':sha(P/'manifests/aponeurosis_selected.csv'),'smp_version':smp.__version__,'torch_version':str(torch.__version__),'scope':'B combines pretrained encoder, architecture, resolution and optimizer changes; not an isolated pretraining ablation'}
    dump(P/'B_resnet34/training_config.json',config);print(json.dumps(config),flush=True)
    model=make_model(True).to(device)
    opt=torch.optim.AdamW([{'params':model.encoder.parameters(),'lr':3e-5},{'params':list(model.decoder.parameters())+list(model.segmentation_head.parameters()),'lr':3e-4}],weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=40,eta_min=1e-6)
    history=[];best=-1.;start=time.monotonic()
    for epoch in range(1,41):
        t=time.monotonic();model.train();total=0.
        for a,b in train:
            a=a.to(device);b=b.to(device);opt.zero_grad(set_to_none=True);z=model(a);loss=lossfn(z,b)
            if not torch.isfinite(loss):raise RuntimeError('Non-finite loss')
            loss.backward();opt.step();total+=loss.item()*len(a)
        model.eval();dices=[];ious=[]
        with torch.inference_mode():
            for a,b in val:
                a=a.to(device);b=b.to(device);pred=(model(a).sigmoid()>=.5).float();inter=(pred*b).sum((1,2,3));ps=pred.sum((1,2,3));ts=b.sum((1,2,3));dices.extend(((2*inter+1e-6)/(ps+ts+1e-6)).cpu().tolist());ious.extend(((inter+1e-6)/(ps+ts-inter+1e-6)).cpu().tolist())
        row={'epoch':epoch,'train_loss':total/len(tr),'val_dice':float(np.mean(dices)),'val_iou':float(np.mean(ious)),'seconds':time.monotonic()-t};history.append(row)
        if row['val_dice']>best:
            best=row['val_dice'];torch.save({'model_state_dict':model.state_dict(),'epoch':epoch,'metrics':row,'config':config},P/'checkpoints/aponeurosis_resnet34_best.pt')
        writecsv(P/'B_resnet34/training_history.csv',history);scheduler.step();print(json.dumps(row),flush=True)
    dump(P/'B_resnet34/training_summary.json',{'best_grid_dice':best,'elapsed_seconds':time.monotonic()-start,'epochs_completed':40,'checkpoint_sha256':sha(P/'checkpoints/aponeurosis_resnet34_best.pt')})
if __name__=='__main__':main()
