from pathlib import Path
import os,sys
R=Path(__file__).resolve().parents[1]
os.environ.setdefault('UMUD_DATA_ROOT',str(R.parent/'UMUD_Member2_OpenCV/data/raw'))
sys.path.insert(0,str(R/'reference/code'))
from common import *
# common.P points to bundled frozen reference.
REF=P
PLAN=json.loads((R/'experiments/plan.json').read_text())
DEVICE='mps' if torch.backends.mps.is_available() else 'cpu'
def checkpoint_model(spec,pretrained=False):
    import segmentation_models_pytorch as smp
    channels=3 if spec['enhanced'] else 1
    if spec['kind']=='tam':
        from tam_model import UNet
        m=UNet()
        if channels==3:m.out=torch.nn.Conv2d(32,3,1)
    elif spec['kind']=='resnet':
        m=smp.Unet(encoder_name='resnet34',encoder_weights=None,in_channels=1,classes=channels)
        if pretrained:
            from torchvision.models import resnet34,ResNet34_Weights
            state=resnet34(weights=ResNet34_Weights.IMAGENET1K_V1).state_dict();state['conv1.weight']=state['conv1.weight'].sum(1,keepdim=True);state.pop('fc.weight');state.pop('fc.bias');m.encoder.load_state_dict(state)
    elif spec['kind']=='pvt':
        m=smp.Segformer(encoder_name='tu-pvt_v2_b0.in1k',encoder_weights=True if pretrained else None,in_channels=1,classes=channels,decoder_segmentation_channels=128)
    elif spec['kind']=='segformer':
        # Apache-2.0 Transformers implementation; no NVIDIA-restricted pretrained weights.
        from transformers import SegformerConfig,SegformerForSemanticSegmentation
        class SegformerFullResolution(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.net=SegformerForSemanticSegmentation(SegformerConfig(num_channels=1,num_labels=channels,hidden_sizes=[32,64,160,256],depths=[2,2,2,2],decoder_hidden_size=128))
            def forward(self,x):
                return torch.nn.functional.interpolate(self.net(x).logits,size=x.shape[-2:],mode='bilinear',align_corners=False)
        m=SegformerFullResolution()
    else:raise ValueError(spec['kind'])
    return m

def normalize_input(x,spec):return x if spec['kind']=='tam' else (x-.449)/.226

def probability_grid(model,a,spec,tta=False):
    x=normalize_input(tensor(a.astype(np.float32),512),spec).to(DEVICE)
    with torch.inference_mode():
        z=model(x);q=z[0,0].sigmoid()
        if tta:
            zf=model(x.flip(-1));q=(q+zf[0,0].sigmoid().flip(-1))/2
        p=q.cpu().numpy()
        direction=z[0,1:3].tanh().cpu().numpy() if z.shape[1]>1 else None
    return p,direction

def restore(q,shape):return np.asarray(Image.fromarray(q.astype('float32')).resize((shape[1],shape[0]),Image.Resampling.BILINEAR))
