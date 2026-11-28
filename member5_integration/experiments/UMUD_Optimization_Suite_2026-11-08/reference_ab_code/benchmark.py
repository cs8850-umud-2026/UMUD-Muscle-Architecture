"""Public 35-image expert benchmark. No benchmark labels used in training or fallback.
Report common complete cases with coverage, and all-case MT separately. This is
NOT the official Kaggle metric; subject overlap and protocol differences remain.
"""
import argparse
from openpyxl import load_workbook
from geometry_baseline import from_masks as legacy,y_at
from geometry_improved import from_masks as improved
from common import *
def old_inner(mask,line,x,side):
    h,w=mask.shape;xi=int(np.clip(round(x),0,w-1));y=int(np.clip(round(y_at(line,x)),0,h-1));radius=max(2,int(h*.02));lo=max(0,y-radius);hi=min(h,y+radius+1)
    col=mask[lo:hi,max(0,xi-2):min(w,xi+3)].mean(1)>.4;yy=np.flatnonzero(col)+lo
    if not len(yy):return float(y_at(line,x))
    nearest=int(yy[np.argmin(abs(yy-y))]);a=b=nearest
    while a>lo and col[a-1-lo]:a-=1
    while b<hi-1 and col[b+1-lo]:b+=1
    return float(b if side=='upper' else a)
def baseline(apo,fasc,scale):
    r=legacy(apo,fasc);r['mt_column_inner_px']=None
    if len(r['aponeuroses'])==2:
        u,d=r['aponeuroses'];xs=np.linspace(max(u[0],d[0]),min(u[2],d[2]),5)[1:-1]
        r['mt_column_inner_px']=float(np.mean([old_inner(apo,d,x,'lower')-old_inner(apo,u,x,'upper') for x in xs]))
    return r
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--include-b',action='store_true');args=ap.parse_args()
    torch.set_num_threads(4);device='mps' if torch.backends.mps.is_available() else 'cpu'
    cache=P/'external_benchmark/predictions';cache.mkdir(exist_ok=True)
    missing=any(not (cache/(p.stem+'.npz')).exists() for p in BENCH.glob('*.tif'))
    if missing:
        apo=loadlocal('aponeurosis',device);fasc=loadlocal('fascicle',device);tam=loadtam(device)
        for p in sorted(BENCH.glob('*.tif')):
            a=gray(p);np.savez_compressed(cache/(p.stem+'.npz'),apo=predict(apo,a,256,.5,device),local_fasc=predict(fasc,a,256,.5,device),tam=predict(tam,a,512,.25,device,pil_resize=True))
        del apo,fasc,tam
    if args.include_b:
        from train_b import make_model,SIZE
        bmodel=make_model(False).to(device);ck=torch.load(P/'checkpoints/aponeurosis_resnet34_best.pt',map_location='cpu',weights_only=True);bmodel.load_state_dict(ck['model_state_dict']);bmodel.eval()
    ws=load_workbook(BENCH/'Results_benchmark_architecture_v0.1.0.xlsx',data_only=True).active;it=iter(ws.values);headers=next(it);expert=[dict(zip(headers,row)) for row in it];result=[];geometry=[]
    variants=['baseline','A']+(['B'] if args.include_b else [])
    for row in expert:
        name=row['ImageID'];p=BENCH/(name+'.tif');data=np.load(cache/(name+'.npz'));scale=10/float(row['Scale_pixel_per_cm']);a=gray(p)
        apob=predict(bmodel,a,SIZE,.5,device,standardize=True) if args.include_b else None
        for variant in variants:
            apomask=apob if variant=='B' else data['apo'];func=baseline if variant=='baseline' else improved
            r=func(apomask,data['tam'],scale);source='tam'
            if r['pa_image_deg'] is None:
                fallback=func(apomask,data['local_fasc'],scale)
                if fallback['pa_image_deg'] is not None:r=fallback;source='local_fascicle_backup'
            values={'pa_deg':r.get('pa_image_deg'),'fl_mm':None if r.get('fl_px') is None else r['fl_px']*scale,'mt_mm':None if r.get('mt_column_inner_px') is None else r['mt_column_inner_px']*scale}
            out={'image_id':name,'variant':variant,'source':source}
            for k,suffix in [('pa_deg','PA'),('fl_mm','FL'),('mt_mm','MT')]:
                labels=[float(row[f'R{i}_{suffix}']) for i in range(1,8) if isinstance(row[f'R{i}_{suffix}'],(int,float))]
                target=float(np.mean(labels));v=values[k];lo,hi={'pa_deg':(5,45),'fl_mm':(30,200),'mt_mm':(10,50)}[k]
                out['true_'+k]=target;out['pred_'+k]=None if v is None else float(np.clip(v,lo,hi));out['raw_'+k]=v;out['abs_error_'+k]=None if v is None else abs(out['pred_'+k]-target)
            result.append(out);geometry.append({'image_id':name,'variant':variant,**r})
    writecsv(P/'external_benchmark/measurement_comparison.csv',result);dump(P/'external_benchmark/geometry.json',geometry)
    # Complete-case intersection is fixed across compared variants, never silently
    # treating missing geometry as zero error or substituting the expert mean.
    summary={'n_images':35,'target':'Mean of available R1-R7; SMA and DLTrack excluded','calibration':'Spreadsheet Scale_pixel_per_cm; known scale isolates measurement geometry','metric':'MAE in degrees/mm, NOT official Kaggle score','variants':{}}
    for variant in variants:
        rs=[r for r in result if r['variant']==variant];summary['variants'][variant]={}
        for k in ['pa_deg','fl_mm','mt_mm']:
            common={row['ImageID'] for row in expert if all(next(r for r in result if r['image_id']==row['ImageID'] and r['variant']==v)['abs_error_'+k] is not None for v in variants)}
            errors=[r['abs_error_'+k] for r in rs if r['image_id'] in common]
            summary['variants'][variant][k]={'coverage':sum(r['abs_error_'+k] is not None for r in rs),'common_n':len(errors),'common_mae':float(np.mean(errors)) if errors else None,'common_median_ae':float(np.median(errors)) if errors else None}
    dump(P/'external_benchmark/summary.json',summary);print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
