"""Additional paired-mask geometry diagnostic; no physical calibration assumed.
78 exact image matches across fascicle/aponeurosis datasets: 33 dev,45 audit.
Ground truth is mask-derived geometry, not expert scalar measurement or Kaggle truth.
"""
from project import *
from geometry_baseline import y_at,measure
from geometry_suite import from_masks
from geometry_experiments import compute
from train_suite import make_model
from evaluate import pred,KEYS
import argparse

def matched():
    f=rows(R/'manifests/fascicle_split.csv');a={r['pixel_hash']:r for r in rows(REF/'manifests/aponeurosis_selected.csv')};return [(r,a[r['pixel_hash']]) for r in f if r['pixel_hash'] in a]

def prepare():
    torch.set_num_threads(2);cv2.setNumThreads(2);m1=loadlocal('aponeurosis','cpu');mf=loadlocal('fascicle','cpu');m2=make_model('unet');c=torch.load(REF/'checkpoints/resnet_aug_boundary.pt',map_location='cpu',weights_only=True);m2.load_state_dict(c['model_state_dict']);m2.eval();out=R/'cache/paired_inputs';out.mkdir(exist_ok=True)
    for i,(f,a) in enumerate(matched()):
        dest=out/(Path(f['filename']).stem+'.npz')
        if dest.exists():continue
        im=gray(RAW/f['image_path']);other=gray(RAW/a['image_path']);assert im.shape==other.shape and np.array_equal(im,other),'Cross-dataset hash mismatch'
        qs=[]
        for m,size,standard in [(m1,256,False),(m2,384,True)]:
            x=tensor(im,size)
            if standard:x=(x-.449)/.226
            with torch.inference_mode():q=(m(x).sigmoid()[0,0]+m(x.flip(-1)).sigmoid()[0,0].flip(-1))/2
            qs.append(cv2.resize(q.numpy(),(im.shape[1],im.shape[0]),interpolation=cv2.INTER_LINEAR))
        backup=predict(mf,im,256,.5,'cpu');np.savez_compressed(dest,apo=(qs[0]+qs[1])/2>=.5,local=backup)
    print('PAIRED_INPUTS_READY',len(matched()),flush=True)

def target(apo,fasc):
    r=from_masks(apo,fasc,None,{'aggregation':'consensus'})
    if len(r.get('aponeuroses',[]))!=2:return None
    u,d=r['aponeuroses'];n,lab,stats,_=cv2.connectedComponentsWithStats(fasc.astype('uint8'),8);fs=[]
    for k in range(1,n):
        if stats[k,cv2.CC_STAT_AREA]<15:continue
        yy,xx=np.where(lab==k)
        if np.ptp(xx)<.05*fasc.shape[1]:continue
        cov=np.cov(np.c_[xx,yy].T);val,vec=np.linalg.eigh(cov)
        if val[-1]/max(val[0],.01)<10 or abs(vec[0,-1])<1e-8:continue
        slope=vec[1,-1]/vec[0,-1];cx=xx.mean();cy=yy.mean()
        if not y_at(u,cx)<cy<y_at(d,cx):continue
        fs.append([float(xx.min()),float(cy+slope*(xx.min()-cx)),float(xx.max()),float(cy+slope*(xx.max()-cx))])
    v=measure(u,d,fs,apo.shape[1]);mt=r.get('mt_column_inner_px')
    if v['pa_image_deg'] is None or v['fl_px'] is None or mt is None or min(v['pa_image_deg'],v['fl_px'],mt)<=0:return None
    return {'pa_deg':v['pa_image_deg'],'fl_px':v['fl_px'],'mt_px':mt,'fascicle_annotation_lines':len(fs)}

def evaluate():
    assert (R/'reports/audit_selection_lock.json').exists(),'Run only after locking all policy selection'
    registry=json.loads((R/'submissions/candidates.json').read_text());policies=[{'file':'reference_0.51346','policy':{'name':'paired_old_tam25','components':[['tam_frozen',False,1.]],'threshold':.25},'geometry':'frozen'}]+registry;records=[];targets_out=[]
    for f,a in matched():
        n=f['filename'];stem=Path(n).stem;fa=np.asarray(Image.open(RAW/f['mask_path']))==int(f['candidate_foreground_value']);ap=np.asarray(Image.open(RAW/a['mask_path']))==int(a['candidate_foreground_value']);gt=target(ap,fa);targets_out.append({'filename':n,'phase':f['phase'],'usable_target':gt is not None,**(gt or {})})
        if gt is None:continue
        d=np.load(R/'cache/paired_inputs'/(stem+'.npz'));oldq=pred(policies[0]['policy'],f['phase'],stem,fa.shape);oldgeo=compute(d['apo'],oldq>=.25,oldq,None,d['local'])
        for item in policies:
            p=item['policy'];q=pred(p,f['phase'],stem,fa.shape);direction=None
            if item['geometry']=='aux_direction':
                with np.load(R/'cache/probabilities'/p['components'][0][0]/f['phase']/(stem+'.npz')) as qd:direction=qd['direction'].astype('float32')
            r=compute(d['apo'],q>=p['threshold'],q,None,d['local'],item['geometry'],oldgeo,direction);v={'pa_deg':r.get('pa_image_deg'),'fl_px':r.get('fl_px'),'mt_px':r.get('mt_column_inner_px')};valid=all(v[k] is not None and np.isfinite(v[k]) and v[k]>0 for k in v);records.append({'candidate':item['file'],'filename':n,'phase':f['phase'],'valid_prediction':valid,**v,**{'true_'+k:gt[k] for k in v}})
    writecsv(R/'reports/paired_mask_targets.csv',targets_out);writecsv(R/'reports/paired_mask_measurements.csv',records);summary=[]
    for phase in ['development','audit']:
        for item in policies:
            rr=[r for r in records if r['phase']==phase and r['candidate']==item['file']];good=[r for r in rr if r['valid_prediction']];out={'phase':phase,'candidate':item['file'],'usable_targets':len(rr),'valid_predictions':len(good),'coverage':len(good)/len(rr) if rr else None}
            if good:out.update(pa_mae_deg=float(np.mean([abs(r['pa_deg']-r['true_pa_deg']) for r in good])),fl_mean_absolute_relative_error=float(np.mean([abs(r['fl_px']-r['true_fl_px'])/r['true_fl_px'] for r in good])),mt_mean_absolute_relative_error=float(np.mean([abs(r['mt_px']-r['true_mt_px'])/r['true_mt_px'] for r in good])))
            summary.append(out)
    writecsv(R/'reports/paired_mask_summary.csv',summary);dump(R/'reports/paired_mask_scope.json',{'matched_images':len(matched()),'source':'Exact cross-dataset image pixel match independently verified via array equality','targets':'Annotation-derived PA and FL/MT pixels using PCA line fits, not expert scalar labels; no mm calibration assumed','selection_use':'Additional post-lock diagnostic only; no candidate re-selection from these results','coverage':'MAE conditional on valid geometry; coverage reported, not silently omitted','apo_model_exposure':'Frozen aponeurosis models may have trained on these images; not independent end-to-end holdout','historical_tam_exposure':'Frozen Tam previously trained on some of these images; new models use conservative grouping'});print('PAIRED_EVALUATION_DONE',flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','evaluate']);arg=ap.parse_args();cv2.setNumThreads(2);globals()[arg.stage]()
