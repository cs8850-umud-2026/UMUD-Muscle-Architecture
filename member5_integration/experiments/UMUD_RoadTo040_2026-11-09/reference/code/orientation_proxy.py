"""Supplementary 239-image fascicle-mask direction proxy, Tam weights frozen.
GT uses connected-component PCA, separate from predicted Hough geometry.
This is image-space orientation, NOT expert pennation angle or Kaggle score.
"""
from common import *
from geometry_baseline import angle,acute,length
from geometry_suite import from_masks,weighted_median
def target_angle(mask):
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype('uint8'),8);angles=[];weights=[]
    for k in range(1,n):
        if stats[k,cv2.CC_STAT_AREA]<15:continue
        y,x=np.where(labels==k)
        if np.ptp(x)<.05*mask.shape[1]:continue
        z=np.c_[x,y].astype(float);cov=np.cov(z.T);val,vec=np.linalg.eigh(cov)
        if val[-1]/max(val[0],.01)<10:continue
        vx,vy=vec[:,-1]
        if abs(vx)<1e-6:continue
        a=float(np.degrees(np.arctan(vy/vx)))
        if abs(a)>75:continue
        angles.append(a);weights.append(float(np.sqrt(val[-1])))
    return weighted_median(angles,weights) if angles else None
def main():
    cv2.setNumThreads(2);torch.set_num_threads(2);device='cpu';apo=loadlocal('aponeurosis',device);tam=loadtam(device);rs=[r for r in rows(P/'manifests/fascicle_selected.csv') if r['split']=='validation'];out=[]
    cache=P/'cache/orientation_proxy';cache.mkdir(exist_ok=True)
    for i,row in enumerate(rs):
        a=gray(RAW/row['image_path']);target=np.asarray(Image.open(RAW/row['mask_path']))==int(row['candidate_foreground_value']);truth=target_angle(target)
        if truth is None:continue
        f=cache/(Path(row['filename']).stem+'.npz')
        if not f.exists():np.savez_compressed(f,apo=predict(apo,a,256,.5,device),tam=predict(tam,a,512,.25,device,pil_resize=True))
        data=np.load(f)
        for name,cfg in [('A',{}),('consensus',{'aggregation':'consensus'})]:
            r=from_masks(data['apo'],data['tam'],None,cfg,a);fs=r['fascicles'];pred=None
            if fs:pred=float(np.mean([angle(l) for l in fs])) if name=='A' else weighted_median([angle(l) for l in fs],[length(l) for l in fs])
            out.append({'filename':row['filename'],'variant':name,'target_orientation_deg':truth,'predicted_orientation_deg':pred,'absolute_error_deg':None if pred is None else acute(pred,truth)})
        if (i+1)%60==0:print('orientation proxy',i+1,flush=True)
    writecsv(P/'reports/orientation_proxy.csv',out);summary={}
    names={r['filename'] for r in out};common={n for n in names if all(next(r for r in out if r['filename']==n and r['variant']==v)['absolute_error_deg'] is not None for v in ['A','consensus'])}
    for v in ['A','consensus']:
        vals=[r['absolute_error_deg'] for r in out if r['variant']==v and r['filename'] in common];summary[v]={'common_n':len(vals),'mean_abs_orientation_error_deg':float(np.mean(vals)),'median_abs_orientation_error_deg':float(np.median(vals))}
    summary['scope']='239 existing validation images screened; GT annotation PCA requires elongated components. Conditional on usable target and predicted directions. This is a mask-derived image-orientation proxy, not PA ground truth. No local fascicle backup used.';dump(P/'reports/orientation_proxy_summary.json',summary);print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
