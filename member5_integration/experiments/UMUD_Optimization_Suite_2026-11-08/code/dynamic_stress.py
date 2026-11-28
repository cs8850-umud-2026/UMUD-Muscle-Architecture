"""New public GM video stress test, 84 manually measured even frames from ONE video.
No temporal smoothing, no retraining, no adjustment from these labels. Not 84 subjects.
"""
import shutil
from openpyxl import load_workbook
from common import *
from geometry_suite import from_masks
from sweep_geometry import values,bounded
D=P/'external_benchmark/dynamic_eval'
CONFIGS={'A':{},'median':{'aggregation':'median'},'consensus':{'aggregation':'consensus'},'weighted_mean':{'aggregation':'weighted_mean'},'quadratic':{'curve':True}}
def main():
    D.mkdir(exist_ok=True);(D/'frames').mkdir(exist_ok=True);(D/'predictions').mkdir(exist_ok=True)
    source=P/'external_benchmark/dynamic_holdout/benchmark_dataset_architecture_GM_dynamic_v0.2.0'
    if not (D/'labels.json').exists():
        book=load_workbook(source/'benchmark_architecture_GM_calf_raise_v0.2.0.xlsx',data_only=True);tables={}
        for key in ['PA','FL']:
            it=iter(book[key].values);next(it);tables[key]={int(row[0]):float(np.mean(row[1:4])) for row in it if row[0] is not None}
        labels=[{'frame':i,'pa_deg':tables['PA'][i],'fl_mm':tables['FL'][i]} for i in sorted(tables['PA']) if i%2==0 and i in tables['FL']]
        dump(D/'labels.json',labels);shutil.copy2(source/'Readme.md',D/'SOURCE_README.md')
        for row in labels:shutil.copy2(source/'frames'/f'frame_{row["frame"]:05d}.png',D/'frames'/f'frame_{row["frame"]:05d}.png')
    labels=json.loads((D/'labels.json').read_text())
    # Visible Telemed ticks at 10mm intervals. Exclude the image-box borders.
    a=gray(D/'frames/frame_00000.png');g=np.asarray(Image.open(D/'frames/frame_00000.png').convert('L'));ids=np.flatnonzero((g[:,74:80]>130).sum(1)>=3);points=[float(v.mean()) for v in np.split(ids,np.where(np.diff(ids)>1)[0]+1) if len(v)];points=[x for x in points if 80<x<530];step=float(np.polyfit(np.arange(len(points)),points,1)[0]);assert len(points)==6 and 70<step<85;scale=10/step
    dump(D/'protocol.json',{'source':'https://osf.io/download/p8r2u/','n_even_frames':len(labels),'video_groups':1,'measurements':'Mean of 3 human raters; even frames only (odd frames interpolated in source)','mm_per_pixel':scale,'tick_points':points,'tick_unit_mm':10,'calibration_evidence':'Public frame visible Telemed 0-to-60mm ruler; six internal ticks. Separate from competition A calibration.','caution':'New video stress test, not verified independent subject holdout. Does not contain MT truth; no artificial MT error reported.','fixed_configs':CONFIGS})
    torch.set_num_threads(2);device='cpu';apo=loadlocal('aponeurosis',device);local=loadlocal('fascicle',device);tam=loadtam(device);result=[]
    for i,row in enumerate(labels):
        stem=f'frame_{row["frame"]:05d}';path=D/'frames'/(stem+'.png');a=gray(path);cache=D/'predictions'/(stem+'.npz')
        if not cache.exists():np.savez_compressed(cache,apo=predict(apo,a,256,.5,device),local_fasc=predict(local,a,256,.5,device),tam=predict(tam,a,512,.25,device,pil_resize=True))
        data=np.load(cache)
        for name,cfg in CONFIGS.items():
            r=from_masks(data['apo'],data['tam'],scale,cfg,a)
            if r['pa_image_deg'] is None:
                alt=from_masks(data['apo'],data['local_fasc'],scale,cfg,a)
                if alt['pa_image_deg'] is not None:r=alt
            v=bounded(values(r,scale));result.append({'variant':name,'frame':row['frame'],'pa_deg':v['pa_deg'],'fl_mm':v['fl_mm'],'true_pa_deg':row['pa_deg'],'true_fl_mm':row['fl_mm']})
        if (i+1)%20==0:print('dynamic',i+1,flush=True)
    writecsv(D/'measurements.csv',result);summary=[]
    for name in CONFIGS:
        for k in ['pa_deg','fl_mm']:
            common=[row['frame'] for row in labels if all(next(r for r in result if r['frame']==row['frame'] and r['variant']==n)[k] is not None for n in CONFIGS)]
            rs=[r for r in result if r['variant']==name];err=[abs(r[k]-r['true_'+k]) for r in rs if r['frame'] in common];summary.append({'variant':name,'metric':k,'coverage':sum(r[k] is not None for r in rs),'common_n':len(common),'mae':float(np.mean(err)) if err else None})
    writecsv(D/'summary.csv',summary);print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
