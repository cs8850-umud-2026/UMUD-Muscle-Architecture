"""OpenCV structure-tensor direction probe, restricted to the predicted muscle band.
This is an automatic fallback experiment, not a modification to Tam's model.
"""
from common import *
from geometry_baseline import y_at,angle,acute,measure
from geometry_suite import from_masks,weighted_median
from sweep_geometry import expert_rows,targets,values,bounded
from run_test_suite import finalize
def texture_measure(image,r):
    if len(r['aponeuroses'])!=2:return None
    u,d=r['aponeuroses'];h,w=image.shape;s=min(1,512/w);a=cv2.resize(norm(image).astype('float32')/255,None,fx=s,fy=s);gx=cv2.Sobel(a,cv2.CV_32F,1,0,ksize=3);gy=cv2.Sobel(a,cv2.CV_32F,0,1,ksize=3);xx=cv2.GaussianBlur(gx*gx,(0,0),3);yy=cv2.GaussianBlur(gy*gy,(0,0),3);xy=cv2.GaussianBlur(gx*gy,(0,0),3);trace=xx+yy;coherence=np.sqrt((xx-yy)**2+4*xy**2)/(trace+1e-8);theta=(.5*np.degrees(np.arctan2(2*xy,xx-yy))+180)%180-90
    left=max(u[0],d[0]);right=min(u[2],d[2]);angles=[];weights=[]
    for x in np.linspace(left+.1*(right-left),right-.1*(right-left),20):
        top=y_at(u,x);bottom=y_at(d,x)
        for y in np.linspace(top+.15*(bottom-top),bottom-.15*(bottom-top),12):
            xi=int(x*s);yi=int(y*s)
            if 0<=xi<a.shape[1] and 0<=yi<a.shape[0] and coherence[yi,xi]>.15:
                direction=float(theta[yi,xi]);pa=acute(direction,angle(d))
                if 3<=pa<=65:angles.append(direction);weights.append(float(trace[yi,xi]*coherence[yi,xi]))
    if len(angles)<12:return None
    angles=np.array(angles);weights=np.array(weights);weights=np.minimum(weights,np.quantile(weights,.9));mode=max(angles,key=lambda v:weights[np.abs(angles-v)<6].sum());keep=np.abs(angles-mode)<6;direction=weighted_median(angles[keep],weights[keep]);fs=[]
    for x in np.linspace(left,right,5)[1:-1]:
        y=(y_at(u,x)+y_at(d,x))/2;dx=.15*w;dy=np.tan(np.deg2rad(direction))*dx;fs.append([x-dx,y-dy,x+dx,y+dy])
    m=measure(u,d,fs,w)
    if m['fl_px'] is None:return None
    return {**r,**m,'fascicles':fs,'texture_direction_deg':direction,'fascicle_source':'opencv_structure_tensor'}
def main():
    result=[];geometries={r['image_id']:r for r in json.loads((P/'experiments/geometry_details.json').read_text()) if r['variant']=='consensus_angle'}
    for row in expert_rows():
        n=row['ImageID'];a=gray(BENCH/(n+'.tif'));r=texture_measure(a,geometries[n]);v=bounded(values(r,10/row['Scale_pixel_per_cm'])) if r is not None else {k:None for k in ['pa_deg','fl_mm','mt_mm']};result.append({'variant':'texture_direction_probe','image_id':n,**v,**{'true_'+k:v for k,v in targets(row).items()}})
    writecsv(P/'experiments/texture_measurements.csv',result)
    base={r['image_id']:r for r in rows(P/'experiments/test_geometry/consensus_angle/submission.csv')};geom={r['image_id']:r for r in json.loads((P/'experiments/test_geometry/consensus_angle/geometry.json').read_text())};scales={r['image_id']:r['mm_per_pixel'] for r in json.loads((P/'baseline_0.73796/calibration_final.json').read_text())};out=[];audit=[]
    for n,b in base.items():
        r=geom[n];used=False
        if r['pa_image_deg'] is None:
            alt=texture_measure(gray(RAW/'test_images_v2/test_set_v2'/n),r)
            if alt is not None:r=alt;used=True
        v,raw,flags=finalize(r,scales[n],b);out.append({'image_id':n,**v});audit.append({'image_id':n,'used_texture':used,'flags':';'.join(flags)})
    target=P/'experiments/test_texture_fallback';target.mkdir(exist_ok=True);writecsv(target/'submission.csv',out);writecsv(target/'audit.csv',audit);dump(target/'summary.json',{'n':309,'used_texture':sum(r['used_texture'] for r in audit),'sha256':sha(target/'submission.csv'),'public_score':None});print('Texture rescues',sum(r['used_texture'] for r in audit),flush=True)
if __name__=='__main__':main()
