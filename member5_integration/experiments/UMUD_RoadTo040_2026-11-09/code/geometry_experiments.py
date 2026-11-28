"""Frozen A2 plus general probability-based refinements. No image-specific overrides."""
import copy
from project import *
from geometry_suite import from_masks,weighted_median,aggregate
from geometry_baseline import lines_from_mask,angle,acute,length,y_at,measure
from run_test_suite import calculate,finalize

def refine_fascicle(line,prob):
    h,w=prob.shape;radius=max(3,h*.009);xs=np.linspace(max(0,line[0]),min(w-1,line[2]),41);pts=[];weights=[]
    for x in xs:
        yc=y_at(line,x);lo=max(0,int(yc-radius));hi=min(h,int(yc+radius)+1)
        if hi<=lo:continue
        col=prob[lo:hi,max(0,int(x)-1):min(w,int(x)+2)].mean(1);z=np.arange(lo,hi);wt=np.square(np.maximum(col-.05,0));total=wt.sum()
        if total<.02:continue
        pts.append([x,float((wt*z).sum()/total)]);weights.append(float(total))
    if len(pts)<15:return line
    pts=np.asarray(pts,np.float32);vx,vy,x,y=map(float,cv2.fitLine(pts,cv2.DIST_WELSCH,0,.01,.01).ravel())
    if abs(vx)<1e-8:return line
    slope=vy/vx;intercept=y-slope*x;out=[float(pts[:,0].min()),0.,float(pts[:,0].max()),0.];out[1]=slope*out[0]+intercept;out[3]=slope*out[2]+intercept
    return out if acute(angle(line),angle(out))<=5 else line

def coherent_lines(mask,u,d):
    h,w=mask.shape;left=max(u[0],d[0]);right=min(u[2],d[2]);fs=[]
    for f in lines_from_mask(mask,'fasc'):
        x=(f[0]+f[2])/2;y=(f[1]+f[3])/2
        if left<=x<=right and y_at(u,x)+h*.01<y<y_at(d,x)-h*.01 and 3<=acute(angle(f),angle(d))<=65:fs.append(f)
    if fs:
        mode=max(fs,key=lambda a:sum(length(b) for b in fs if acute(angle(a),angle(b))<=8));fs=[f for f in fs if acute(angle(f),angle(mode))<=8]
    return fs

def compute(apo,mask,prob,scale,local,mode='frozen',reference_geometry=None,direction=None):
    r=calculate(apo,mask,local,scale,{'aggregation':'consensus'},None)
    if mode=='frozen':return r
    locked=mode.startswith('locked_')
    if locked and reference_geometry and len(reference_geometry.get('aponeuroses',[]))==2:
        u,d=reference_geometry['aponeuroses'];fs=coherent_lines(mask,u,d);source='tam'
        if not fs:fs=coherent_lines(local,u,d);source='local_backup'
        if not fs:return r
        r=copy.deepcopy(reference_geometry);r.update(fascicles=fs,fascicle_source=source,aponeuroses=[u,d]);r.update(measure(u,d,fs,apo.shape[1]))
    elif len(r.get('aponeuroses',[]))!=2 or not r.get('fascicles'):return r
    u,d=r['aponeuroses'];fs=r['fascicles']
    if r.get('fascicle_source')=='local_backup':return r
    if mode in ['probability_refine','locked_probability_refine']:
        fs=[refine_fascicle(f,prob) for f in fs]
    elif mode=='aux_direction' and direction is not None:
        # Head predicts direction in resized 512 coordinates. Convert to original axes.
        h,w=mask.shape;dx=restore(direction[0],mask.shape);dy=restore(direction[1],mask.shape);theta=.5*np.arctan2(dy,dx);theta=np.arctan(np.tan(theta)*h/w)*180/np.pi
        pred=[]
        for f in fs:
            xs=np.linspace(max(0,f[0]),min(w-1,f[2]),31).astype(int);ys=np.clip(np.round([y_at(f,x) for x in xs]),0,h-1).astype(int);valid=(dx[ys,xs]**2+dy[ys,xs]**2>.15)&(prob[ys,xs]>.15)
            if valid.sum()<8:pred.append(f);continue
            t=float(np.median(theta[ys[valid],xs[valid]]))
            if acute(t,angle(f))>8:pred.append(f);continue
            cx=(f[0]+f[2])/2;cy=(f[1]+f[3])/2;half=(f[2]-f[0])/2;rise=np.tan(np.deg2rad(t))*half;pred.append([cx-half,cy-rise,cx+half,cy+rise])
        fs=pred
    r=aggregate(r,fs,u,d,apo,{'aggregation':'consensus'});r['postprocess_policy']=mode;return r
