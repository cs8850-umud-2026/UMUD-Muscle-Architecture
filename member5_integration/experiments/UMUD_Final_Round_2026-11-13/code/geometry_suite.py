"""Predeclared geometry ablations, based on frozen A.
No individual image overrides or benchmark labels enter this module.
All coordinates remain in the original image frame. Fixed constants are descriptive
heuristics, not a calibrated anatomical probability or an expert annotation.
"""
import numpy as np,cv2
from geometry_baseline import lines_from_mask,y_at,slope,angle,acute,length,measure,from_masks as legacy

def apply_roi(apo,fasc,image):
    h,w=image.shape;scale=min(1,384/max(h,w));a=cv2.resize(image.astype('float32'),None,fx=scale,fy=scale);a=(a-a.min())/max(float(a.max()-a.min()),1)
    mu=cv2.blur(a,(15,15));var=cv2.blur(a*a,(15,15))-mu*mu
    textured=((var>.0025)&(mu>.03)).astype('uint8');textured=cv2.morphologyEx(textured,cv2.MORPH_CLOSE,np.ones((11,11),np.uint8))
    n,labels,stats,_=cv2.connectedComponentsWithStats(textured,8)
    if n<2:return apo,fasc
    k=1+np.argmax(stats[1:,cv2.CC_STAT_AREA]);x,y,ww,hh,area=stats[k]
    if area<.2*textured.size:return apo,fasc
    roi=np.zeros((h,w),bool);x0=max(0,int(x/scale));x1=min(w,int((x+ww)/scale)+1);y0=max(0,int(y/scale));y1=min(h,int((y+hh)/scale)+1);roi[y0:y1,x0:x1]=True
    return apo&roi,None if fasc is None else fasc&roi

def weighted_median(v,w):
    order=np.argsort(v);v=np.asarray(v)[order];w=np.asarray(w)[order];return float(v[np.searchsorted(np.cumsum(w),w.sum()/2)])

def curved_measure(apo,u,d,fs):
    h,w=apo.shape;polys=[]
    for l,side in [(u,'upper'),(d,'lower')]:
        pts=inner_samples(apo,l,side,61)
        if len(pts)<15:return None
        x,y=np.asarray(pts).T;x=x/w;keep=np.ones(len(x),bool)
        for _ in range(3):
            coef=np.polyfit(x[keep],y[keep],2);res=y-np.polyval(coef,x);mad=np.median(abs(res-np.median(res)));keep=abs(res)<max(3,3*1.4826*mad)
            if keep.sum()<10:return None
        if abs(coef[0])>.3*h:return None
        polys.append(coef)
    left=max(u[0],d[0]);right=min(u[2],d[2]);xs=np.linspace(left,right,5)[1:-1]/w;gaps=np.polyval(polys[1],xs)-np.polyval(polys[0],xs)
    if gaps.min()<=0:return None
    pas=[];fls=[]
    for f in fs:
        pts=[]
        for c in polys:
            q=c.copy();q[1]-=slope(f)*w;q[2]-=y_at(f,0);roots=np.roots(q);real=[float(r.real*w) for r in roots if abs(r.imag)<1e-6 and -.5*w<=r.real*w<=1.5*w]
            if not real:break
            x=min(real,key=lambda r:abs(r-(f[0]+f[2])/2));pts.append((x,y_at(f,x)))
        if len(pts)==2:
            dist=float(np.linalg.norm(np.subtract(*pts)));deep_slope=float(np.polyval(np.polyder(polys[1]),pts[1][0]/w)/w);pa=acute(angle(f),np.degrees(np.arctan(deep_slope)))
            if 0<dist<2*w and 3<pa<65:pas.append(pa);fls.append(dist)
    return {'mt_column_inner_px':float(np.mean(gaps)),'pa_image_deg':float(np.median(pas)) if pas else None,'fl_px':float(np.median(fls)) if fls else None,'quadratic_coefficients':np.asarray(polys).tolist()}

def aggregate(result,fs,u,d,apo,config):
    mode=config.get('aggregation','spatial3')
    measurements=[(f,measure(u,d,[f],apo.shape[1])) for f in fs];measurements=[(f,m) for f,m in measurements if m['fl_px'] is not None]
    if measurements and mode!='spatial3':
        ps=np.array([m['pa_image_deg'] for f,m in measurements]);ls=np.array([m['fl_px'] for f,m in measurements]);weights=np.array([length(f) for f,m in measurements])
        if mode=='median':p=float(np.median(ps));l=float(np.median(ls))
        elif mode=='weighted_median':p=weighted_median(ps,weights);l=weighted_median(ls,weights)
        elif mode=='trimmed_mean':
            mid=np.median(ps);mad=np.median(abs(ps-mid));keep=abs(ps-mid)<=max(1,2*1.4826*mad);p=float(np.mean(ps[keep]));l=float(np.mean(ls[keep]))
        elif mode=='weighted_mean':
            mid=weighted_median(ps,weights);keep=abs(ps-mid)<=4;p=float(np.average(ps[keep],weights=weights[keep]));l=float(np.average(ls[keep],weights=weights[keep]))
        elif mode=='consensus':
            signed=weighted_median([angle(f) for f,m in measurements],weights);new=[]
            for f,m in measurements:
                cx=(f[0]+f[2])/2;cy=(f[1]+f[3])/2;dx=(f[2]-f[0])/2;dy=np.tan(np.deg2rad(signed))*dx
                mm=measure(u,d,[[cx-dx,cy-dy,cx+dx,cy+dy]],apo.shape[1])
                if mm['fl_px'] is not None:new.append(mm)
            p=float(np.median([m['pa_image_deg'] for m in new])) if new else result['pa_image_deg'];l=float(np.median([m['fl_px'] for m in new])) if new else result['fl_px']
        else:raise ValueError(mode)
        result.update(pa_image_deg=p,fl_px=l,fascicles=[f for f,m in measurements])
    if config.get('curve'):
        c=curved_measure(apo,u,d,fs)
        if c is not None and c['pa_image_deg'] is not None:result.update(c)
    result['experiment_config']=config
    return result

def inner_samples(mask,line,side,n=41):
    h,w=mask.shape;xs=np.linspace(max(0,line[0]),min(w-1,line[2]),n);points=[]
    for x in xs:
        xi=int(round(x));yc=y_at(line,x);lo=max(0,int(yc-h*.025));hi=min(h,int(yc+h*.025)+1)
        if hi<=lo:continue
        col=mask[lo:hi,max(0,xi-2):min(w,xi+3)].mean(1)>.4
        yy=np.flatnonzero(col)
        if not len(yy):continue
        k=int(yy[np.argmin(abs(yy+lo-yc))]);a=b=k
        while a>0 and col[a-1]:a-=1
        while b<len(col)-1 and col[b+1]:b+=1
        points.append((x,float(lo+(b if side=='upper' else a))))
    return points

def refine(mask,line,side):
    pts=inner_samples(mask,line,side)
    if len(pts)<8:return line
    v=cv2.fitLine(np.asarray(pts,np.float32),cv2.DIST_WELSCH,0,.01,.01).reshape(-1)
    vx,vy,x,y=map(float,v)
    if abs(vx)<1e-6:return line
    m=vy/vx;b=y-m*x
    out=[line[0],m*line[0]+b,line[2],m*line[2]+b]
    return out if acute(angle(out),angle(line))<8 else line

def from_masks(apo,fasc=None,mm_per_pixel=None,config=None,image=None):
    config=config or {}
    if config.get("roi") and image is not None:
        apo,fasc=apply_roi(apo,fasc,image)
    cv2.setRNGSeed(2026)
    h,w=apo.shape;al=lines_from_mask(apo,'apo');fl=[] if fasc is None else lines_from_mask(fasc,'fasc');pairs=[]
    for i,a in enumerate(al):
        for b in al[i+1:]:
            u,d=sorted([a,b],key=lambda l:y_at(l,w/2));left=max(u[0],d[0]);right=min(u[2],d[2]);span=right-left
            if span<w*.2 or acute(angle(u),angle(d))>20:continue
            xs=np.linspace(left,right,9);gaps=np.array([y_at(d,x)-y_at(u,x) for x in xs])
            if gaps.min()<h*.08 or gaps.max()>h*.85:continue
            fs=[]
            for f in fl:
                x=(f[0]+f[2])/2;y=y_at(f,x)
                if left<=x<=right and y_at(u,x)+h*.01<y<y_at(d,x)-h*.01 and 3<=acute(angle(f),angle(d))<=65:fs.append(f)
            coherent=[]
            if fs:
                mode=max(fs,key=lambda a:sum(length(b) for b in fs if acute(angle(a),angle(b))<=8))
                coherent=[f for f in fs if acute(angle(f),angle(mode))<=8]
            # Penalize a pair spanning another continuous predicted aponeurosis.
            intervening=0.
            for mid in al:
                if mid is a or mid is b:continue
                ml=max(left,mid[0]);mr=min(right,mid[2]);x=(ml+mr)/2
                if mr>ml and y_at(u,x)+h*.04<y_at(mid,x)<y_at(d,x)-h*.04:intervening=max(intervening,(mr-ml)/span)
            coverage=min(1.,sum(length(f) for f in coherent)/(2*span))
            density=0.
            if fasc is not None:
                vals=[]
                for x in xs:
                    xi=int(np.clip(x,0,w-1));lo=max(0,int(y_at(u,x)+h*.01));hi=min(h,int(y_at(d,x)-h*.01))
                    if hi>lo:vals.append(float(fasc[lo:hi,xi].mean()))
                density=float(np.mean(vals)) if vals else 0.
            boundary_support=min(1.,span/w)
            plausible=1.
            if mm_per_pixel is not None:
                thickness=float(np.median(gaps))*mm_per_pixel
                plausible=1. if 10<=thickness<=50 else .25
            score=boundary_support+config.get('fasc_weight',1.2)*coverage+min(.6,4*density)-config.get('intervening_weight',1.2)*intervening+.3*plausible
            if config.get('shallow_prior'):score-=.5*y_at(u,w/2)/h
            pairs.append((score,u,d,coherent,{'span_fraction':span/w,'coherent_fascicles':len(coherent),'intervening_band_fraction':intervening,'fascicle_density':density}))
    if not pairs:
        out=legacy(apo,fasc);out['mt_column_inner_px']=None;out['algorithm']='A_robust_inner_v1';return out
    pairs.sort(key=lambda p:p[0],reverse=True);s,u,d,fs,evidence=pairs[0]
    if not config.get('no_refine'):
        u=refine(apo,u,'upper');d=refine(apo,d,'lower')
    left=max(u[0],d[0]);right=min(u[2],d[2])
    result=measure(u,d,fs,w)
    # Avoid over-weighting a dense cluster: select long supported fascicles from
    # left, middle, right spatial thirds, then average accepted measurements.
    representatives=[]
    for lo,hi in zip(np.linspace(left,right,4)[:-1],np.linspace(left,right,4)[1:]):
        candidates=[f for f in fs if lo<=(f[0]+f[2])/2<=hi]
        if candidates:representatives.append(max(candidates,key=length))
    accepted=[(f,measure(u,d,[f],w)) for f in representatives]
    accepted=[(f,m) for f,m in accepted if m['fl_px'] is not None]
    if accepted:
        result['pa_image_deg']=float(np.mean([m['pa_image_deg'] for _,m in accepted]));result['fl_px']=float(np.mean([m['fl_px'] for _,m in accepted]))
    distances=[y_at(d,x)-y_at(u,x) for x in np.linspace(left,right,5)[1:-1]]
    result.update(status='candidate_geometry_requires_review' if result['fl_px'] is not None else 'thickness_only_no_usable_fascicle',aponeuroses=[u,d],fascicles=[f for f,_ in accepted] or fs,mt_column_inner_px=float(np.mean(distances)),mt_column_samples_px=distances,valid_pair_candidates=len(pairs),pair_score=float(s),pair_score_margin=float(s-pairs[1][0]) if len(pairs)>1 else None,pair_evidence=evidence,algorithm='A_robust_inner_v1',warnings=['automatic_anatomy_not_expert_verified'])
    if len(pairs)>1:result['warnings'].append('multiple_boundary_pair_candidates')
    result=aggregate(result,fs,u,d,apo,config)
    return result
