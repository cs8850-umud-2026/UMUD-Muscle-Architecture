"""A: automatic evidence-based pair ranking and consistent robust inner-border geometry.
No individual image overrides or benchmark labels enter this module.
All coordinates remain in the original image frame. Fixed constants are descriptive
heuristics, not a calibrated anatomical probability or an expert annotation.
"""
import numpy as np,cv2
from geometry_baseline import lines_from_mask,y_at,slope,angle,acute,length,measure,from_masks as legacy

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

def from_masks(apo,fasc=None,mm_per_pixel=None):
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
            score=boundary_support+1.2*coverage+min(.6,4*density)-1.2*intervening+.3*plausible
            pairs.append((score,u,d,coherent,{'span_fraction':span/w,'coherent_fascicles':len(coherent),'intervening_band_fraction':intervening,'fascicle_density':density}))
    if not pairs:
        out=legacy(apo,fasc);out['mt_column_inner_px']=None;out['algorithm']='A_robust_inner_v1';return out
    pairs.sort(key=lambda p:p[0],reverse=True);s,u,d,fs,evidence=pairs[0]
    u=refine(apo,u,'upper');d=refine(apo,d,'lower');left=max(u[0],d[0]);right=min(u[2],d[2])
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
    return result
