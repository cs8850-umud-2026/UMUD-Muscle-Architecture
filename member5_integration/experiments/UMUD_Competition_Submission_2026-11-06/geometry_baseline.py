"""Exploratory straight-line geometry in original-image pixels; not physical ground truth."""
import math
import cv2
import numpy as np


def slope(l): return (l[3]-l[1])/(l[2]-l[0])
def y_at(l,x): return l[1]+slope(l)*(x-l[0])
def angle(l): return math.degrees(math.atan(slope(l)))
def acute(a,b):
    d=abs(a-b)%180
    return min(d,180-d)
def length(l):return math.hypot(l[2]-l[0],l[3]-l[1])


def lines_from_mask(mask, task):
    h,w=mask.shape;scale=min(1.,512/max(h,w));sw=max(32,round(w*scale));sh=max(32,round(h*scale))
    small=cv2.resize(mask.astype('uint8'),(sw,sh),interpolation=cv2.INTER_NEAREST)
    edge=cv2.Canny(small*255,50,150)
    found=cv2.HoughLinesP(edge,1,np.pi/180,threshold=max(12,int(sw*.06)),minLineLength=max(12,sw*(.22 if task=='apo' else .07)),maxLineGap=max(3,sw*.025))
    lines=[]
    for x1,y1,x2,y2 in ([] if found is None else np.asarray(found).reshape(-1,4)):
        if x1==x2:continue
        if x1>x2:x1,y1,x2,y2=x2,y2,x1,y1
        l=[float(x1*w/sw),float(y1*h/sh),float(x2*w/sw),float(y2*h/sh)]
        if abs(angle(l))<=(35 if task=='apo' else 75):lines.append(l)
    if task=='apo':
        # Long connected bands provide full supported extents, rather than only one Hough fragment.
        n,labels,stats,_=cv2.connectedComponentsWithStats(small,8)
        for idx in range(1,n):
            if stats[idx,cv2.CC_STAT_WIDTH]<sw*.18:continue
            yy,xx=np.where(labels==idx);ux=np.unique(xx)
            med=np.array([np.median(yy[xx==x]) for x in ux])
            m,b=np.polyfit(ux,med,1);res=np.abs(m*ux+b-med)
            if np.median(res)>sh*.025 or np.quantile(res,.95)>sh*.06:continue
            l=[float(ux.min()*w/sw),float((m*ux.min()+b)*h/sh),float(ux.max()*w/sw),float((m*ux.max()+b)*h/sh)]
            if abs(angle(l))<=35:lines.append(l)
    keep=[]
    for l in sorted(lines,key=length,reverse=True):
        match=next((i for i,k in enumerate(keep) if abs(y_at(l,w/2)-y_at(k,w/2))<h*(.035 if task=='apo' else .015) and acute(angle(l),angle(k))<8),None)
        if match is None:keep.append(l)
        elif task=='apo':
            # Preserve union of supported x extents. Previously discarding duplicate fragments
            # shortened the apparent overlap and incorrectly rejected visible boundary pairs.
            k=keep[match];xs=[l[0],l[2],k[0],k[2]];ys=[l[1],l[3],k[1],k[3]]
            m,b=np.polyfit(xs,ys,1,w=np.sqrt([length(l),length(l),length(k),length(k)]))
            keep[match]=[min(xs),float(m*min(xs)+b),max(xs),float(m*max(xs)+b)]
    return keep[:60]


def measure(upper,lower,fascicles,width):
    left=max(upper[0],lower[0]);right=min(upper[2],lower[2])
    if right<=left:return {'pa_image_deg':None,'fl_px':None,'mt_px':None,'reason':'no_boundary_overlap'}
    mu=slope(upper);md=slope(lower);den=1+mu*md
    mt=[]
    if abs(den)>1e-8:
        for x in np.linspace(left,right,5):mt.append(abs((y_at(upper,x)-y_at(lower,x))/den)*math.sqrt(1+md*md))
    fl=[];pa=[];outside=0;rejected=0
    for f in fascicles:
        pts=[]
        for boundary in (upper,lower):
            div=slope(f)-slope(boundary)
            if abs(div)<1e-8:break
            x=(y_at(boundary,0)-y_at(f,0))/div;pts.append((x,y_at(f,x)))
        if len(pts)!=2:rejected+=1;continue
        dist=math.dist(*pts)
        if dist>2*width or any(x<-.5*width or x>1.5*width for x,y in pts):rejected+=1;continue
        outside+=int(any(x<0 or x>width-1 for x,y in pts))
        fl.append(dist);pa.append(acute(angle(f),angle(lower)))
    return {'pa_image_deg':float(np.median(pa)) if pa else None,'fl_px':float(np.median(fl)) if fl else None,'mt_px':float(np.median(mt)) if mt else None,'accepted_fascicles':len(fl),'extrapolated_outside_image':outside,'rejected_extrapolations':rejected}


def from_masks(apo,fasc=None):
    cv2.setRNGSeed(2026)
    h,w=apo.shape;al=lines_from_mask(apo,'apo');pairs=[]
    for i,a in enumerate(al):
        for b in al[i+1:]:
            u,d=sorted([a,b],key=lambda l:y_at(l,w/2));left=max(u[0],d[0]);right=min(u[2],d[2])
            if right-left<w*.2 or acute(angle(u),angle(d))>20:continue
            gap=[y_at(d,x)-y_at(u,x) for x in [left,right]]
            if min(gap)<.08*h or max(gap)>.85*h:continue
            pairs.append((length(u)+length(d)+(right-left),u,d))
    out={'status':'missing_aponeurosis_pair','aponeuroses':[],'fascicles':[],'pa_image_deg':None,'fl_px':None,'mt_px':None,'warnings':['uncalibrated_image_coordinates','heuristic_line_selection_requires_review'],'valid_pair_candidates':len(pairs)}
    if not pairs:return out
    _,u,d=max(pairs,key=lambda p:p[0]);out['aponeuroses']=[u,d]
    if len(pairs)>1:out['warnings'].append('multiple_boundary_pair_candidates')
    fs=[]
    if fasc is not None:
        if fasc.shape!=apo.shape:raise ValueError('Both masks must use the same original-image coordinates')
        for f in lines_from_mask(fasc,'fasc'):
            x=(f[0]+f[2])/2;y=y_at(f,x)
            if y_at(u,x)<y<y_at(d,x) and 3<=acute(angle(f),angle(d))<=65:fs.append(f)
        if fs:
            mode=max(fs,key=lambda a:sum(length(b) for b in fs if acute(angle(a),angle(b))<=8))
            fs=[f for f in fs if acute(angle(f),angle(mode))<=8]
    out['fascicles']=fs;out.update(measure(u,d,fs,w))
    out['status']='candidate_geometry_requires_review' if out['fl_px'] is not None else 'thickness_only_no_usable_fascicle'
    return out
