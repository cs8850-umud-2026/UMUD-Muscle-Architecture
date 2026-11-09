"""Classical image-only baseline; masks/labels are never inputs to prediction."""
from dataclasses import dataclass
import math
import cv2
import numpy as np


@dataclass
class Line:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def slope(self):
        return (self.y2-self.y1)/(self.x2-self.x1)

    @property
    def angle(self):
        return math.degrees(math.atan(self.slope))

    @property
    def length(self):
        return math.hypot(self.x2-self.x1, self.y2-self.y1)

    def y(self, x):
        return self.y1+self.slope*(x-self.x1)

    def array(self):
        return [float(self.x1), float(self.y1), float(self.x2), float(self.y2)]


def acute_angle(a, b):
    d=abs(a-b)%180
    return min(d,180-d)


def load_gray(path):
    # IMREAD_UNCHANGED avoids silently applying an orientation transform.
    raw=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f'Cannot decode image: {path}')
    if raw.ndim==3:
        raw=cv2.cvtColor(raw,cv2.COLOR_BGRA2GRAY if raw.shape[2]==4 else cv2.COLOR_BGR2GRAY)
    if raw.ndim!=2:
        raise ValueError(f'Unsupported shape: {raw.shape}')
    if raw.dtype!=np.uint8:
        lo,hi=np.percentile(raw,[0.5,99.5])
        raw=np.clip((raw.astype(float)-lo)*255/max(float(hi-lo),1),0,255).astype(np.uint8)
    return raw


def hough(edge, min_length, gap, threshold):
    found=cv2.HoughLinesP(edge,1,np.pi/180,threshold=int(threshold),
                          minLineLength=int(min_length),maxLineGap=int(gap))
    lines=[]
    if found is not None:
        for x1,y1,x2,y2 in found[:,0]:
            if x1==x2:
                continue
            if x1>x2:
                x1,y1,x2,y2=x2,y2,x1,y1
            lines.append(Line(float(x1),float(y1),float(x2),float(y2)))
    return lines


def line_brightness(line, image):
    h,w=image.shape
    xs=np.linspace(max(0,line.x1),min(w-1,line.x2),80)
    ys=np.clip(np.rint([line.y(x) for x in xs]).astype(int),0,h-1)
    return float(np.mean(image[ys,np.rint(xs).astype(int)])/255)


def deduplicate(lines, width, tolerance, angle_tolerance=4):
    kept=[]
    for line in sorted(lines,key=lambda v:v.length,reverse=True):
        if not any(abs(line.y(width/2)-k.y(width/2))<tolerance and
                   acute_angle(line.angle,k.angle)<angle_tolerance for k in kept):
            kept.append(line)
    return kept


def refine_bright_ridge(line, image):
    """Move a Canny-edge proposal toward a local bright-band centerline."""
    h,w=image.shape
    radius=max(4,round(h*.012))
    xs=np.linspace(max(0,line.x1),min(w-1,line.x2),80)
    centers=np.rint(np.array([line.y(x) for x in xs])).astype(int)
    offsets=np.arange(-radius,radius+1)
    yy=np.clip(centers[:,None]+offsets[None,:],0,h-1)
    xx=np.clip(np.rint(xs).astype(int)[:,None]+np.array([-1,0,1])[None,:],0,w-1)
    profile=image[yy[:,:,None],xx[:,None,:]].mean(axis=2).astype(float)
    weights=np.maximum(profile-np.percentile(profile,25,axis=1)[:,None],0)**3
    denominator=weights.sum(axis=1)
    ys=np.divide((yy*weights).sum(axis=1),denominator,out=centers.astype(float),where=denominator>0)
    ys=np.array(ys);m,b=np.polyfit(xs,ys,1)
    for _ in range(2):
        residual=abs(ys-(m*xs+b));keep=residual<=max(2,float(np.median(residual))*2.5)
        if keep.sum()<10:break
        m,b=np.polyfit(xs[keep],ys[keep],1)
    return Line(line.x1,float(m*line.x1+b),line.x2,float(m*line.x2+b))


def select_aponeuroses(lines, image, cfg):
    h,w=image.shape
    lines=deduplicate([l for l in lines if abs(l.angle)<=cfg['apo_max_angle_deg']],w,2)[:120]
    lines=[refine_bright_ridge(l,image) for l in lines]
    lines=[l for l in lines if abs(l.angle)<=cfg['apo_max_angle_deg']]
    lines=deduplicate(lines,w,max(5,h*0.018))[:60]
    best=None
    best_score=-1
    for i,a in enumerate(lines):
        for b in lines[i+1:]:
            upper,lower=sorted([a,b],key=lambda l:l.y(w/2))
            separations=[lower.y(x)-upper.y(x) for x in [0,w/2,w-1]]
            if min(separations)<h*cfg['apo_pair_min_separation']:
                continue
            if max(separations)>h*cfg['apo_pair_max_separation']:
                continue
            if acute_angle(a.angle,b.angle)>cfg['apo_max_angle_difference']:
                continue
            if any(not 0<=line.y(x)<h for line in [upper,lower] for x in [0,w-1]):
                continue
            overlap=max(0,min(a.x2,b.x2)-max(a.x1,b.x1))/w
            score=(a.length+b.length)/w+0.6*overlap+0.4*(line_brightness(a,image)+line_brightness(b,image))
            if score>best_score:
                best_score=score
                best=(upper,lower)
    return best,best_score,len(lines)


def geometry(upper, lower, fascicles, width, spacing=None):
    """Reference geometry for handoff, not clinical ground truth.

    Coordinates are ORIGINAL-image pixels. Optional spacing=(mm/px x, mm/px y).
    MT: intersections along the deep-line normal at 25/50/75% of image width.
    FL: straight-line extrapolation to both aponeuroses; medians across candidates.
    """
    sx,sy=spacing or (1.,1.)
    def transform(l):return Line(l.x1*sx,l.y1*sy,l.x2*sx,l.y2*sy)
    u,d=transform(upper),transform(lower)
    thickness=[]
    for x in [0.25*width*sx,0.5*width*sx,0.75*width*sx]:
        # p+t*(-m_d,1) intersects y=m_u*x+b_u.
        denominator=1+u.slope*d.slope
        if abs(denominator)>1e-8:
            t=(u.y(x)-d.y(x))/denominator
            thickness.append(abs(t)*math.sqrt(1+d.slope*d.slope))
    lengths=[];angles=[];outside=0
    for original in fascicles:
        f=transform(original)
        points=[]
        for apo in [u,d]:
            den=f.slope-apo.slope
            if abs(den)<1e-8:
                break
            x=(apo.y(0)-f.y(0))/den
            points.append((x,f.y(x)))
        if len(points)==2:
            lengths.append(math.dist(*points))
            angles.append(acute_angle(f.angle,d.angle))
            outside+=int(any(x<0 or x>width*sx for x,y in points))
    return {'pa_deg' if spacing else 'pa_image_deg':float(np.median(angles)) if angles else None,
            'fl_mm' if spacing else 'fl_px':float(np.median(lengths)) if lengths else None,
            'mt_mm' if spacing else 'mt_px':float(np.median(thickness)) if thickness else None,
            'fascicles_extrapolated_outside_width':outside}


def predict(gray, cfg):
    cv2.setRNGSeed(int(cfg['seed']))
    h0,w0=gray.shape
    if min(h0,w0)<32:
        raise ValueError('Image must be at least 32 pixels in each dimension')
    x0,y0,x1,y1=cfg['roi']
    left,top=int(w0*x0),int(h0*y0)
    right,bottom=int(w0*x1),int(h0*y1)
    roi_source='fixed_roi'
    if cfg.get('auto_roi',False):
        from .enhanced import find_viewport
        (left,top,right,bottom),roi_source=find_viewport(gray,(left,top,right,bottom))
    crop=gray[top:bottom,left:right]
    if min(crop.shape)<16:raise ValueError('ROI is too small')
    scale=min(1.,cfg['max_dimension']/max(crop.shape))
    w,h=max(16,round(crop.shape[1]*scale)),max(16,round(crop.shape[0]*scale))
    small=cv2.resize(crop,(w,h),interpolation=cv2.INTER_AREA)
    sx=crop.shape[1]/w;sy=crop.shape[0]/h
    smooth=cv2.medianBlur(small,int(cfg['median_kernel']))
    enhanced=cv2.createCLAHE(clipLimit=cfg['clahe_clip'],tileGridSize=(8,8)).apply(smooth)
    edge=cv2.Canny(enhanced,cfg['canny_low'],cfg['canny_high'])
    # Both original edges and a horizontally opened image contribute candidates.
    horizontal=cv2.morphologyEx(enhanced,cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT,(max(5,int(w*.04)),1)))
    horizontal_edge=cv2.Canny(horizontal,cfg['canny_low'],cfg['canny_high'])
    lines=[]
    for source in [edge,horizontal_edge]:
        lines+=hough(source,w*cfg['apo_min_length_fraction'],w*cfg['apo_gap_fraction'],max(15,w*.08))
    paths=[];ridge_image=np.zeros_like(small);dominant_angle=None
    if cfg.get('stage',0)>=2:
        from .enhanced import choose_shallow_pair,trace_boundary
        pair,score,n_apo,response=choose_shallow_pair(lines,enhanced,cfg)
        if pair:
            paths=[trace_boundary(l,response,cfg.get('apo_trace_radius',.035)) for l in pair]
            if np.any(paths[1][:,1]-paths[0][:,1]<max(4,h*.06)):
                paths=[]
            if paths:
                pair=tuple(Line(0,float(np.polyval(np.polyfit(p[:,0],p[:,1],1),0)),w-1,float(np.polyval(np.polyfit(p[:,0],p[:,1],1),w-1))) for p in paths)
    else:
        pair,score,n_apo=select_aponeuroses(lines,enhanced,cfg)
    fascicles=[]
    warnings=['heuristic_candidates_not_anatomically_verified','manual_roi_may_be_needed']
    if pair:
        upper,lower=pair
        xs=np.arange(w)
        yy=np.arange(h)[:,None]
        margin=max(4,h*.015)
        up_y=np.interp(xs,paths[0][:,0],paths[0][:,1]) if paths else np.array([upper.y(x) for x in xs])
        low_y=np.interp(xs,paths[1][:,0],paths[1][:,1]) if paths else np.array([lower.y(x) for x in xs])
        belt=(yy>up_y+margin)&(yy<low_y-margin)
        if cfg.get('stage',0)>=3:
            from .enhanced import detect_fascicle_ridges
            fascicles,ridge_image,dominant_angle=detect_fascicle_ridges(enhanced,belt,lower,cfg)
        else:
            internal=edge.copy();internal[~belt]=0
            raw=hough(internal,w*cfg['fasc_min_length_fraction'],w*cfg['fasc_gap_fraction'],max(12,w*.025))
            raw=[l for l in raw if cfg['fasc_relative_angle_min']<=acute_angle(l.angle,lower.angle)<=cfg['fasc_relative_angle_max']]
            raw=deduplicate(raw,w,max(3,h*.01))
            if raw:
                # A mode, not the arithmetic mean, keeps opposite orientations separate.
                mode=max(raw,key=lambda l:sum(k.length for k in raw if acute_angle(l.angle,k.angle)<=cfg['fasc_angle_bandwidth']))
                fascicles=[l for l in raw if acute_angle(l.angle,mode.angle)<=cfg['fasc_angle_bandwidth']]
                fascicles=sorted(fascicles,key=lambda l:l.length,reverse=True)[:cfg['max_fascicles']]
    def original(l):return Line(left+l.x1*sx,top+l.y1*sy,left+l.x2*sx,top+l.y2*sy)
    apos=[]
    if pair:
        apos=[original(Line(0,l.y(0),w-1,l.y(w-1))) for l in pair]
    fs=[original(l) for l in fascicles]
    original_paths=[np.column_stack((left+p[:,0]*sx,top+p[:,1]*sy)) for p in paths]
    apo_mask=np.zeros_like(gray);fasc_mask=np.zeros_like(gray)
    thickness=max(1,round(cfg['line_thickness_work_px']*(sx+sy)/2))
    fasc_thickness=max(1,round(cfg.get('fasc_line_thickness_work_px',cfg['line_thickness_work_px'])*(sx+sy)/2))
    if original_paths:
        for path in original_paths:cv2.polylines(apo_mask,[np.rint(path).astype(np.int32)],False,255,thickness)
    else:
        for l in apos:cv2.line(apo_mask,(round(l.x1),round(l.y1)),(round(l.x2),round(l.y2)),255,thickness)
    for l in fs:cv2.line(fasc_mask,(round(l.x1),round(l.y1)),(round(l.x2),round(l.y2)),255,fasc_thickness)
    result={'schema_version':2,'algorithm_version':'v2' if cfg.get('stage',0)>0 else 'v1_compat','status':'ok_candidates' if fs else ('no_fascicle' if pair else 'no_aponeurosis_pair'),
            'original_shape':[h0,w0],'coordinate_system':'original_image_pixels_xy_top_left',
            'roi_original_xyxy':[left,top,right,bottom],'roi_source':roi_source,'aponeurosis_polylines':[p.tolist() for p in original_paths],'dominant_fascicle_angle_work_deg':dominant_angle,'working_shape':[h,w],
            'aponeuroses':[l.array() for l in apos],'fascicles':[l.array() for l in fs],
            'aponeurosis_candidate_count':n_apo,'pair_selection_score':score if pair else None,
            'raster_line_width_original_px':thickness,'fascicle_raster_width_original_px':fasc_thickness,'warnings':warnings,
            'pa_image_deg':None,'fl_px':None,'mt_px':None}
    if pair:result.update(geometry(*apos,fs,w0))
    overlay=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
    for ll,color in [([] if original_paths else apos,(0,210,255)),(fs,(80,240,80))]:
        for l in ll:cv2.line(overlay,(round(l.x1),round(l.y1)),(round(l.x2),round(l.y2)),color,max(2,thickness),cv2.LINE_AA)
    if original_paths:
        overlay[apo_mask>0]=(0,210,255)
    cv2.rectangle(overlay,(left,top),(right-1,bottom-1),(255,130,30),2)
    cv2.putText(overlay,result['status'],(12,26),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2)
    return result,{'aponeurosis':apo_mask,'fascicle':fasc_mask,'overlay':overlay,'enhanced':enhanced,'edges':edge,'ridge_centers':ridge_image}
