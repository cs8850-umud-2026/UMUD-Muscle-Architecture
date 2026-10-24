"""Image-only v2: texture viewport, shallow boundary pair and ridge centerlines."""
import math
import cv2
import numpy as np
from .pipeline import Line,acute_angle,deduplicate,hough,refine_bright_ridge


def find_viewport(gray, fallback):
    """Largest connected speckle-texture region, not largest bright rectangle.

    No filename, labels, dataset identity or image-specific settings are inputs.
    Returns original-pixel exclusive bounding box and diagnostic source.
    """
    h,w=gray.shape;scale=min(1.,640/max(h,w))
    small=cv2.resize(gray,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
    f=small.astype(np.float32)
    mean=cv2.blur(f,(15,15));variance=np.maximum(cv2.blur(f*f,(15,15))-mean*mean,0)
    texture=((variance>36)&(mean>12)).astype(np.uint8)
    texture=cv2.morphologyEx(texture,cv2.MORPH_CLOSE,np.ones((17,17),np.uint8))
    texture=cv2.morphologyEx(texture,cv2.MORPH_OPEN,np.ones((11,11),np.uint8))
    n,labels,stats,_=cv2.connectedComponentsWithStats(texture,8)
    options=[i for i in range(1,n) if stats[i,cv2.CC_STAT_WIDTH]>.25*small.shape[1] and stats[i,cv2.CC_STAT_HEIGHT]>.2*small.shape[0]]
    if not options:return fallback,'fixed_roi_fallback'
    best=max(options,key=lambda i:stats[i,cv2.CC_STAT_AREA]);component=labels==best
    if component.sum()<.12*component.size:return fallback,'fixed_roi_fallback'
    # Trim thin UI connectors from the component's bounding box.
    support=((variance>64)&(mean>12))&component
    count=support.sum(axis=0)
    active=np.flatnonzero(count>.40*np.percentile(count,85))
    if not len(active):return fallback,'fixed_roi_fallback'
    runs=np.split(active,np.flatnonzero(np.diff(active)>1)+1)
    cols=max(runs,key=len)
    rows=np.flatnonzero(support[:,cols].sum(axis=1)>.30*len(cols))
    if len(cols)<.25*small.shape[1] or len(rows)<.2*small.shape[0]:return fallback,'fixed_roi_fallback'
    # Local-variance windows extend beyond the true signal; move a few pixels inward.
    pad=3
    x0,x1=int((cols[0]+pad)/scale),int((cols[-1]-pad+1)/scale)
    y0,y1=int((rows[0]+pad)/scale),int((rows[-1]-pad+1)/scale)
    box=(max(0,x0),max(0,y0),min(w,x1),min(h,y1))
    return box,'texture_component'


def boundary_response(image):
    f=image.astype(np.float32)
    smooth=cv2.GaussianBlur(f,(0,0),sigmaX=3,sigmaY=1.4)
    background=cv2.GaussianBlur(f,(0,0),sigmaX=3,sigmaY=9)
    return np.maximum(smooth-background,0)


def sample_line(line,image,xs=None):
    h,w=image.shape
    if xs is None:xs=np.linspace(.04*w,.96*w,100)
    ys=line.y(xs)
    return cv2.remap(image,xs.astype(np.float32)[None,:],ys.astype(np.float32)[None,:],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)[0]


def choose_shallow_pair(lines,image,cfg):
    h,w=image.shape;response=boundary_response(image)
    lines=deduplicate([l for l in lines if abs(l.angle)<=cfg['apo_max_angle_deg']],w,2)[:120]
    lines=[refine_bright_ridge(l,image) for l in lines]
    lines=deduplicate(lines,w,max(4,.012*h))[:65]
    scale=max(8,float(np.percentile(response,97)))
    scored=[]
    for l in lines:
        if not all(.01*h<=l.y(x)<.98*h for x in [.03*w,.97*w]):continue
        values=sample_line(l,response)
        # A continuous local ridge matters more than a long edge segment.
        support=float(np.mean(values>.22*scale))
        strength=float(np.mean(np.minimum(values/scale,1.5)))
        score=1.5*strength+support+.15*min(l.length/w,1)
        scored.append((l,score,support))
    best=None;best_score=-float('inf')
    for i,(a,sa,ca) in enumerate(scored):
        for b,sb,cb in scored[i+1:]:
            upper,lower=sorted([a,b],key=lambda l:l.y(w/2))
            separation=np.array([lower.y(x)-upper.y(x) for x in [.03*w,w/2,.97*w]])
            if separation.min()<cfg['apo_pair_min_separation']*h or separation.max()>cfg['apo_pair_max_separation']*h:continue
            if not cfg.get('apo_upper_min_fraction',.05)*h<=upper.y(w/2)<=.45*h:continue
            if acute_angle(a.angle,b.angle)>cfg['apo_max_angle_difference']:continue
            if min(ca,cb)<cfg.get('apo_min_support',.25):continue
            shallow=cfg.get('apo_shallow_penalty',1.3)*(upper.y(w/2)/h+.6*lower.y(w/2)/h)
            score=sa+sb-shallow-cfg.get('apo_angle_penalty',.08)*acute_angle(a.angle,b.angle)
            if score>best_score:best=(upper,lower);best_score=score
    return best,(best_score if best else -1),len(scored),response


def trace_boundary(line,response,radius_fraction=.035):
    """Smooth path in a narrow corridor; preserves anatomy curvature locally.

    DP states are vertical offsets from the proposed line. Transition penalties
    prevent independent bright pixels from making an erratic contour.
    """
    h,w=response.shape;xs=np.arange(0,w,3,dtype=np.float32)
    if xs[-1]!=w-1:xs=np.append(xs,w-1)
    radius=max(5,round(h*radius_fraction));offset=np.arange(-radius,radius+1,dtype=np.float32)
    yy=line.y(xs)[None,:]+offset[:,None]
    xx=np.broadcast_to(xs,yy.shape)
    values=cv2.remap(response,xx.astype(np.float32),yy.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    values=values/max(8,float(np.percentile(response,97)))
    values-=.15*(offset[:,None]/radius)**2
    n=len(offset);back=np.zeros((len(xs),n),np.int16);previous=values[:,0].copy()
    steps=np.arange(-2,3)
    for j in range(1,len(xs)):
        options=np.full((len(steps),n),-1e6,np.float32)
        for k,d in enumerate(steps):
            idx=np.arange(n)+d;valid=(idx>=0)&(idx<n)
            options[k,valid]=previous[idx[valid]]-.1*abs(d)
        best=options.argmax(axis=0);back[j]=np.arange(n)+steps[best]
        previous=options[best,np.arange(n)]+values[:,j]
    state=int(previous.argmax());path=[]
    for j in range(len(xs)-1,-1,-1):
        path.append(yy[state,j]);state=int(back[j,state]) if j else state
    y=np.array(path[::-1],np.float32)
    y=cv2.GaussianBlur(y[None,:],(0,0),sigmaX=2)[0]
    return np.column_stack((xs,np.clip(y,0,h-1)))


def ridge_kernel(angle,sigma=1.3,length=6.):
    radius=12;yy,xx=np.mgrid[-radius:radius+1,-radius:radius+1].astype(np.float32)
    rad=np.deg2rad(angle);u=xx*np.cos(rad)+yy*np.sin(rad);v=-xx*np.sin(rad)+yy*np.cos(rad)
    kernel=np.exp(-u*u/(2*length*length))*(np.exp(-v*v/(2*sigma*sigma))-.5*np.exp(-v*v/(8*sigma*sigma)))
    kernel-=kernel.mean();kernel/=np.maximum(kernel,0).sum()
    return kernel.astype(np.float32)


def detect_fascicle_ridges(image,belt,lower,cfg):
    h,w=image.shape
    if belt.sum()<100:return [],np.zeros_like(image),None
    angles=[a for a in np.arange(-45,46,5) if cfg['fasc_relative_angle_min']<=acute_angle(a,lower.angle)<=cfg['fasc_relative_angle_max']]
    source=image.astype(np.float32);responses=[];scores=[]
    for angle in angles:
        r=cv2.filter2D(source,cv2.CV_32F,ridge_kernel(angle,cfg.get('fasc_ridge_sigma',1.3)))
        responses.append(r);scores.append(float(np.percentile(r[belt],95)))
    mode=int(np.argmax(scores));angle=float(angles[mode]);response=responses[mode]
    yy,xx=np.indices(image.shape,dtype=np.float32);rad=np.deg2rad(angle)
    dx,dy=-2*np.sin(rad),2*np.cos(rad)
    plus=cv2.remap(response,(xx+dx).astype(np.float32),(yy+dy).astype(np.float32),cv2.INTER_LINEAR)
    minus=cv2.remap(response,(xx-dx).astype(np.float32),(yy-dy).astype(np.float32),cv2.INTER_LINEAR)
    threshold=max(cfg.get('fasc_min_response',4.),float(np.percentile(response[belt],cfg.get('fasc_response_percentile',70))))
    peaks=(response>=plus)&(response>=minus)&(response>threshold)&belt
    ridge=(peaks.astype(np.uint8)*255)
    raw=hough(ridge,w*cfg['fasc_min_length_fraction'],w*.012,max(10,w*.02))
    raw=[l for l in raw if acute_angle(l.angle,angle)<=cfg['fasc_angle_bandwidth']]
    # Keep only segments whose sampled support remains inside the muscle band.
    raw=[l for l in raw if np.mean(sample_line(l,belt.astype(np.float32),np.linspace(l.x1,l.x2,30))>.5)>.95]
    raw=deduplicate(raw,w,max(2,h*.006),angle_tolerance=3)
    raw=sorted(raw,key=lambda l:l.length,reverse=True)[:cfg['max_fascicles']]
    return raw,ridge,angle
