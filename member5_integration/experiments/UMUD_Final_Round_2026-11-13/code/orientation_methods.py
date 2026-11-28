"""Fixed, image-general direction estimators. No labels or image IDs enter here.

Structure tensor definition: Gaussian-smoothed outer products of image gradients.
Reference: https://scikit-image.org/docs/stable/api/skimage.feature.html#skimage.feature.structure_tensor
The implementation below uses OpenCV and NumPy, not a new neural network.
"""
import math
import cv2
import numpy as np
from geometry_baseline import lines_from_mask, y_at, angle, acute, length, measure
from geometry_suite import weighted_median

THRESHOLDS=(.10,.15,.25,.35)


def coherent_lines(mask, upper, deep):
    cv2.setRNGSeed(2026)
    h,w=mask.shape; left=max(upper[0],deep[0]);right=min(upper[2],deep[2])
    fs=[]
    for f in lines_from_mask(mask,'fasc'):
        x=(f[0]+f[2])/2;y=(f[1]+f[3])/2
        if left<=x<=right and y_at(upper,x)+h*.01<y<y_at(deep,x)-h*.01 and 3<=acute(angle(f),angle(deep))<=65:
            fs.append(f)
    if fs:
        mode=max(fs,key=lambda a:sum(length(b) for b in fs if acute(angle(a),angle(b))<=8))
        fs=[f for f in fs if acute(angle(f),angle(mode))<=8]
    return fs


def line_direction(fs):
    return weighted_median([angle(f) for f in fs],[length(f) for f in fs]) if fs else None


def mask_hypotheses(prob, upper, deep):
    return [{'threshold':t,'lines':(fs:=coherent_lines(prob>=t,upper,deep)),
             'direction_deg':line_direction(fs)} for t in THRESHOLDS]


def threshold_direction(hypotheses):
    aa=[h['direction_deg'] for h in hypotheses if h['direction_deg'] is not None]
    if not aa:return None,0
    mode=max(aa,key=lambda a:sum(acute(a,b)<=8 for b in aa))
    accepted=[a for a in aa if acute(a,mode)<=8]
    return (float(np.median(accepted)) if len(accepted)>=3 else None),len(accepted)


def tensor_direction(image, upper, deep):
    """Estimate texture orientation inside the chosen compartment, without Tam masks."""
    h,w=image.shape; ratio=min(1.,768/max(h,w)); ww=max(16,round(w*ratio));hh=max(16,round(h*ratio))
    a=cv2.resize(image.astype('float32'),(ww,hh),interpolation=cv2.INTER_AREA)
    lo,hi=np.percentile(a,[1,99]);a=np.clip((a-lo)/max(float(hi-lo),1e-6),0,1).astype('float32')
    a=cv2.GaussianBlur(a,(0,0),1.2)
    gx=cv2.Sobel(a,cv2.CV_32F,1,0,ksize=3);gy=cv2.Sobel(a,cv2.CV_32F,0,1,ksize=3)
    xx=cv2.GaussianBlur(gx*gx,(0,0),4.);xy=cv2.GaussianBlur(gx*gy,(0,0),4.);yy=cv2.GaussianBlur(gy*gy,(0,0),4.)
    energy=xx+yy;coherence=np.sqrt((xx-yy)**2+4*xy**2)/(energy+1e-10)
    theta=.5*np.arctan2(2*xy,xx-yy)+np.pi/2
    # Correct actual rounded resize factors, so orientations stay in original coordinates.
    theta=np.arctan2(np.sin(theta)/(hh/h),np.cos(theta)/(ww/w))
    deg=(np.degrees(theta)+90)%180-90
    y,x=np.mgrid[:hh,:ww];x=x/(ww/w);y=y/(hh/h)
    left=max(upper[0],deep[0]);right=min(upper[2],deep[2]);span=right-left
    yu=y_at(upper,x);yd=y_at(deep,x);fraction=(y-yu)/np.maximum(yd-yu,1.)
    pa=np.abs(deg-angle(deep))%180;pa=np.minimum(pa,180-pa)
    valid=(x>left+.1*span)&(x<right-.1*span)&(fraction>.15)&(fraction<.85)&(coherence>.35)&(energy>1e-8)&(np.abs(deg)<75)&(pa>3)&(pa<65)
    weight=coherence**2*np.sqrt(energy)

    def estimate(selected):
        if selected.sum()<100:return None,0.
        values=deg[selected];weights=weight[selected]
        hist,bins=np.histogram(values,bins=np.arange(-75.5,76.,1.),weights=weights)
        # Fixed smoothing, no validation-fitted orientation bias.
        hist=cv2.GaussianBlur(hist.astype('float32')[None,:],(0,0),1.5).ravel()
        mode=float((bins[:-1]+.5)[int(np.argmax(hist))]);keep=np.abs(values-mode)<=5
        mass=float(weights[keep].sum()/max(float(weights.sum()),1e-10))
        if not keep.any():return None,mass
        v=np.radians(values[keep])*2
        result=.5*np.degrees(np.arctan2(np.sum(weights[keep]*np.sin(v)),np.sum(weights[keep]*np.cos(v))))
        return float(result),mass

    direction,mass=estimate(valid)
    bins=[]
    for l,r in zip(np.linspace(left,right,4)[:-1],np.linspace(left,right,4)[1:]):
        t,confidence=estimate(valid&(x>=l)&(x<r));bins.append({'angle':t,'peak_mass':confidence})
    agreeing=sum(b['angle'] is not None and direction is not None and acute(b['angle'],direction)<=8 for b in bins)
    return {'direction_deg':direction if mass>=.20 else None,'unfiltered_direction_deg':direction,
            'peak_mass':mass,'valid_pixels':int(valid.sum()),'spatial_bins':bins,'agreeing_spatial_bins':agreeing}


def measurement_at_direction(direction, upper, deep, width, centers=None):
    if direction is None:return None
    if centers is None:
        left=max(upper[0],deep[0]);right=min(upper[2],deep[2])
        centers=[(float(x),float((y_at(upper,x)+y_at(deep,x))/2)) for x in np.linspace(left,right,5)[1:-1]]
    fs=[]
    for cx,cy in centers:
        half=max(1.,width*.05);dy=math.tan(math.radians(direction))*half
        fs.append([cx-half,cy-dy,cx+half,cy+dy])
    result=measure(upper,deep,fs,width)
    if result['fl_px'] is None or result['pa_image_deg'] is None:return None
    return {'pa_deg':result['pa_image_deg'],'fl_px':result['fl_px'],
            'used_lines':fs,'accepted_lines':result['accepted_fascicles'],
            'extrapolated_outside_image':result['extrapolated_outside_image']}


def run_methods(feature, prior_values):
    """Return PA/FL candidates; keep the scored reference's MT exactly."""
    names=['threshold_consensus','image_tensor','guarded_tensor_hybrid']
    results={n:{'values':dict(prior_values),'changed_by_method':False,'reason':'no_usable_boundary_pair'} for n in names}
    if len(feature['aponeuroses'])!=2:return results
    upper,deep=feature['aponeuroses'];hs=feature['hypotheses'];tensor=feature['tensor'];width=feature['shape'][1]
    h15=next(h for h in hs if h['threshold']==.15);tam=h15['direction_deg'];centers=[((f[0]+f[2])/2,(f[1]+f[3])/2) for f in h15['lines']]
    consensus,agreement=threshold_direction(hs)
    choices={'threshold_consensus':(consensus,centers or None),
             'image_tensor':(tensor['direction_deg'],None),'guarded_tensor_hybrid':(None,centers or None)}
    if tam is not None and tensor['direction_deg'] is not None and tensor['peak_mass']>=.30 and tensor['agreeing_spatial_bins']>=2 and acute(tam,tensor['direction_deg'])<=6:
        choices['guarded_tensor_hybrid']=(.75*tam+.25*tensor['direction_deg'],centers or None)
    for name,(direction,cs) in choices.items():
        result=measurement_at_direction(direction,upper,deep,width,cs)
        if result is None:
            results[name]['reason']='no_accepted_orientation_or_intersections'
            continue
        v=dict(prior_values);v['pa_deg']=float(np.clip(result['pa_deg'],5,45));v['fl_mm']=max(v['mt_mm'],float(np.clip(result['fl_px']*feature['mm_per_pixel'],30,200)))
        results[name]={'values':v,'changed_by_method':True,'reason':'method_applied','direction_deg':direction,
                       'threshold_agreement':agreement,**result}
    return results
