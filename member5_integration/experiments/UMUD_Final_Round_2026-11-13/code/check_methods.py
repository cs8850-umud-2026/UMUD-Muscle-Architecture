"""Analytic orientation tests; not evidence of clinical or leaderboard accuracy."""
import json,math
from pathlib import Path
import numpy as np
from orientation_methods import tensor_direction,measurement_at_direction,threshold_direction,run_methods

def main():
    outputs=[]
    for degrees in [-23.,18.]:
        h,w=600,1000;y,x=np.mgrid[:h,:w]
        image=(127+100*np.cos((y-math.tan(math.radians(degrees))*x)*2*np.pi/18)).astype('float32')
        u,d=[50.,150.,950.,150.],[50.,450.,950.,450.]
        result=tensor_direction(image,u,d)
        assert result['direction_deg'] is not None,result
        assert abs(result['direction_deg']-degrees)<1.0,(degrees,result)
        outputs.append({'true_direction_deg':degrees,**result})
    empty=tensor_direction(np.zeros((300,600),np.float32),[0,80,599,80],[0,220,599,220])
    assert empty['direction_deg'] is None
    u,d=[0.,100.,600.,160.],[0.,260.,600.,320.]
    measured=measurement_at_direction(20.,u,d,600)
    expected_fl=160/(math.sin(math.radians(20))-.1*math.cos(math.radians(20)))
    assert abs(measured['fl_px']-expected_fl)<1e-7
    assert abs(measured['pa_deg']-(20-math.degrees(math.atan(.1))))<1e-8
    consensus,n=threshold_direction([{'direction_deg':d} for d in [-20.,-19.,-21.,35.]])
    assert consensus==-20. and n==3
    consensus,n=threshold_direction([{'direction_deg':d} for d in [-20.,20.,None,None]])
    assert consensus is None
    prior={'pa_deg':15.,'fl_mm':80.,'mt_mm':20.}
    missing=run_methods({'aponeuroses':[]},prior)
    assert all(r['values']==prior and not r['changed_by_method'] for r in missing.values())
    out={'passed':True,'synthetic_tensor_orientations':outputs,'blank_image_rejected':True,
         'parallel_sloped_aponeuroses_expected_fl_px':expected_fl,'measured_fl_px':measured['fl_px'],
         'threshold_outlier_rejected':True,'missing_geometry_keeps_frozen_values':True}
    (Path(__file__).resolve().parents[1]/'reports/synthetic_checks.json').write_text(json.dumps(out,indent=2))
    print('Synthetic checks passed',flush=True)

if __name__=='__main__':main()
