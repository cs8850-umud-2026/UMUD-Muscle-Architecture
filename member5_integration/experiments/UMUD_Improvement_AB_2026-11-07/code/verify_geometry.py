"""Meaningful geometry checks with known synthetic anatomy, not accuracy claims."""
import math
from common import *
from geometry_improved import from_masks
def main():
    apo=np.zeros((384,512),bool);apo[80:86,20:492]=1;apo[220:226,20:492]=1
    fasc=np.zeros(apo.shape,np.uint8)
    m=math.tan(math.radians(18))
    for offset in [20,75,130]:
        for x in range(25,488):
            y=int(round(m*x+offset))
            if 90<y<215:fasc[max(0,y-1):y+2,x]=1
    r=from_masks(apo,fasc,.1)
    assert abs(r['mt_column_inner_px']-135)<4,r
    assert abs(r['pa_image_deg']-18)<3,r
    expected=135/math.sin(math.radians(18));assert abs(r['fl_px']-expected)/expected<.12,r
    # A long, spurious superficial band should not displace a pair supported
    # by fascicles. This detects the original length-only ranking weakness.
    apo[20:26,:]=1;r2=from_masks(apo,fasc,.1)
    assert abs(r2['mt_column_inner_px']-135)<4,r2
    empty=from_masks(np.zeros_like(apo),fasc,.1)
    assert empty['pa_image_deg'] is None and empty['mt_column_inner_px'] is None
    dump(P/'reports/synthetic_geometry_checks.json',{'passed':True,'known_pa_deg':18,'predicted_pa_deg':r['pa_image_deg'],'known_mt_px':135,'predicted_mt_px':r['mt_column_inner_px'],'known_fl_px':expected,'predicted_fl_px':r['fl_px'],'decoy_band_pair_test_passed':True,'empty_mask_test_passed':True,'meaning':'Implementation checks only, not real-data anatomical validation'})
    print('Synthetic geometry checks passed',flush=True)
if __name__=='__main__':main()
