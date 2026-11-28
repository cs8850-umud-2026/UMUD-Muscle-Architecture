"""Known geometry and pathological input tests for the new consensus estimator."""
import math
from common import *
from geometry_suite import from_masks
def main():
    apo=np.zeros((384,512),bool);apo[80:86,20:492]=1;apo[220:226,20:492]=1;fasc=np.zeros(apo.shape,np.uint8);m=math.tan(math.radians(18))
    for offset in [20,75,130]:
        for x in range(25,488):
            y=int(round(m*x+offset))
            if 90<y<215:fasc[y-1:y+2,x]=1
    outputs=[]
    for cfg in [{},{'aggregation':'consensus'},{'aggregation':'weighted_mean'},{'curve':True}]:
        r=from_masks(apo,fasc,.1,cfg);assert abs(r['mt_column_inner_px']-135)<4;assert abs(r['pa_image_deg']-18)<3;assert abs(r['fl_px']-135/math.sin(math.radians(18)))/r['fl_px']<.12;outputs.append({'config':cfg,'pa':r['pa_image_deg'],'fl':r['fl_px'],'mt':r['mt_column_inner_px']})
    empty=from_masks(np.zeros_like(apo),fasc,.1,{'aggregation':'consensus'});assert empty['pa_image_deg'] is None
    nofasc=from_masks(apo,np.zeros_like(apo),.1,{'aggregation':'consensus'});assert nofasc['pa_image_deg'] is None and abs(nofasc['mt_column_inner_px']-135)<4
    assert sha(P/'experiments/test_geometry/A_spatial3/submission.csv')==sha(P/'reference_A/submission.csv')
    dump(P/'reports/geometry_implementation_checks.json',{'passed':True,'synthetic_outputs':outputs,'empty_mask_handled':True,'no_fascicle_thickness_retained':True,'frozen_A_reproduced_byte_identically':True,'meaning':'Implementation verification, not clinical validation'})
    print('Geometry checks passed',flush=True)
if __name__=='__main__':main()
