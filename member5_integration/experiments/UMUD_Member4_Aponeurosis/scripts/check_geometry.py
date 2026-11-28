import sys,math
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P/'src'))
from geometry import measure,from_masks
u=[0.,20.,200.,20.];d=[0.,80.,200.,80.];f=[20.,20.,140.,80.]
r=measure(u,d,[f],200)
assert abs(r['mt_px']-60)<1e-8
assert abs(r['fl_px']-math.sqrt(120**2+60**2))<1e-8
assert abs(r['pa_image_deg']-math.degrees(math.atan(.5)))<1e-8
assert measure(u,d,[[0,40,200,40]],200)['fl_px'] is None
assert from_masks(np.zeros((100,200),dtype=bool))['status']=='missing_aponeurosis_pair'
assert measure(u,d,[[0,40,200,40.1]],200)['rejected_extrapolations']==1
import cv2
am=np.zeros((120,240),dtype='uint8');fm=am.copy()
cv2.line(am,(10,20),(230,20),1,3);cv2.line(am,(10,80),(230,80),1,3)
cv2.line(fm,(30,20),(150,80),1,2)
r=from_masks(am,fm)
assert r['status']=='candidate_geometry_requires_review',r
assert abs(r['mt_px']-60)<6,r
assert abs(r['pa_image_deg']-26.565)<5,r
print('PASS: known angle/length/thickness, parallel lines, empty mask, excessive extrapolation')
