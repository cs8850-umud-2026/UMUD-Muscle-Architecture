"""Known-answer tests for the new image-only steps, independent of Kaggle scores."""
import json
from pathlib import Path
import cv2
import numpy as np
import pytest
from umud_cv.pipeline import Line,predict
from umud_cv.enhanced import find_viewport,trace_boundary,detect_fascicle_ridges


def config():
    return json.loads((Path(__file__).resolve().parents[1]/'configs/v2_initial.json').read_text())


def test_viewport_rejects_constant_gray_side_panel_and_isolated_text():
    rng=np.random.default_rng(42)
    image=np.zeros((480,640),np.uint8);image[:,520:]=65
    image[70:420,100:490]=np.clip(rng.normal(85,28,(350,390)),0,255).astype(np.uint8)
    cv2.putText(image,'TEST',(10,30),cv2.FONT_HERSHEY_SIMPLEX,.6,255,1)
    box,source=find_viewport(image,(0,0,640,480))
    assert source=='texture_component'
    assert abs(box[0]-100)<15 and abs(box[2]-490)<15
    assert abs(box[1]-70)<15 and abs(box[3]-420)<15


def test_curve_tracker_follows_known_bending_ridge():
    h,w=160,360;xs=np.arange(w);truth=65+8*np.sin(2*np.pi*xs/w)
    yy=np.arange(h)[:,None]
    response=(50*np.exp(-(yy-truth)**2/4)).astype(np.float32)
    path=trace_boundary(Line(0,65,w-1,65),response,.08)
    error=np.abs(path[:,1]-(65+8*np.sin(2*np.pi*path[:,0]/w)))
    assert error.mean()<1.5
    assert np.diff(path[:,0]).min()>0


def test_ridge_detector_has_no_candidates_on_flat_image():
    image=np.full((160,240),90,np.uint8);belt=np.ones_like(image,dtype=bool)
    lines,centers,_=detect_fascicle_ridges(image,belt,Line(0,130,239,130),config())
    assert not lines and not centers.any()


def test_v2_restores_original_coords_and_exports_non_crossing_curves():
    cfg=config();cfg.update(auto_roi=False,roi=[.1,.1,.9,.9],max_dimension=300)
    image=np.zeros((800,1200),np.uint8)
    cv2.line(image,(140,220),(1060,220),230,10)
    cv2.line(image,(140,600),(1060,600),230,10)
    for start in range(-300,1000,160):cv2.line(image,(start,230),(start+650,590),170,3)
    prediction,masks=predict(image,cfg)
    assert prediction['schema_version']==2
    assert len(prediction['aponeuroses'])==2
    assert masks['aponeurosis'].shape==image.shape
    assert prediction['roi_original_xyxy']==[120,80,1080,720]
    paths=prediction['aponeurosis_polylines']
    assert len(paths)==2
    assert np.all(np.asarray(paths[1])[:,1]>np.asarray(paths[0])[:,1])
    assert paths[0][0][0]==pytest.approx(120)
    assert np.median(np.asarray(paths[0])[:,1])==pytest.approx(220,abs=20)
    assert np.median(np.asarray(paths[1])[:,1])==pytest.approx(600,abs=20)
