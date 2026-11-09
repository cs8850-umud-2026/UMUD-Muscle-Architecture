import json
from pathlib import Path
import numpy as np
import pytest
from umud_cv.pipeline import Line,geometry,predict
from umud_cv.data import aligned_target,check_manifest,metrics,Resolver


def test_geometry_known_triangle_and_anisotropic_spacing():
    upper=Line(0,10,100,10);lower=Line(0,30,100,30);f=Line(0,10,20,30)
    g=geometry(upper,lower,[f],100)
    assert g['pa_image_deg']==pytest.approx(45)
    assert g['mt_px']==pytest.approx(20)
    assert g['fl_px']==pytest.approx(np.sqrt(800))
    g=geometry(upper,lower,[f],100,(2,1))
    assert g['pa_deg']==pytest.approx(np.degrees(np.arctan(.5)))
    assert g['fl_mm']==pytest.approx(np.sqrt(2000))
    assert g['mt_mm']==pytest.approx(20)


def test_unknown_alignment_does_not_get_resized_or_scored():
    mask=np.array([[0,255],[0,0]],np.uint8)
    with pytest.raises(ValueError,match='unverified'):aligned_target(mask,(4,4),{})
    review=dict(verified='True',evidence='explicit reviewed example',foreground_value='255',alignment_mode='identity')
    with pytest.raises(ValueError,match='shape'):aligned_target(mask,(4,4),review)
    review['alignment_mode']='resize'
    assert aligned_target(mask,(4,4),review).sum()==4
    review['foreground_value']='0'
    assert aligned_target(mask,(4,4),review).sum()==12


def test_metrics_failures_are_not_dropped():
    target=np.zeros((20,20),bool);target[10,:]=True
    assert metrics(target,target)['dice']==1
    assert metrics(np.zeros_like(target),target)['dice']==0
    shifted=np.roll(target,2,axis=0)
    assert metrics(shifted,target,tolerance=3)['dice']==0
    assert metrics(shifted,target,tolerance=3)['tolerant_recall']==1


def test_reject_duplicate_and_cross_task_leakage():
    row=dict(dataset='Aponeurosis',filename='a',image_path='a',mask_path='b',split='train',pixel_hash='same')
    with pytest.raises(ValueError,match='Duplicate'):check_manifest([row,row])
    other={**row,'dataset':'Fascicle','split':'validation'}
    with pytest.raises(ValueError,match='leakage'):check_manifest([row,other])


def test_blank_image_returns_failure_not_fake_anatomy():
    cfg=json.loads((Path(__file__).resolve().parents[1]/'configs/baseline.json').read_text())
    result,images=predict(np.zeros((200,300),np.uint8),cfg)
    assert result['status']=='no_aponeurosis_pair'
    assert result['fl_px'] is None
    assert not images['aponeurosis'].any()


def test_resolver_refuses_basename_guessing(tmp_path):
    (tmp_path/'image_0000.tif').touch()
    with pytest.raises(FileNotFoundError):Resolver(tmp_path).get('apo/folder/image_0000.tif')
    with pytest.raises(ValueError):Resolver(tmp_path).get('../other.tif')


def test_coordinate_restoration_on_cropped_resized_image():
    import cv2
    cfg=json.loads((Path(__file__).resolve().parents[1]/'configs/baseline.json').read_text())
    cfg.update(auto_roi=False,roi=[.1,.1,.9,.9],max_dimension=300)
    gray=np.zeros((800,1200),np.uint8)
    cv2.line(gray,(140,220),(1060,220),230,10)
    cv2.line(gray,(140,600),(1060,600),230,10)
    for start in range(-300,1000,160):cv2.line(gray,(start,230),(start+650,590),170,5)
    result,masks=predict(gray,cfg)
    assert len(result['aponeuroses'])==2
    ys=[(l[1]+l[3])/2 for l in result['aponeuroses']]
    assert ys[0]==pytest.approx(220,abs=20)
    assert ys[1]==pytest.approx(600,abs=20)
    assert masks['aponeurosis'].shape==gray.shape
    assert result['working_shape'][1]==300
    assert result['aponeuroses'][0][0]==pytest.approx(120)


def test_affine_alignment_uses_mask_to_image_direction():
    mask=np.zeros((10,10),np.uint8);mask[2,3]=255
    r=dict(verified='True',evidence='known synthetic transform',foreground_value='255',alignment_mode='affine',mask_to_image_affine='[[1,0,4],[0,1,5]]')
    target=aligned_target(mask,(20,20),r)
    assert target[7,7]
    assert target.sum()==1


def test_palette_mask_uses_stored_ids_not_display_colors(tmp_path):
    from PIL import Image
    from umud_cv.data import load_mask
    ids=np.full((10,20),255,np.uint8);ids[4,:]=0
    im=Image.fromarray(ids).convert('P')
    palette=[]
    for i in range(256):palette.extend([255-i]*3)
    im.putpalette(palette);path=tmp_path/'palette.tif';im.save(path)
    mask=load_mask(path)
    assert np.array_equal(mask,ids)
    target=aligned_target(mask,ids.shape,dict(verified='True',evidence='known palette fixture',foreground_value='0',alignment_mode='identity'))
    assert target.sum()==20
    assert target[4,:].all()
