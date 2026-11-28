"""Validate frozen inputs, output schema, trained checkpoint provenance and masks."""
from common import *
def main():
    expected={'baseline_0.73796/submission.csv':'d6ae63d1229cfa2c4f4eefb9aefc810a32e8d33263488185e691c10a306b9866','checkpoints/tam_fascicle_frozen.pt':'9a4945ab89fbd8c2575d96bb6ecd091d5b3cea6f5783c2759a55827c97df941f','checkpoints/aponeurosis_best.pt':'a069a2c2a4f15d74def9874a4d5ffe759334e28ce1dd721ab9c805e8abc60001','checkpoints/fascicle_best.pt':'1d02da9630ab3d1f92bce877c28719e475ad3813a8eb1dcdd15ea0ea662664eb','A_geometry/submission.csv':'afa692b599da7b06e820782d673855bd0c46a1bc708ab81658cf503ae4d7a315','B_resnet34/submission.csv':'63d48a9ebb9c990ac1cebdd46577c87415728e65287f096416cde7b032ce4a14','checkpoints/aponeurosis_resnet34_best.pt':'8bf8fa957e0a7d9602a4ef5bca98932db38842d1b76a4c41dd5d8ba8316cb043'}
    for path,h in expected.items():assert sha(P/path)==h,(path,sha(P/path),h)
    base=rows(P/'baseline_0.73796/submission.csv');names=[r['image_id'] for r in base];checks=[]
    assert len(names)==len(set(names))==309
    for v,d in [('A','A_geometry'),('B','B_resnet34')]:
        rs=rows(P/d/'submission.csv');assert list(rs[0])==['image_id','pa_deg','fl_mm','mt_mm'];assert [r['image_id'] for r in rs]==names
        for r in rs:
            assert all(np.isfinite(float(r[k])) and low<=float(r[k])<=high for k,(low,high) in {'pa_deg':(5,45),'fl_mm':(30,200),'mt_mm':(10,50)}.items())
            assert float(r['fl_mm'])>=float(r['mt_mm'])
        assert sha(P/d/'submission.csv')==sha(P/f'submissions/submission_{v}.csv')
        checks.append({'variant':v,'rows':len(rs),'same_ids_and_order':True,'schema_and_bounds_passed':True,'reproduced_sha256':sha(P/d/'submission.csv')})
    for n in names:
        stem=Path(n).stem;paths=[P/'frozen_inputs/tam_test_masks'/(n+'_mask.png'),P/'frozen_inputs/local_aponeurosis_test_masks'/(stem+'.png'),P/'frozen_inputs/local_fascicle_test_masks'/(stem+'.png'),P/'B_resnet34/test_masks'/(stem+'.png')];shapes=[]
        for path in paths:
            a=np.asarray(Image.open(path));assert set(np.unique(a)).issubset({0,255});shapes.append(a.shape)
        assert len(set(shapes))==1
    manifest=rows(P/'manifests/aponeurosis_selected.csv');tr=[r for r in manifest if r['split']=='train'];va=[r for r in manifest if r['split']=='validation'];assert len(tr)==245 and len(va)==71
    assert not ({r['pixel_hash'] for r in tr}&{r['pixel_hash'] for r in va});assert not ({r['candidate_group'] for r in tr}&{r['candidate_group'] for r in va})
    hist=rows(P/'B_resnet34/training_history.csv');assert len(hist)==40;best=max(hist,key=lambda r:float(r['val_dice']));assert int(best['epoch'])==26
    ck=torch.load(P/'checkpoints/aponeurosis_resnet34_best.pt',map_location='cpu',weights_only=True);assert ck['epoch']==26
    verification={'passed':True,'immutable_hashes_verified':expected,'submissions':checks,'test_masks_checked':309*4,'train_validation_split':{'train':245,'validation':71,'pixel_hash_overlap':0,'candidate_group_overlap':0,'subject_independence':'unknown'},'B_epochs_completed':40,'B_selected_epoch':26,'tam_weights_and_masks_unchanged':True,'new_kaggle_submissions_sent':False,'note':'File and implementation checks do not establish anatomical correctness or leaderboard improvement.'}
    if OLD.exists():
        assert sha(OLD/'submission.csv')==expected['baseline_0.73796/submission.csv']
        assert sha(OLD/'calibration_final.json')==sha(P/'baseline_0.73796/calibration_final.json')
        for n in names:assert sha(OLD/'tam_original/unet512_20261101_211947/test_fascicle_masks'/(n+'_mask.png'))==sha(P/'frozen_inputs/tam_test_masks'/(n+'_mask.png'))
        verification['original_folder_source_and_all_Tam_masks_match']=True
    dump(P/'reports/delivery_verification.json',verification);print(json.dumps(verification,indent=2),flush=True)
if __name__=='__main__':main()
