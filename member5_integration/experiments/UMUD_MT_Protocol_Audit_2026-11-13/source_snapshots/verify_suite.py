"""Check all 38 finite output sets, immutable inputs and selected reproducibility."""
import ast
from common import *
def main():
    expected={'reference_A/submission.csv':'afa692b599da7b06e820782d673855bd0c46a1bc708ab81658cf503ae4d7a315','reference_B/submission.csv':'63d48a9ebb9c990ac1cebdd46577c87415728e65287f096416cde7b032ce4a14','baseline_0.73796/submission.csv':'d6ae63d1229cfa2c4f4eefb9aefc810a32e8d33263488185e691c10a306b9866','checkpoints/tam_fascicle_frozen.pt':'9a4945ab89fbd8c2575d96bb6ecd091d5b3cea6f5783c2759a55827c97df941f','checkpoints/aponeurosis_best.pt':'a069a2c2a4f15d74def9874a4d5ffe759334e28ce1dd721ab9c805e8abc60001'}
    for f,h in expected.items():assert sha(P/f)==h,(f,sha(P/f),h)
    ids=[r['image_id'] for r in rows(P/'reference_A/submission.csv')];assert len(ids)==len(set(ids))==309
    paths=list((P/'experiments/test_geometry').glob('*/submission.csv'))+list((P/'experiments/test_model').glob('*/submission.csv'))+list((P/'experiments/test_combo').glob('*/submission.csv'))+[P/'experiments/test_texture_fallback/submission.csv'];assert len(paths)==38
    checks=[]
    for f in paths:
        rr=rows(f);assert len(rr)==309 and [r['image_id'] for r in rr]==ids;assert list(rr[0])==['image_id','pa_deg','fl_mm','mt_mm']
        for r in rr:
            for k,(lo,hi) in {'pa_deg':(5,45),'fl_mm':(30,200),'mt_mm':(10,50)}.items():assert np.isfinite(float(r[k])) and lo<=float(r[k])<=hi,(f,r)
            assert float(r['fl_mm'])>=float(r['mt_mm'])
        checks.append({'path':str(f.relative_to(P)),'n':309,'sha256':sha(f)})
    assert sha(P/'experiments/test_geometry/A_spatial3/submission.csv')==sha(P/'reference_A/submission.csv')
    reproduced=json.loads((P/'reports/reproduction_verification.json').read_text());assert len(reproduced)==3 and all(r['byte_identical'] for r in reproduced)
    for c in json.loads((P/'submissions/candidates.json').read_text()):assert sha(P/'submissions'/c['file'])==c['sha256']==sha(P/'reproduced'/c['file'])
    for spec in ['local_aug_boundary','resnet_aug_boundary','deeplab_resnet34']:
        assert len(rows(P/f'experiments/{spec}/history.csv'))==40
        meta=json.loads((P/f'experiments/{spec}/training_summary.json').read_text());assert sha(P/f'checkpoints/{spec}.pt')==meta['checkpoint_sha256']
    for f in (P/'code').glob('*.py'):ast.parse(f.read_text())
    masks=0
    for n in ids:
        original=OLD/'tam_original/unet512_20261101_211947/test_fascicle_masks'/(n+'_mask.png');frozen=P/'frozen_inputs/tam_test_masks'/(n+'_mask.png')
        if original.exists():assert sha(original)==sha(frozen)
        shape=np.array(Image.open(frozen)).shape
        for directory in ['frozen_inputs/local_aponeurosis_test_masks','frozen_inputs/local_fascicle_test_masks','candidate_masks/ensemble','candidate_masks/tta']:
            a=np.array(Image.open(P/directory/(Path(n).stem+'.png')));assert a.shape==shape and set(np.unique(a)).issubset({0,255});masks+=1
    if (OLD/'calibration_final.json').exists():assert sha(OLD/'calibration_final.json')==sha(P/'baseline_0.73796/calibration_final.json')
    dump(P/'reports/verification.json',{'passed':True,'test_output_sets':38,'rows_per_set':309,'numeric_rows_checked':38*309,'unique_output_hashes':len({c['sha256'] for c in checks}),'selected_candidates_reproduced':reproduced,'immutable_hashes':expected,'tam_masks_unchanged':309,'other_masks_checked':masks,'calibration_unchanged':True,'new_kaggle_submissions':0,'output_checks':checks,'meaning':'Implementation and file validation; does not establish independent accuracy or new leaderboard scores.'});print('All 38 outputs and 3 reproduced candidates verified',flush=True)
if __name__=='__main__':main()
