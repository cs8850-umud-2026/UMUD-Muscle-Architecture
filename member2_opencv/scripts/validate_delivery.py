"""Check delivery integrity, output coverage and preserved-source consistency."""
import argparse,csv,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from umud_cv.data import check_manifest,digest,read_csv
ROOT=Path(__file__).resolve().parents[1]

def main():
    import os
    os.chdir(ROOT)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-prefix',default='results/final_')
    args=parser.parse_args()
    checks=[]
    frozen=json.loads(Path('configs/V2_FROZEN.json').read_text())
    assert digest('configs/selected.json')==frozen['config_sha256']
    for name,sha in frozen['source_sha256'].items():assert digest(Path('umud_cv')/name)==sha
    manifest=read_csv('manifests/member1/baseline_segmentation_manifest_v2.csv');check_manifest(manifest)
    for split,n in [('train',3083),('validation',721),('test',309)]:
        root=Path(args.results_prefix+split)
        summary=json.loads((root/'summary.json').read_text())
        records=[json.loads(s) for s in (root/'predictions.jsonl').read_text().splitlines()]
        metrics=read_csv(root/'metrics.csv');samples=read_csv(root/'samples_used.csv')
        assert len(records)==len(metrics)==len(samples)==n
        assert summary['images_requested']==n and summary['status_counts'].get('error',0)==0
        assert summary['evaluation_status_counts'].get('evaluated_verified_alignment',0)=={'train':24,'validation':48,'test':0}[split]
        assert len({r['sample_id'] for r in records})==n
        assert digest(root/'config_used.json')==digest('configs/selected.json')
        for task in ['aponeurosis','fascicle']:
            assert len(list((root/'masks'/task).glob('*.png')))==n
        for r in records:
            assert r['original_shape'][0]>0 and r['original_shape'][1]>0
            assert r['coordinate_system']=='original_image_pixels_xy_top_left'
            assert len(r['aponeuroses']) in (0,2)
            assert r['schema_version']==2
            left,top,right,bottom=r['roi_original_xyxy']
            h,w=r['original_shape']
            assert 0<=left<right<=w and 0<=top<bottom<=h
            for path in r.get('aponeurosis_polylines',[]):
                assert all(0<=x<w and 0<=y<h for x,y in path)
        for p in (root/'workers').glob('run_*/provenance.json'):
            provenance=json.loads(p.read_text())
            for name,value in provenance['source_sha256'].items():
                assert digest(Path('umud_cv')/name)==value,f'Changed source: {name}'
        checks.append(dict(split=split,records=n,masks_per_task=n,source_hashes_match=True))
    with open('data/raw/sample_submission.csv',encoding='utf-8-sig',newline='') as f:
        sample=list(csv.DictReader(f,delimiter=';'))
    test=read_csv('manifests/test.csv')
    assert {r['image_id'] for r in sample}.issubset({r['filename'] for r in test})
    assert {r['filename'] for r in test}=={p.name for p in Path('data/raw/test_images_v2/test_set_v2').rglob('*') if p.is_file() and p.suffix.lower() in {'.tif','.tiff','.png','.jpg','.jpeg','.bmp'}}
    assert len(test)==309
    selected=json.loads(Path('configs/selected.json').read_text())
    assert selected['_selection']['split']=='train'
    assert selected['_selection']['review_file_sha256']==digest('manifests/train_alignment_reviewed.csv')
    output=dict(passed=True,checks=checks,test_ids_match_official_test_directory=True,sample_submission_rows=len(sample),sample_ids_are_subset=True,total_records=4113,total_masks=8226,
                note='Integrity checks do not establish anatomical accuracy.')
    Path('results/delivery_validation.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output,indent=2))

if __name__=='__main__':main()
