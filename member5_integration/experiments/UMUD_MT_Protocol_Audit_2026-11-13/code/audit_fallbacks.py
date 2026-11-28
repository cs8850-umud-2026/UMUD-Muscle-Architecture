"""Trace every missing-MT case; never invent an unsupported inner boundary."""
from pathlib import Path
from audit_and_reproduce import P, rows, dump, geo, y_at, np, Image, json


def main():
    initial = {r['image_id']:r for r in rows(P/'original/initial_prediction_audit.csv')}
    cvlines = {r['filename']:r for r in map(json.loads,(P/'original/opencv_common_geometry.jsonl').read_text().splitlines())}
    scales = {r['image_id']:r['mm_per_pixel'] for r in json.loads((P/'original/calibration_final.json').read_text())}
    audits=[]
    for prefix,folder in [('consensus','local_aponeurosis_test_masks'),('ensemble','candidate_masks/ensemble'),('tta','candidate_masks/tta')]:
        geometry=json.loads((P/'reports'/f'{prefix}_geometry.json').read_text())
        for r in geometry:
            if r.get('mt_column_inner_px') is not None:
                continue
            n=r['image_id'];u,d=cvlines[n]['aponeuroses']
            left=max(u[0],d[0]);right=min(u[2],d[2]);xs=np.linspace(left,right,5)[1:-1]
            raw=float(np.mean([y_at(d,x)-y_at(u,x) for x in xs]))*scales[n]
            assert abs(raw-float(initial[n]['raw_mt_mm']))<1e-10
            assert float(np.clip(raw,10,50))==r['final']['mt_mm']
            mask=np.asarray(Image.open(P/'frozen_inputs'/folder/(Path(n).stem+'.png')))>0
            points=[geo.inner_samples(mask,line,side) for line,side in [(u,'upper'),(d,'lower')]]
            refined=[geo.refine(mask,line,side) for line,side in [(u,'upper'),(d,'lower')]]
            supported=[refined[0] is not u,refined[1] is not d]
            proposal=None
            if all(supported):
                gaps=[y_at(refined[1],x)-y_at(refined[0],x) for x in xs]
                if min(gaps)>0:
                    proposal=float(np.mean(gaps))*scales[n]
            audits.append({'variant':prefix,'image_id':n,'fallback_chain':'current -> A2 consensus -> A -> initial OpenCV',
                           'direction':'vertical column difference, three locations, mean',
                           'initial_raw_mt_mm':raw,'unchanged_final_mt_mm':r['final']['mt_mm'],
                           'bounds_mm':[10,50],'opencv_lines':cvlines[n]['aponeuroses'],
                           'upper_supported_inner_points':len(points[0]),'lower_supported_inner_points':len(points[1]),
                           'upper_inner_refit_supported':supported[0],'lower_inner_refit_supported':supported[1],
                           'supported_inner_border_candidate_raw_mm':proposal,
                           'decision':'No supported two-border replacement; retain original and flag uncertainty' if proposal is None else 'Supported candidate requires separate validation; not automatically applied'})
    dump(P/'reports/fallback_audit.json',audits)
    print(json.dumps(audits,indent=2))


if __name__=='__main__':
    main()
