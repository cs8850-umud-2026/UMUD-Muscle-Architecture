"""Re-run frozen masks with the exact original calculation/export function bodies.

Only original function definitions are loaded by AST: this avoids training/model
imports and all original scripts' main functions. Never writes to the old suite.
"""
from pathlib import Path
import ast
import csv
import hashlib
import json
import sys
import math
from collections import Counter

import cv2
import numpy as np
from PIL import Image

P = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P / 'source_snapshots'))
import geometry_suite as geo
from geometry_baseline import y_at, measure, angle, acute


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False))


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def writecsv(path, rs):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, list(dict.fromkeys(k for r in rs for k in r)))
        writer.writeheader()
        writer.writerows(rs)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_functions(filename, names, namespace):
    tree = ast.parse((P / 'source_snapshots' / filename).read_text())
    defs = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in defs} == set(names)
    exec(compile(ast.Module(body=defs, type_ignores=[]), filename, 'exec'), namespace)


ns = {'np': np, 'from_masks': geo.from_masks}
load_functions('sweep_geometry.py', ['values', 'bounded'], ns)
load_functions('run_test_suite.py', ['calculate', 'finalize'], ns)
calculate, finalize = ns['calculate'], ns['finalize']
original_refine = geo.refine
refine_calls = []


def tracked_refine(mask, line, side):
    """Observe unchanged inner-edge fitting, including its silent fallback."""
    pts = geo.inner_samples(mask, line, side)
    out = original_refine(mask, line, side)
    accepted = out is not line
    refine_calls.append({'side': side, 'inner_points': len(pts), 'accepted': accepted,
                         'reason': 'inner_edge_refit' if accepted else 'original_line_retained',
                         'input_line': list(line), 'output_line': list(out)})
    return out


def synthetic_checks():
    # An inclined pair separates column distance from perpendicular distance.
    width, height, m, gap = 512, 512, math.tan(math.radians(25)), 150.
    apo = np.zeros((height, width), bool)
    for x in range(20, 491):
        yu = int(round(50 + m*x)); yd = yu + int(gap)
        apo[yu-5:yu+1, x] = True
        apo[yd:yd+6, x] = True
    out = geo.from_masks(apo, np.zeros_like(apo), .1, {'aggregation': 'consensus'})
    assert abs(out['mt_column_inner_px'] - gap) < 2
    assert abs(out['mt_column_inner_px'] - out['mt_px']) > 10
    exported = ns['values'](out, .1)
    assert exported['mt_mm'] == out['mt_column_inner_px']*.1
    assert abs(exported['mt_mm'] - 15) < .2
    # Export must never silently substitute the legacy perpendicular field.
    missing = {'pa_image_deg': None, 'fl_px': None, 'mt_px': 900., 'mt_column_inner_px': None}
    assert ns['values'](missing, .1)['mt_mm'] is None
    final, _, flags = finalize(missing, .1, {'pa_deg': 10., 'fl_mm': 50., 'mt_mm': 15.})
    assert final['mt_mm'] == 15. and 'mt_mm_A_fallback' in flags
    # A deliberately sloping, nonparallel pair has exactly these three column gaps.
    u, d = [0., 100., 400., 180.], [0., 250., 400., 370.]
    xs = np.linspace(0, 400, 5)[1:-1]
    gaps = [y_at(d, x) - y_at(u, x) for x in xs]
    assert np.allclose(gaps, [160., 170., 180.])
    return {'passed': True, 'inclined_test_column_mt_px': out['mt_column_inner_px'],
            'inclined_test_unused_legacy_mt_px': out['mt_px'],
            'inclined_test_export_mt_mm': exported['mt_mm'],
            'nonparallel_three_gaps_px': gaps, 'legacy_field_not_used_on_failure': True}


def main():
    cv2.setNumThreads(2)
    checks = synthetic_checks()
    dump(P/'reports/synthetic_tests.json', checks)
    geo.refine = tracked_refine
    scales = {r['image_id']: r['mm_per_pixel'] for r in json.loads((P/'original/calibration_final.json').read_text())}
    variants = json.loads((P/'original/candidates.json').read_text())
    summary, audit = [], []
    for c, prefix in zip(variants, ['consensus', 'ensemble', 'tta']):
        # Deliberately follow the original fallback chain, using freshly reproduced consensus.
        basepath = P/'original/reference_A.csv' if prefix == 'consensus' else P/'submissions/reproduced_submission_01_A2_consensus.csv'
        base = rows(basepath)
        maskdir = P/'frozen_inputs/local_aponeurosis_test_masks' if prefix == 'consensus' else P/'frozen_inputs/candidate_masks'/('ensemble' if prefix == 'ensemble' else 'tta')
        previous = {r['image_id']:r for r in rows(P/'original'/c['file'])}
        results, details, comparison = [], [], []
        for i,b in enumerate(base):
            n=b['image_id']; stem=Path(n).stem
            apo=np.asarray(Image.open(maskdir/(stem+'.png')))>0
            tam=np.asarray(Image.open(P/'frozen_inputs/tam_test_masks'/(n+'_mask.png')))>0
            local=np.asarray(Image.open(P/'frozen_inputs/local_fascicle_test_masks'/(stem+'.png')))>0
            assert apo.shape == tam.shape == local.shape
            refine_calls.clear()
            r=calculate(apo,tam,local,scales[n],c['geometry'],None)
            v,raw,flags=finalize(r,scales[n],b)
            result={'image_id':n,**v};results.append(result)
            sample_x=[];sample_gaps=[]
            if r.get('mt_column_inner_px') is not None:
                u,d=r['aponeuroses'];left=max(u[0],d[0]);right=min(u[2],d[2])
                sample_x=np.linspace(left,right,5)[1:-1].tolist()
                sample_gaps=[y_at(d,x)-y_at(u,x) for x in sample_x]
                assert np.allclose(sample_gaps,r['mt_column_samples_px'],atol=1e-10,rtol=0)
                assert math.isclose(np.mean(sample_gaps),r['mt_column_inner_px'],abs_tol=1e-10)
                assert math.isclose(raw['mt_mm'],np.mean(sample_gaps)*scales[n],abs_tol=1e-10)
                assert len(refine_calls)>=2
            calls=list(refine_calls[-2:]) if r.get('mt_column_inner_px') is not None else []
            detail={'image_id':n,**r,'mt_refinement_audit':calls,'mm_per_pixel':scales[n],
                    'column_sample_x':sample_x,'final':v,'flags':flags}
            details.append(detail)
            a={'variant':prefix,'image_id':n,'source':r['fascicle_source'],
               'mt_column_inner_px':r.get('mt_column_inner_px'),'unused_legacy_mt_px':r.get('mt_px'),
               'mm_per_pixel':scales[n],'raw_mt_mm':raw['mt_mm'],'final_mt_mm':v['mt_mm'],
               'selected_upper_refit':calls[0]['accepted'] if calls else None,
               'selected_lower_refit':calls[1]['accepted'] if calls else None,
               'upper_inner_points':calls[0]['inner_points'] if calls else None,
               'lower_inner_points':calls[1]['inner_points'] if calls else None,
               'flags':';'.join(flags)}
            for j in range(3):
                a[f'sample_{j+1}_x']=sample_x[j] if sample_x else None
                a[f'sample_{j+1}_gap_px']=sample_gaps[j] if sample_gaps else None
            audit.append(a)
            comparison.append({'image_id':n,**{k+'_delta':v[k]-float(previous[n][k]) for k in v}})
            if (i+1)%75 == 0: print(prefix,i+1,flush=True)
        assert len(results)==309 and len({r['image_id'] for r in results})==309
        assert set(previous)=={r['image_id'] for r in results}
        assert all(math.isfinite(r[k]) and lo<=r[k]<=hi for r in results for k,(lo,hi) in {'pa_deg':(5,45),'fl_mm':(30,200),'mt_mm':(10,50)}.items())
        out=P/'submissions'/('reproduced_'+c['file']);writecsv(out,results)
        original=P/'original'/c['file']
        assert sha(original)==c['sha256'], 'Original CSV changed before audit'
        assert sha(out)==sha(original), (prefix,'reproduction differs')
        writecsv(P/'reports'/f'{prefix}_difference.csv',comparison)
        dump(P/'reports'/f'{prefix}_geometry.json',details)
        selected=[a for a in audit if a['variant']==prefix]
        summary.append({'variant':prefix,'rows':len(results),'byte_identical':True,'sha256':sha(out),
                        'column_measurements':sum(a['raw_mt_mm'] is not None for a in selected),
                        'mt_fallbacks':[a['image_id'] for a in selected if a['raw_mt_mm'] is None],
                        'mt_bounded':[a['image_id'] for a in selected if 'mt_mm_bounded' in a['flags']],
                        'refit_not_accepted':[a['image_id'] for a in selected if a['raw_mt_mm'] is not None and not(a['selected_upper_refit'] and a['selected_lower_refit'])],
                        'max_abs_change':{k:max(abs(r[k+'_delta']) for r in comparison) for k in ['pa_deg','fl_mm','mt_mm']}})
    writecsv(P/'reports/mt_per_image_audit.csv',audit)
    dump(P/'reports/reproduction_summary.json',summary)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    main()
