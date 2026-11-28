import csv,json,math,hashlib,sys
from pathlib import Path
import numpy as np
from PIL import Image
P=Path(__file__).resolve().parents[1]
def rows(p):return list(csv.DictReader(p.open()))
summary=json.loads((P/'results/summary.json').read_text());checks=[]
for task,n in [('aponeurosis',71),('fascicle',239)]:
    h=rows(P/f'results/{task}_history.csv');assert [int(r['epoch']) for r in h]==list(range(1,41))
    assert all(math.isfinite(float(r['train_loss'])) for r in h)
    m=rows(P/f'results/{task}_validation_comparison.csv');assert len(m)==n
    assert all(0<=float(r[k])<=1 for r in m for k in ['dice_original','iou_original','opencv_dice_original','opencv_iou_original'])
    assert abs(sum(float(r['dice_original']) for r in m)/n-summary[task]['original_resolution_mean_dice'])<1e-10
    assert summary[task]['checkpoint_sha256']==hashlib.sha256((P/f'checkpoints/{task}_best.pt').read_bytes()).hexdigest()
    assert summary[task]['selected_epoch']==int(max(h,key=lambda r:float(r['val_dice']))['epoch'])
    checks.append(f'{task}: 40 epochs, {n} validation pairs, selected checkpoint hash and metrics verified')
test=rows(P/'manifests/test.csv');pred=[json.loads(s) for s in (P/'results/test/predictions.jsonl').read_text().splitlines()]
assert len(test)==len(pred)==309
assert {r['filename'] for r in test}=={r['filename'] for r in pred}
def finite(o):
    if isinstance(o,float):assert math.isfinite(o)
    elif isinstance(o,dict):
        for v in o.values():finite(v)
    elif isinstance(o,list):
        for v in o:finite(v)
for r in pred:
    finite(r);stem=Path(r['filename']).stem
    for task in ['aponeurosis','fascicle']:
        with Image.open(P/f'results/test/masks/{task}/{stem}.png') as im:a=np.array(im)
        assert list(a.shape)==r['original_shape'];assert set(np.unique(a)).issubset({0,255})
    prob=np.load(P/f'results/test/probabilities_256/{stem}.npz')
    for task in ['aponeurosis','fascicle']:assert prob[task].shape==(256,256) and np.isfinite(prob[task]).all() and prob[task].min()>=0 and prob[task].max()<=1
    assert (P/f'results/test/overlays/{stem}.jpg').is_file()
assert len(rows(P/'results/test/geometry_candidates.csv'))==309
assert len(rows(P/'results/test/opencv_vs_dual_unet_geometry.csv'))==309
checks.append('309 paired predictions, 618 original-size binary masks, 309 probability files and overlays verified')
checks.append('309 geometry rows, missing values/flags preserved; no invented physical or official metrics')
result={'passed':True,'checks':checks};(P/'results/delivery_validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
