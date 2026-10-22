"""Build an inference-only manifest from an explicitly selected test image directory."""
import argparse,csv
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('image_dir');p.add_argument('--data-root',required=True);p.add_argument('--output',required=True);a=p.parse_args()
root=Path(a.data_root).resolve();images=sorted(x for x in Path(a.image_dir).rglob('*') if x.suffix.lower() in {'.tif','.tiff','.png','.jpg','.jpeg','.bmp'})
rows=[dict(dataset='Test',filename=x.name,image_path=x.resolve().relative_to(root).as_posix(),mask_path='',split='test',use_for_baseline='True') for x in images]
if not rows:raise SystemExit('No test images found')
if len({r['filename'] for r in rows})!=len(rows):raise SystemExit('Ambiguous duplicate test basenames; inspect before proceeding')
with Path(a.output).open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(f'Wrote {len(rows)} test rows; no labels and no submission generated.')
