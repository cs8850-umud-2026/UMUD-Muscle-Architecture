"""Verify this curated archive; no raw data or model dependencies required."""
from pathlib import Path
import ast
import csv
import hashlib
import json
import math

P = Path(__file__).resolve().parent

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    manifest = json.loads((P / 'snapshot_sha256.json').read_text())
    for path, expected in manifest.items():
        assert sha(P / path) == expected, f'Hash mismatch: {path}'
    sources = sorted((P / 'experiments').rglob('*.py'))
    for source in sources:
        ast.parse(source.read_text(), filename=str(source.relative_to(P)))
    with (P / 'public_scores.csv').open() as f:
        scores = list(csv.DictReader(f))
    ids = None
    for row in scores:
        path = P / 'submissions' / row['file']
        assert sha(path) == row['sha256'], f'Submission hash mismatch: {path.name}'
        with path.open() as f:
            reader = csv.DictReader(f)
            assert reader.fieldnames == ['image_id', 'pa_deg', 'fl_mm', 'mt_mm']
            records = list(reader)
        current = [r['image_id'] for r in records]
        assert len(current) == len(set(current)) == 309
        if ids is None:
            ids = current
        assert current == ids, f'ID/order mismatch: {path.name}'
        for record in records:
            for key in ['pa_deg', 'fl_mm', 'mt_mm']:
                assert math.isfinite(float(record[key]))
    print(json.dumps({'snapshot_files_verified': len(manifest), 'python_files_parsed': len(sources),
                      'scored_csvs_verified': len(scores), 'unique_images_per_csv': 309,
                      'scope': 'Artifact integrity and format, not accuracy verification.'}, indent=2))

if __name__ == '__main__':
    main()
