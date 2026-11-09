"""Reproduce the frozen Member 2 baseline on train, validation and test."""
import argparse
from datetime import datetime
from pathlib import Path
import os
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',help='New output folder; defaults to a timestamped results directory')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--limit',type=int,default=0,help='Optional smoke-test limit per split; zero runs all records')
    args=parser.parse_args()
    os.chdir(ROOT)
    output=Path(args.output or ('results/run_'+datetime.now().strftime('%Y%m%d_%H%M%S')))
    if output.exists():raise SystemExit('Choose a new output directory')
    if not (ROOT/'data/raw/test_images_v2/test_set_v2').is_dir():
        raise SystemExit('Official data missing. See README_中文.md: 数据准备.')
    output.mkdir(parents=True)
    env={**os.environ,'OPENCV_LOG_LEVEL':'ERROR'}
    for split in ['train','validation','test']:
        manifest='manifests/test.csv' if split=='test' else 'manifests/member1/baseline_segmentation_manifest_v2.csv'
        cmd=[sys.executable,'scripts/run_parallel.py','--data-root','data/raw','--manifest',manifest,
             '--split',split,'--config','configs/selected.json','--reviews','manifests/alignment_verified.csv',
             '--workers',str(args.workers),'--limit',str(args.limit),'--overlays','40','--save-masks',
             '--output',str(output/split)]
        print(f'Running {split}...',flush=True)
        subprocess.run(cmd,env=env,check=True)
    print(f'Completed: {output.resolve()}')
    if sys.platform=='darwin':subprocess.run(['open',str(output/'validation/report.html')],check=False)

if __name__=='__main__':main()
