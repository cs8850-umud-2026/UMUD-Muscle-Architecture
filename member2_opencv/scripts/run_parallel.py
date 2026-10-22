"""Run the same fixed baseline on independent CPU processes and combine their results."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter,defaultdict
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from umud_cv.cli import choose_rows,new_output,report,save_json
from umud_cv.data import check_manifest,digest,read_csv,write_csv


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--data-root',required=True);p.add_argument('--output',required=True)
 p.add_argument('--manifest',default='manifests/member1/baseline_segmentation_manifest_v2.csv')
 p.add_argument('--config',default='configs/baseline.json');p.add_argument('--split',choices=['train','validation','test'],default='train')
 p.add_argument('--run-type',default='parallel_real_data_baseline');p.add_argument('--reviews');p.add_argument('--calibration');p.add_argument('--limit',type=int,default=0)
 p.add_argument('--workers',type=int,default=4);p.add_argument('--overlays',type=int,default=40);p.add_argument('--save-masks',action='store_true')
 a=p.parse_args()
 if not 1<=a.workers<=12:raise SystemExit('Use 1 to 12 workers')
 allrows=read_csv(a.manifest);check_manifest(allrows);cfg=json.loads(Path(a.config).read_text())
 rows=choose_rows(allrows,a.split,a.limit,cfg['seed'],'all');out=new_output(a.output)
 for folder in ['overlays','masks/aponeurosis','masks/fascicle','workers']:(out/folder).mkdir(parents=True,exist_ok=True)
 write_csv(out/'samples_used.csv',rows);save_json(out/'config_used.json',cfg)
 tasks=[]
 n=min(a.workers,len(rows))
 for i in range(n):
  manifest=out/'workers'/f'samples_{i}.csv';write_csv(manifest,rows[i::n]);dest=out/'workers'/f'run_{i}'
  cmd=[sys.executable,'-m','umud_cv.cli','run','--data-root',a.data_root,'--manifest',str(manifest),'--config',a.config,'--split',a.split,'--output',str(dest),'--run-type',a.run_type,'--threads','1','--overlays',str((a.overlays+n-1)//n)]
  if a.reviews:cmd+=['--reviews',a.reviews]
  if a.calibration:cmd+=['--calibration',a.calibration]
  if a.save_masks:cmd+=['--save-masks']
  tasks.append((i,cmd,dest))
 def execute(task):
  i,cmd,dest=task
  with (out/'workers'/f'worker_{i}.log').open('w') as log:
   r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
  if r.returncode:raise RuntimeError(f'Worker {i} failed; see its log')
  return dest
 start=time.perf_counter()
 with ThreadPoolExecutor(n) as pool:
  destinations=list(pool.map(execute,tasks))
 wall=time.perf_counter()-start;records=[]
 with (out/'predictions.jsonl').open('w') as f:
  for dest in destinations:
   f.write((dest/'predictions.jsonl').read_text());records+=read_csv(dest/'metrics.csv')
   for folder in ['overlays','masks/aponeurosis','masks/fascicle']:
    for file in (dest/folder).glob('*'):shutil.move(str(file),str(out/folder/file.name))
 for dest in destinations:
  (dest/'report.html').write_text('<!doctype html><meta charset="utf-8"><p>Images are consolidated in the <a href="../../report.html">combined report</a>.</p>')
 for row in records:
  for name in ['dice','iou','tolerant_precision','tolerant_recall','elapsed_seconds','pa_image_deg','fl_px','mt_px']:
   if row.get(name):row[name]=float(row[name])
 summary={'run_type':a.run_type,'split':a.split,'workers':n,'images_requested':len(rows),
          'status_counts':dict(Counter(r['status'] for r in records)),
          'evaluation_status_counts':dict(Counter(r['evaluation_status'] for r in records)),
          'wall_seconds':wall,'total_wall_seconds_including_merge':time.perf_counter()-start,'wall_seconds_per_record':wall/len(rows),
          'median_worker_seconds_per_record':float(np.median([r['elapsed_seconds'] for r in records])),
          'configuration_tuned_on_real_data':bool(cfg.get('_selection',{}).get('verified_train_samples',0)),
          'metrics':{},'limitations':['Returned candidates are not guaranteed correct.','Only explicitly verified alignment/foreground is scored.','Candidate-line masks are not dense segmentations.','No official UMUD Score; no mm values without verified calibration.']}
 for ds in sorted(set(r['dataset'] for r in records)):
  scored=[r for r in records if r['dataset']==ds and isinstance(r.get('dice'),float)]
  groups=defaultdict(list)
  for r in scored:groups[r.get('pixel_hash') or r['sample_id']].append(r['dice'])
  summary['metrics'][ds]={'evaluated_images':len(scored),'requested_images':sum(r['dataset']==ds for r in records),
     'dice_mean_per_record':float(np.mean([r['dice'] for r in scored])) if scored else None,
     'dice_mean_per_unique_image_hash':float(np.mean([np.mean(v) for v in groups.values()])) if groups else None,
     'iou_mean_per_record':float(np.mean([r['iou'] for r in scored])) if scored else None}
 save_json(out/'summary.json',summary);write_csv(out/'metrics.csv',records)
 save_json(out/'provenance.json',{'runner_sha256':digest(__file__),'manifest_sha256':digest(a.manifest),'config_sha256':digest(a.config),'reviews_sha256':digest(a.reviews) if a.reviews else None,'workers':n,'worker_provenance_files':[str(d.relative_to(out)/'provenance.json') for d in destinations]})
 report(out,summary,records);print(json.dumps(summary,indent=2))
 if summary['status_counts'].get('error')==len(rows):raise SystemExit('All records failed')


if __name__=='__main__':main()
