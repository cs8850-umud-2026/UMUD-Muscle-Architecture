"""Fixed small train-only search; writes compact trial evidence and staged ablation."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from umud_cv.cli import run,save_json
from umud_cv.data import digest,key,load_reviews,read_csv,write_csv

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',default='data/raw');p.add_argument('--output',default='results/v2_training_search');a=p.parse_args()
 out=Path(a.output)
 if out.exists():raise SystemExit('Choose a new directory')
 reviews=load_reviews('manifests/train_alignment_reviewed.csv')
 rows=[r for r in read_csv('manifests/member1/baseline_segmentation_manifest_v2.csv') if r['split']=='train' and reviews.get(key(r),{}).get('verified','').lower()=='true']
 assert len(rows)==24
 out.mkdir();write_csv(out/'train_samples.csv',rows)
 base=json.loads(Path('configs/v2_initial.json').read_text());trials=[]
 def trial(name,cfg):
  path=out/f'{name}.json';save_json(path,cfg)
  args=argparse.Namespace(config=str(path),manifest=str(out/'train_samples.csv'),data_root=a.data_root,output=str(out/name),split='train',dataset='all',limit=0,reviews='manifests/train_alignment_reviewed.csv',threads=1,calibration=None,tolerance=3,save_masks=False,overlays=0,debug=False,run_type='v2_training_only_parameter_search')
  s=run(args);m={ds:v['dice_mean_per_unique_image_hash'] for ds,v in s['metrics'].items()}
  if any(v is None for v in m.values()):raise ValueError('Incomplete training evaluation')
  record=dict(name=name,macro_dice=sum(m.values())/len(m),dataset_dice=m,config=cfg)
  trials.append(record);return record
 for minimum in [.04,.08]:
  for shallow in [.5,1.3]:
   for angle in [.04,.12]:
    trial(f'pair_{len(trials):02d}',{**base,'apo_upper_min_fraction':minimum,'apo_shallow_penalty':shallow,'apo_angle_penalty':angle})
 best=max(trials,key=lambda x:x['macro_dice'])
 for percentile in [60,80]:trial(f'ridge_p{percentile}',{**best['config'],'fasc_response_percentile':percentile})
 preliminary=max(trials,key=lambda x:x['macro_dice'])
 trial('full_with_legacy_line_width',{**preliminary['config'],'fasc_line_thickness_work_px':3})
 winner=max(trials,key=lambda x:x['macro_dice']);chosen=dict(winner['config'])
 chosen['_selection']={'split':'train','verified_train_samples':24,'review_file_sha256':digest('manifests/train_alignment_reviewed.csv'),'selection_record':'v2_selection.json','selected_trial':winner['name'],'trial_count':len(trials),'prior_validation_seen':True,'this_round_validation_used_for_selection':False}
 save_json(out/'selected_config.json',chosen)
 save_json(out/'selection.json',dict(objective='Macro mean Dice on 12+12 visually reviewed training examples',trials=trials,selected_trial=winner['name'],selection_split='train',this_round_validation_used=False,limitations='Small sample; exploratory tuning; validation from v1 has been seen and is not a pristine final holdout.'))
 ablations=[]
 for name,stage in [('roi_only',1),('roi_and_aponeuroses',2)]:
  c={**chosen,'stage':stage,'fasc_line_thickness_work_px':3}
  ablations.append(trial(name,c))

 save_json(out/'ablation.json',dict(records=ablations,final=winner,scope='Training subset only; diagnostics, not independent evaluation.'))
 print('SELECTED',winner['name'],winner['dataset_dice'])

if __name__=='__main__':main()
