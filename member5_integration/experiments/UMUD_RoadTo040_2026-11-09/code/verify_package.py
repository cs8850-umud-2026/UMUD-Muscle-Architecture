from project import *
import csv

def main():
 registry=json.loads((R/'submissions/candidates.json').read_text());base=rows(R/'submissions/reference_0.51346.csv');ids=[x['image_id'] for x in base];expected='010de4c7aca0d0c57a640e80525352ff0ffd0bc09651423c76e1f7c7391dde7a'
 assert sha(R/'submissions/reference_0.51346.csv')==expected
 original=R.parent/'UMUD_Optimization_Suite_2026-11-08/submissions/submission_02_A2_aponeurosis_ensemble.csv'
 if original.exists():assert sha(original)==expected
 lock=json.loads((R/'reports/audit_selection_lock.json').read_text())
 assert sha(R/'experiments/policies_locked_before_audit.json')==lock['policy_sha256']
 assert sha(R/'experiments/measurement_selection_locked.json')==lock['measurement_selection_sha256']
 auditids={r['filename'] for r in rows(R/'manifests/fascicle_split.csv') if r['phase']=='audit'};checks=[]
 specs=PLAN['models']+(json.loads((R/'experiments/extra_models.json').read_text()) if (R/'experiments/extra_models.json').exists() else [])
 for spec in specs:
  cp=R/'checkpoints'/(spec['name']+'.pt');cphash=sha(cp);ck=torch.load(cp,map_location='cpu',weights_only=True);summary=json.loads((R/'experiments'/spec['name']/'summary.json').read_text());assert sha(cp)==summary['checkpoint_sha256'];assert not set(ck['training_ids'])&auditids
  if 'development_ids' in ck:assert not set(ck['development_ids'])&auditids
  history=rows(R/'experiments'/spec['name']/'history.csv');assert len(history)==summary['actual_epochs']
  if 'best_checkpoint_metric' in summary:
   best=max(history,key=lambda h:float(h['checkpoint_metric']));assert int(best['epoch'])==ck['epoch'] and np.isclose(float(best['checkpoint_metric']),summary['best_checkpoint_metric'])
  else:assert ck['epoch']==summary['actual_epochs']
  counts={}
  for subset,n in [('development',145),('audit',145),('benchmark',35),('test',309)]:
   files=list((R/'cache/probabilities'/spec['name']/subset).glob('*.npz'));assert len(files)==n;counts[subset]=len(files)
   for f in files:
    with np.load(f) as d:assert str(d['checkpoint_sha256'])==cphash;assert d['prob'].dtype==np.float32 and np.isfinite(d['prob']).all() and np.isfinite(d['tta']).all()
  checks.append(dict(model=spec['name'],epochs=summary['actual_epochs'],train_count=len(ck['training_ids']),cache_counts=counts,audit_training_overlap=0))
 variants=json.loads((R/'experiments/inference_variants.json').read_text())
 for v in variants:
  for subset,n in [('development',145),('audit',145),('benchmark',35),('test',309)]:
   files=list((R/'cache/probabilities'/v['name']/subset).glob('*.npz'));assert len(files)==n
   for f in files:
    with np.load(f) as d:assert str(d['checkpoint_sha256'])==v['parent_checkpoint_sha256'] and d['prob'].shape==(768,768) and np.isfinite(d['prob']).all() and np.isfinite(d['tta']).all()
 for c in registry:
  path=R/'submissions'/c['file'];assert sha(path)==c['sha256'];rr=rows(path);assert [x['image_id'] for x in rr]==ids and len(set(ids))==309
  assert list(rr[0])==['image_id','pa_deg','fl_mm','mt_mm']
  for a in rr:
   pa,fl,mt=[float(a[k]) for k in ['pa_deg','fl_mm','mt_mm']];assert np.isfinite([pa,fl,mt]).all() and 5<=pa<=45 and 30<=fl<=200 and 10<=mt<=50 and fl>=mt
  assert len(list((R/c['mask_directory']).glob('*.png')))==309
  assert c['public_score'] is None
 dump(R/'reports/package_verification.json',dict(frozen_sha256_unchanged=True,audit_selection_hashes_unchanged=True,new_models=checks,candidate_count=len(registry),all309rows_order_finite_bounds=True,all_candidate_masks_present=True,submitted=False))
 print('PACKAGE_VERIFIED',len(registry),flush=True)
if __name__=='__main__':main()
