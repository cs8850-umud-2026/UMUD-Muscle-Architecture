from project import *
from geometry_experiments import compute
from evaluate_model_suite import probability as apo_probability
from sweep_geometry import expert_rows,values,bounded,targets
from evaluate import pred,KEYS
refgeo={r['image_id']:r for r in json.loads((R/'reports/baseline_geometry_details.json').read_text())};out=[]
for row in expert_rows():
 n=row['ImageID'];a=gray(BENCH/(n+'.tif'));data=np.load(REF/'external_benchmark/predictions'/(n+'.npz'));apo=apo_probability([['old_local',True,.5],['resnet_aug_boundary',True,.5]],'benchmark',n,a.shape)>=.5;scale=10/row['Scale_pixel_per_cm']
 for tta in [False,True]:
  p={'components':[['tam_frozen',tta,1.]]};q=pred(p,'benchmark',n,a.shape);mask=(q>=.25 if tta else data['tam'])
  for mode in ['frozen','probability_refine','locked_pair','locked_probability_refine']:
   r=compute(apo,mask,q,scale,data['local_fasc'],mode,refgeo[n]);out.append(dict(image_id=n,tta=tta,geometry=mode,**bounded(values(r,scale)),**{'true_'+k:v for k,v in targets(row).items()}))
writecsv(R/'reports/early_geometry_probe_measurements.csv',out)
b2={r['image_id']:r for r in rows(REF/'experiments/geometry_measurements.csv') if r['variant']=='consensus_angle'};ex={r['image_id'] for r in json.loads((REF/'external_benchmark/registered_overlap.json').read_text())['images'] if r['registered_matches']};summary=[]
for cohort in ['all34','screened14']:
 ids=[n for n in b2 if all(b2[n][k] for k in KEYS) and (cohort=='all34' or n not in ex)]
 for tta in [False,True]:
  for mode in ['frozen','probability_refine','locked_pair','locked_probability_refine']:
   by={r['image_id']:r for r in out if r['tta']==tta and r['geometry']==mode};errors=[]
   for n in ids:
    r=by[n];v=np.array([float(b2[n][k]) if r[k] is None else r[k] for k in KEYS]);t=np.array([float(b2[n]['true_'+k]) for k in KEYS]);errors.append(abs(v-t))
   e=np.mean(errors,axis=0);summary.append(dict(cohort=cohort,tta=tta,geometry=mode,pa_mae=e[0],fl_mae=e[1],mt_mae=e[2]))
writecsv(R/'reports/early_geometry_probe_summary.csv',summary);print(json.dumps(summary,indent=2))
