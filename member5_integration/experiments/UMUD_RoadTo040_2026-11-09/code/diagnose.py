from project import *
from evaluate_model_suite import probability
from run_test_suite import calculate
from sweep_geometry import expert_rows,values,targets
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import Counter
policy=[['old_local',True,.5],['resnet_aug_boundary',True,.5]];out=[];details=[]
ex={r['image_id'] for r in json.loads((REF/'external_benchmark/registered_overlap.json').read_text())['images'] if r['registered_matches']}
for row in expert_rows():
 n=row['ImageID'];a=gray(BENCH/(n+'.tif'));q=np.load(REF/'external_benchmark/predictions'/(n+'.npz'));apo=probability(policy,'benchmark',n,a.shape)>=.5;scale=10/row['Scale_pixel_per_cm'];r=calculate(apo,q['tam'],q['local_fasc'],scale,{'aggregation':'consensus'},a);v=values(r,scale);flags=[]
 if not r.get('fascicles'):flags.append('no_accepted_fascicles')
 if len(r.get('fascicles',[]))<3:flags.append('few_supported_lines')
 if r.get('pair_score_margin') is not None and r['pair_score_margin']<.15:flags.append('ambiguous_boundary_pair')
 if r.get('extrapolated_outside_image',0)>0:flags.append('extrapolation_outside_frame')
 if r['fascicle_source']!='tam':flags.append('local_fascicle_fallback')
 t=targets(row);err=None if any(v[k] is None for k in v) else float(np.mean([abs(v[k]-t[k])/t[k] for k in v]));out.append(dict(image_id=n,known_overlap=n in ex,flags=';'.join(flags),relative_error=err,**v,**{'true_'+k:v for k,v in t.items()}));details.append(dict(image_id=n,**r))
writecsv(R/'reports/baseline_geometry_diagnosis.csv',out);dump(R/'reports/baseline_geometry_details.json',details)
selected=sorted([r for r in out if not r['known_overlap'] and r['relative_error'] is not None],key=lambda r:r['relative_error'],reverse=True)[:4]
fig,axs=plt.subplots(2,2,figsize=(15,10))
for ax,r in zip(axs.flat,selected):
 a=gray(BENCH/(r['image_id']+'.tif'));ax.imshow(a,cmap='gray');g=next(z for z in details if z['image_id']==r['image_id'])
 for l in g.get('aponeuroses',[]):ax.plot([l[0],l[2]],[l[1],l[3]],color='cyan',lw=2)
 for l in g.get('fascicles',[]):ax.plot([l[0],l[2]],[l[1],l[3]],color='orange',lw=2)
 ax.set_title(f"{r['image_id']} | PA {r['pa_deg']:.1f} vs {r['true_pa_deg']:.1f} deg\nFL {r['fl_mm']:.1f} vs {r['true_fl_mm']:.1f} mm | {r['flags'] or 'no heuristic flag'}",fontsize=10);ax.axis('off')
fig.suptitle('Frozen .51346 pipeline: worst screened diagnostic examples\nCyan: selected aponeuroses; orange: accepted fascicle segments. Values: prediction vs expert mean.');fig.tight_layout();fig.savefig(R/'figures/baseline_worst_cases.png',dpi=120);plt.close(fig)
print(Counter(f for r in out for f in r['flags'].split(';') if f))
