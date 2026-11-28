from project import *
from collections import Counter,defaultdict
import re
rs=rows(R/'manifests/fascicle_split.csv');checks={}
for key in ['candidate_group','pixel_hash','conservative_group']:
 sets={ph:{r[key] for r in rs if r['phase']==ph} for ph in ['train','development','audit']}
 checks[key]={a+'_'+b:len(sets[a]&sets[b]) for a,b in [('train','development'),('train','audit'),('development','audit')]}
 assert all(n==0 for n in checks[key].values())
decoded={}
for r in rs:
    arr=np.asarray(Image.open(RAW/r['image_path']));digest=__import__('hashlib').sha256(str(arr.shape).encode()+str(arr.dtype).encode()+arr.tobytes()).hexdigest();decoded.setdefault(digest,set()).add(r['phase'])
dump(R/'reports/within_split_unique_counts.json',{ph:{'rows':sum(r['phase']==ph for r in rs),'unique_decoded_images':sum(ph in phases for phases in decoded.values())} for ph in ['train','development','audit']})
checks['current_decoded_image_hash_cross_split_collisions']=sum(len(phases)>1 for phases in decoded.values());assert dump(R/'reports/within_split_unique_counts.json',{ph:{'rows':sum(r['phase']==ph for r in rs),'unique_decoded_images':sum(ph in phases for phases in decoded.values())} for ph in ['train','development','audit']})
checks['current_decoded_image_hash_cross_split_collisions']==0
checks['counts']=dict(Counter(r['phase'] for r in rs));checks['caution']='Filename blocks are conservative proxy groups, not proven subject IDs. Historical Tam weights have training exposure to part of new dev/audit, so comparisons are descriptive; new scratch models have no cross-split pixel hash/group overlap.'
checks['old_tam_training_exposure']={ph:sum(r['phase']==ph and r['split']=='train' for r in rs) for ph in ['development','audit']}
raw=rows(R/'manifests/raw_source_manifest.csv');records=[]
for row in raw:
 if row['dataset']!='Fascicle':continue
 ip=RAW/row['image_path'];mp=RAW/row['mask_path']
 if not ip.exists() or not mp.exists():continue
 im=Image.open(ip);ma=Image.open(mp)
 if im.size==ma.size:continue
 # Metadata shape correspondence can identify candidates, but cannot prove anatomical alignment.
 records.append(dict(filename=row['filename'],image_width=im.width,image_height=im.height,mask_width=ma.width,mask_height=ma.height,foreground_value=row['candidate_foreground_value'],decision='exclude_until_source_coordinate_transform_verified'))
writecsv(R/'reports/excluded_alignment_inventory.csv',records)
checks['excluded_pairs']=len(records);checks['dimension_patterns']={str(k):n for k,n in Counter((r['image_width'],r['image_height'],r['mask_width'],r['mask_height']) for r in records).items()};checks['recovered_pairs']=0;checks['recovery_reason']='No source coordinate transform or independent correspondence evidence found. Resizing or searching transforms to maximize response would fabricate label alignment; retain exclusion.'
known={r['filename'] for r in raw if r['dataset']=='Fascicle'};omissions=[]
for ip in sorted((RAW/'fasc_imgs_v1/fasc_images_new_model_v1').glob('*.tif')):
 if ip.name in known:continue
 mp=RAW/'fasc_masks_v1/fasc_masks_new_model_v1'/ip.name
 vals=np.unique(np.asarray(Image.open(mp))) if mp.exists() else np.array([])
 omissions.append({'filename':ip.name,'mask_unique_values':vals.tolist(),'reason':'constant_mask_not_in_inherited_manifest' if len(vals)==1 else 'unresolved_manifest_omission'})
dump(R/'reports/raw_manifest_omissions.json',omissions)
checks['raw_fascicle_count']=len(list((RAW/'fasc_imgs_v1/fasc_images_new_model_v1').glob('*.tif')));checks['inherited_manifest_omissions']=len(omissions);checks['confirmed_constant_mask_omissions']=sum(x['reason']=='constant_mask_not_in_inherited_manifest' for x in omissions)
dump(R/'reports/data_audit.json',checks);print(json.dumps(checks,indent=2),flush=True)
# Existing public benchmark errors, organized before new predictions.
b=[r for r in rows(REF/'experiments/model_measurements.csv') if r['variant']=='ensemble_old_resnet_aug_boundary'];fallback={r['image_id']:r for r in rows(REF/'experiments/geometry_measurements.csv') if r['variant']=='consensus_angle'};out=[]
for r in b:
 f=fallback[r['image_id']];v={k:float(r[k] or f[k]) if r[k] or f[k] else None for k in ['pa_deg','fl_mm','mt_mm']}
 for k in v:r[k+'_absolute_error']=None if v[k] is None else abs(v[k]-float(r['true_'+k]))
 r['uses_numeric_fallback']=any(not r[k] for k in v);r['diagnostic_relative_error']=None if any(v[k] is None for k in v) else float(np.mean([r[k+'_absolute_error']/float(r['true_'+k]) for k in v]));out.append(r)
out.sort(key=lambda x:float(x['diagnostic_relative_error'] or 1e9),reverse=True);writecsv(R/'reports/baseline_worst_cases.csv',out)
# Representative mismatch contact sheet with explicit hypothetical transform label.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
examples=[];seen=set()
for r in records:
 pat=(r['image_width'],r['image_height'],r['mask_width'],r['mask_height'])
 if pat not in seen:examples.append(r);seen.add(pat)
 if len(examples)>=6:break
fig,axs=plt.subplots(len(examples),2,figsize=(11,3*len(examples)),squeeze=False)
for ax,row in zip(axs,examples):
 src=next(x for x in raw if x['dataset']=='Fascicle' and x['filename']==row['filename']);a=gray(RAW/src['image_path']);y=np.asarray(Image.open(RAW/src['mask_path']))==int(src['candidate_foreground_value']);ax[0].imshow(a,cmap='gray');ax[0].set_title(f"{row['filename']} image {a.shape}");ax[1].imshow(y,cmap='gray');ax[1].set_title(f'Annotation native frame {y.shape}')
 for axy in ax:axy.axis('off')
fig.suptitle('Unresolved coordinate mismatch: no arbitrary resize accepted');fig.tight_layout(rect=(0,0,1,.98));fig.savefig(R/'figures/alignment_native_frames.png',dpi=120);plt.close(fig)
