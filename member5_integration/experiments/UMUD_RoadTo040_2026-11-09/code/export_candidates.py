from project import *
from evaluate import pred,KEYS
from geometry_experiments import compute
from run_test_suite import calculate,finalize
from collections import Counter
import copy

def main():
    cv2.setNumThreads(2);policies={p['name']:p for p in json.loads((R/'experiments/policies_locked_before_audit.json').read_text())};ranking=json.loads((R/'experiments/measurement_selection_locked.json').read_text());selected=[]
    def add(item,role):
        if item is None or any(x['policy']==item['policy'] and x['geometry']==item['geometry'] for x in selected):return
        selected.append({**item,'role':role})
    new=[x for x in ranking if x['policy']!='reference_0.51346' and not (x['policy']=='frozen_tam25' and x['geometry'] in ['frozen','locked_pair'])]
    add(new[0],'best_local_diagnostic_candidate')
    add(next((x for x in new if x['policy'].startswith('frozen_tam')),None),'geometry_or_TTA_only_control')
    add(next((x for x in new if x['policy'].startswith(('blend_','ensemble_'))),None),'ensemble_candidate')
    add(next((x for x in new if x['policy'].startswith('segformer_b0_')),None),'SegFormer_architecture_comparison')
    add(next((x for x in new if x['policy'].startswith('segformer_pvtv2_')),None),'pretrained_Transformer_comparison')
    add(next((x for x in new if x['policy'].startswith('resnet34_')),None),'pretrained_CNN_comparison')
    add(next((x for x in new if x['policy'].startswith('resnet34_imagebalanced_')),None),'duplicate_balanced_training_comparison')
    add(next((x for x in new if x['policy']=='unet_topology_direction' or x['policy']=='unet_topology_direction_tta'),None),'topology_direction_comparison')
    add(next((x for x in new if x['policy'] in ['unet_control','unet_control_tta']),None),'matched_split_UNet_control')
    add(next((x for x in new if x['policy'].startswith('multiscale_')),None),'multiscale_inference_comparison')
    add(next((x for x in new if x['policy'] in ['resnet34_topology_direction','resnet34_topology_direction_tta']),None),'standard_sampling_ResNet_control')
    add(next((x for x in new if x['policy']=='frozen_tam_threshold' and x['geometry']=='locked_pair'),None),'strong_local_alternative_locked_pair')
    scales={r['image_id']:r['mm_per_pixel'] for r in json.loads((REF/'baseline_0.73796/calibration_final.json').read_text())};base=rows(R/'submissions/reference_0.51346.csv');fallback={r['image_id']:r for r in rows(REF/'submissions/submission_01_A2_consensus.csv')}
    context={}
    for b in base:
        n=b['image_id'];stem=Path(n).stem;apo=np.asarray(Image.open(REF/'candidate_masks/ensemble'/(stem+'.png')))>0;old=np.asarray(Image.open(REF/'frozen_inputs/tam_test_masks'/(n+'_mask.png')))>0;local=np.asarray(Image.open(REF/'frozen_inputs/local_fascicle_test_masks'/(stem+'.png')))>0;r=calculate(apo,old,local,scales[n],{'aggregation':'consensus'},None);v,_,_=finalize(r,scales[n],fallback[n]);assert all(abs(v[k]-float(b[k]))<1e-10 for k in KEYS);context[n]=r
    dump(R/'reports/frozen_reference_geometry.json',context)
    registry=[]
    for index,item in enumerate(selected,1):
        p=policies[item['policy']];tag=f'{index:02d}_{p["name"]}_{item["geometry"]}';out=R/'experiments/test'/tag;out.mkdir(parents=True,exist_ok=True);maskdir=R/'masks'/tag;maskdir.mkdir(exist_ok=True);rr=[];audit=[];geos=[]
        for b in base:
            n=b['image_id'];stem=Path(n).stem;apo=np.asarray(Image.open(REF/'candidate_masks/ensemble'/(stem+'.png')))>0;local=np.asarray(Image.open(REF/'frozen_inputs/local_fascicle_test_masks'/(stem+'.png')))>0;q=pred(p,'test',stem,apo.shape);mask=(np.asarray(Image.open(REF/'frozen_inputs/tam_test_masks'/(n+'_mask.png')))>0 if p['name'] in ['frozen_tam25','frozen_tam_threshold'] and p['threshold']==.25 else q>=p['threshold']);direction=None
            if item['geometry']=='aux_direction':
                with np.load(R/'cache/probabilities'/p['components'][0][0]/'test'/(stem+'.npz')) as data:direction=data['direction'].astype('float32')
            r=compute(apo,mask,q,scales[n],local,item['geometry'],context[n],direction);v,raw,flags=finalize(r,scales[n],fallback[n]);r['legacy_source_label']=r['fascicle_source'];r['fascicle_source']=p['name'] if r['fascicle_source']=='tam' else r['fascicle_source'];rr.append(dict(image_id=n,**v));audit.append(dict(image_id=n,source=r['fascicle_source'],flags=';'.join(f.replace('_A_fallback','_frozen_A2_fallback') for f in flags),**{'raw_'+k:v for k,v in raw.items()},**v));geos.append(dict(image_id=n,**r));Image.fromarray(mask.astype('uint8')*255).save(maskdir/(n+'_mask.png'))
        f=R/'submissions'/('candidate_'+tag+'.csv');writecsv(f,rr);writecsv(out/'audit.csv',audit);dump(out/'geometry.json',geos)
        for r in rr:
            assert all(np.isfinite(r[k]) for k in KEYS) and 5<=r['pa_deg']<=45 and 30<=r['fl_mm']<=200 and 10<=r['mt_mm']<=50 and r['fl_mm']>=r['mt_mm']
        assert len(rr)==309 and [r['image_id'] for r in rr]==[r['image_id'] for r in base]
        registry.append(dict(file=f.name,sha256=sha(f),rows=309,public_score=None,policy=p,geometry=item['geometry'],role=item['role'],local_diagnostic=item,mask_directory=str(maskdir.relative_to(R)),source_counts=dict(Counter(a['source'] for a in audit)),numeric_fallback_rows=sum('fallback' in a['flags'] for a in audit),missing_raw_counts={k:sum(a['raw_'+k] is None for a in audit) for k in KEYS},changed_rows_vs_reference=sum(any(abs(float(b[k])-r[k])>1e-8 for k in KEYS) for b,r in zip(base,rr))))
        print('EXPORTED',f.name,flush=True)
    first_by_hash={}
    for c in registry:
        c['identical_predictions_to']=('reference_0.51346.csv' if c['changed_rows_vs_reference']==0 else first_by_hash.get(c['sha256']))
        first_by_hash.setdefault(c['sha256'],c['file'])
    dump(R/'submissions/candidates.json',registry);dump(R/'reports/export_verification.json',{'reference_reproduced_all309':True,'reference_sha256':sha(R/'submissions/reference_0.51346.csv'),'candidate_count':len(registry),'all_unique_ids_match':True,'all_finite_bounded':True,'submitted_to_kaggle':False})
if __name__=='__main__':main()
