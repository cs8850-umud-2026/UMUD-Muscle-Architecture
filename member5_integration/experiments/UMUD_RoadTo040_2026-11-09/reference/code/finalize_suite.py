"""Package three selected candidates, mask inputs, comparisons and figures."""
import shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import *
from evaluate_model_suite import probability
CANDIDATES=[
 {'id':'A2_consensus','file':'submission_01_A2_consensus.csv','source':'experiments/test_geometry/consensus_angle','model_policy':None,'mask_dir':'frozen_inputs/local_aponeurosis_test_masks','fallback':'reference_A/submission.csv'},
 {'id':'A2_aponeurosis_ensemble','file':'submission_02_A2_aponeurosis_ensemble.csv','source':'experiments/test_model/ensemble_old_resnet_aug_boundary','model_policy':'ensemble_old_resnet_aug_boundary','mask_dir':'candidate_masks/ensemble','fallback':'submissions/submission_01_A2_consensus.csv'},
 {'id':'A2_flip_TTA','file':'submission_03_A2_flip_TTA.csv','source':'experiments/test_model/old_local_tta','model_policy':'old_local_tta','mask_dir':'candidate_masks/tta','fallback':'submissions/submission_01_A2_consensus.csv'},
]
def main():
    policies=json.loads((P/'experiments/model_policies.json').read_text());base=rows(P/'reference_A/submission.csv')
    for c in CANDIDATES:
        shutil.copy2(P/c['source']/'submission.csv',P/'submissions'/c['file']);c.update(sha256=sha(P/'submissions'/c['file']),public_score=None,geometry={'aggregation':'consensus'})
        if c['model_policy']:
            policy=policies[c['model_policy']];c['probability_policy']=policy;out=P/c['mask_dir'];out.mkdir(parents=True,exist_ok=True)
            for r in base:
                n=r['image_id'];stem=Path(n).stem;shape=np.asarray(Image.open(P/'frozen_inputs/local_aponeurosis_test_masks'/(stem+'.png'))).shape;mask=probability(policy['policy'],'test',stem,shape)>=policy['threshold'];Image.fromarray(mask.astype('uint8')*255).save(out/(stem+'.png'))
    dump(P/'submissions/candidates.json',CANDIDATES)
    # Same 34 / 14 A-complete images for all selected comparisons. Model missing
    # values use A2; coverage and fallback counts remain separately visible.
    gr=rows(P/'experiments/geometry_measurements.csv');mr=rows(P/'experiments/model_measurements.csv');a={r['image_id']:r for r in gr if r['variant']=='A_spatial3'};a2={r['image_id']:r for r in gr if r['variant']=='consensus_angle'};sources={'A_0.53152':a,'A2_consensus':a2}
    for name,policy in [('A2_aponeurosis_ensemble','ensemble_old_resnet_aug_boundary'),('A2_flip_TTA','old_local_tta')]:sources[name]={r['image_id']:r for r in mr if r['variant']==policy}
    ex={r['image_id'] for r in json.loads((P/'external_benchmark/registered_overlap.json').read_text())['images'] if r['registered_matches']};table=[];keys=['pa_deg','fl_mm','mt_mm']
    for cohort,ids in [('all_public_diagnostic',list(a)),('screened',[n for n in a if n not in ex])]:
        valid=[n for n in ids if all(a[n][k] for k in keys)]
        for name,source in sources.items():
            errors=[];fallback=0
            for n in valid:
                row=source[n];pred=[]
                for k in keys:
                    if not row[k]:fallback+=1
                    pred.append(float(row[k] or a2[n][k]))
                errors.append(abs(np.array(pred)-np.array([float(a[n]['true_'+k]) for k in keys])))
            m=np.mean(errors,axis=0);table.append({'cohort':cohort,'variant':name,'n':len(valid),'pa_mae_deg':float(m[0]),'fl_mae_mm':float(m[1]),'mt_mae_mm':float(m[2]),'fallback_values':fallback})
    writecsv(P/'reports/selected_candidate_comparison.csv',table)
    fig,axes=plt.subplots(2,3,figsize=(12,7));colors=['#777777','#1a9988','#df9a24','#4c78a8']
    for j,cohort in enumerate(['all_public_diagnostic','screened']):
        rr=[r for r in table if r['cohort']==cohort]
        for i,(k,label) in enumerate([('pa_mae_deg','PA / degrees'),('fl_mae_mm','FL / mm'),('mt_mae_mm','MT / mm')]):
            ax=axes[j,i];ax.bar(['A','A2','Ensemble','Flip TTA'],[r[k] for r in rr],color=colors);ax.set_title(f'{label}: mean absolute error | n={rr[0]["n"]}');ax.grid(axis='y',alpha=.2)
    fig.suptitle('Top: all public diagnostic images | Bottom: detected overlaps excluded\nDevelopment evidence only; lower is better. New Kaggle scores unknown.');fig.tight_layout();fig.savefig(P/'reports/selected_comparison.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4))
    for name in ['local_aug_boundary','resnet_aug_boundary','deeplab_resnet34']:
        h=rows(P/f'experiments/{name}/history.csv');ax.plot([int(r['epoch']) for r in h],[float(r['val_dice']) for r in h],label=name)
    ax.set(xlabel='Epoch',ylabel='384-grid validation Dice',title='Three new aponeurosis training runs');ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(P/'reports/training_curves.png',dpi=160);plt.close(fig)
    training=[json.loads((P/f'experiments/{n}/training_summary.json').read_text()) for n in ['local_aug_boundary','resnet_aug_boundary','deeplab_resnet34']]
    dump(P/'reports/final_summary.json',{'known_public_scores':{'original':.73796,'A':.53152,'B':.54454},'new_public_scores':{c['id']:None for c in CANDIDATES},'candidate_comparison':table,'additional_training_runs':3,'additional_epochs':120,'training_seconds':sum(r['elapsed_seconds'] for r in training),'geometry_configs':18,'model_policies':15,'segmentation_threshold_evaluations':45,'combination_policies':4,'texture_fallback_probe':1,'complete_test_output_sets':38,'rows_per_output':309,'tam_unchanged':True,'calibration_unchanged':True,'scope':'Finite systematic search, not proof of global optimum; no new candidate submissions sent'})
    print(json.dumps(table,indent=2),flush=True)
if __name__=='__main__':main()
