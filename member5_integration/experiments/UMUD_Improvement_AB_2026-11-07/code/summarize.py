"""Produce honest aggregate comparisons including overlap sensitivity and artifacts."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import ImageDraw
from common import *
def main():
    result=rows(P/'external_benchmark/measurement_comparison.csv');variants=['baseline','A','B'];keys=['pa_deg','fl_mm','mt_mm']
    reg=json.loads((P/'external_benchmark/registered_overlap.json').read_text());excluded={r['image_id'] for r in reg['images'] if r['registered_matches']};ids=sorted({r['image_id'] for r in result});lookup={(r['image_id'],r['variant']):r for r in result}
    tables=[]
    for cohort,names in [('all_public_diagnostic',ids),('no_detected_registered_overlap',[n for n in ids if n not in excluded])]:
        for k in keys:
            common=[n for n in names if all(lookup[n,v]['abs_error_'+k] for v in variants)]
            for v in variants:
                vals=np.array([float(lookup[n,v]['abs_error_'+k]) for n in common]);baseline=np.array([float(lookup[n,'baseline']['abs_error_'+k]) for n in common])
                tables.append({'cohort':cohort,'variant':v,'metric':k,'available_images':len(names),'coverage':sum(bool(lookup[n,v]['abs_error_'+k]) for n in names),'common_n':len(common),'mae':float(vals.mean()),'median_ae':float(np.median(vals)),'mean_error_change_vs_baseline':float((vals-baseline).mean()),'improved_images':int((vals<baseline).sum()),'worse_images':int((vals>baseline).sum())})
    writecsv(P/'reports/expert_measurement_summary.csv',tables)
    base={r['image_id']:r for r in rows(P/'baseline_0.73796/submission.csv')};sub={v:{r['image_id']:r for r in rows(P/f'submissions/submission_{v}.csv')} for v in ['A','B']};changed=[]
    for n in base:
        row={'image_id':n}
        for k in keys:
            row['baseline_'+k]=float(base[n][k])
            for v in ['A','B']:row[v+'_'+k]=float(sub[v][n][k]);row[v+'_delta_'+k]=float(sub[v][n][k])-float(base[n][k])
        changed.append(row)
    writecsv(P/'reports/test_prediction_changes.csv',changed)
    fig,axes=plt.subplots(2,3,figsize=(12,7))
    for j,cohort in enumerate(['all_public_diagnostic','no_detected_registered_overlap']):
        for i,k in enumerate(keys):
            rs=[r for r in tables if r['cohort']==cohort and r['metric']==k];axes[j,i].bar([r['variant'] for r in rs],[r['mae'] for r in rs],color=['#777','#22a6a1','#e6a23c']);axes[j,i].set_title(k+' MAE | common n='+str(rs[0]['common_n']));axes[j,i].set_ylabel('degrees' if k=='pa_deg' else 'mm');axes[j,i].grid(axis='y',alpha=.2)
    fig.suptitle('Top: all public diagnostic images | Bottom: detected overlaps excluded\nLower MAE is better. Neither panel establishes subject-independent performance.');fig.tight_layout();fig.savefig(P/'reports/measurement_comparison.png',dpi=170);plt.close(fig)
    h=rows(P/'B_resnet34/training_history.csv');fig,ax=plt.subplots(figsize=(8,4));ax.plot([int(r['epoch']) for r in h],[float(r['val_dice']) for r in h]);ax.set(xlabel='Epoch',ylabel='384-grid validation Dice',title='B: ResNet34 encoder U-Net (not original-resolution Dice)');ax.grid(alpha=.2);fig.tight_layout();fig.savefig(P/'reports/B_training_curve.png',dpi=170);plt.close(fig)
    # Paired validation examples chosen by Dice delta, not attractive pictures.
    val=rows(P/'B_resnet34/validation_comparison.csv');order=sorted(val,key=lambda r:float(r['dice_delta']));chosen=order[:3]+order[-3:];manifest={r['filename']:r for r in rows(P/'manifests/aponeurosis_selected.csv')};canvas=Image.new('RGB',(1200,6*250),'white');d=ImageDraw.Draw(canvas)
    for i,r in enumerate(chosen):
        m=manifest[r['filename']];a=norm(gray(RAW/m['image_path']));target=np.asarray(Image.open(RAW/m['mask_path']))==int(m['candidate_foreground_value'])
        paths=[None,P/'frozen_inputs/local_aponeurosis_validation_masks'/(Path(r['filename']).stem+'.png'),P/'B_resnet34/validation_masks'/(Path(r['filename']).stem+'.png')]
        for j,path in enumerate(paths):
            rgb=np.repeat(a[...,None],3,-1);mask=target if path is None else np.asarray(Image.open(path))>0;rgb[mask]=(rgb[mask]*.3+np.array([255,160,20])*.7).astype('uint8');im=Image.fromarray(rgb);im.thumbnail((395,218));canvas.paste(im,(j*400,i*250+28));label=['Target','Baseline','B'][j];d.text((j*400+3,i*250+3),f'{r["filename"]} {label} delta={float(r["dice_delta"]):+.3f}',fill='black')
    canvas.save(P/'reports/validation_worst_best_deltas.jpg')
    dump(P/'reports/comparison_summary.json',{'baseline_public_score':.73796,'new_public_scores':{'A':None,'B':None},'benchmark_images':35,'registered_overlap_images':len(excluded),'measurement_metrics':tables,'segmentation':json.loads((P/'B_resnet34/validation_summary.json').read_text()),'submission_status':'Not uploaded; user submits','calibration_scope':'Frozen original calibration; external benchmark uses known spreadsheet scale'})
    print(json.dumps(tables,indent=2),flush=True)
if __name__=='__main__':main()
