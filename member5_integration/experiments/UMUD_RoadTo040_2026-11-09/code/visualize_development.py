from project import *
from evaluate import pred
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
 policies=json.loads((R/'experiments/policies_locked_before_audit.json').read_text());ranking=json.loads((R/'experiments/measurement_selection_locked.json').read_text());pd={p['name']:p for p in policies};best=next(r for r in ranking if r['policy'] in pd)
 names=['frozen_tam25',best['policy'],'segformer_b0_topology_direction','segformer_pvtv2_b0_topology_direction'];chosen=[pd[n] for n in names]
 rs=[r for r in rows(R/'manifests/fascicle_split.csv') if r['phase']=='development'];groups=sorted({r['conservative_group'] for r in rs});sample=[next(r for r in rs if r['conservative_group']==g) for g in groups]
 fig,axs=plt.subplots(len(sample),6,figsize=(18,3.2*len(sample)),squeeze=False)
 for row,r in zip(axs,sample):
  a=gray(RAW/r['image_path']);y=np.asarray(Image.open(RAW/r['mask_path']))==int(r['candidate_foreground_value']);stem=Path(r['filename']).stem;panels=[('Input '+r['filename'],None),('Annotation',y)]+[(p['name'].replace('_topology_direction',''),pred(p,'development',stem,a.shape)>=p['threshold']) for p in chosen]
  for ax,(title,mask) in zip(row,panels):
   ax.imshow(a,cmap='gray')
   if mask is not None:
    overlay=np.zeros((*mask.shape,4));overlay[mask]=[1,.25,.1,.8];ax.imshow(overlay)
   ax.set_title(title,fontsize=8,wrap=True);ax.axis('off')
 fig.suptitle('Development examples: first filename in each group; qualitative only',fontsize=13);fig.tight_layout(rect=(0,0,1,.96));fig.savefig(R/'figures/development_examples.png',dpi=140);plt.close(fig)
 dump(R/'reports/visual_example_selection.json',{'selection':'first manifest entry per development group, no cherry-picking by score','filenames':[r['filename'] for r in sample],'policies':names,'audit_images_shown':False})
if __name__=='__main__':main()
