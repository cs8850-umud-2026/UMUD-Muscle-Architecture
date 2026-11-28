"""Post-lock inspection of largest test prediction changes, without editing outputs."""
from project import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    registry=json.loads((R/'submissions/candidates.json').read_text());ref={r['image_id']:r for r in rows(R/'submissions/reference_0.51346.csv')};records=[]
    for c in registry:
        rr=rows(R/'submissions'/c['file']);d=[]
        for r in rr:
            n=r['image_id'];z=[(float(r[k])-float(ref[n][k]))/tol for k,tol in zip(['pa_deg','fl_mm','mt_mm'],[6,12,3])];d.append(dict(candidate=c['file'],image_id=n,normalized_change=float(np.abs(z).mean()),pa_delta=float(r['pa_deg'])-float(ref[n]['pa_deg']),fl_delta=float(r['fl_mm'])-float(ref[n]['fl_mm']),mt_delta=float(r['mt_mm'])-float(ref[n]['mt_mm'])))
        d.sort(key=lambda r:r['normalized_change'],reverse=True);records+=d
    writecsv(R/'reports/test_changes_vs_reference.csv',records);c=registry[0];changed=[r for r in records if r['candidate']==c['file']][:6];tag=c['file'].removeprefix('candidate_').removesuffix('.csv');new={r['image_id']:r for r in json.loads((R/'experiments/test'/tag/'geometry.json').read_text())};old=json.loads((R/'reports/frozen_reference_geometry.json').read_text());fig,axs=plt.subplots(3,2,figsize=(13,12))
    for ax,r in zip(axs.flat,changed):
        n=r['image_id'];a=gray(RAW/'test_images_v2/test_set_v2'/n);ax.imshow(a,cmap='gray')
        for g,color,label in [(old[n],'#1fe1ff','Frozen'),(new[n],'#ff8b24','Candidate')]:
            for j,line in enumerate(g.get('fascicles',[])):ax.plot([line[0],line[2]],[line[1],line[3]],color=color,lw=1.2,label=label if j==0 else None)
        ax.set_title(f"{n}: dPA={r['pa_delta']:+.1f}deg dFL={r['fl_delta']:+.1f}mm dMT={r['mt_delta']:+.1f}mm",fontsize=9);ax.axis('off')
        if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=7,loc='lower right')
    fig.suptitle('Six largest prediction changes: no test ground truth; no manual corrections',fontsize=13);fig.tight_layout(rect=(0,0,1,.97));fig.savefig(R/'figures/test_largest_changes.png',dpi=130);plt.close(fig)
    dump(R/'reports/test_change_scope.json',{'selection':'largest normalized absolute changes in first preselected candidate, not known errors','test_labels_used':False,'candidate_values_modified':False,'interpretation':'Visual risk inspection only. Large change is neither proof of improvement nor proof of error.'})
if __name__=='__main__':main()
