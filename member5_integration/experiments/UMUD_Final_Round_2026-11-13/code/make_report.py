from pathlib import Path
import csv,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

P=Path(__file__).resolve().parents[1]

def main():
    ranking=json.loads((P/'reports/local_ranking.json').read_text())
    with (P/'reports/benchmark_metrics.csv').open() as f:metrics=list(csv.DictReader(f))
    labels={'reference_0.51346':'Frozen baseline (.51346 public)',
            'prior_threshold015_free':'Prior Tam .15 / automatic pair',
            'prior_threshold015_locked':'Prior Tam .15 / frozen pair',
            'threshold_consensus':'New: threshold direction consensus',
            'guarded_tensor_hybrid':'New: guarded texture hybrid',
            'image_tensor':'New: image texture orientation'}
    fig,axs=plt.subplots(1,2,figsize=(15,5.5),gridspec_kw={'width_ratios':[1.4,1]})
    ys=np.arange(len(ranking));colors=['#207d62' if r['policy'].startswith('prior_') else '#536a86' if r['policy']=='reference_0.51346' else '#a76c48' for r in ranking]
    axs[0].barh(ys,[r['balanced_local_score'] for r in ranking],color=colors)
    axs[0].set_yticks(ys,[labels[r['policy']] for r in ranking],fontsize=9);axs[0].invert_yaxis()
    for y,r in zip(ys,ranking):axs[0].text(r['balanced_local_score']+.01,y,f"{r['balanced_local_score']:.4f}",va='center',fontsize=9)
    axs[0].set_xlim(0,.92);axs[0].set_xlabel('Reused local diagnostic score (lower is better)')
    axs[0].set_title('Three new methods did not beat prior candidates')
    selected=[r for r in metrics if r['policy']=='reference_0.51346'];bottom=np.zeros(2)
    for key,label,color in [('pa_primary_contribution','PA','#536a86'),('fl_primary_contribution','FL','#a76c48'),('mt_primary_contribution','MT','#207d62')]:
        v=np.array([float(r[key]) for r in selected]);axs[1].bar(['All 34','Screened 14'],v,bottom=bottom,label=label,color=color);bottom+=v
    axs[1].set_ylabel('Contribution to primary local score');axs[1].set_title('Error budget of the frozen baseline');axs[1].legend()
    fig.suptitle('UMUD final local round | frozen weights and scale | 2026-11-13',fontsize=13)
    fig.text(.5,.01,'These are reused diagnostic sets, not Kaggle scores or an independent holdout. No new submission was uploaded.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.04,1,.95]);fig.savefig(P/'figures/local_comparison.png',dpi=160);fig.savefig(P/'figures/local_comparison.pdf');plt.close(fig)

if __name__=='__main__':main()
