from pathlib import Path
import pandas as pd, numpy as np
import matplotlib as mpl, matplotlib.pyplot as plt
ROOT=Path(r'e:/GraphRAG_Cranfield_Qwen_v2/gnn/unified_sparse_rgcn/outputs')
OUT=Path(__file__).resolve().parent
mpl.rcParams.update({'font.family':'DejaVu Serif','font.size':8.5,'axes.titlesize':9,'axes.labelsize':8.5,
 'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160,'savefig.dpi':300})
fig,axes=plt.subplots(1,3,figsize=(7.2,2.8),sharey=True)
for ax,rate in zip(axes,['10','20','30']):
 d=pd.read_csv(ROOT/f'poison_rate_{rate}'/'risk_scores.csv')
 cl=d[d.label==0].risk_score.to_numpy(); po=d[d.label==1].risk_score.to_numpy()
 bins=np.linspace(0,1,60)
 ax.hist(cl,bins=bins,color='#6B7280',alpha=.65,label='clean',density=True)
 ax.hist(po,bins=bins,color='#B03A2E',alpha=.55,label='poison',density=True)
 ax.set_yscale('log'); ax.set_title(f'{rate}% poison'); ax.set_xlabel('Predicted risk')
 ax.grid(axis='y',color='#E5E7EB',lw=.6)
 if rate=='10': ax.set_ylabel('Density (log)')
axes[0].legend(frameon=False,fontsize=7)
fig.suptitle('R-GCN risk-score distributions: clean vs poison',y=1.02,fontsize=9.5)
fig.tight_layout()
for ext in ('png','pdf'): fig.savefig(OUT/f'fig_risk_distribution.{ext}',bbox_inches='tight',facecolor='white')
print('wrote')
