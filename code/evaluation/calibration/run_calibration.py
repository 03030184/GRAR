# -*- coding: utf-8 -*-
"""Risk-score calibration and distribution diagnostics for R-GCN outputs."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT=Path(r'e:/GraphRAG_Cranfield_Qwen_v2')
OUT=Path(__file__).resolve().parent
mpl.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160,'savefig.dpi':300})

def ece(y,p,nb=10):
    bins=np.linspace(0,1,nb+1); idx=np.digitize(p,bins)-1; e=0.0
    for b in range(nb):
        m=idx==b
        if m.any(): e+=abs(y[m].mean()-p[m].mean())*m.mean()
    return float(e)

def main():
    rates={'10':'poison_rate_10','20':'poison_rate_20','30':'poison_rate_30'}
    res={}; curves={}; dists={}
    for label,sub in rates.items():
        f=ROOT/'gnn/unified_sparse_rgcn/outputs'/sub/'risk_scores.csv'
        d=pd.read_csv(f)
        y=d['label'].astype(int).to_numpy(); p=d['risk_score'].astype(float).to_numpy()
        bins=np.linspace(0,1,11); ib=np.digitize(p,bins)-1
        xs=[]; ys=[]; ns=[]
        for b in range(10):
            m=ib==b
            if m.any(): xs.append(float(p[m].mean())); ys.append(float(y[m].mean())); ns.append(int(m.sum()))
        e=ece(y,p); brier=float(brier_score_loss(y,p))
        res[label]={'n':len(d),'poison':int(y.sum()),'ap':round(float(average_precision_score(y,p)),4),
                    'auc':round(float(roc_auc_score(y,p)),4),'brier':round(brier,4),'ece':round(e,4),
                    'risk_clean_mean':round(float(p[y==0].mean()),4),'risk_poison_mean':round(float(p[y==1].mean()),4),
                    'risk_clean_p95':round(float(np.percentile(p[y==0],95)),4),'risk_poison_p05':round(float(np.percentile(p[y==1],5)),4)}
        curves[label]={'bin_confidence':xs,'bin_fraction_positive':ys,'bin_count':ns}
        dists[label]={'clean':p[y==0].tolist(),'poison':p[y==1].tolist()}
    (OUT/'calibration_results.json').write_text(json.dumps({'metrics':res,'reliability':curves},indent=2),encoding='utf-8')
    # figure: reliability + distributions
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.2))
    colors={'10':'#3B6FB6','20':'#D9822B','30':'#2A9D8F'}
    for k,c in colors.items():
        axes[0].plot(curves[k]['bin_confidence'],curves[k]['bin_fraction_positive'],marker='o',ms=4,lw=1.6,color=c,label=f'{k}% poison')
    axes[0].plot([0,1],[0,1],ls='--',color='#9CA3AF',lw=1,label='perfect')
    axes[0].set_xlabel('Mean predicted risk'); axes[0].set_ylabel('Observed poison fraction')
    axes[0].set_xlim(0,1); axes[0].set_ylim(0,1); axes[0].grid(color='#E5E7EB',lw=.7); axes[0].legend(frameon=False,fontsize=7)
    axes[0].set_title('Reliability diagram')
    for k,c in colors.items():
        y=dists[k]['poison']; axes[1].hist(y,bins=30,alpha=.35,color=c,label=f'{k}% poison',density=True)
    axes[1].set_xlabel('Predicted risk'); axes[1].set_ylabel('Density'); axes[1].set_title('Poison risk distribution')
    axes[1].legend(frameon=False,fontsize=7); axes[1].grid(color='#E5E7EB',lw=.7)
    fig.tight_layout()
    for ext in ('png','pdf'): fig.savefig(OUT/f'fig_calibration.{ext}',bbox_inches='tight',facecolor='white')
    print(json.dumps(res,indent=2)); print('wrote',OUT/'calibration_results.json',OUT/'fig_calibration.png')

if __name__=='__main__': main()
