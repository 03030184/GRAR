# R-GCN convergence curves (R3-2)

Date: 2026-12-09

This adds the convergence diagnostic requested by R3-2. The 20% Cranfield
qrels-free model is trained for three model seeds (42/43/44); the figure plots
training and validation BCE loss against epoch on a log scale. Best epochs are
recorded in `convergence_results.json`.

The curves are a diagnostic of optimization stability, not a new performance
claim. They show that the three seeds converge smoothly and early stopping
selects a stable validation minimum; they do not turn the near-perfect
in-distribution result into evidence of OOD generalization.

## Files

- `fig_convergence.png` / `.pdf`
- `convergence_results.json`
- Training outputs: `gnn/unified_sparse_rgcn/outputs/poison_rate_20_convergence/`
