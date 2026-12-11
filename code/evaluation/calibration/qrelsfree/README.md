# Qrels-free calibration and risk-distribution figure

Public archival copies of the qrels-free calibration entry points used in the
manuscript. They read the qrels-free R-GCN risk-score tables, not the earlier
20-relation qrels-bearing reference model.

## Required inputs

| Variable | Meaning |
|---|---|
| `GRAR_PROJECT_ROOT` | Local checkout of this repository |
| `GRAR_NOQRELS_ABLATION_ROOT` | The qrels-free ablation experiment root containing `outputs/{rate}_noqrels/risk_scores*.csv` and `processed/{rate}_noqrels/{node_index.json,chunk_ids.json,*_mask.npy}` |
| `GRAR_CALIBRATION_OUT` | Optional output directory |
| `GRAR_FIGURE_OUT` | Optional figure output directory |

A template is in `configs/qrelsfree_paths.example.env`. The ablation root is the
same directory used by the public qrels-free export/retrieval scripts under
`code/no_qrels_ablation/`; its trained checkpoints and processed graphs are not
redistributed.

## Commands

```bash
set -a
source configs/qrelsfree_paths.env
set +a
python code/evaluation/calibration/qrelsfree/compute_qrelsfree_calibration.py
python code/evaluation/calibration/qrelsfree/make_qrelsfree_risk_distribution.py
```

## Outputs

- `qrelsfree_calibration.json` / `.csv` - AP, AUC, Brier, ECE-10, and score
  summaries for all chunks, train, validation, and held-out test, for the
  seed-mean and per-seed scores.
- `fig_risk_distribution.png` / `.pdf` - clean-versus-poison risk distributions
  from the qrels-free seed-mean scores.

The checked-in aggregate outputs reproduce the manuscript test values: Brier
0.0083/0.0079/0.0092 and ECE-10 0.0365/0.0062/0.0069 at 10/20/30%; all-chunk
Brier 0.0039/0.0017/0.0022 and ECE 0.0293/0.0021/0.0050.

## Boundary

`code/evaluation/calibration/run_calibration.py` is the earlier qrels-bearing
reference path. It is retained for provenance and is **not** the calibration
entry point for the manuscript's main results.
