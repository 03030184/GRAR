# Out-of-distribution calibration for cross-generator / style-preserving scores (R5-3)

Date: 2026-12-09

## Purpose

The manuscript already reports in-distribution Brier/ECE and risk distributions
for Cranfield. R5 asked for a calibration view beyond the in-distribution
setting. This note uses the existing NQ DeepSeek style-preserving risk-score
tables; no new model training is needed.

The OOD sets are NQ 10/20/30% style-preserving attacks scored by models trained
on the synthetic NQ family. They are not the same distribution as the synthetic
training scores.

## Results

| Scorer | Rate | n | poison | AP | AUC | Brier | ECE-10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Graph R-GCN | 10% | 1,490 | 149 | 0.9140 | 0.9856 | 0.0412 | 0.0551 |
| Graph R-GCN | 20% | 745 | 149 | 0.9514 | 0.9840 | 0.0523 | 0.0733 |
| Graph R-GCN | 30% | 497 | 149 | 0.9638 | 0.9773 | 0.0518 | 0.0530 |
| Content MLP | 10% | 1,490 | 149 | 0.8301 | 0.9694 | 0.0280 | 0.0196 |
| Content MLP | 20% | 745 | 149 | 0.7970 | 0.9596 | 0.0572 | 0.0465 |
| Content MLP | 30% | 497 | 149 | 0.8093 | 0.9293 | 0.0873 | 0.0588 |

## Interpretation

- Graph detection remains strong on this OOD style-preserving set (AP
  0.914--0.964), but calibration is worse than the in-distribution Cranfield
  calibration: ECE rises to 0.053--0.073 and Brier to 0.041--0.052.
- The content MLP has lower Brier on 10% but higher AP/AUC gap and worse
  calibration at 30% (ECE 0.0588, Brier 0.0873).
- This is a **calibration boundary**, not a new SOTA claim. It shows that a
  threshold selected on in-distribution scores should not be assumed calibrated
  after a generator/style shift.
- The manuscript should use this as an OOD calibration caveat, not as evidence
  that the graph model is universally calibrated.

## Files

- `run_ood_calibration.py`
- `ood_calibration_results.json`
- `fig_ood_calibration.png` / `.pdf`
