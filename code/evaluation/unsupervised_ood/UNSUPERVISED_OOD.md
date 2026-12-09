# Label-Free and OOD Boundary (2026-12-03)

Purpose: answer R4-1 (supervised BCE is unrealistic) with measured label-free
baselines rather than only a stated assumption.

## Protocol

Cranfield qrels-free processed graph, 10/20/30% poisoning. All label-free detectors
are trained on **clean training chunks only** and scored on the held-out test chunks;
no poison labels are used for fitting or threshold selection. Isolation Forest uses
300 trees, contamination=auto, three seeds; the reported value is the mean over seeds.
One-Class SVM uses RBF, nu=0.05, gamma=scale. The autoencoder is 384-128-32-128-384,
trained on clean chunks for 150 epochs with MSE.

## Detection (AP / AUC)

| Method | 10% | 20% | 30% |
|---|---:|---:|---:|
| Isolation Forest (embedding only) | 0.143 / 0.535 | 0.299 / 0.675 | 0.458 / 0.678 |
| Isolation Forest (full features) | 0.146 / 0.575 | 0.295 / 0.663 | 0.462 / 0.676 |
| One-Class SVM (embedding) | 0.241 / 0.739 | 0.422 / 0.775 | 0.605 / 0.788 |
| Clean-only autoencoder (embedding) | 0.163 / 0.650 | 0.322 / 0.700 | 0.495 / 0.712 |
| Supervised text-only MLP | ~0.995 | ~0.997 | ~0.998 |
| Supervised qrels-free R-GCN | ~0.995 | ~0.998 | ~0.998 |

At a 95%-clean-specificity threshold, Isolation Forest reaches F1 0.09/0.14/0.25;
the supervised models are near 0.97--0.98. The label-free detectors are therefore not
a substitute for supervised risk scoring on this benchmark.

## OOD evidence already in the paper

- Leave-one-poison-type-out: held-out attack types are detected at AUPRC
  0.994--0.999, so the detector is not merely memorizing a single poison type.
- Cross-generator DeepSeek attack: detection saturates, but answer-level mitigation
  is risk re-ranking.
- Official PoisonedRAG external corpus: query-grouped AP 0.994, but zero-shot transfer
  of the synthetic MS MARCO-5K detector is at chance (AUC 0.498).
- Style-preserving NQ probe: graph detection advantage survives, but the 10% gain
  depends on the conflict-edge prior.

## Interpretation

The supervised label is doing substantial work: label-free anomaly detection on the
same features is far below the supervised detector at every rate. We therefore do not
claim label-free deployment or universal OOD generalization; the paper reports the
supervised-label assumption and the measured OOD boundaries. This is a boundary
result, not a replacement for GRAR's supervised risk scorer.

Files: `run_unsupervised.py`, `unsupervised_results.json`,
`run_unsupervised_extra.py`, `unsupervised_extra_results.json`.
