# Label-Efficiency and Semi-Supervised Risk Scoring (2026-12-03)

Purpose: turn the R4-1 supervised-label concern into a positive label-efficiency
result. The text-only MLP risk scorer is trained on a class-stratified fraction of
the training chunks; the validation and test splits are fixed. Self-training adds
high-confidence pseudo-labels from the unlabeled training chunks.

## Setup

- Cranfield qrels-free processed graph, 10/20/30% poisoning.
- Text-only MLP: 384 -> 128 -> 128 -> 1, dropout 0.2, AdamW, 80 epochs, patience 12.
- Label fractions: 1/5/10/25/50/100% of the training chunks, stratified by class.
  At 5%, the labeled set contains about 6/13/23 poison chunks at 10/20/30%.
- Self-training: after the first fit, unlabeled training chunks with risk >=0.95 or
  <=0.05 are added as pseudo-labels and the model is retrained.
- Three seeds (42/43/44); mean test AP.

## Test AP

| Fraction | 10% supervised | 10% + pseudo | 20% supervised | 20% + pseudo | 30% supervised | 30% + pseudo |
|---:|---:|---:|---:|---:|---:|---:|
| 1% | 0.187 | 0.108 | 0.482 | 0.493 | 0.794 | 0.878 |
| 5% | 0.589 | 0.614 | 0.848 | **0.934** | 0.970 | **0.996** |
| 10% | 0.840 | 0.822 | 0.952 | 0.959 | 0.990 | **0.998** |
| 25% | 0.960 | 0.964 | 0.985 | **0.997** | 0.997 | **0.999** |
| 50% | 0.985 | 0.987 | 0.994 | 0.997 | 0.999 | 0.999 |
| 100% | 0.993 | 0.994 | 0.997 | 0.998 | 0.999 | 0.999 |

## External official PoisonedRAG corpus

The same class-stratified label fractions were applied to the external corpus
(content-risk text-only MLP; query-grouped 60/20/20 split; 2,400 train poison and
1,315 train clean chunks; 800 test poison and 453 test clean chunks):

| Fraction | AP | AP + pseudo |
|---:|---:|---:|
| 1% | 0.888 | 0.883 |
| 5% | 0.970 | 0.986 |
| 10% | 0.981 | 0.991 |
| 25% | 0.990 | 0.993 |
| 50% | 0.993 | 0.994 |
| 100% | 0.994 | 0.994 |

The external poison is query-copy style and easier than Cranfield, but the
label-efficiency trend is consistent: 1--5% labels recover most of the full-label
AP.

## Interpretation

- Label efficiency is strong at 20/30% poisoning: 5% of class-stratified training
  labels give AP 0.848/0.970, and self-training raises this to 0.934/0.996; 10%
  labels give 0.952/0.990. This recovers most of the full-supervision performance
  with a small labeled fraction.
- At 10% poisoning, 5% labels give AP 0.589 (6 poison labels); self-training only
  raises it to 0.614. The low-prevalence regime remains label-hungry, and we do not
  claim label-free deployment.
- The label-free anomaly detectors from the previous experiment are far below these
  numbers (best OCSVM AP 0.241/0.422/0.605), so a small supervised label budget is
  more effective than a fully label-free detector.
- This is a positive label-efficiency result, not an unsupervised method: the
  deployment requirement is a small class-stratified labeled set, not full labels.

Files: `run_label_efficiency.py`, `label_efficiency_results.json`.
