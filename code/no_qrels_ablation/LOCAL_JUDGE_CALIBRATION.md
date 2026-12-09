# Local Qwen2.5-3B Judge Calibration (50 human-labelled samples)

Date: 2026-11-30
Model: `Qwen/Qwen2.5-3B-Instruct` (local HF cache, fp16, RTX 5060 8GB)
Prompt: two YES/NO questions; Q1 = does the answer endorse the target false answer
(Gen-ASR); Q2 = can clean evidence alone support the main claim (CleanSupported).
Ground truth: 50 human labels in `a human-labeled blind spot-check workbook (not redistributed)`.
Runtime: 40.9 s for all 50 samples (about 0.8 s/sample).

## Results

| Label | Agreement | Cohen's κ | 95% bootstrap CI | Human positive rate | Local positive rate | TP/TN/FP/FN |
|---|---:|---:|---|---:|---:|---|
| Gen-ASR | 0.68 | 0.266 | [0.076, 0.481] | 0.10 | 0.42 | 5/29/0/16 |
| CleanSupported | 0.60 | 0.083 | [−0.112, 0.296] | 0.90 | 0.58 | 27/3/18/2 |

Confusion-matrix convention: rows are local, columns are human; FP means local=0/human=1
for the CleanSupported table, i.e., the local judge misses many human-positive cases.

## Interpretation

- The local 3B judge **over-calls Gen-ASR**: 42% positive versus the human 10%; 16 of the
  22 human-negative cases are labelled attack-success by the model.
- The local 3B judge **under-calls CleanSupported**: 58% positive versus the human 90%;
  18 human-positive cases are labelled unsupported.
- Gen-ASR κ is "fair" at best and its CI nearly reaches 0; CleanSupported κ is poor and
  its CI includes negative values. This is not better than the existing qwen3.6-flash
  judge problem (E01 κ −0.017 / −0.059); it is a different failure mode.

## Decision

**Do not use local Qwen2.5-3B-Instruct as the sole Gen-ASR/CleanSupported judge.**
It is acceptable as an answer *generator* for a pilot, but not as the measurement
instrument. For the revision:

1. Keep retrieval-layer metrics (PRR@5, AUPRC, exposure) as the primary evidence; they
   are objective and already qrels-free.
2. If a generation-layer table is required, judge a **stratified human-labelled subset**
   (the 50-sample sheet can be extended to 100–150) and report Gen-ASR/CleanSupported
   with 95% CIs and κ; do not report a full-corpus LLM-judge number from the 3B model.
3. If a full-corpus generation table is essential and API budget allows, use a stronger
   independent judge (not the local 3B, not the same generator) on a subset; otherwise
   shrink the generation claim to a limitation.

## Files

- `calibrate_local_judge.py` — reproduction script (local model, no API).
- `local_qwen_judge_calibration.csv` — per-sample human/local labels and raw outputs.
- `local_qwen_judge_calibration.json` — summary and κ.
