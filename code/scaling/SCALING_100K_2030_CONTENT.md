# 100K 20/30% content-risk boundary

Date: 2026-12-09

This is a **content-risk** run, not a 100K heterogeneous-graph R-GCN run. It uses
100K clean MS MARCO passages plus a random 20K/30K subset of the 100K
LoRA-generated poison; the text-only MLP is trained on training-query poison and
clean chunks and evaluated on 160 held-out queries.

## Results

| Rate | Clean | Poison | Test poison | AP | AUC | Base hit@5 | Risk hit@5 | Base ratio | Risk ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20% | 80,000 | 20,000 | 4,969 | 0.9432 | 0.9919 | 0.9875 | 0.5500 | 0.9688 | 0.3900 |
| 30% | 70,000 | 30,000 | 7,520 | 0.9562 | 0.9913 | 0.9938 | 0.7875 | 0.9750 | 0.6475 |

Detection remains high, but **risk-aware re-ranking degrades badly at this
prevalence**: at 20% it removes less than half of the base poison exposure, and
at 30% the reduction is smaller still. This is a high-prevalence boundary result,
not a defense-quality win.

## Why it is not a 1M graph result

- It is 100K, not 1M.
- It uses a text-only MLP, not the heterogeneous R-GCN.
- It does not build a 100K KG or train a 100K graph model.
- The 1M 20/30% graph result remains out of scope; generating 200K/300K verified
  poison alone would take roughly 7--13 days at the measured LoRA throughput.

Do not cite this as a 100K graph-defense success or as a substitute for the 1M
20/30% request. It is a measured boundary showing that high-prevalence risk
re-ranking is harder than the 10% content-risk stress test.

## Files

- `run_100k_2030_content.py`
- `defense_100k_2030_content_results.json`
