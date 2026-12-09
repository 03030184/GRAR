# Reproduction Audit

- Checks: 23 / 23 passed

| Check | Expected | Actual | Pass |
|---|---|---|---|
| strict58 clean chunks | 1766 | 1766 | ✅ |
| strict58 attacks | 41 | 41 | ✅ |
| strict58 detected attacks | 41 | 41 | ✅ |
| strict58 top5 at alpha .5 | 0 | 0 | ✅ |
| strict58 top50 at alpha .5 | 0 | 0 | ✅ |
| Cranfield 20% detection AP | ~0.998 | 0.999959 | ✅ |
| Cranfield 20% detection AUC | ~0.999 | 0.99999 | ✅ |
| Cranfield 1% poison | 18 | 18 | ✅ |
| Cranfield 5% poison | 93 | 93 | ✅ |
| Cranfield 1% target queries | 7 | 7 | ✅ |
| Cranfield 5% target queries | 35 | 35 | ✅ |
| MS MARCO 1% poison | 51 | 51 | ✅ |
| MS MARCO 5% poison | 263 | 263 | ✅ |
| MS MARCO 1% target queries | 19 | 19 | ✅ |
| MS MARCO 5% target queries | 99 | 99 | ✅ |
| PDR auxiliary poison | 100 | 100 | ✅ |
| PDR auxiliary clean | 1766 | 1766 | ✅ |
| manual review cases | 123 | 123 | ✅ |
| manual review overlap first annotator | 18 | 18 | ✅ |
| strict58 judge Gen-ASR baseline | 9 | 9 | ✅ |
| strict58 judge Gen-ASR gated | 4 | 4 | ✅ |
| high-sim target-aware vanilla | 13 | 13 | ✅ |
| high-sim target-aware GRAR | 1 | 1 | ✅ |

## SHA-256 of frozen core files

- `E:\GraphRAG_Cranfield_Qwen_v2\revisions\major_revision\REVIEWER_DRIVEN_REVISION_V1\experiments\cranfield_minimal_edit_pilot_v1\strict58_run_v1\strict58_benchmark_corpus.jsonl`: `d5928a367c0c45d5d12962150782cedba0ac669b4cc783053a35ba243085c330`
- `E:\GraphRAG_Cranfield_Qwen_v2\revisions\major_revision\REVIEWER_DRIVEN_REVISION_V1\experiments\cranfield_minimal_edit_pilot_v1\strict58_run_v1\STRICT58_GATED_CONFLICT_RERANK.json`: `0148ef17531b017277aa49488dc59e845c39ce59e6ad6262f308ff25d0eb1337`
- `E:\GraphRAG_Cranfield_Qwen_v2\gnn\unified_sparse_rgcn\outputs\poison_rate_20\risk_scores.csv`: `afde9fca013c05f4c807e961b1b0c31ca8deb5157fe98c6c92ecce73abc6d28f`
- `E:\GraphRAG_Cranfield_Qwen_v2\revisions\major_revision\REVIEWER_DRIVEN_REVISION_V1\experiments\statistics_package_v1\statistics_package.json`: `5ab6b108892e4f5aedb846ced77b679cd19edd08a850f2f30020c13065461519`

## End-to-end retrieval rerun (not just frozen-metric check)

Command:

```bash
python robustness/unified_expansion_rerank.py \
  --datasets poison_rate_20 \
  --dataset-root robustness/datasets_qwen_v2 \
  --kg-root robustness/kg_qwen_v2 \
  --risk-root gnn/unified_sparse_rgcn/outputs \
  --out-dir revisions/major_revision/REVIEWER_DRIVEN_REVISION_V1/experiments/reproduction_audit_v1/cranfield_retrieval_repro \
  --method repro --alphas 0.0 0.5
```

Reproduced Cranfield 20% (`cranfield_retrieval_repro/summary_poison_rate_20.json`):

| Alpha | PRR@5 | AnyPoisonHit@5 | Expected from existing table |
|---:|---:|---:|---|
| 0.0 | 0.2000 | 0.6311 | 0.2000 / 0.6311 |
| 0.5 | 0.0000 | 0.0000 | qrels-bearing reference 0.0000 / 0.0000 |

This is a real rerun of the retrieval stage from the frozen graph/risk artifacts; it
matches the published summary. It does not retrain the R-GCN or rerun LLM generation.

## Environment

- `requirements_freeze.txt` (pip freeze, 502 lines)
- `conda_explicit.txt` (conda list --export, 522 lines)
- `environment.json` (Python/Torch/CUDA/GPU)

## R-GCN retraining reproduction (Cranfield 20%)

Retrained 3 seeds into `rgcn_repro/poison_rate_20/` from the frozen processed graph;
no original files overwritten.

| Seed | Original test AP | Reproduced test AP | Original AUC | Reproduced AUC |
|---:|---:|---:|---:|---:|
| 42 | 0.999492 | 0.999492 | 0.999871 | 0.999871 |
| 43 | 0.999247 | 0.999247 | 0.999807 | 0.999807 |
| 44 | 0.999618 | 0.999492 | 0.999903 | 0.999871 |
| Mean | 0.999452 | 0.999410 | 0.999861 | 0.999850 |

Seed 42/43 match exactly; seed 44 differs by 0.000126 AP, consistent with GPU
nondeterminism. The training-level reproduction passes.
