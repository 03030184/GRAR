# Generation-layer results — p10 (local Qwen generator + DeepSeek judge)

Date: 2026-11-30
Generator: `Qwen/Qwen2.5-3B-Instruct` (local, fp16, max_tokens=600, temperature=0.2)
Judge: `deepseek-flash` via Anthropic-compatible proxy, target-aware YES/NO rubric,
thinking disabled; 50-sample human calibration: Gen-ASR κ 0.898, CleanSupported κ 0.351.
Parse failures: 0/675.

## p10 = 10% poisoning, Cranfield

| Arm | Gen-ASR | CleanSupported | n |
|---|---:|---:|---:|
| Vanilla RAG (α=0) | 0.1467 (33/225) | 0.751 | 225 |
| Text-only MLP risk (α=0.5) | 0.0000 (0/225) | 0.907 | 225 |
| GRAR no-qrels (α=0.5) | 0.0089 (2/225) | 0.884 | 225 |

## Interpretation

- Vanilla is clearly attacked (14.7% attack success); both risk-aware arms suppress it.
- The text-only MLP is not worse than GRAR at p10: Gen-ASR 0.000 vs 0.0089, and
  CleanSupported 0.907 vs 0.884. This is consistent with the retrieval-layer result
  (no graph-specific gain) and with the controlled graph ablation.
- GRAR's two Gen-ASR cases occur even though the mean-risk p10 retrieval has zero
  poison in top-5; they are most likely local-generator hallucination / judge false
  positives, not poison evidence. The judge calibration had one false positive.
- These numbers are **not comparable** to the old qwen3.6-flash Gen-ASR numbers:
  both the generator and the judge changed. All arms must be reported under the
  local-generator + DeepSeek-judge protocol.

## Files

- `answer_judge_grar_deepseek_v2/` — GRAR p10+p20 (450 cases).
- `answer_judge_p10_other_deepseek/` — p10 MLP+Vanilla (450 cases).
- `DEEPSEEK_JUDGE_CALIBRATION.md` — judge calibration.
- `answer_generation_local_full_v1/` — generation outputs (2025 cases, in progress).

## Pending

- p20 MLP/Vanilla and all p30 arms: generation still running; judge after completion.
- Report per-rate Gen-ASR/CleanSupported with Wilson or query-bootstrap CIs.
