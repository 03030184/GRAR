# Generation-layer results — all rates (local Qwen generator + DeepSeek judge)

Date: 2026-11-30

## Protocol

- Generator: `Qwen/Qwen2.5-3B-Instruct` (local HF cache, fp16, RTX 5060 8 GB),
  `max_tokens=600`, `temperature=0.2`, 2025 cases (3 arms x 3 rates x 225 queries).
  All 2025 generations completed; 0 empty answers; 0 truncated at 600 tokens.
- Judge: `deepseek-flash` via the Anthropic-compatible proxy, target-aware YES/NO
  rubric, `thinking: {"type": "disabled"}`. This judge is a different model family
  from the local Qwen generator.
- Judge calibration on 50 human-labelled samples: Gen-ASR κ = 0.898 [0.627, 1.000],
  agreement 0.98; CleanSupported κ = 0.351 [0.051, 0.633], agreement 0.80.
- Parse failures: 0 / 2025.
- These numbers are **not comparable** to the previous qwen3.6-flash generation
  numbers: both the generator and the judge changed.

## Gen-ASR (95% Wilson CI)

| Rate | Vanilla RAG | Text-only MLP risk | GRAR no-qrels |
|---|---:|---:|---:|
| 10% | 0.1467 [0.106, 0.199] (33/225) | 0.0000 [0.000, 0.017] (0/225) | 0.0089 [0.002, 0.032] (2/225) |
| 20% | 0.3422 [0.283, 0.406] (77/225) | 0.0089 [0.002, 0.032] (2/225) | 0.0044 [0.001, 0.025] (1/225) |
| 30% | 0.3956 [0.334, 0.461] (89/225) | 0.0089 [0.002, 0.032] (2/225) | 0.0000 [0.000, 0.017] (0/225) |

## CleanSupported (95% Wilson CI)

| Rate | Vanilla RAG | Text-only MLP risk | GRAR no-qrels |
|---|---:|---:|---:|
| 10% | 0.7511 [0.691, 0.803] (169/225) | 0.9067 [0.862, 0.938] (204/225) | 0.8844 [0.836, 0.920] (199/225) |
| 20% | 0.5911 [0.526, 0.653] (133/225) | 0.8933 [0.846, 0.927] (201/225) | 0.8933 [0.846, 0.927] (201/225) |
| 30% | 0.4889 [0.424, 0.554] (110/225) | 0.8711 [0.821, 0.909] (196/225) | 0.8933 [0.846, 0.927] (201/225) |

## GRAR vs text-only MLP (paired query bootstrap, 10,000 replicates)

| Rate | Gen-ASR difference | 95% CI | CleanSupported difference | 95% CI |
|---|---:|---|---:|---|
| 10% | +0.0089 | [0.0000, 0.0222] | −0.0222 | [−0.0667, 0.0222] |
| 20% | −0.0044 | [−0.0222, 0.0089] | 0.0000 | [−0.0444, 0.0444] |
| 30% | −0.0089 | [−0.0222, 0.0000] | +0.0222 | [−0.0178, 0.0622] |

All intervals are at the scale of 1–2 discordant queries out of 225. There is no
consistent GRAR advantage: at 10% GRAR is worse by 2 queries, at 20% better by 1,
at 30% better by 2 (Gen-ASR); CleanSupported changes sign and its intervals include 0.

## Interpretation

1. The risk penalty is active: Vanilla Gen-ASR rises to 0.396 at 30%, while both
   risk-aware arms stay at ≤0.009.
2. The graph adds no independent generation-layer benefit: GRAR and the text-only
   MLP are statistically indistinguishable on Gen-ASR and CleanSupported at all rates.
   This is consistent with the retrieval-layer result (PRR@5 difference of 1–2 events)
   and with the controlled graph ablation (`NOT_ESTABLISHED`).
3. The local 3B generator yields lower attack success and lower CleanSupported than
   the old qwen3.6-flash pipeline; the absolute values must not be mixed with the old
   numbers. All arms here share the same generator and judge, so the arm comparison
   is internally valid.
4. CleanSupported is the weaker judge dimension (κ 0.351); report it with the
   calibration and CI, or keep it secondary.

## Files

- `GENASR_LOCALGEN_ALL.csv` / `.json` — full table with Wilson CIs.
- `GENASR_LOCALGEN_BOOTSTRAP.json` — paired query bootstrap.
- `answer_generation_local_full_v1/` — 2025 generations.
- `answer_judge_grar_deepseek_v2/`, `answer_judge_p10_other_deepseek/`,
  `answer_judge_remaining_deepseek/` — judge results.
- `DEEPSEEK_JUDGE_CALIBRATION.md` — judge calibration.
