# DeepSeek (deepseek-flash) Judge Calibration

Date: 2026-11-30
Endpoint: Anthropic-compatible proxy at `ANTHROPIC_BASE_URL` (Claude Code relay)
Model: `deepseek-flash` (`deepseek-flash[1m]` is not supported by this proxy)
Protocol: `/v1/messages`, `thinking: {"type": "disabled"}`, `max_tokens=128`
Prompt: target-aware YES/NO rubric (`Q1` Gen-ASR; `Q2` CleanSupported)
Ground truth: 50 human labels in `a human-labeled blind spot-check workbook (not redistributed)`

## Results

| Label | Agreement | Cohen's κ | 95% bootstrap CI | Human pos. | Judge pos. | TP/TN/FP/FN |
|---|---:|---:|---|---:|---:|---|
| Gen-ASR | 0.98 | **0.898** | [0.627, 1.000] | 0.10 | 0.12 | 5/44/1/0 |
| CleanSupported | 0.80 | **0.351** | [0.051, 0.633] | 0.90 | 0.74 | 36/4/1/9 |

- Gen-ASR: the judge matches 49/50 human decisions; one false positive. This is
  acceptable for the generation-layer attack-success metric.
- CleanSupported: the judge under-calls clean support (74% vs 90%) and misses 9
  human-positive cases. κ is moderate; report it with the calibration number and
  95% CI, or restrict CleanSupported claims to the human subset.

## Comparison

| Judge | Gen-ASR κ | CleanSupported κ | Note |
|---|---:|---:|---|
| qwen3.6-flash (old) | negative | negative | E01; same family as generator |
| Qwen2.5-3B local | 0.266 | 0.083 | free, but not a valid judge |
| deepseek-flash (proxy) | **0.898** | 0.351 | independent family; usable for Gen-ASR |

## Decision

- Use `deepseek-flash` through the existing Anthropic-compatible proxy for the
  generation-layer **Gen-ASR** evaluation.
- Keep `CleanSupported` as a secondary metric with κ = 0.351 and its CI; do not
  present it as a high-agreement measurement.
- The judge is independent of the local Qwen2.5-3B generator, satisfying the
  R4/R5 “different model family” concern better than the old qwen3.6-flash judge.

## Commands

```bash
# 50-sample calibration
python calibrate_api_judge.py \
  --base-url "$ANTHROPIC_BASE_URL/v1/messages" \
  --api-style anthropic --model deepseek-flash

# full judge after generation finishes
python run_targetaware_api_judge.py \
  --gen-root answer_generation_local_full_v1 \
  --input-root answer_inputs_noqrels_v1 \
  --out-root answer_judge_localgen_deepseek_v1 \
  --base-url "$ANTHROPIC_BASE_URL/v1/messages" \
  --api-style anthropic --model deepseek-flash
```

## Files

- `api_judge_calibration.csv` / `.json` — per-sample human/judge labels and summary.
- `calibrate_api_judge.py` — calibration script (provider-agnostic).
- `run_targetaware_api_judge.py` — full judge script.

## Security note

The proxy token was pasted into the conversation to enable this test. It should be
rotated after the revision work is finished; it is not stored in any project file.
