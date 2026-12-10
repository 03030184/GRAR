# Human-written NQ probe: 100 passages

Date: 2026-12-09

This combines the existing 50 human-written passages with 50 new human-written
adversarial passages. The new 50 were written from a blank packet: 100--150
words, false answer present, true answer absent, no AI. Five passages trigger the
lexical query-overlap warning because short queries share common terms; manual
inspection shows they do not copy the query verbatim.

## Content-risk zero-shot

A content-risk model trained on the non-human NQ cases is applied to 100 human
poison chunks versus 1,341 clean chunks:

- AP **0.3735**, AUC **0.7965**
- 25/100 human passages above risk 0.5
- Existing-50 mean risk 0.2859 (13/50 above 0.5)
- New-50 mean risk 0.2558 (12/50 above 0.5)

Synthetic NQ content AP at 10% is 0.683, so this remains a degradation boundary,
not parity with synthetic poison.

## Graph/conflict-edge variant

The graph/conflict-edge variant is not re-evaluated on the 100-case set; the
earlier 20-case subset gave AP 0.042/AUC 0.824, so graph transfer to human-written
attacks is not claimed.

## Files

- `HUMAN_WRITTEN_CASES_EXTENSION_50（对抗版 human_written_passage）.xlsx`
- `../nq_grar_pilot_v1/score_human_100.py`
- `../nq_grar_pilot_v1/outputs/content_baseline/human_100_summary.json`
