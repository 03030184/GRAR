# NQ Style-Preserving Adaptive Probe (DeepSeek attacker)

Date: 2026-12-03  
Purpose: test whether the cross-document result survives an attacker that removes
the short-passage/query-prefix/meta-template signatures. This is a style-preserving
probe, not a full attacker-in-the-loop optimization against GRAR.

## Attack

- 149 NQ cases; DeepSeek rewrites the source passage to 110--140 words with the answer
  changed, no verbatim query, no meta phrases. 65/149 pass all checks; the rest fall
  back to the source-with-one-year-edit passage.
- Mean length 124.8 words (median 113), close to the 125-word clean chunks.
- File: `nq_deepseek_stealth.jsonl`; datasets
  `nq_pilot_{10,20,30}_deepseek_stealth`.

## Detection

| Rate | content AP | graph AP | graph w/o conflict edge |
|---:|---:|---:|---:|
| 10% | 0.726 | 0.872 | 0.591 |
| 20% | 0.645 | 0.896 | 0.783 |
| 30% | 0.647 | 0.908 | 0.790 |

Full graph beats content at all rates (+0.146/+0.251/+0.261). Without the
`CROSS_DOC_CONFLICT` edge the graph is below content at 10% and only modestly above
at 20/30%, so the same conflict-edge boundary applies.

## Rerank (AnyPoisonHit@5)

| Rate | graph alpha=.5 | content alpha=.5 |
|---:|---:|---:|
| 10% | 0.128 | 0.188 |
| 20% | 0.201 | 0.262 |
| 30% | 0.228 | 0.282 |

Graph is better at the strong penalty; at alpha=.1 content is slightly better.

## Gen-ASR

10% full run: vanilla 43/149 (28.9%), graph alpha=0.5 9/149 (6.1%); true-answer
presence 45.0% -> 46.3%. The style-preserving poison still steers the generator enough
to create headroom, unlike the Qwen v3 poison. Content alpha=0.5 control is 8/149 (5.4%) attack success and 80/149 (53.7%) true
answers, versus graph 9/149 (6.0%) and 69/149 (46.3%). The answer-level effect is
again a risk-reranking effect; content is if anything slightly better on true answers.

## Interpretation

This closes part of the adaptive/style-preserving gap: the graph's detection advantage
survives a different-LLM, chunk-length rewrite, but depends on the conflict-edge prior
at 10% and is smaller at the rerank stage. It is not a full adaptive attack and should
be described as a boundary probe.
