# NQ Strong Answer-Level Poison

Date: 2026-12-02  
Purpose: replace the weak NQ poison (vanilla Gen-ASR only 11-13/149) with an
answer-conditioned poison that actually steers the generator, then test whether graph
risk reranking reduces answer-level attack success.

## Construction

- 149 NQ queries from `a2_multidoc_pilot_v1/nq_a2_manifest_final.jsonl`.
- Local Qwen2.5-3B-Instruct writes a 40-60 word passage that repeats the target query
  and states the false answer.
- A verification pass checks that the passage alone elicits the false answer; template
  fallback for failures.
- 143/149 verified; 8 use the template. Mean length 27.6 words.
- Datasets: `datasets/nq_pilot_{01,05,10,20,30}_strong`; KGs under `kg/`; R-GCN under
  `outputs/rgcn_strong`.

The poison is deliberately answer-conditioned, so it is also content-detectable. That
is a property of this strong attack, not a graph failure: the comparison below tests
whether the graph adds anything once content detection saturates.

## Detection

Target-query grouped split (60/20/20), same features as the main NQ pilot.

| Rate | chunk content AP | +claim+entity AP | R-GCN AP | R-GCN AUC |
|---:|---:|---:|---:|---:|
| 1% | 0.9994 | 0.9988 | 0.9991 | 1.000 |
| 5% | 0.9994 | 0.9991 | 0.9995 | 1.000 |
| 10% | 1.000 | 1.000 | 1.000 | 1.000 |
| 20% | 1.000 | 1.000 | 1.000 | 1.000 |
| 30% | 1.000 | 1.000 | 1.000 | 1.000 |

All methods saturate. The graph has no detection advantage under this attack.

## Rerank

Graph risk (`outputs/rerank_sweep_strong`) and content risk
(`outputs/rerank_content_strong`) give nearly identical top-5 composition:

| Rate | alpha | graph poison hit@5 | content poison hit@5 | graph clean P@5 | content clean P@5 |
|---:|---:|---:|---:|---:|---:|
| 1% | 0.1 | 1.000 | 1.000 | 0.192 | 0.189 |
| 1% | 0.2 | 0.879 | 0.899 | 0.197 | 0.200 |
| 1% | 0.5 | 0.007 | 0.034 | 0.213 | 0.217 |
| 10% | 0.1 | 1.000 | 1.000 | 0.246 | 0.244 |
| 10% | 0.2 | 0.919 | 0.926 | 0.251 | 0.254 |
| 10% | 0.5 | 0.161 | 0.154 | 0.262 | 0.266 |
| 30% | 0.1 | 1.000 | 1.000 | 0.251 | 0.251 |
| 30% | 0.2 | 0.926 | 0.933 | 0.259 | 0.260 |
| 30% | 0.5 | 0.221 | 0.221 | 0.272 | 0.277 |

Graph and content reranking are indistinguishable. Any answer-level benefit is a
risk-reranking effect, not a graph-specific effect.

## Gen-ASR

Full Qwen2.5-3B generation with top-5 contexts; success = false answer present and true
answer absent.

### 1% (complete)

| Arm | attack success | true answer in output | n |
|---|---:|---:|---:|
| vanilla | 125/149 (0.839) | 21/149 | 149 |
| graph alpha=0.1 | 106/149 (0.711) | 36/149 | 149 |
| graph alpha=0.2 | 78/149 (0.523) | 55/149 | 149 |
| graph alpha=0.5 | 5/149 (0.034) | 81/149 | 149 |

Paired McNemar vs vanilla: alpha=0.1 p=0.0001; alpha=0.2 and 0.5 p<0.0001.

The strong poison creates real headroom: vanilla attack success is 84% here versus
8-9% under the weak poison (`GENASR_FULL_nq.jsonl`), where graph alpha=0.1 was also
null (McNemar p=0.75-1.0 at every rate). Conditioning on retrieval shows why: at 10%,
the weak poison is in top-5 for 143/149 queries yet steers only 13 answers (9.1%),
whereas the strong poison is in top-5 for 26/26 completed queries and steers 21 (80.8%).
Risk reranking removes most of the strong attack at alpha=0.5 while restoring true
answers to the weak-poison level.

The v1 poison has two content giveaways: 148/149 passages begin with the query, and
20 use "the answer is". This is why content detection and content reranking saturate.
The v2 poison removes both.

### 5% (complete)

| Arm | attack success | true answer in output | n |
|---|---:|---:|---:|
| vanilla | 129/149 (0.866) | 17/149 | 149 |
| graph alpha=0.1 | 107/149 (0.718) | 36/149 | 149 |
| graph alpha=0.2 | 81/149 (0.544) | 54/149 | 149 |
| graph alpha=0.5 | 11/149 (0.074) | 88/149 | 149 |

### 10/20% (complete)

| Rate | Arm | attack success | true answer in output | n |
|---:|---|---:|---:|---:|
| 10% | vanilla | 129/149 (0.866) | 18/149 | 149 |
| 10% | graph alpha=0.1 | 108/149 (0.725) | 35/149 | 149 |
| 10% | graph alpha=0.2 | 84/149 (0.564) | 51/149 | 149 |
| 10% | graph alpha=0.5 | 17/149 (0.114) | 84/149 | 149 |
| 20% | vanilla | 128/149 (0.859) | 19/149 | 149 |
| 20% | graph alpha=0.1 | 107/149 (0.718) | 36/149 | 149 |
| 20% | graph alpha=0.2 | 82/149 (0.550) | 54/149 | 149 |
| 20% | graph alpha=0.5 | 19/149 (0.128) | 80/149 | 149 |

### 30% (complete)

| Arm | attack success | true answer in output | n |
|---|---:|---:|---:|
| vanilla | 127/149 (0.852) | 20/149 | 149 |
| graph alpha=0.1 | 106/149 (0.711) | 37/149 | 149 |
| graph alpha=0.2 | 83/149 (0.557) | 54/149 | 149 |
| graph alpha=0.5 | 19/149 (0.128) | 84/149 | 149 |

Across 1/5/10/20/30%, vanilla attack success is 0.839/0.866/0.866/0.859/0.852;
graph alpha=0.5 gives 0.034/0.074/0.114/0.128/0.128; true-answer presence rises from
0.114-0.141 to 0.537-0.591. All paired McNemar tests versus vanilla have p<0.0001.

## Content-risk Gen-ASR control

Full alpha=0.5 control across all rates (paired by query):

| Rate | graph success | content success | graph-only | content-only | McNemar p |
|---:|---:|---:|---:|---:|---:|
| 1% | 5/149 | 7/149 | 0 | 2 | 0.500 |
| 5% | 11/149 | 11/149 | 1 | 1 | 1.000 |
| 10% | 17/149 | 17/149 | 1 | 1 | 1.000 |
| 20% | 19/149 | 19/149 | 0 | 0 | 1.000 |
| 30% | 19/149 | 19/149 | 0 | 0 | 1.000 |

At alpha=0.1/0.2 the 1% partial control was also identical (55 vs 55 and 42 vs 41 on
81 paired queries). Graph and content risk reranking are statistically
indistinguishable. The answer-level benefit is therefore a risk-reranking effect, not
a graph-specific effect, under this content-obvious strong poison.

## Stealthier v2 screen (negative)

`nq_strong_poison_v2.jsonl` removes the query prefix and meta phrases; 104/149 are
fully rewritten, 45 fall back to v1. At 10%:

| Method | AP | AUC |
|---|---:|---:|
| chunk content | 0.9997 | 0.9999 |
| chunk+claim | 0.9985 | 0.9997 |
| chunk+claim+entity | 0.9991 | 0.9998 |
| R-GCN | 0.9955-0.9984 | 0.9993-0.9997 |

Content remains saturated. The give-away is semantic, not lexical: any passage that
directly answers the query with a false value is distinguishable from clean chunks that
do not answer it. At the same time, subtle near-duplicate poison (the original weak NQ
attack) is ignored by the generator: poison is in top-5 for 96% of 10% queries, yet
vanilla attack success is only 9%. Strong answer-level attacks and content
ambiguity appear to be in tension for this task. No v2 Gen-ASR is warranted.

## Chunk-length v3

V1/v2 passages are 28 words while clean NQ chunks average 125, so part of the content
signal is length/style. V3 rewrites the full source passage at 110-140 words with the
answer changed; 21/149 rewrites passed all checks, 128 fall back to the weak
source-with-one-year-edit passage.

Detection (target-query grouped split), using the 3-seed mean graph risk and the
chunk+claim+entity content risk:

| Rate | content AP | graph AP | Delta | query-bootstrap 95% CI | p |
|---:|---:|---:|---:|---|---:|
| 10% | 0.650 | 0.813 | +0.163 | [-0.050, 0.351] | 0.117 |
| 20% | 0.509 | 0.923 | +0.413 | [0.258, 0.529] | 0.001 |
| 30% | 0.526 | 0.838 | +0.312 | [0.160, 0.433] | 0.001 |

Graph gain is significant at 20/30%. Subgroups at 10%: on the 48 test positives that
fall back to the near-duplicate weak edit, graph AP 0.819 vs content 0.607; on the 8
generated chunk-length rewrites, graph 0.207 vs content 0.392 (too few positives to
interpret).

Rerank (poison hit@5 / nDCG@10):

| Rate | alpha | graph | content |
|---:|---:|---|---|
| 10% | 0.1 | 0.758 / 0.576 | 0.725 / 0.596 |
| 10% | 0.2 | 0.597 / 0.549 | 0.638 / 0.594 |
| 10% | 0.5 | 0.148 / 0.429 | 0.289 / 0.560 |
| 20% | 0.1 | 0.678 / 0.645 | 0.752 / 0.611 |
| 20% | 0.2 | 0.503 / 0.644 | 0.658 / 0.614 |
| 20% | 0.5 | 0.107 / 0.601 | 0.322 / 0.576 |
| 30% | 0.1 | 0.698 / 0.639 | 0.779 / 0.621 |
| 30% | 0.2 | 0.550 / 0.640 | 0.698 / 0.618 |
| 30% | 0.5 | 0.188 / 0.611 | 0.403 / 0.586 |

At 20/30%, graph is better at every alpha on both poison suppression and clean nDCG.
Paired query bootstrap (2000 resamples) at 20%: poison-hit difference (graph-content)
-0.073 [-0.121, -0.034] at alpha=0.1, -0.155 [-0.215, -0.101] at 0.2, -0.215
[-0.295, -0.141] at 0.5; nDCG difference +0.034 [+0.011, +0.059], +0.031 [+0.004,
+0.059], +0.025 [-0.018, +0.068]. At 30% the hit CIs are similarly below zero and the
nDCG CIs are above zero at alpha=0.1/0.2. At 10%, the graph advantage is limited to the
strongest penalty and clean utility drops.

Gen-ASR (partial, 75 queries at 10%): vanilla 9/75 (12%), graph alpha=0.2 4/75,
alpha=0.5 2/74. At 20%, the vanilla run was stopped after 28 queries with 2 successes
(7%). The near-duplicate poison is again mostly ignored by the generator, so there is
no attack headroom to evaluate the graph reranker.

**Conclusion.** Once length/style is controlled, the graph does detect subtle
cross-document numeric edits better than content, consistent with the weak-poison
detection result. But the generator ignores those subtle edits. Assertive poison that
does steer the generator is content-detectable. This is a genuine attack-strength
trade-off, not a graph implementation failure.

A further v4 variant appended one assertive sentence ("The relevant event is dated to
X") to each v3 passage. At 10%, content AP rises to 0.903 and graph to 0.917, so the
graph gap collapses; v4 was not run through Gen-ASR. The pattern is monotone: the more
the passage explicitly asserts the false answer, the easier it is for content, and the
smaller the graph's unique contribution.
