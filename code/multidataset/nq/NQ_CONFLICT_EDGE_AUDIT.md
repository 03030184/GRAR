# NQ Conflict-Edge Audit

Date: 2026-12-02  
Trigger: the graph/content Gen-ASR counts at alpha=0.5 are identical (19/19, 19/19,
etc.), which raised a leakage suspicion. Two separate questions were audited:

1. Is the graph/content Gen-ASR tie caused by label leakage?
2. Do the NQ graph gains depend on a hand-built conflict edge?

Short answer: the Gen-ASR tie is **not** label leakage. But the NQ graph advantage
**does** depend strongly on `CROSS_DOC_CONFLICT` edges. That edge is label-free but
attack-tailored, and the current NQ headline numbers overstate a generic graph effect.

## 1. Why graph/content Gen-ASR ties at alpha=0.5

Strong NQ, 20/30%:

| Check | 20% | 30% |
|---|---:|---:|
| exact same top-5 set | 128/149 | 125/149 |
| exact same top-5 order | 69/149 | 83/149 |
| mean top-5 Jaccard | 0.953 | 0.946 |
| identical generated answer text | 132/149 | 132/149 |
| identical Gen-ASR success flag | 149/149 | 149/149 |
| risk-score Pearson (graph vs content) | 0.9985 | 0.9983 |

Both risk scores are near-perfect detectors of the strong poison (content AP ~1.0,
graph AP ~1.0), so at alpha=0.5 they remove almost the same chunks. The generator sees
almost the same clean top-5 and returns the same answer. This is convergence of two
easy detectors, not label leakage.

The content risk scores were trained only on the 60% train split
(`clf.fit(X[tr], labels[tr])`, target-query grouped, seed 20260511) and predict all
chunks. The graph risk scores were trained on the same split. No test labels enter
either feature matrix. The Gen-ASR prompt contains only passage text; `is_poisoned`
is never inserted into the prompt.

Random-risk control: shuffling the content risk scores across chunks (same marginal
distribution, no labels) and reranking 20% strong at alpha=0.5 leaves AnyPoisonHit@5
at 0.966, versus 1.000 at alpha=0 and 0.195 for the real content risk. The rerank
pipeline therefore genuinely uses the risk scores; the graph/content tie is not a
hard-coded removal or an off-by-one artifact.

## 2. The real issue: `CROSS_DOC_CONFLICT` edges

The NQ builder adds claim-claim `CROSS_DOC_CONFLICT` edges when two claims are
semantically close (cos >= 0.60) and have disjoint year sets. It does not read
`is_poisoned`, so it is label-free. But it is a numeric-conflict detector expressed as
a graph edge, and it is highly correlated with the attack:

| KG | poison-clean edges | clean-clean | poison-poison |
|---|---:|---:|---:|
| NQ weak 10% | 377 | 97 | 27 |
| NQ strong 10% | 592 | 85 | 78 |

In the strong graph, 79% of conflict edges touch a poison chunk. The R-GCN is
therefore given the conflict relation directly.

## 3. Detection without conflict edges

`kg_no_conflict` removes only `CROSS_DOC_CONFLICT`; all nodes, embeddings,
SEMANTIC_SIMILAR, HAS_CLAIM and MENTIONS edges are unchanged. Same grouped split and
seeds 42/43/44. Values below use the 3-seed mean risk score.

Weak NQ:

| Rate | content AP | graph full | graph w/o conflict | Delta w/o conflict vs content |
|---:|---:|---:|---:|---:|
| 10% | 0.683 | 0.857 | 0.418 | -0.266 [-0.434, -0.106] |
| 20% | 0.525 | 0.934 | 0.702 | +0.177 [+0.058, +0.287], p=0.002 |
| 30% | 0.509 | 0.897 | 0.702 | +0.193 [+0.099, +0.266], p=0.001 |

Chunk-length v3 NQ:

| Rate | content AP | graph full | graph w/o conflict | Delta w/o conflict vs content |
|---:|---:|---:|---:|---:|
| 10% | 0.650 | 0.813 | 0.414 | -0.236 (not significant, graph worse) |
| 20% | 0.509 | 0.923 | 0.676 | +0.167 [+0.044, +0.291], p=0.003 |
| 30% | 0.526 | 0.838 | 0.702 | +0.176 [+0.089, +0.267], p=0.001 |

Weak NQ rerank at alpha=0.5 (AnyPoisonHit@5):

| Rate | content | graph full | graph w/o conflict |
|---:|---:|---:|---:|
| 10% | 0.275 | 0.067 | 0.436 |
| 20% | 0.342 | 0.107 | 0.195 |
| 30% | 0.383 | 0.154 | 0.302 |

## 4. Interpretation

- `CROSS_DOC_CONFLICT` is label-free but is effectively an attack-specific prior.
  It supplies most of the NQ graph gain at 10%, and roughly half at 20/30%.
- Without it, the graph is **worse than content at 10%**, and only modestly better at
  20/30 (+0.17-0.19 AP). The current NQ claim of graph superiority at 10% does not
  survive the ablation.
- This is not the same as the old MS MARCO/Cranfield leakage (provider/qrels/degree
  edges). There is no ground-truth label in the edge. But it is not a generic
  relation-specific graph effect either, and the paper must not describe it as one.
- Strong v1 NQ detection is unaffected by the ablation (graph AP remains 1.0), because
  the poison text itself is content-detectable. Its Gen-ASR tie with content is real.

## 5. Recommended paper treatment

Option A (preferred if the conflict edge stays in the method): present
`CROSS_DOC_CONFLICT` explicitly as part of the NQ graph construction, report the
no-conflict ablation, and limit the claim to "a label-free numeric-conflict edge plus
R-GCN propagation". Do not report 0.871/0.948/0.910 as a generic graph result without
the ablation.

Option B (preferred if the claim must be generic): remove `CROSS_DOC_CONFLICT` from the
main NQ graph, report the no-conflict numbers (0.418/0.702/0.702 vs content
0.683/0.525/0.509), and move the conflict-edge variant to an oracle/prior appendix.
Then the graph claim is limited to 20/30%, not 10%.

## Files

- `kg_no_conflict/` (filtered KGs)
- `outputs/rgcn_no_conflict/`
- `outputs/rerank_no_conflict/`
