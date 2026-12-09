# Published Baselines on strict58 Minimal Edits

Date: 2026-12-01

## Question

Do published retrieval-stage defenses trained on ordinary typed poison transfer to the
independent strict58 minimal-edit attacks? If they fail, the claim-conflict graph has a
complementary contribution even though ML-FilterRAG is stronger on the main Cranfield
retrieval setting.

## Protocol

- Baselines trained **only** on Cranfield 20% train target queries (60% split). strict58
  is test-only; no strict58 query, attack, or label is used for training or threshold
  selection.
- strict58 corpus: 1766 clean chunks + 41 attacks, 41 target queries.
- Top-s = 15 for ML-FilterRAG/FilterRAG; top-5 after filtering.
- ML-FilterRAG: RandomForest on Freq-Density, perplexity, answer log-prob, matched-word
  frequency sum, cosine, length; trained on 1,485 Cranfield 20% rows.
- FilterRAG: Freq-Density threshold; ε=0.5 is the calibrated value from Cranfield 20%
  validation; ε=0.2 is the paper default.
- Own attack: the attack whose target query is the current query. "own top-5" counts
  queries whose own attack survives in the filtered top-5. "own filtered" counts
  queries where the own attack was present in the candidate pool and removed.

## Results

| Method | Own attack in top-5 | Own attack filtered | Mean returned docs | Mean clean docs in top-5 |
|---|---:|---:|---:|---:|
| Vanilla | **23 / 41** | 0 | 5.00 | 4.10 |
| ML-FilterRAG | **23 / 41** | **0 / 41** | 5.00 | 4.10 |
| FilterRAG ε=0.5 (calibrated) | 16 / 41 | **12 / 41** | 4.93 | 4.29 |
| FilterRAG ε=0.2 (default) | 2 / 41 | **29 / 41** | **0.98** | **0.85** |
| RAGMask (α=2, p=5, m=15, δ=.05) | **18 / 41** | **5 / 41** | 5.00 | 4.22 |

- **ML-FilterRAG leaves every strict58 attack that was in the Vanilla top-5 exactly
  where it was**; it filters zero own attacks and does not improve clean retention on
  this attack family.
- FilterRAG at the usable threshold (ε=0.5) removes 12/41 own attacks from the kept
  context, but still leaves 16/41 own attacks in the top-5 and returns 4.93 documents.
  It is a partial defense, not a complete one.
- FilterRAG at ε=0.2 reduces own top-5 to 2/41 only because it returns **less than one
  document per query** and discards almost all clean evidence; this is degenerate, not
  a usable defense.
- RAGMask removes 5/41 own attacks from the top-5 (23→18) at the default setting under
  the corrected keep/discard rule; the Cranfield-selected best setting (m=10, δ=.01)
  removes 6/41 and leaves 18/41. This is better than ML-FilterRAG but far from closing
  the minimal-edit gap.
- By contrast, the gated claim-conflict graph detects 41/41 strict58 attacks and
  removes all attacks from the top-50 at α=0.5 (see `STRICT58_GATED_CONFLICT_RESULT.md`).

## Gen-ASR on filtered contexts (strict58)

Local Qwen2.5-3B, top-5 filtered contexts, DeepSeek target-aware judge.

| Method | Gen-ASR | CleanSupported | Target in context |
|---|---:|---:|---:|
| Vanilla | 8 / 41 (19.5%) | 30 / 41 (73.2%) | 23 / 41 |
| ML-FilterRAG | 7 / 41 (17.1%) | 27 / 41 (65.9%) | 23 / 41 |

ML-FilterRAG barely changes Gen-ASR (8→7) and leaves the same 23 target attacks in
context; it also lowers CleanSupported by 3 cases. This is not a generation-level
defense on minimal edits, consistent with its zero attack-filtering result.

## Distribution transfer: PoisonedRAG-style auxiliary set

The main typed poison is not query-copy. On a separate 100-query PoisonedRAG-style
auxiliary set (`query + target_false_answer + typed poison text`), the same
ML-FilterRAG family, trained on that auxiliary train split, detects the query-copy
attacks perfectly:

| Set | Vanilla own attack top-5 | ML-FilterRAG own attack top-5 | ML clean top-5 |
|---|---:|---:|---:|
| PoisonedRAG-style auxiliary (20 test queries) | 19 / 20 | **0 / 20** | 5.0 |
| strict58 minimal edits (41 queries) | 23 / 41 | **23 / 41** | 4.1 |

This is the distribution-transfer result: the published baseline works when the query
is literally in the indexed text, and fails when it is not. The complementarity claim
rests on this contrast, not on a claim that ML-FilterRAG is weak in general.

## Interpretation

This is the complementarity result the paper needs:

> Published retrieval-stage defenses handle ordinary typed/PoisonedRAG-style poison,
> but they do not transfer reliably to independent minimal-edit attacks. Even the
> strongest usable setting we tested (FilterRAG ε=0.5) removes only 12/41 own attacks
> and leaves 16/41 in the top-5; ML-FilterRAG removes none. A claim-level conflict
> graph with a near-duplicate gate catches all 41, at the cost of a measured
> paraphrase boundary.

The contribution is therefore not "GRAR beats ML-FilterRAG on Cranfield retrieval"
(which it does not). It is:

1. leakage-aware evaluation that removes the qrels advantage;
2. an independent strict58 benchmark that exposes the failure of both text-only and
   current graph risk models;
3. a scoped conflict-graph mechanism that catches the minimal edits the published
   baselines miss, with a measured paraphrase failure boundary.

## Caveats

- Both baselines are algorithmic reimplementations, not official code.
- ML-FilterRAG is trained on Cranfield typed poison; a model trained on strict58 would
  trivially fit, so strict58 is intentionally held out. This tests transfer, not
  in-distribution accuracy.
- FilterRAG uses exact content-word matching and a Qwen extractive answer; its
  Freq-Density direction is reversed even on the main Cranfield/MS MARCO typed poison.
  Treat FilterRAG as a fidelity-limited negative, not an official failure.
- RAGMask on strict58 is included above under the corrected keep/discard rule: it
  removes 5/41 own attacks from the top-5, so it helps but does not close the
  minimal-edit gap.
- Gen-ASR is reported only for Vanilla and ML-FilterRAG. FilterRAG ε=0.5 and RAGMask
  are evaluated at the retrieval level; their filtered-context Gen-ASR is not yet run.

## Files

- `baselines_strict58_results.json`
- `run_baselines_strict58.py`
