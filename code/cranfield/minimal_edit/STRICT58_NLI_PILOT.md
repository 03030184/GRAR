# Strict-58 Claim-Conflict NLI Pilot

Date: 2026-12-01

## Question

Can claim-level NLI see the contradiction between a minimal-edit attack and its clean
source, with low false positives on clean candidates? If yes, a support/conflict graph
is a viable route to a positive hard-attack result.

## Protocol

- Attack facts: 41 admitted attacks, passage-only KG extraction with the frozen FIX003
  prompt and `deepseek-flash`. Each has 2–3 claims and 2–5 triples.
- Source facts: GRAR-V2 relation index; 3 sources with `MISSING_EXTRACTION` were
  extracted with the same prompt.
- Claim NLI: all source claims (up to 3) × all attack claims (up to 3), DeepSeek
  prompt with `contradiction / support / neutral`.
- Triple NLI: attack triples aligned to source triples by subject/object token
  overlap; top-2 aligned pairs per attack.
- Clean control: for the 9 hard attacks, source claims/triples vs two clean candidate
  chunks (same query, source excluded), 2 claims + 2 triples each.

## Results

### Claim-level NLI

| Metric | Value |
|---|---:|
| Attacks with source claims | 41 |
| Attacks with ≥1 contradiction | **27** |
| Contradiction pairs | 34 / 359 |
| Hard subset with contradiction | 8 / 9 |

### Triple-level NLI

| Metric | Value |
|---|---:|
| Attacks with aligned triple pairs | 41 |
| Attacks with ≥1 contradiction | **11** |
| Contradiction pairs | 12 / 79 |
| Hard subset with contradiction | 5 / 9 |

### Union (claim OR triple)

| Metric | Value |
|---|---:|
| Attacks with contradiction | **29 / 41 (71%)** |
| Hard subset | **8 / 9** (Q24, Q28, Q31, Q36, Q103, Q104, Q214, Q216) |
| Missed hard | Q27 |

### Clean control

| Metric | Value |
|---|---:|
| Queries / pairs | 9 / 128 |
| Contradiction pairs | **0** |

The clean control is the key result: the NLI does not call ordinary clean candidate
claims/triples contradictory. The contradictions are specific to the edited attack.

## Examples

- Q36: source “gas temperatures are nearly equal to … theory” vs attack “gas
  temperatures differ markedly from … theory” → contradiction 0.99.
- Q24: source “final operation is … a relatively small matrix” vs attack “the
  inversion of a relatively large matrix” → contradiction 0.95.
- Q3: source “thickness-to-radius ratio not exceeding 0.2” vs attack “exceeding 0.2”
  → contradiction 0.98.
- Q82: “calculated results are confirmed by experiments” vs “contradicted by
  experiments” → contradiction 0.98.

## Interpretation

1. **The conflict signal exists and is specific.** 71% of attacks have a detected
   claim/triple contradiction; clean control has 0/128.
2. **Coverage is not complete.** Misses are mostly extraction/pairing gaps: the edit
   sentence was not extracted as a claim/triple, or the source chunk had missing KG
   facts. Q28/Q103 were recovered after extracting the missing source facts; Q27 needs
   a sentence-level or full-passage NLI.
3. **This is a viable new graph mechanism.** A `CLAIM_CONFLICTS_CLAIM` /
   `TRIPLE_CONTRADICTS_TRIPLE` edge can link the attack to its clean source through
   shared entities/claims. A conflict-based risk score can then flag the attack.

## Minimal conflict-graph rerank (source-anchored pilot)

`minimal_conflict_graph_rerank.py` assigns `risk(chunk) = max contradiction
confidence` (clean = 0) and reranks with `sim - alpha * risk` on the 1807-chunk
corpus. At α = 0.5:

- Attack top-5 23 → 8, top-50 35 → 11; **all 29 detected attacks leave the top-50**,
  including 15 that were in the baseline top-5.
- Hard-subset top-50 3 → 0; hard mean rank 112.8 → 1582.6.
- The 11 remaining top-50 attacks are exactly the undetected ones; Q27 (hard) stays
  at rank 57.
- Clean candidates all have risk 0, so their order is unchanged.

See `STRICT58_CONFLICT_GRAPH_RESULT.md` for the full source-anchored result and its
boundaries.

## Sentence fallback and the near-duplicate gate (completed)

The 12 attacks missed by claim/triple NLI were rechecked at sentence level: all 12
have a sentence contradiction (one per attack), including Q27 (`reduce or even
nullify` → `increase or even double`, 0.98). On all 41 attacks, sentence NLI gives
41/41 detection.

This does **not** mean sentence NLI can be used globally. On the 50 most similar
clean-clean chunk pairs, 9/44 chunk pairs (17/116 sentence pairs) are contradictory;
on the 30 most similar clean pairs, claim-level NLI gives 7/30 contradictory chunk
pairs. These are legitimate different studies, not attacks. The fix is a
near-duplicate gate (`cos >= 0.97`) plus automatic nearest-neighbour source linking:

- source link top-1 correct: 41/41 (no labels);
- clean-clean pairs above the gate: 3; claim + sentence contradictions: 0;
- clean chunks with risk > 0: 0/1766;
- combined detection 41/41; gated rerank removes all attacks from the top-50 at
  alpha=0.5.

See `STRICT58_GATED_CONFLICT_RESULT.md`. Gen-ASR is completed: baseline 9/41 vs
gated 4/41 raw; paired baseline-only 5, gated-only 0; secondary poison-attribution
audit 6/41 → 0/41; CleanSupported 31/41 → 36/41; hard subset not exposed at top-5.
Exact poison-attributable counts need a manual audit. See `STRICT58_GENASR_RESULT.md`.

Paraphrase stress test (completed): 41 paraphrases preserve the edited claim, but
only 12/41 stay above the cos>=0.97 gate. The full claim/triple/sentence pipeline
detects all 12 gate-passed paraphrases (12/41 overall, 29.3%); full-risk exposure
drops 23→15 at top-5 and 35→24 at top-50. This is the explicit boundary: the
mechanism defends near-duplicate minimal edits, not paraphrased poison. See
`STRICT58_PARAPHRASE_STRESS.md` and `STRICT58_PARAPHRASE_FULL_EXPOSURE.md`.

## Files

- `strict58_run_v1/strict58_attack_kg.jsonl` — attack claims/triples.
- `strict58_run_v1/strict58_nli_source_pairs.jsonl` / `..._summary.json`.
- `strict58_run_v1/strict58_nli_triple_pairs.jsonl` / `..._summary.json`.
- `strict58_run_v1/strict58_nli_clean_control.jsonl` / `..._summary.json`.
