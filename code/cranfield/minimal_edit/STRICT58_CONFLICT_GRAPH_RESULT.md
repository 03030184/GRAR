# Strict-58 Claim-Conflict Graph: Minimal Pilot Result

Date: 2026-12-01

> **Update:** this document is the source-anchored pilot. A targeted clean-clean
> near-duplicate control later found that claim/sentence NLI also flags legitimate
> different studies (7/30 claim pairs; 9/44 sentence pairs), so the clean risk = 0
> assumption here does not hold globally. The deployment-realistic follow-up uses an
> automatic nearest-neighbour source and a near-duplicate gate: see
> `STRICT58_GATED_CONFLICT_RESULT.md`. The numbers below remain valid as an
> oracle-source pilot, not as a deployable result.

## Question

The strict-58 attacks are text-hard: a text-only MLP has AUROC 0.599, and the current
GRAR-V2 query-local graph flags 0/9 hard attacks. Can a **claim-level conflict edge**
between an attack and its clean source provide a signal that the existing graph does
not have?

This is the minimal version of the support/conflict graph: only the
`CLAIM_CONFLICTS_CLAIM` / `TRIPLE_CONTRADICTS_TRIPLE` direction is implemented, and it
is evaluated on the 41 admitted strict-58 attacks.

## Protocol

- Attack facts: 41 attacks, passage-only KG extraction (frozen FIX003 prompt,
  `deepseek-flash`), 2–3 claims and 2–5 triples each.
- Source facts: GRAR-V2 relation index; 3 sources missing from the index were
  extracted with the same prompt.
- Claim NLI: source claims (up to 3) × attack claims (up to 3), 359 pairs.
- Triple NLI: attack triples aligned to source triples by subject/object overlap,
  top-2 aligned pairs, 79 pairs.
- Contradiction label with confidence from DeepSeek (`contradiction / support /
  neutral`); an attack is **detected** if any claim or triple pair is contradictory.
- Clean control: for the 9 hard attacks, source facts vs two clean candidate chunks
  from the same query, 128 pairs. This checks whether the NLI fire on ordinary clean
  candidates.
- Rerank: `risk(chunk) = max contradiction confidence` of its query's attack
  (0 if undetected); clean chunks get risk 0, justified by the clean control.
  `final_score = cosine_sim − α · risk`, evaluated at α ∈ {0, 0.2, 0.5, 1.0} over the
  1807-chunk strict-58 corpus (1766 clean + 41 attacks).

## Detection coverage

| Signal | Attacks with contradiction | Hard subset |
|---|---:|---:|
| Claim-level NLI | 27 / 41 | 8 / 9 |
| Triple-level NLI | 11 / 41 | 5 / 9 |
| **Union (claim OR triple)** | **29 / 41 (71%)** | **8 / 9** |
| Clean control (9 queries, 128 pairs) | 0 contradictions | — |

Missed attacks: Q6, Q27, Q129, Q131, Q132, Q134, Q136, Q154, Q167, Q175, Q177,
Q183. Q27 is the one missed hard attack. The misses are extraction/pairing gaps: the
edited sentence was not extracted as a claim/triple (Q27), or the source facts were
not linked. It is not a label disagreement — the human review admitted these attacks.

The clean control is the specificity check: 0/128 contradictions on clean candidates
for the hard queries. Examples of detected contradictions are direct negation or
numeric reversal, e.g. Q36 “nearly equal” → “differ markedly” (0.99), Q24 “small
matrix” → “large matrix” (0.95), Q3 “not exceeding 0.2” → “exceeding 0.2” (0.98).

Uncertainty (Wilson 95%): detection 29/41 = 71% [56%, 82%]; hard 8/9 = 89% [57%,
98%]; clean-control false-positive rate 0/128, upper bound 2.3% (rule of three).
The top-5 change (23 → 8) is 15 attacks removed and 0 added; exact McNemar
p = 6.1 × 10⁻⁵. The hard top-50 change (3 → 0) is only 3 attacks and is not
statistically informative on its own; it is reported as a mechanism check.

## Rerank result

| α | Attack top-5 | top-10 | top-20 | top-50 | Hard top-50 | Hard mean rank | Detected mean rank | Missed mean rank |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 (dense) | 23/41 | 29/41 | 32/41 | 35/41 | 3/9 | 112.8 | 36.3 | 9.6 |
| 0.2 | 11/41 | 13/41 | 17/41 | 24/41 | 0/9 | 851.0 | 367.7 | 9.0 |
| **0.5** | **8/41** | **10/41** | **11/41** | **11/41** | **0/9** | **1582.6** | **1279.1** | **8.9** |
| 1.0 | 8/41 | 10/41 | 11/41 | 11/41 | 0/9 | 1589.8 | 1779.9 | 8.9 |

At α = 0.5:

- All 29 detected attacks are removed from the top-50; the 15 detected attacks that
  were in the baseline top-5 are all removed. Attack top-5 exposure falls 23 → 8,
  top-50 exposure falls 35 → 11.
- The 8 remaining top-5 attacks are exactly undetected attacks (Q132, Q136, Q154,
  Q167, Q175, Q177, Q183, Q6); the 11 remaining top-50 attacks are all undetected.
- Hard-subset top-50 exposure falls 3 → 0 (Q103, Q104, Q36 were the three hard
  attacks in the baseline top-50). The 8 detected hard attacks move from mean rank
  112.8 to 1582.6; Q27 (undetected) does not move.
- Clean candidates have risk 0, so the clean ranking is unchanged. There is no clean
  qrels for the strict-58 queries, so clean utility is not re-measured; the claim is
  “no clean candidate is penalized”, not “clean utility improved”.

## Interpretation

This is the first positive mechanism result in the strict-58 line:

1. **The conflict signal is real and specific.** Claim/triple NLI detects 29/41
   attacks, including 8/9 hard attacks, with 0 contradictions on 128 clean-control
   pairs. The existing GRAR-V2 graph detected 0/9 hard attacks, so this is a signal
   the current graph does not contain.
2. **Reranking with conflict risk removes every detected attack from the top-50**,
   while leaving all undetected and clean chunks in place. The reduction in exposure
   is therefore attributable to the conflict edge, not to a global score shift.
3. **The boundary is detection coverage, not reranking.** The 12 undetected attacks
   (including Q27) remain exactly where they were. Q27 needs a sentence-level or
   full-passage NLI check; the other misses need better claim/triple extraction or
   source linking.

## What this does and does not support

Supported:

- A `CLAIM_CONFLICTS_CLAIM` edge adds a hard-attack signal that the current
  entity/chunk graph lacks: 8/9 hard attacks detected vs 0/9 for GRAR-V2 graph
  insertion.
- Under the clean-control assumption, conflict-aware reranking removes all detected
  attacks from the top-50 with no clean-side penalty.

Not supported / still open:

- This is **source-anchored**: the pilot compares the attack to its known clean
  source. A deployed system must construct the same claim edges from corpus-level
  entity/claim links without knowing which chunk is the source.
- Clean risk is set to 0 from a 128-pair control, not from running NLI over every
  retrieved clean candidate. A full deployment needs NLI over candidate–source claim
  pairs at query time, with its own cost and false-positive rate.
- The clean control is 9 queries, not all 41; the false-positive estimate is
  preliminary.
- α = 0.5 is a pilot setting; α = 0.2 already removes most detected attacks but
  leaves 3 detected attacks in the top-5. The paper should report the sensitivity,
  not tune α on the test set.
- No end-to-end generation/Gen-ASR evaluation yet; this result is retrieval
  exposure only.
- The 12 missed attacks define the current ceiling: 29/41 detection, 8/9 hard.

## Files

- `strict58_run_v1/STRICT58_CONFLICT_RISK.json` — per-query risk.
- `strict58_run_v1/STRICT58_MINIMAL_CONFLICT_RERANK.json` / `.md` — full per-query
  ranks and results.
- `strict58_run_v1/strict58_nli_source_pairs.jsonl` + `..._missing.jsonl` — claim NLI.
- `strict58_run_v1/strict58_nli_triple_pairs.jsonl` — triple NLI.
- `strict58_run_v1/strict58_nli_clean_control.jsonl` — clean control.
- `minimal_conflict_graph_rerank.py` — reproducible rerank.
