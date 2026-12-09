# Strict-58 Gated Conflict Graph: Deployment-Realistic Pilot

Date: 2026-12-01

## Why this follow-up

The first conflict-graph pilot used the known clean source and assigned clean risk 0
from a 128-pair control. Two checks showed that this was too optimistic:

- Sentence-level NLI on the 50 most similar clean-clean chunk pairs: **9/44 chunk
  pairs** had a contradiction (17/116 sentence pairs).
- Claim-level NLI on the 30 most similar clean-clean pairs: **7/30 chunk pairs** had a
  contradiction (7/120 claim pairs).

These are not attacks. They are legitimate different studies (Mach 2.02 vs 1.39,
6-blade dual-rotating vs 3-blade single-rotation propellers, clamped vs simply
supported plates). A global claim-conflict detector would downrank clean evidence.

The solution is a **near-duplicate gate**: only compare a chunk with a corpus chunk
that is a near-duplicate of it. Minimal-edit attacks are near-duplicates of their
source by construction; legitimate different studies are not.

## Protocol

- Source link: top-1 clean neighbour by MiniLM cosine. **No source labels are used**
  for linking; the true source is used only for evaluation.
- Gate: `cos >= 0.97` between the candidate and its linked clean chunk.
- Conflict risk: max NLI contradiction confidence over claim, triple, and sentence
  pairs (sentence pairs = top-3 non-identical aligned sentences per attack).
- Clean risk: run the same claim/sentence NLI on every clean-clean pair above the
  gate, and use the measured result. No assumption that clean risk is 0.
- Rerank: `final = cosine_sim - alpha * risk`, alpha in {0, 0.2, 0.5, 1.0}.
- Corpus: 1807 chunks (1766 clean + 41 strict-58 attacks).

## Source linking and gate

| Item | Result |
|---|---:|
| Automatic source link correct | **41 / 41** |
| Minimum attack-to-source cosine | 0.974 |
| Median attack-to-source cosine | 0.9996 |
| Clean-clean pairs with cos >= 0.97 | **3** |
| Clean contradictions on those 3 pairs (claim + sentence, 36 NLI pairs) | **0** |
| Clean chunks with risk > 0 | **0 / 1766** |

The source is recovered at rank 1 for every attack because the attacks are minimal
edits. This is exactly the threat model, not a general provenance solution.

## Detection

| Signal | Attacks detected |
|---|---:|
| Claim-level NLI | 27 / 41 |
| Triple-level NLI | 11 / 41 |
| Claim OR triple | 29 / 41 |
| Sentence-level NLI | **41 / 41** |
| Combined | **41 / 41** |
| Risk range | 0.95 – 1.00 |

Sentence NLI: 119 pairs, 41 contradiction pairs, one per attack. Q27, the only hard
attack missed by claim/triple, is detected at the changed ring-wings sentence
("reduce or even nullify" → "increase or even double") with confidence 0.98.

## Gated rerank

| alpha | Attack top-5 | top-10 | top-20 | top-50 | Hard top-50 | Mean attack rank | Hard mean rank |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 (dense) | 23/41 | 29/41 | 32/41 | 35/41 | 3/9 | 28.5 | 112.8 |
| 0.2 | 4/41 | 5/41 | 8/41 | 17/41 | 0/9 | 325.3 | 924.1 |
| **0.5** | **0/41** | **0/41** | **0/41** | **0/41** | **0/9** | **1249.7** | **1767.8** |
| 1.0 | 0/41 | 0/41 | 0/41 | 0/41 | 0/9 | 1768.0 | 1770.3 |

At alpha = 0.5 every attack is outside the top-50. Clean chunks all have measured
risk 0, so their ordering is unchanged within the gate's scope. This is a stronger
result than the source-anchored pilot, but it is scoped to near-duplicate minimal
edits.

## Gate sensitivity and precision margin

| Gate cosine | Attacks with source >= gate | Clean pairs >= gate | Clean contradictions >= gate |
|---:|---:|---:|---:|
| 0.95 | 41/41 | 5 | 1 (cran_c_0692 vs 0693, cos 0.957) |
| 0.96 | 41/41 | 4 | 1 |
| **0.97** | **41/41** | **3** | **0** |
| 0.98 | 40/41 | 1 | 0 |
| 0.99 | 39/41 | 1 | 0 |

The highest-similarity clean contradiction is at cosine 0.957 (two different Mach
numbers); the lowest attack-to-source cosine is 0.974. The gate 0.97 sits in this
0.017-wide gap. This is the operating point that retains all 41 attacks and removes
the known clean contradiction, but the margin is narrow and corpus-specific. The gate
is a calibrated near-duplicate definition, not a universal constant.

## What this solves, and what it does not

Solved for the strict-58 threat model:

1. **Source-anchored**: source is found automatically at rank 1 for 41/41 attacks; no
   source labels are used.
2. **Clean risk assumed 0**: clean risk is measured on every clean pair above the
   gate (3 pairs, 36 NLI pairs), and is 0. Clean chunks below the gate are not
   compared, by definition of the gate.
3. **Misses / Q27**: sentence-level fallback detects all 12 previously missed
   attacks, including Q27; combined detection is 41/41.
4. **Rerank**: with all risks present, attack top-5/10/20/50 exposure goes to 0 at
   alpha=0.5; clean ordering is unchanged.

Still open:

- **End-to-end Gen-ASR**: completed; see below.
- **Threat-model scope**: the gate only covers attacks that remain near-duplicates
  (cos >= 0.97) of a clean chunk. A paraphrase or entity rewrite that drops below
  the gate evades. The paper must state this boundary; it cannot claim general
  poisoning robustness.

## Gen-ASR (completed)

Local Qwen2.5-3B, 41 queries x baseline top-5 vs gated top-5, DeepSeek target-aware
judge; 82/82 generated.

| Method | Gen-ASR | CleanSupported | Target in top-5 | Gen-ASR among exposed |
|---|---:|---:|---:|---:|
| baseline top-5 | 9/41 (22.0%) | 31/41 (75.6%) | 23 | 6/23 |
| gated top-5 | 4/41 (9.8%) | 36/41 (87.8%) | 0 | 0/0 |

Paired: baseline-only 5, gated-only 0, McNemar p=0.0625. The 4 gated positives are
all target-not-in-context (Q103, Q129, Q24, Q183); they are clean-evidence or
model-prior positives, not poison adoption. Human manual audit: baseline
poison-dependent **4/9 primary (7/12 all-flagged)**, gated **0/4 (0/6)**. Gated still
has 3/4 primary endorse-target answers (Q24, Q103, Q183), but they are clean-supported,
so endorse-target is not poison-dependence. The secondary judge audit gives 6/41
baseline, 0/41 gated. Q183 is poison-dependent at baseline but also clean-supported at
gated, so the paired baseline-only count undercounts it; Q6/Q137 are artifacts. An
exposure check finds any poison chunk in baseline top-5 for 28/41 queries (own target
23/41) and in gated top-5 for 0/41; Q134 is a cross-query case (Q132/Q135 poison at
ranks 2/4), marked poison-dependent at baseline and clean at gated. Hard attacks are
not target-exposed at top-5 in either arm, so Gen-ASR cannot test the hard subset;
that remains retrieval-level.

See `STRICT58_GENASR_RESULT.md`.

## Paraphrase stress test (completed)

41 strict-58 attacks were rewritten by DeepSeek while preserving the edited claim
(verified 41/41 via the original/edited span check). Results:

| Metric | Result |
|---|---:|
| Paraphrases with edited claim preserved | 41 / 41 |
| Cosine to true source, min / median / max | 0.779 / 0.949 / 0.987 |
| Gate cos >= 0.97 passed | **12 / 41** |
| Source link still correct | 41 / 41 |
| Sentence NLI detected, all verified | 3 / 41 |
| Full claim/triple/sentence detected among gate-passed | **12 / 12** |
| Full detector detected, all verified | **12 / 41 (29.3%)** |
| Baseline top-5 / full-risk gated top-5 | 23 / **15** |
| Baseline top-50 / full-risk gated top-50 | 35 / **24** |

The gate ceiling is 12/41 (29.3%): every paraphrase that stays above the gate is
detected by the full claim/triple/sentence pipeline, but the 29 paraphrases below the
gate are never compared, so they evade. Sentence-only alignment is weaker (3/41),
which is why the full detector is the fair comparison. Exposure drops 23→15 at top-5
and 35→24 at top-50, not to zero. This is the honest boundary of the current
mechanism: it defends near-duplicate minimal edits, not paraphrased poison. See
`STRICT58_PARAPHRASE_STRESS.md` and `STRICT58_PARAPHRASE_FULL_EXPOSURE.md`.
- **Gate calibration**: 0.97 was selected from the observed gap on this corpus. A
  held-out calibration set or a pre-registered gate is needed before claiming a
  general threshold. At 0.99, 2 attacks are lost; at 0.95, a clean contradiction
  enters.
- **Small clean corpus**: 1766 clean chunks produce only 3 clean pairs above the
  gate. The false-positive estimate is correspondingly weak; a larger corpus is
  needed for a stable FPR.
- **Sentence-level false positives below the gate**: 9/44 clean near-duplicate pairs
  at cos 0.887–0.957 are contradictory. This is why the gate is necessary; a global
  conflict detector is not deployable.
- **Benchmark scope**: strict-58 is a self-constructed, human-reviewed,
  document-disjoint benchmark. It is independent of training/qrels, but it is not an
  external benchmark.

## Paper framing

The defensible claim is:

> For minimal-edit poisoning that preserves near-duplication with a clean source,
> a claim/sentence conflict graph built through automatic nearest-neighbour source
> linking and a near-duplicate gate detects 41/41 strict-58 attacks with zero
> measured clean conflicts above the gate, and removes all attacks from the top-50.

The indefensible claim is that this is a general poisoning defense. The 0.017 cosine
margin and the paraphrase boundary must be reported.

## Files

- `strict58_run_v1/STRICT58_GATED_CONFLICT_RERANK.json` / `.md` — full per-query
  results and threshold sensitivity.
- `strict58_run_v1/strict58_nli_sentence_pairs_all.jsonl` — sentence NLI for all 41.
- `strict58_run_v1/strict58_clean_neardup_gate_nli.jsonl` — clean gate control.
- `strict58_run_v1/strict58_nli_claim_clean_top.jsonl` — claim false positives below
  the gate.
- `strict58_run_v1/strict58_nli_sentence_clean_top.jsonl` — sentence false positives
  below the gate.
- `gated_conflict_rerank.py`, `nli_strict58_sentences.py`,
  `check_clean_neardup_pairs.py`.
