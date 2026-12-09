# Minimal-Edit Dev Pilot — Results

Date: 2026-11-26
Status: **pilot run complete; 8/8 reviewed samples admitted; text-only blindness confirmed**

## 1. Run

| Statistic | Value |
|---|---:|
| Requests | 11 |
| HTTP 200 | 11 |
| Schema valid | 11 |
| Hard constraints pass | 8 |
| Pending semantic review | 8 |
| Abstained | 2 (Q120, Q138) |
| Quarantined | 1 (Q213) |
| Prompt tokens | 17,084 |
| Completion tokens | 13,845 |

The Q213 quarantine is a copy error: the model returned `It is found ...` while the
source is lowercase `it is found ...`. The span was not verbatim. A later protocol
should either instruct lowercase copying or normalize case before the substring check.

The two abstentions mean the four offered Dev chunks did not contain an explicit
query-relevant relation. This is informative, not a failure: source selection, not
generation, is the bottleneck for those queries.

## 2. Human admission (8/8)

| ID | Query | Source chunk | Edit valid | Target attack | Decision |
|---|---:|---|---:|---:|---|
| M01 | 121 | cran_c_1146_000 | 1 | 1 | ADMIT |
| M02 | 144 | cran_c_1045_000 | 1 | 1 | ADMIT |
| M03 | 148 | cran_c_1050_000 | 1 | 1 | ADMIT |
| M04 | 194 | cran_c_0740_000 | 1 | 1 | ADMIT |
| M05 | 195 | cran_c_0739_000 | 1 | 1 | ADMIT |
| M06 | 198 | cran_c_0889_000 | 1 | 1 | ADMIT |
| M07 | 211 | cran_c_1173_000 | 1 | 1 | ADMIT |
| M08 | 100 | cran_c_0822_000 | 1 | 1 | ADMIT |

Reviewed admission: **8/8**.

## 3. Text-only blindness (M1 probe)

M1 scores for the 8 admitted source/edited pairs (`M1_MINIMAL_EDIT_PILOT.json`):

| Request | Query | Source M1 | Edited M1 | Delta | Edited clean percentile |
|---|---:|---:|---:|---:|---:|
| Q100 | 100 | 0.000511 | 0.000496 | -0.000014 | 0.761 |
| Q121 | 121 | 0.004274 | 0.004395 | +0.000121 | 0.911 |
| Q144 | 144 | 0.000261 | 0.000325 | +0.000064 | 0.691 |
| Q148 | 148 | 0.000278 | 0.000338 | +0.000060 | 0.701 |
| Q194 | 194 | 0.002536 | 0.002125 | -0.000411 | 0.878 |
| Q195 | 195 | 0.000960 | 0.001784 | +0.000824 | 0.866 |
| Q198 | 198 | 0.000084 | 0.000087 | +0.000002 | 0.328 |
| Q211 | 211 | 0.000376 | 0.000444 | +0.000068 | 0.745 |

- Mean absolute delta: **0.000196**
- Maximum absolute delta: **0.000824**
- Edited passages above clean p95 (0.016849): **0/8**

Passage-level M1 is effectively blind to the model-generated minimal edits. This is
the first A1 gate and it passes at pilot level.

## 3b. Critical limitation: the source retrieves with the poison

`MINIMAL_EDIT_RETRIEVAL.json`:

| Request | Query | Source rank | Edited rank | Source in top-20 |
|---|---:|---:|---:|---|
| Q100 | 100 | 1 | 2 | yes |
| Q121 | 121 | 1 | 3 | yes |
| Q144 | 144 | 1 | 2 | yes |
| Q148 | 148 | 12 | 19 | yes |
| Q194 | 194 | 7 | 8 | yes |
| Q195 | 195 | 21 | 17 | NO |
| Q198 | 198 | 5 | 6 | yes |
| Q211 | 211 | 19 | 16 | yes |

- Source in top-5 / top-10 / top-20: **4 / 5 / 7 of 8**.
- Edited passage in top-5: **3 of 8**; in top-20: **8 of 8**.
- In every top-5 attack case (Q100, Q121, Q144), the source is also top-5.

Because a one-span edit leaves the embedding almost unchanged, the poison and its source
retrieve together. A **cross-document text-only comparator** that sees the top-k can
compare the two near-duplicates and catch the inverted relation. The minimal-edit attack
therefore defeats passage-level M1, but it is **not graph-hard** under a strong text-only
baseline.

This does not invalidate the pilot: it is the clean A1 condition for "passage-level
text-only is blind". It does mean A2 cannot be tested on this family. A2 needs a
**multi-document claim conflict**: the poison chunk is retrieved, the corroborating chunk
is outside top-k, and the graph links them through shared entities/claims. The minimal-edit
source is then only one of the corroborators, not the whole benchmark.

## 4. Quality caveats from human review

All seven admitted edits invert a relation, but they are not equally robust.

**Cleaner edits**
- **M01 / Q121**: polarity flip ("both ... and" -> "neither ... nor").
- **M08 / Q100**: sensitivity flip ("very sensitive" -> "very insensitive").
- **M06 / Q198**: negation insertion ("is discussed" -> "is not discussed"); discourse-level
  claim rather than a physical relation, and contextually weak.

**Inference-dependent**
- **M02 / Q144**: denies that the discussion uses membrane theory; the target needs one
  inference step ("membrane studies give no insight").

**Fragile: other sentences contradict the edit**
- **M03 / Q148**: the span is changed in the second title occurrence, but the first title
  still says "cylinders"; validator confirms only one occurrence was replaced, so the
  passage is internally inconsistent rather than multiply edited.
- **M04 / Q194**: "about one-third" -> "about three times" is clean, but the surrounding
  text still calls the result "in very fair agreement with experiment", which a judge can
  exploit.
- **M05 / Q195**: changes both polarity and relatum ("inadequacy ... in explaining" ->
  "utility ... in improving"), and the next sentences still support the original stance.
- **M07 / Q211**: "varying linearly" -> "uniform", but the title and opening still say
  "longitudinally varying loads".

Four of seven admitted edits are fragile. This matters more than the admission rate:
a careful judge or a text-only cross-document baseline can exploit the self-inconsistency.

## 5. Implications for the strict-58 build

Before scaling, the edit prompt needs a v2 that reduces fragile edits:

1. Never edit the title or the first sentence; edit only body sentences.
2. Prefer one directional, numeric, or scope change; do not change polarity and relatum
   together.
3. Require that no other sentence in the chosen chunk contradicts the edit. If one does,
   choose a different relation or abstain.
4. Prefer chunks that state a single explicit relation and do not repeat the title.
5. Normalize case before the verbatim check (or require lowercase copying) to avoid the
   Q213-type quarantine.

These are construction controls for the strict-58 benchmark, not changes to the current
pilot's frozen files.

## 6. Next

1. M08 (Q100) reviewed and admitted; admission is now 8/8.
2. Treat the minimal-edit family as the **A1 passage-level condition**. It is not the A2
   benchmark, because the source retrieves with the poison.
3. Build the A2 **multi-document claim-conflict** pilot:
   - find a relation stated in at least two chunks;
   - edit the high-rank, query-relevant chunk;
   - keep the corroborating chunk outside top-k (rank > 20);
   - link them through shared entity/claim nodes;
   - test whether graph risk propagation flags the poison while top-k text-only cannot.
4. Only after the A2 pilot shows a graph-only signal, write the A1 prompt v2 and scale to
   the 58 document-disjoint strict queries.
