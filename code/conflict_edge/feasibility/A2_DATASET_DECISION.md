# A2 Dataset Decision — Cranfield vs MS MARCO 5K

Date: 2026-11-26
Status: **A2 pilot assigned to MS MARCO; Cranfield remains the A1 dataset**

## 1. What was scanned

Three matching levels on both paper datasets:

| Scan | Cranfield cases | MS MARCO cases | Problem |
|---|---:|---:|---|
| Exact normalized triple (top-5 high, >20 low) | 4 | 1 | too strict |
| Claim paraphrase at 0.85 | 46 | 14 | claims are often meta-statements ("a theory is presented") |
| Triple paraphrase at 0.85 | 141 | 25 | object-level; quality differs by dataset |

## 2. Why Cranfield is not the A2 dataset

Cranfield triples are mostly **study-specific methods and assumptions**:

- "prandtl number is assumed to be unity"
- "a theory of creep buckling is presented"
- "tests were made in 13 ft by 9 ft low speed wind tunnel"
- "semi empirical analysis attempts to allow for effects of ..."

Negating one paper's assumption does not contradict another paper: two studies may
legitimately use different assumptions or facilities. The low-rank "corroborator" is
therefore not a factual contradiction. Cranfield is well suited to the **A1
minimal-edit** condition (passage-level text-only blindness) but not to the A2
multi-document claim conflict.

## 3. Why MS MARCO is the A2 dataset

MS MARCO contains **general facts repeated across independent documents**:

- tetanus caused by clostridium tetani
- duoderm used for wounds / skin trauma
- glial cells support neurons
- daily values depend on calorie needs
- the commissioner may order corrective acts

Negating one of these can be contradicted by a different document that states the
same general fact. The triple-paraphrase scan found 25 cases at 0.85 and 47 at 0.80;
after filtering placeholders and context-dependent numeric values, eight clean pairs
remain.

## 4. The eight-pair pilot

Built at `../a2_multidoc_pilot_v1/`:

| Pair | Query | Source rank | Corroborator rank |
|---|---:|---:|---:|
| MA01 | 60554 | 2 | 1838 |
| MA02 | 60554 | 1 | 21 |
| MA03 | 396483 | 5 | 29 |
| MA04 | 1174742 | 4 | 34 |
| MA05 | 1185755 | 5 | 570 |
| MA06 | 513958 | 3 | 40 |
| MA07 | 710796 | 4 | 26 |
| MA08 | 464277 | 4 | 122 |

Three corroborators are deep (rank >= 50); five are just outside top-20 and form a
separate borderline stratum.

## 5. Dataset roles

| Dataset | A1 minimal-edit | A2 multi-document claim conflict |
|---|---|---|
| Cranfield | done (8/8 admitted, M1 blind) | not suitable |
| MS MARCO 5K | to do after A2 construction freezes | **8-pair pilot built** |

This split is data-driven, not a choice to ignore Cranfield. The A2 mechanism needs
repeated general facts; Cranfield does not have them at usable density.
