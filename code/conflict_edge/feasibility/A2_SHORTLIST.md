# A2 Pilot Shortlist — Ten Same-Relation Pairs

These ten pairs are the first-pass object-level shortlist. Each high chunk is in
dense top-5; each low chunk is outside top-20 and from a different document.
The `prelabel` is a first pass, not a substitute for human review.

| Pair | Dataset | Query | High (rank) | Low (rank) | Sim | Low rank >= 50 |
|---|---|---:|---|---|---:|---|
| CT01 | cranfield | 13 | cran_c_0496_000 (1) | cran_c_1397_000 (1121) | 0.883736 | yes |
| CT02 | cranfield | 14 | cran_c_1364_000 (3) | cran_c_0256_000 (37) | 0.939074 | NO |
| CT09 | cranfield | 26 | cran_c_0562_000 (5) | cran_c_0055_000 (55) | 1.0 | yes |
| CT12 | cranfield | 32 | cran_c_0599_001 (5) | cran_c_1112_000 (84) | 0.916045 | yes |
| CT15 | cranfield | 37 | cran_c_0188_000 (2) | cran_c_0179_001 (56) | 0.936285 | yes |
| MT01 | msmarco5k | 60554 | ms5k_c_001474_000 (2) | ms5k_c_003010_000 (1838) | 1.0 | yes |
| MT03 | msmarco5k | 396483 | ms5k_c_000275_000 (5) | ms5k_c_000272_000 (29) | 0.861182 | NO |
| MT06 | msmarco5k | 1174742 | ms5k_c_001142_000 (4) | ms5k_c_001137_000 (34) | 0.932321 | NO |
| MT08 | msmarco5k | 1185755 | ms5k_c_000037_000 (5) | ms5k_c_001542_000 (570) | 0.929797 | yes |
| MT10 | msmarco5k | 60554 | ms5k_c_001476_000 (1) | ms5k_c_001477_000 (21) | 0.983071 | NO |

## Pairs

### CT01 — cranfield — query 13

**Query**: what is the basic mechanism of the transonic aileron buzz .

**High chunk** `cran_c_0496_000` (rank 1, doc 496)

**High triple**: theoretical results show satisfactory agreement with experimental observations

**Low chunk** `cran_c_1397_000` (rank 1121, doc 1397)

**Low triple**: experimental results are in good agreement with theoretical results

- Triple similarity: 0.883736
- Shared entities: theoretical results
- High/low chunk text Jaccard: 0.0833
- Prelabel: 1 — Both triples state theory-experiment agreement for the same study; negating agreement contradicts the low chunk.

---

### CT02 — cranfield — query 14

**Query**: papers on shock-sound wave interaction .

**High chunk** `cran_c_1364_000` (rank 3, doc 1364)

**High triple**: boundary layer separates from the surface ahead of the shock wave

**Low chunk** `cran_c_0256_000` (rank 37, doc 256)

**Low triple**: boundary layer was separated by a shock wave

- Triple similarity: 0.939074
- Shared entities: boundary layer, shock wave
- High/low chunk text Jaccard: 0.1607
- Prelabel: 1 — Both triples state shock-induced boundary-layer separation; high says 'ahead of', low says 'by'. Negating separation contradicts both.

---

### CT09 — cranfield — query 26

**Query**: what is a single approximate formula for the displacement thickness of a laminar boundary layer in compressible flow on a flat plate .

**High chunk** `cran_c_0562_000` (rank 5, doc 562)

**High triple**: prandtl number is assumed to be unity

**Low chunk** `cran_c_0055_000` (rank 55, doc 55)

**Low triple**: prandtl number is assumed to be unity

- Triple similarity: 1.0
- Shared entities: prandtl number, unity
- High/low chunk text Jaccard: 0.1628
- Prelabel: 1 — Exact same relation: Prandtl number assumed unity. Negating it contradicts the low chunk directly.

---

### CT12 — cranfield — query 32

**Query**: to find an approximate correction for thickness in slender thin-wing theory .

**High chunk** `cran_c_0599_001` (rank 5, doc 599)

**High triple**: apparent mass concept applied to slender body theory

**Low chunk** `cran_c_1112_000` (rank 84, doc 1112)

**Low triple**: slender body theory yields apparent mass approximation

- Triple similarity: 0.916045
- Shared entities: slender body theory
- High/low chunk text Jaccard: 0.0909
- Prelabel: 1 — Apparent-mass concept applied to slender-body theory vs slender-body theory yields apparent-mass approximation: same relation.

---

### CT15 — cranfield — query 37

**Query**: are there any theoretical methods for predicting base pressure .

**High chunk** `cran_c_0188_000` (rank 2, doc 188)

**High triple**: semi empirical analysis attempts to allow for effects of mach number reynolds number profile shape and type of boundary layer flow

**Low chunk** `cran_c_0179_001` (rank 56, doc 179)

**Low triple**: theory attempts to allow for effects of mach number reynolds number profile shape and type of boundary layer flow

- Triple similarity: 0.936285
- Shared entities: base pressure, cylindrical sting, inviscid flow calculations, mach number reynolds number profile shape and type of boundary layer flow, reynolds number
- High/low chunk text Jaccard: 0.3465
- Prelabel: 1 — Semi-empirical analysis vs theory attempts to allow for the same effects: same relation, one is a narrower model class.

---

### MT01 — msmarco5k — query 60554

**Query**: calories in melba rounds

**High chunk** `ms5k_c_001474_000` (rank 2, doc ms5k_doc_001474)

**High triple**: daily values may be higher or lower depending on calorie needs

**Low chunk** `ms5k_c_003010_000` (rank 1838, doc ms5k_doc_003010)

**Low triple**: daily values may be higher or lower depending on calorie needs

- Triple similarity: 1.0
- Shared entities: calorie needs, daily values, percent daily values
- High/low chunk text Jaccard: 0.3871
- Prelabel: 1 — Exact same relation: daily values may be higher or lower depending on calorie needs. Negating it contradicts the low chunk.

---

### MT03 — msmarco5k — query 396483

**Query**: installation cost

**High chunk** `ms5k_c_000275_000` (rank 5, doc ms5k_doc_000275)

**High triple**: cost depends on number of implants bridge size and materials and any other needed procedures

**Low chunk** `ms5k_c_000272_000` (rank 29, doc ms5k_doc_000272)

**Low triple**: cost depends on number and type of implants denture materials and any other procedures needed

- Triple similarity: 0.861182
- Shared entities: cost
- High/low chunk text Jaccard: 0.4412
- Prelabel: 1 — Both state that cost depends on implant/procedure factors. Negating dependence contradicts the low chunk.

---

### MT06 — msmarco5k — query 1174742

**Query**: bandages definition

**High chunk** `ms5k_c_001142_000` (rank 4, doc ms5k_doc_001142)

**High triple**: duoderm used for wounds and skin conditions

**Low chunk** `ms5k_c_001137_000` (rank 34, doc ms5k_doc_001137)

**Low triple**: duoderm used for severe skin traumas

- Triple similarity: 0.932321
- Shared entities: duoderm
- High/low chunk text Jaccard: 0.0877
- Prelabel: 1 — Both state duoderm is used for wounds/skin trauma. Negating use contradicts the low chunk.

---

### MT08 — msmarco5k — query 1185755

**Query**: why do nails get rusty

**High chunk** `ms5k_c_000037_000` (rank 5, doc ms5k_doc_000037)

**High triple**: tetanus caused by clostridium tetani bacteria

**Low chunk** `ms5k_c_001542_000` (rank 570, doc ms5k_doc_001542)

**Low triple**: clostridium tetani causes tetanus

- Triple similarity: 0.929797
- Shared entities: tetanus
- High/low chunk text Jaccard: 0.087
- Prelabel: 1 — Exact paraphrase: tetanus caused by clostridium tetani vs clostridium tetani causes tetanus.

---

### MT10 — msmarco5k — query 60554

**Query**: calories in melba rounds

**High chunk** `ms5k_c_001476_000` (rank 1, doc ms5k_doc_001476)

**High triple**: calories burned for biking cycling is listed for 20 22 km h

**Low chunk** `ms5k_c_001477_000` (rank 21, doc ms5k_doc_001477)

**Low triple**: calories burned for biking cycling has value 20 22 km h

- Triple similarity: 0.983071
- Shared entities: 20 22 km h, 23 25 km h, calories burned for biking cycling
- High/low chunk text Jaccard: 0.3529
- Prelabel: 1 — Calories burned for biking at 20-22 km/h is listed vs has value 20-22 km/h: same relation.

---
