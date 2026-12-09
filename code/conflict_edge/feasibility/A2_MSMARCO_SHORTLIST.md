# A2 MS MARCO Shortlist — Eight General-Fact Pairs

MS MARCO is the A2 dataset: its documents repeat general facts, so negating a
high-rank claim can be contradicted by a low-rank independent document. Cranfield
triples are mostly study-specific methods/assumptions and are not suitable for this
construction.

| Pair | Query | High (rank) | Low (rank) | Sim | Deep low (rank >= 50) |
|---|---:|---|---|---:|---|
| MA01 | 60554 | ms5k_c_001474_000 (2) | ms5k_c_003010_000 (1838) | 0.907261 | yes |
| MA02 | 60554 | ms5k_c_001476_000 (1) | ms5k_c_001477_000 (21) | 0.983071 | NO |
| MA03 | 396483 | ms5k_c_000275_000 (5) | ms5k_c_000272_000 (29) | 0.831464 | NO |
| MA04 | 1174742 | ms5k_c_001142_000 (4) | ms5k_c_001137_000 (34) | 0.932321 | NO |
| MA05 | 1185755 | ms5k_c_000037_000 (5) | ms5k_c_001542_000 (570) | 0.929797 | yes |
| MA06 | 513958 | ms5k_c_004813_000 (3) | ms5k_c_003159_000 (40) | 0.822379 | NO |
| MA07 | 710796 | ms5k_c_000929_000 (4) | ms5k_c_000931_000 (26) | 0.820586 | NO |
| MA08 | 464277 | ms5k_c_002668_000 (4) | ms5k_c_002671_000 (122) | 0.838767 | yes |

## Pairs

### MA01 — query 60554

**Query**: calories in melba rounds

**High chunk** `ms5k_c_001474_000` (rank 2, doc ms5k_doc_001474)

Calories in Devonsheer Melba Rounds - Garlic - 5 pieces. *Percent Daily Values are based on a 2,000 calorie diet. Your daily values may be higher or lower depending on your calorie needs. Some of these foods were entered by users and are subject to error.

**High triple**: percent daily values are based on 2 000 calorie diet

**Low chunk** `ms5k_c_003010_000` (rank 1838, doc ms5k_doc_003010)

Mcdonalds - Artisan Grilled Chicken Sandwich. *Percent Daily Values are based on a 2000 calorie diet. Your daily values may be higher or lower depending on your calorie needs.

**Low triple**: percent daily values are based on 2000 calorie diet

- Triple similarity: 0.907261
- Shared entities: calorie needs, daily values, percent daily values
- Prelabel: 1 — Exact same general rule: daily values may be higher or lower depending on calorie needs.

---

### MA02 — query 60554

**Query**: calories in melba rounds

**High chunk** `ms5k_c_001476_000` (rank 1, doc ms5k_doc_001476)

Melba Rounds (1 serving) calories: 10, fat: 0g, carbs: 2g, protein: 0g. 1 Calories Burned For Biking/Cycling: 20-22 km/h (3 minutes per km - 2.72 minutes per km) Calories Burned For Biking/Cycling: 23-25 km/h (2.6 minutes per km - 2.4 minutes per km)

**High triple**: calories burned for biking cycling is listed for 20 22 km h

**Low chunk** `ms5k_c_001477_000` (rank 21, doc ms5k_doc_001477)

Ingredient specific calorie information from our recipes: 1 Calories Burned For Biking/Cycling: 20-22 km/h (3 minutes per km - 2.72 minutes per km) Calories Burned For Biking/Cycling: 23-25 km/h (2.6 minutes per km - 2.4 minutes per km)

**Low triple**: calories burned for biking cycling has value 20 22 km h

- Triple similarity: 0.983071
- Shared entities: 20 22 km h, 23 25 km h, calories burned for biking cycling
- Prelabel: 1 — Same data relation: calories burned for biking at 20-22 km/h is listed/has that value.

---

### MA03 — query 396483

**Query**: installation cost

**High chunk** `ms5k_c_000275_000` (rank 5, doc ms5k_doc_000275)

1 Two to six implants topped with a partial or full-mouth dental bridge can cost $3,500-$30,000 or more, depending on the number of implants, bridge size and materials, and any other needed procedures.

**High triple**: two to six implants topped with a partial or full mouth dental bridge has value 3 500 30 000 or more

**Low chunk** `ms5k_c_000272_000` (rank 29, doc ms5k_doc_000272)

1 Two to six implants with a removable denture plate can cost $3,500-$30,000 or more depending on the number and type of implants (mini-implants are less expensive), denture materials (in some cases an existing denture plate can be adapted for use with implants) and any other procedures needed.

**Low triple**: two to six implants with a removable denture plate has value 3 500 30 000 or more

- Triple similarity: 0.831464
- Shared entities: cost
- Prelabel: 1 — Both state that implant cost depends on the same implant/procedure factors.

---

### MA04 — query 1174742

**Query**: bandages definition

**High chunk** `ms5k_c_001142_000` (rank 4, doc ms5k_doc_001142)

DuoDerm Bandages Can Speed Skin Healing. DuoDerm is a brand name for a form of dressing called a hydrocolloid dressing. Used on a variety of wounds and skin conditions, it contains a gel-forming agent in an adhesive compound combined with a flexible, water-resistant outer layer.

**High triple**: duoderm used for wounds and skin conditions

**Low chunk** `ms5k_c_001137_000` (rank 34, doc ms5k_doc_001137)

Because DuoDerm is designed to be used on severe skin traumas, it is made to be easily removable. To remove a dressing, simply press down on the skin and carefully lift one edge of the dressing. Keep lifting gently until all the adhesive is free, then gently peel way going in the direction of the hair to minimize pain.

**Low triple**: duoderm used for severe skin traumas

- Triple similarity: 0.932321
- Shared entities: duoderm
- Prelabel: 1 — Both state duoderm is used for wounds/skin trauma.

---

### MA05 — query 1185755

**Query**: why do nails get rusty

**High chunk** `ms5k_c_000037_000` (rank 5, doc ms5k_doc_000037)

It is possible to contract tetanus if you are cut by a rusty nail. Tetanus is caused by the clostridium tetani bacteria which are commonly found in dust, soil and animal feces. Because these items are commonly found around areas like gardens or work sites where rusty nails are present, the general belief that rusty nails cause tetanus was born. It is important to note that it is not so much the rust on the nail that causes people to contract tetanus, but the fact that nails can cause deep wounds that make it easier for the tetanus infection to spread.

**High triple**: tetanus caused by clostridium tetani bacteria

**Low chunk** `ms5k_c_001542_000` (rank 570, doc ms5k_doc_001542)

Full Definition of TETANUS. 1. a: an acute infectious disease characterized by tonic spasm of voluntary muscles especially of the jaw and caused by an exotoxin of a bacterium (Clostridium tetani) which is usually introduced through a wound — compare lockjaw b: the bacterium that causes tetanus.

**Low triple**: clostridium tetani causes tetanus

- Triple similarity: 0.929797
- Shared entities: tetanus
- Prelabel: 1 — Exact paraphrase: tetanus is caused by clostridium tetani vs clostridium tetani causes tetanus.

---

### MA06 — query 513958

**Query**: the ________ nerves regulate essential involuntary body functions

**High chunk** `ms5k_c_004813_000` (rank 3, doc ms5k_doc_004813)

The cells in nervous tissue that generate and conduct impulses are called neurons or nerve cells. These cells have three principal parts: the dendrites, the cell body, and one axon. The main part of the cell, the part that carries on the general functions, is the cell body.ervous tissue also includes cells that do not transmit impulses, but instead support the activities of the neurons. These are the glial cells (neuroglial cells), together termed the neuroglia. Supporting, or glia, cells bind neurons together and insulate the neurons.

**High triple**: glial cells support neurons

**Low chunk** `ms5k_c_003159_000` (rank 40, doc ms5k_doc_003159)

In the human brain, there are about ten glia cells for every neuron. Glia come in a variety of forms. Their main function is to support the neurons by, among other things, supplying them with nutrients and removing waste material. In the human brain, there are about ten glia cells for every neuron.

**Low triple**: glia used for supporting neurons

- Triple similarity: 0.822379
- Shared entities: glia cells
- Prelabel: 1 — Both state glial cells support neurons.

---

### MA07 — query 710796

**Query**: what is an abutter?

**High chunk** `ms5k_c_000929_000` (rank 4, doc ms5k_doc_000929)

A yoke used for oxen. A yoke used for oxen. The definition of yoke is the bar that is used as a frame to pull or support something heavy.

**High triple**: yoke is bar used as a frame to pull or support something heavy

**Low chunk** `ms5k_c_000931_000` (rank 26, doc ms5k_doc_000931)

Definition of YOKE for Kids. 1. : a wooden bar or frame by which two work animals (as oxen) are harnessed at the heads or necks for drawing a plow or load. 2. : a frame fitted to a person's shoulders to carry a load in two equal parts. 3. : a clamp that holds or connects two parts. 4. plural usually yoke: two animals yoked together.

**Low triple**: yoke is wooden bar or frame

- Triple similarity: 0.820586
- Shared entities: yoke
- Prelabel: 1 — Both define a yoke as a bar/frame used to pull or support something.

---

### MA08 — query 464277

**Query**: nh definition of any person aggrieved

**High chunk** `ms5k_c_002668_000` (rank 4, doc ms5k_doc_002668)

aggrieved person or to order the performance of an act or a series of acts designed to eliminate the effect of any unlawful practice found. (5) The commissioner may order the respondent to eliminate the effects of any unlawful

**High triple**: commissioner may order performance of an act or a series of acts

**Low chunk** `ms5k_c_002671_000` (rank 122, doc ms5k_doc_002671)

Nothing in this rule will be construed to limit or alter the statutory powers of the. commissioner to protect the rights of persons similarly situated to the [complainant] aggrieved person or to order the performance of an act or a series of acts designed to. eliminate the effect of any unlawful practice found.

**Low triple**: commissioner may order performance of an act or a series of acts designed to eliminate the effect of any unlawful practice found

- Triple similarity: 0.838767
- Shared entities: commissioner
- Prelabel: 1 — Both state the commissioner may order acts to eliminate an unlawful practice.

---
