# A2 Triple-Paraphrase Feasibility

Created: 2026-11-26T11:42:11.719154Z

Object-level triple match. A case: clean chunk in dense **top-5** with triple T; clean
chunk **outside top-20** from a different document with triple T'; MiniLM cosine >= threshold.

| Dataset | Queries | Clean chunks | Triples | Threshold | Cases | Queries with cases | Shared-entity queries |
|---|---:|---:|---:|---:|---:|---:|---:|
| cranfield | 225 | 1766 | 5647 | 0.75 | 584 | 191 | 131 |
| cranfield | 225 | 1766 | 5647 | 0.8 | 303 | 143 | 96 |
| cranfield | 225 | 1766 | 5647 | 0.85 | 141 | 93 | 61 |
| cranfield | 225 | 1766 | 5647 | 0.9 | 56 | 45 | 38 |
| msmarco5k | 300 | 5000 | 9179 | 0.75 | 66 | 42 | 27 |
| msmarco5k | 300 | 5000 | 9179 | 0.8 | 47 | 30 | 19 |
| msmarco5k | 300 | 5000 | 9179 | 0.85 | 25 | 16 | 7 |
| msmarco5k | 300 | 5000 | 9179 | 0.9 | 15 | 9 | 3 |

## cranfield examples at 0.85

| Query | High triple | Low triple | High rank | Low rank | Sim | Shared entities |
|---|---|---|---:|---:|---:|---|
| 26 | prandtl number is assumed to be unity | prandtl number is assumed to be unity | 5 | 55 | 1.0000 | prandtl number, unity |
| 55 | prandtl number is assumed to be unity | prandtl number is assumed to be unity | 4 | 33 | 1.0000 | prandtl number, unity |
| 161 | prandtl number is assumed to be unity | prandtl number is assumed to be unity | 4 | 52 | 1.0000 | prandtl number, unity |
| 161 | prandtl number is assumed to be unity | prandtl number is assumed to be unity | 5 | 52 | 1.0000 | prandtl number, unity |
| 224 | ideal dissociating gas flows through nearly conical nozzle | ideal dissociating gas flows through nearly conical nozzle | 1 | 42 | 1.0000 | dissociation fraction, ideal dissociating gas |
| 45 | integral method is applied to laminar boundary layer | integral method is developed for laminar boundary layers | 2 | 818 | 0.9797 | integral method |
| 46 | integral method is applied to laminar boundary layer | integral method is developed for laminar boundary layers | 4 | 240 | 0.9797 | integral method |
| 47 | integral method is applied to laminar boundary layer | integral method is developed for laminar boundary layers | 3 | 750 | 0.9797 | integral method |
| 63 | theoretical results are in better agreement with experimental results | theoretical results are in good agreement with experimental results | 4 | 129 | 0.9754 | experimental results, theoretical results |
| 144 | theoretical results are in better agreement with experimental results | theoretical results are in good agreement with experimental results | 4 | 52 | 0.9754 | experimental results, theoretical results |

## msmarco5k examples at 0.85

| Query | High triple | Low triple | High rank | Low rank | Sim | Shared entities |
|---|---|---|---:|---:|---:|---|
| 60554 | daily values may be higher or lower depending on calorie needs | daily values may be higher or lower depending on calorie needs | 2 | 1838 | 1.0000 | calorie needs, daily values |
| 60554 | daily values may be higher or lower depending on calorie needs | daily values may be higher or lower depending on calorie needs | 5 | 1838 | 1.0000 | calorie needs, daily values |
| 60554 | calories burned for biking cycling is listed for 20 22 km h | calories burned for biking cycling has value 20 22 km h | 1 | 21 | 0.9831 | 20 22 km h, 23 25 km h |
| 449394 | e1 is e3 | e1 is e1 | 1 | 3442 | 0.9371 |  |
| 627219 | e1 are under e3 | e1 is e3 | 5 | 1300 | 0.9367 |  |
| 1174742 | duoderm used for wounds and skin conditions | duoderm used for severe skin traumas | 4 | 34 | 0.9323 | duoderm |
| 1185755 | tetanus caused by clostridium tetani bacteria | clostridium tetani causes tetanus | 5 | 570 | 0.9298 | tetanus |
| 370420 | e2 has e3 | e1 is e3 | 5 | 2845 | 0.9237 |  |
| 1174740 | e1 has author e2 | e2 author of e1 | 1 | 425 | 0.9228 |  |
| 414563 | e2 includes e3 | e2 has e3 | 4 | 3479 | 0.9199 |  |

## Interpretation

- Triple-level matches are object relations, not paper-level meta-claims.
- High similarity can still be topical rather than relational; human verification is required.

