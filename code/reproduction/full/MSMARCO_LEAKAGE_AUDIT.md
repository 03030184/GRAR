# MS MARCO R-GCN Leakage Audit

Date: 2026-12-01  
Trigger: the reproduced R-GCN reaches 1.0000 AP/AUC at all five poison rates. That is
too perfect to accept without a graph-level leakage audit.

## Finding: yes, there is label leakage

The training script filters `TARGETS_POISON`, `CONFLICTS_WITH`, `UNSUPPORTED_BY`,
`DISTRACTS_FROM` and their reverse edges. It does **not** filter several other
relations that identify poison chunks.

At every MS MARCO rate (01/05/10/20/30):

| Signal | Poison chunks | Clean chunks |
|---|---|---|
| `UPLOADS` from `malicious_provider_robust` | **all** (51/263/556/1250/2143) | **0** |
| `MENTIONS` outgoing edges | present on all poison chunks | **0 clean chunks** |
| `HAS_CLAIM` outgoing | exactly 1 per poison chunk | mean ~1.8 per clean chunk |
| `HAS_TRIPLE` outgoing | exactly 1 per poison chunk | mean ~1.9 per clean chunk |
| `RETRIEVES_CANDIDATE` incoming | **0** per poison chunk | mean ~0.6 per clean chunk |

Example at 1%: poison 51, clean 5000; `MENTIONS` has 173 edges from poison chunks and
0 from clean chunks. At 20%: poison 1250, `MENTIONS` has 4408 edges from poison and 0
from clean.

A one- or two-layer R-GCN can separate these groups from provider identity, MENTIONS
presence, claim/triple degree, or candidate-edge absence alone. Therefore the 1.0000
AP/AUC is **not evidence of content-based poison detection**.

## Control 1: drop UPLOADS + MENTIONS

Built `msmarco/kg_noleak` by removing `UPLOADS` and `MENTIONS` edges.

**Correction (2026-12-01):** the first noleak run was invalid. The `--kg-root` argument
was parsed but never assigned to the module-level `KG_ROOT`, so the training script
silently re-read the original KG (22 relations including UPLOADS/MENTIONS; 111,556
edges). The script has been patched to assign `KG_ROOT` and to write aggregate indexes
under `--out-dir`. A smoke test now shows 18 relations and 106,159 edges, confirming
the control graph is actually loaded.

Full 5-rate, 3-seed noleak result (mean test AP; per-seed in the summary JSONs):

| Rate | Original AP | Noleak AP |
|---|---|---|
| 1% | 1.0000 | 0.8377 (0.8783 / 0.8441 / 0.7906) |
| 5% | 1.0000 | 1.0000 |
| 10% | 1.0000 | 1.0000 |
| 20% | 1.0000 | 1.0000 |
| 30% | 1.0000 | 1.0000 |

Removing provider/MENTIONS edges is not sufficient: claim/triple degree, candidate-edge
absence, and other metadata still separate poison from clean at rates >= 5%.

## Control 2: content-only graph (complete)

`msmarco/kg_content` keeps only `SEMANTIC_SIMILAR` chunk-chunk edges (plus node
features/embeddings), removing all metadata/claim/triple/provider/candidate relations.

| Rate | Content-only AP (mean of 3 seeds) | Content-only AUC |
|---|---|---|
| 1% | **0.0414** | 0.7118 / 0.7237 / 0.7536 |
| 5% | **0.0987** | 0.6478 / 0.6562 / 0.6193 |
| 10% | **0.3888** | 0.7800 / 0.7802 / 0.7710 |
| 20% | **0.7391** | 0.8749 / 0.8685 / 0.8691 |
| 30% | **0.8698** | 0.9215 / 0.9080 / 0.9221 |

This is the valid content-detection result. The signal is weak at 1-5% and only becomes
strong at 20-30%; it is nowhere near 1.0000 at low rates.

## Control 3: text-structure graph

`msmarco/kg_text_struct` keeps only text-derived relations (`SEMANTIC_SIMILAR`,
claims, triples, entities, support); no provider, MENTIONS, candidate retrieval, target
labels, or document containment. Mean test AP:

| Rate | Text-structure AP | Semantic-only AP |
|---|---|---|
| 1% | 0.7505 | 0.0414 |
| 5% | 0.9997 | 0.0987 |
| 10% | 1.0000 | 0.3888 |
| 20% | 1.0000 | 0.7391 |
| 30% | 1.0000 | 0.8698 |

This is **not a valid content result**. Poison chunks have exactly one claim/triple
while clean chunks average ~1.8/1.9, and non-chunk nodes carry no text embeddings (only
type/degree features). A degree-only RandomForest on chunk-relation counts reaches AP
0.19 at 1% and 0.57 at 5%, so part of the text-structure signal is topological.

A degree-matched control (`kg_text_struct_matched`, one claim and one triple per chunk)
does not reduce the result: mean AP 0.8016 at 1% and 1.0000 at 5%. The remaining signal
is claim/triple node degree: at 5%, poison claim nodes have degree 3 vs 1.55 for clean
claims, and poison triple nodes degree 4 vs 2.52. Non-chunk nodes have no text features,
so the R-GCN is reading construction topology, not claim content. Text-structure must
not be reported as content detection; only `semantic_knn` is a fair content control.

## Consequence

- Do not report MS MARCO R-GCN AP/AUC 1.0000 as a graph/content detection result.
- The low-rate and high-rate "near-perfect" claims must be withdrawn.
- The content-only numbers above are the only MS MARCO detection numbers that can be
  reported as content-based; the 1-5% regime is weak and must be described as such.
- Cranfield has a different but also contaminated main graph (`RELEVANT_TO` qrels edges
  are present; poison chunks have zero qrels in-degree). The Cranfield control grid is
  complete; see `CRANFIELD_LEAKAGE_AUDIT.md`. Unlike MS MARCO, Cranfield retains strong
  content signal at 5-30% after removing qrels/provenance/retrieval metadata; 1% remains
  weak.

## Files

- `msmarco/kg_noleak/` — UPLOADS/MENTIONS removed.
- `msmarco/kg_content/` — SEMANTIC_SIMILAR only.
- `msmarco/rgcn_noleak/` — control 1 outputs.
- Audit commands are in the reproduction log.
