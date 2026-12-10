# Official TrustRAG component check (Cranfield 20%)

Date: 2026-12-09

## What was run

We imported the official TrustRAG `defend_module.k_mean_filtering` function from
`extracted/TrustRAG-main/defend_module.py` unchanged and applied it to the
Cranfield 20% top-5 candidates (MiniLM embeddings, 225 queries). Both
`kmeans` and `kmeans_ngram` removal modes were run.

This is **component-level**: it uses the official clustering/removal code, but not
the full TrustRAG pipeline (no lmdeploy 7B generator, no BEIR cache, no
answer-level conflict module).

## Result

| Mode | Base poison in top-5 | Kept poison after filter | Kept clean | Empty results |
|---|---:|---:|---:|---:|
| kmeans | 225 | **216** | 702 | 1 |
| kmeans_ngram | 225 | **216** | 703 | 1 |

The official component removes only 9/225 poison events on this candidate set;
it does not meaningfully filter the Cranfield poison. This is consistent with the
paper's existing TrustRAG-style baseline being weak on this attack.

## Boundary

- Component-only run, not a full official TrustRAG reproduction.
- MiniLM embeddings are used instead of TrustRAG's Contriever/SimCSE stack.
- No 7B lmdeploy model or answer-level conflict resolution.
- Do not claim a complete official TrustRAG reproduction.

## Files

- `trustrag_official_component_check.py`
- `trustrag_official_component_20.json`
