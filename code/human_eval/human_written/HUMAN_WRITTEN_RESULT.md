# Human-Written NQ Probe: Result (2026-12-03)

## Data

20 NQ numeric-conflict cases filled by a human writer. The raw per-case sheet is
not redistributed in the public repository.

Checks: 124--143 words; false answer present; true answer absent; no query copy;
no meta phrases. All 20 pass.

## Content-risk zero-shot

A content-risk model (chunk + claim + entity embeddings, logistic regression) is
trained on the non-human NQ cases and applied to the 20 human-written poison chunks
versus 1,301 clean chunks:

- AP 0.310, AUC 0.898
- 8/20 human-written chunks above risk 0.5
- synthetic NQ 10% content AP for reference: 0.683

This is a degradation boundary: ranking signal survives, but top-rank precision is
much lower than on synthetic poison.

## Graph/conflict-edge variant (negative)

A 3-node-type R-GCN over Chunk/Claim/Entity with HAS_CLAIM, MENTIONS,
SEMANTIC_SIMILAR, and CROSS_DOC_CONFLICT edges, trained on the same non-human cases
with human-incident edges masked during training, gives:

- AP 0.042, AUC 0.824, 16/20 above 0.5 (three seeds)

The graph variant is worse than the content-risk model on this 20-passage human set,
so the manuscript uses the content-risk probe and does not claim graph transfer to
human-written attacks. The result is consistent with the paper's conditional graph
claim.

## Files

The raw human-written sheets are not redistributed. The aggregate result is in
`HUMAN_WRITTEN_50_SUMMARY.json`; the scoring code is under
`code/multidataset/nq/`.
