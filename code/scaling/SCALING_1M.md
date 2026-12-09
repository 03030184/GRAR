# 1M-Chunk Retrieval-Scale Check (2026-12-03)

Purpose: extend the retrieval-scale check from 500K to 1M chunks, and run the 1M
online graph path. These are system-scale measurements, not defense-quality runs.

## Data

- `clean_chunks_1m.jsonl`: 1,000,000 unique MS MARCO passages sampled with the same
  ordered-pass/md5-dedup rule.
- First 500,000 chunk ids and content hashes match `clean_chunks_500k.jsonl`
  (0 mismatches), so the 1M tier is a strict extension of 500K/100K.

## Protocol

- Disk-backed 1M x 384 float32 embeddings (`emb_1m.npy`).
- JSONL byte-offset index; only retrieved top-50 passages read per query.
- Retrieval scans 50,000-passage blocks, keeps top-50 per block, merges to global
  top-50; same local R-GCN risk path.
- 300 queries; p50/p95. A materialized global entity index is not built: the 16 GB
  host cannot hold the 1M x entity-set index.

## Results

`run_1m_retrieval.py` (retrieval-scale; risk includes on-disk text fetch):

- retrieval p50 133.3 ms / p95 152.5 ms
- local R-GCN risk p50 16.3 ms / p95 25.3 ms
- total p50 150.0 ms / p95 172.9 ms

`run_1m_full_pipeline.py` (streaming entity extraction + online top-50 local graph;
text fetch excluded from the risk timer):

- streaming entity extraction over 1M chunks: 13.5 s, 4,357,068 mentions
- offline RSS 0.48 GB; peak serving RSS 1.95 GB
- retrieval p50 132.5 ms / p95 147.3 ms
- risk p50 7.1 ms / p95 8.6 ms
- total p50 139.8 ms / p95 153.9 ms
- including on-disk text fetch: total p50 150.0 ms / p95 172.9 ms

## 1M low-prevalence defense stress test

`run_1m_external_defense.py` adds the official external PoisonedRAG corpus (10,000
poison + 11,161 clean) to the 1M clean pool (total 1,021,161; 0.98% poison
prevalence). The external text-only MLP is trained on the 480 external training
queries and applied to the full pool; 160 held-out queries are used for retrieval and
re-ranking.

- full-corpus detection AUC 0.933 (800 held-out poison among 1.01M; AP 0.032 because
  prevalence is 0.08%); held-out external AP/AUC 0.994/0.989
- retrieval p50 121.4 ms / p95 127.8 ms
- target-poison hit@5 0.850 -> 0.075 at alpha=0.5; poison ratio in top-5 0.704 -> 0.031;
  mean own-clean count 0.344 -> 1.094

This is a content-risk stress test, not a 1M graph model and not a 10/20/30%
comparison.

## Boundary

No 1M graph-defense-quality or Gen-ASR result is claimed. The available real external
poison pool is 10K documents (0.98% prevalence at 1M); generating 100K--300K poison
passages for 10/20/30% prevalence is outside the current local-generation compute
budget. The 1M full-pipeline result is a system check; the 1M defense result is a
low-prevalence content-risk stress test.
