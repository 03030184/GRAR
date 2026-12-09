# Llama-3.2-3B LoRA 100K poison generation

Status: running/resumable. As of 2026-12-06 18:49, 459/800 query shards and
54,875/100,000 verified passages are complete (about 1.9 days remaining at the
measured rate). The earlier pause was caused by a competing external raw-data mirror process using
about 6.5 GB of the 8 GB GPU; the watcher (`wait_gpu_then_generate.py`) resumed the
generator when the GPU became free. Shards are written per query and can be resumed.
No data in `data/external` was read or modified; only the model weights were copied
earlier to `E:/models/Llama-3.2-3B-Instruct`.

Adapter: `lora_adapter/` (LoRA r=16, alpha=32, 24.3M trainable parameters, one epoch
on 2,849 instruction pairs).

## Verified calibration

- Held-out 160 external queries, deterministic: 131/160 = 81.9% verified; false target
  present 158/160 = 98.8%; true leak 18/160 = 11.3%; 16.2 s/passage.
- Batch-4 sampling, 160 queries x 4 = 640 outputs: 544/640 = 85.0% verified; 3.18 s
  per output; 6.75 GB peak GPU memory.
- 100K verified target at ~85% acceptance is about 118K attempts, i.e. about 4.3 days
  at the measured batch-4 throughput.

## Generation

Target: 800 external queries x 125 verified passages = 100,000 verified passages.
Each query writes `shards_100k/<qid>.jsonl`; only verified passages are written.
The generator is resumable: existing verified shard rows are loaded, and only the
missing rows are generated.

Start/resume:

```bash
cd "e:/GraphRAG_Cranfield_Qwen_v2/revisions/major_revision/REVIEWER_DRIVEN_REVISION_V1/experiments/llama_lora_poison_v1"
PYTHONIOENCODING=utf-8 python -u generate_100k.py --per-query 125 --batch 4 --max-attempts 400 >> generate_100k.log 2>&1
```

Check progress:

```bash
ls shards_100k | wc -l
wc -l shards_100k/*.jsonl | tail -1
```

When all 800 shards have 125 verified rows, `generated_100k.jsonl` and
`generation_summary.json` are written by the script. The output is **not yet** a 1M
defense-quality result; the paper only reports the generator calibration, not a 1M
10/20/30% graph-defense claim.

## Training data

- Official external 10K poison: query-grouped 480/160/160; only training-query poison
  texts are targets (2,400 rows).
- MS MARCO-5K: 300 claim-level rewrites.
- NQ strong v3: 149 answer-level rewrites.
- Held-out external queries are never used in training.
