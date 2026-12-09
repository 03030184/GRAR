#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
11_generate_benchmark_inputs.py

Generates synthetic batch-write inputs for the Fabric latency/throughput
benchmark (Package D, S/M/L scales). Payloads are synthetic but structurally
identical to the paper-scope audit batches: a JSON payload with
audit_version/run_id/batch_hash/num_records plus a list of N synthetic record
hashes so that payload SIZE scales with the number of records (S=100, M=500,
L=1000 record hashes ~7KB/35KB/70KB). The chaincode accepts value_hash="" and
fills the computed hash itself (main.go registerBatch).

Output: fabric_cranfield/benchmark_inputs/perf_{S,M,L}.jsonl
        (legacy-compatible row format: seq/record_type/register_function/
         batch_id/record_count/batch_commitment/merkle_root/fabric_invoke)

Usage:
  python fabric_cranfield/scripts/11_generate_benchmark_inputs.py
"""

import hashlib
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_ROOT / "fabric_cranfield" / "benchmark_inputs"

SCALES = {"S": 100, "M": 500, "L": 1000}
BATCHES_PER_SCALE = 20
RUN_ID = "benchmark_20260828"


def sha256_hex(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def build_row(scale: str, record_count: int, seq: int) -> dict:
    batch_id = f"perf_{scale}_{seq:03d}"
    record_hashes = [sha256_hex(f"{batch_id}_record_{i:05d}") for i in range(record_count)]
    payload = {
        "batch_id": batch_id,
        "audit_version": "1.0",
        "run_id": RUN_ID,
        "batch_hash": sha256_hex("".join(record_hashes)),
        "num_records": record_count,
        "value_hash": "",
        "dataset_id": f"benchmark_{scale}",
        "record_type": "perf_synthetic",
        "records": record_hashes,
    }
    payload_str = json.dumps(payload, ensure_ascii=False)
    return {
        "seq": seq,
        "record_type": "PerfSynthetic",
        "register_function": "RegisterEvidenceBatch",
        "batch_id": batch_id,
        "record_count": record_count,
        "batch_commitment": sha256_hex(payload_str),
        "merkle_root": sha256_hex(batch_id),
        "fabric_invoke": {
            "function": "RegisterEvidenceBatch",
            "args": [batch_id, payload_str],
        },
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for scale, n in SCALES.items():
        rows = [build_row(scale, n, i + 1) for i in range(BATCHES_PER_SCALE)]
        out = OUT_DIR / f"perf_{scale}.jsonl"
        with open(out, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[OK] {scale}: {len(rows)} batches x {n} records -> {out} "
              f"(payload ~{len(rows[0]['fabric_invoke']['args'][1]) // 1024}KB)")


if __name__ == "__main__":
    main()
