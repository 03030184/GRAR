# -*- coding: utf-8 -*-
"""Blockchain-audit revision experiments (offline, no Fabric required).

1. Verify existing batch commitments and detect post-hoc tampering of an
   experimental answer-citation record (gen_asr).
2. Benchmark a conventional signed append-only log (SHA-256 chain + Ed25519)
   on the same batch commitments.
3. Extrapolate audit batch counts, on-chain payload bytes, and Fabric write time
   to 50K/100K/1M chunks.
"""
from __future__ import annotations

import hashlib
import json
import statistics
import time
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

ROOT = Path("e:/GraphRAG_Cranfield_Qwen_v2")
CR_AUDIT = ROOT / "fabric_cranfield" / "audit_records_paper_scope_v4"
CR_BATCH = ROOT / "fabric_cranfield" / "chaincode_input_v4" / "cranfield_audit_batches.jsonl"
MM_BATCH = Path("E:/GraphRAG_MSMARCO_5K/fabric/audit_qianwen36_flash/batches/fabric_batches_onchain.jsonl")
OUT = Path(__file__).resolve().parent


def stable_json(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_obj(obj):
    return sha256_text(stable_json(obj))


def merkle_root(hashes):
    if not hashes:
        return sha256_text("EMPTY_MERKLE_ROOT")
    level = list(hashes)
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        level = [sha256_text(level[i] + level[i + 1]) for i in range(0, len(level), 2)]
    return level[0]


def compact(record):
    rt = record.get("record_type", "")
    c = {"record_type": rt, "record_id": record.get("record_id", ""),
         "dataset_id": record.get("dataset_id", "cranfield_qwen_v2")}
    fields = {
        "EvidenceRegistry": ["chunk_id", "doc_id", "provider_pseudonym", "evidence_hash", "content_hash"],
        "RiskRegistry": ["split", "chunk_id", "alpha", "risk_mean", "risk_min", "risk_max",
                          "observation_count", "model_version", "risk_payload_hash"],
        "RetrievalLog": ["case_id", "split", "method", "query_id", "alpha", "top_k",
                          "top_k_results", "retrieval_payload_hash"],
        "AnswerCitationLog": ["split", "method", "query_id", "alpha", "answer_hash", "cited_chunks",
                               "correctness", "support_label", "gen_asr", "poison_claim",
                               "cited_poison", "answer_citation_payload_hash"],
    }.get(rt)
    if fields:
        for k in fields:
            c[k] = record.get(k, "")
    else:
        c.update(record)
    c["compact_hash"] = sha256_obj(c)
    return c


def batch_commitment(batch, records):
    hs = [compact(r)["compact_hash"] for r in records]
    payload = {
        "schema_version": batch["schema_version"],
        "dataset_id": batch["dataset_id"],
        "record_type": batch["record_type"],
        "batch_id": batch["batch_id"],
        "batch_index": batch["batch_index"],
        "record_count": batch["record_count"],
        "record_ids": [r.get("record_id", "") for r in records],
        "record_hashes": hs,
        "merkle_root": merkle_root(hs),
        "source_file": batch["source_file"],
    }
    return sha256_obj(payload), hs


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def tamper_test():
    batches = load_jsonl(CR_BATCH)
    files = {
        "EvidenceRegistry": CR_AUDIT / "evidence_records.jsonl",
        "RiskRegistry": CR_AUDIT / "risk_records.jsonl",
        "RetrievalLog": CR_AUDIT / "retrieval_records.jsonl",
        "AnswerCitationLog": CR_AUDIT / "answer_citation_records.jsonl",
    }
    raw = {k: load_jsonl(v) for k, v in files.items()}
    pos = {k: {r["record_id"]: i for i, r in enumerate(v)} for k, v in raw.items()}
    verified = 0
    detected = 0
    baseline_mismatch = 0
    tested = 0
    examples = []
    by_type = {k: {"verified": 0, "tampered": 0, "detected": 0} for k in raw}
    for b in batches:
        rt = b["record_type"]
        if rt not in raw:
            continue
        n = int(b["record_count"])
        a = pos[rt].get(b["first_record_id"])
        z = pos[rt].get(b["last_record_id"])
        if a is None or z is None or z - a + 1 != n:
            baseline_mismatch += 1
            continue
        recs = raw[rt][a:z + 1]
        commit, _ = batch_commitment(b, recs)
        if commit != b["batch_commitment"]:
            baseline_mismatch += 1
            continue
        verified += 1
        by_type[rt]["verified"] += 1
        # Tamper exactly one experimental record in the batch.
        r = dict(recs[0])
        if rt == "AnswerCitationLog":
            old = r.get("gen_asr", "")
            r["gen_asr"] = "false" if str(old).lower() == "true" else "true"
            field = "gen_asr"
        elif rt == "RiskRegistry":
            old = r.get("risk_mean", "")
            r["risk_mean"] = str(float(old) + 0.25) if old not in ("", None) else "0.25"
            field = "risk_mean"
        elif rt == "RetrievalLog":
            old = r.get("top_k", 0)
            r["top_k"] = int(old) + 1 if str(old).isdigit() else 4
            field = "top_k"
        else:
            old = r.get("content_hash", "")
            r["content_hash"] = sha256_text("tampered:" + str(old))
            field = "content_hash"
        tampered = list(recs)
        tampered[0] = r
        tcommit, _ = batch_commitment(b, tampered)
        tested += 1
        by_type[rt]["tampered"] += 1
        if tcommit != b["batch_commitment"]:
            detected += 1
            by_type[rt]["detected"] += 1
            if len(examples) < 3:
                examples.append({"batch_id": b["batch_id"], "record_type": rt,
                                 "field": field, "old": old, "new": r.get(field)})
    return {"batches_total": len(batches), "batches_verified": verified,
            "baseline_mismatch": baseline_mismatch, "tamper_tested": tested,
            "tamper_detected": detected, "by_type": by_type, "examples": examples}


def signed_log_benchmark():
    batches = load_jsonl(CR_BATCH) + load_jsonl(MM_BATCH)
    key = Ed25519PrivateKey.generate()
    pub = key.public_key()
    times = []
    bytes_total = 0
    prev = "0" * 64
    for b in batches:
        payload = stable_json({k: b.get(k) for k in
                               ["batch_id", "record_type", "record_count", "merkle_root",
                                "batch_commitment", "created_at"]})
        t0 = time.perf_counter()
        digest = sha256_text(prev + payload)
        sig = key.sign(digest.encode())
        pub.verify(sig, digest.encode())
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000.0)
        bytes_total += len(sig) + len(digest.encode()) + len(prev.encode())
        prev = digest
    return {"batches": len(batches), "mean_ms": statistics.mean(times),
            "median_ms": statistics.median(times), "p95_ms": sorted(times)[int(0.95 * (len(times) - 1))],
            "bytes_per_batch": bytes_total / len(batches),
            "throughput_batches_s": 1000.0 / statistics.mean(times)}


def scale_extrapolation():
    # Paper/batch facts: MS MARCO 5K = 300 queries, 41,346 records, 127 batches.
    # Evidence and risk records scale with corpus; retrieval/citation scale with queries.
    mm = {"chunks": 5000, "evidence": 9946, "risk": 25999, "retrieval": 2700, "citation": 2700}
    cr = {"chunks": 1766, "evidence": 3566, "risk": 10596, "retrieval": 2700, "citation": 2700}
    def calc(d, chunks):
        factor = chunks / d["chunks"]
        ev = int(round(d["evidence"] * factor))
        risk = int(round(d["risk"] * factor))
        rb = (ev + 499) // 500 + (risk + 499) // 500 + (d["retrieval"] + 99) // 100 + (d["citation"] + 99) // 100 + 1
        return {"chunks": chunks, "evidence": ev, "risk": risk,
                "retrieval": d["retrieval"], "citation": d["citation"], "batches": rb}
    rows = []
    # average on-chain payload bytes from actual Fabric batch records
    payload_sizes = []
    for f in [CR_BATCH, MM_BATCH]:
        for b in load_jsonl(f):
            payload_sizes.append(len(stable_json(b.get("chain_payload", b))))
    avg_payload = statistics.mean(payload_sizes)
    for name, d in [("MS MARCO-like", mm), ("Cranfield-like", cr)]:
        for chunks in [5000, 50000, 100000, 1000000]:
            r = calc(d, chunks)
            r["name"] = name
            r["onchain_kb"] = r["batches"] * avg_payload / 1024.0
            r["fabric_write_min_at_1_4_bps"] = r["batches"] / 1.4 / 60.0
            rows.append(r)
    return {"avg_chain_payload_bytes": avg_payload, "rows": rows}


def main():
    out = {"tamper": tamper_test(), "signed_log": signed_log_benchmark(),
           "scale": scale_extrapolation()}
    (OUT / "AUDIT_EXPERIMENT_RESULTS.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
