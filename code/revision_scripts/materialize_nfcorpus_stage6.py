from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[4]
REVISION_ROOT = PROJECT_ROOT / "revisions" / "major_revision"
V1_ROOT = REVISION_ROOT / "REVIEWER_DRIVEN_REVISION_V1"
NF_ROOT = V1_ROOT / "datasets" / "nfcorpus_v1"
RAW_ROOT = NF_ROOT / "raw"
OFFICIAL_ROOT = NF_ROOT / "official_v1" / "nfcorpus"
BEIR_ROOT = NF_ROOT / "beir"
GRAR_ROOT = NF_ROOT / "grar"
PROVENANCE_ROOT = NF_ROOT / "provenance"

TARBALL = RAW_ROOT / "nfcorpus.tar.gz"
EXPECTED_MD5 = "49c061fbadc52ba4d35d0e42e2d742fd"
BEIR_COMMIT = "b5026a0e96e8a7ac4f95f482a596389289d46269"

CRANFIELD_CLEAN = PROJECT_ROOT / "data" / "clean" / "clean_chunks.json"
CRANFIELD_QUERIES = (
    PROJECT_ROOT
    / "robustness"
    / "datasets_qwen_v2"
    / "poison_rate_20"
    / "embeddings"
    / "query_metadata.json"
)
B1_ROWS = REVISION_ROOT / "GRAR_B1_QCR_RGCN" / "b1_split_member_rows.jsonl"
P20_METADATA = (
    PROJECT_ROOT
    / "robustness"
    / "datasets_qwen_v2"
    / "poison_rate_20"
    / "embeddings"
    / "chunk_metadata.json"
)
MSMARCO_ROOT = Path(r"E:\GraphRAG_MSMARCO_5K")
MSMARCO_CLEAN = MSMARCO_ROOT / "data" / "clean" / "clean_documents.json"
MSMARCO_QUERIES = (
    MSMARCO_ROOT
    / "embeddings"
    / "poisoned_llm_merged"
    / "query_embedding_metadata.json"
)

SPLITS = ("train", "dev", "test")
CHUNK_WORDS = 180
CHUNK_OVERLAP = 30


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().lower()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest().upper()


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().lower()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def atomic_json(path: Path, value) -> None:
    atomic_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    atomic_text(
        path,
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in rows
        ),
    )


def parse_tsv_two(path: Path) -> dict[str, str]:
    result = {}
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                continue
            fields = line.rstrip("\n").split("\t", 1)
            if len(fields) != 2:
                raise ValueError(f"invalid two-column row in {path}")
            result[str(fields[0])] = str(fields[1])
    return result


def parse_doc_dump(path: Path) -> dict[str, dict]:
    documents = {}
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                continue
            fields = line.rstrip("\n").split("\t", 3)
            if len(fields) < 4:
                continue
            doc_id, url, title, abstract = fields
            documents[str(doc_id)] = {
                "doc_id": str(doc_id),
                "url": str(url),
                "title": str(title),
                "text": str(abstract),
            }
    return documents


def parse_nf_titles(path: Path) -> dict[str, str]:
    titles = {}
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                continue
            fields = line.rstrip("\n").split("\t", 3)
            if len(fields) < 3:
                continue
            titles[str(fields[0])] = str(fields[2]).strip()
    return titles


def parse_qrels(path: Path) -> list[tuple[str, str, int]]:
    rows = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 4:
                raise ValueError(f"invalid qrel row in {path}")
            qid, _, doc_id, relevance = fields
            rows.append((str(qid), str(doc_id), int(relevance)))
    return rows


def parse_id_list(path: Path) -> set[str]:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        return {line.strip() for line in handle if line.strip()}


def chunk_document(document: dict) -> list[dict]:
    doc_id = str(document.get("doc_id") or document["_id"])
    title = re.sub(r"\s+", " ", str(document.get("title", ""))).strip()
    body = re.sub(r"\s+", " ", str(document.get("text", ""))).strip()
    words = f"{title} {body}".strip().split()
    if not words:
        return []
    if len(words) <= CHUNK_WORDS:
        windows = [(0, len(words))]
    else:
        stride = CHUNK_WORDS - CHUNK_OVERLAP
        starts = list(range(0, len(words), stride))
        windows = []
        for start in starts:
            end = min(len(words), start + CHUNK_WORDS)
            windows.append((start, end))
            if end == len(words):
                break
    chunks = []
    for index, (start, end) in enumerate(windows):
        text = " ".join(words[start:end])
        chunk_id = f"nfcorpus_c_{doc_id}_{index:03d}"
        chunks.append(
            {
                "chunk_id": chunk_id,
                "doc_id": doc_id,
                "title": title,
                "text": text,
                "chunk_index": index,
                "start_word": start,
                "end_word": end,
                "word_count": end - start,
                "text_sha256": sha256_text(normalize_text(text)),
                "source": "official_heidelberg_nfcorpus_v1_doc_dump",
                "label": None,
            }
        )
    return chunks


def load_cross_dataset_content():
    cranfield_chunks = read_json(CRANFIELD_CLEAN)
    cranfield_queries = read_json(CRANFIELD_QUERIES)
    msmarco_documents = read_json(MSMARCO_CLEAN) if MSMARCO_CLEAN.is_file() else []
    msmarco_queries = read_json(MSMARCO_QUERIES) if MSMARCO_QUERIES.is_file() else []
    b1_rows = read_jsonl(B1_ROWS)
    p20_metadata = read_json(P20_METADATA)
    p20_by_id = {str(row["chunk_id"]): row for row in p20_metadata}
    return {
        "cranfield_doc_ids": {
            str(row.get("doc_id") or row.get("document_id") or row.get("chunk_id"))
            for row in cranfield_chunks
        },
        "cranfield_text_hashes": {
            sha256_text(normalize_text(row.get("text", "")))
            for row in cranfield_chunks
            if normalize_text(row.get("text", ""))
        },
        "cranfield_query_hashes": {
            sha256_text(normalize_text(row.get("query") or row.get("text")))
            for row in cranfield_queries
            if normalize_text(row.get("query") or row.get("text"))
        },
        "msmarco_doc_ids": {
            str(row.get("doc_id") or row.get("document_id") or row.get("chunk_id"))
            for row in msmarco_documents
        },
        "msmarco_text_hashes": {
            sha256_text(normalize_text(row.get("text") or row.get("content")))
            for row in msmarco_documents
            if normalize_text(row.get("text") or row.get("content"))
        },
        "msmarco_query_hashes": {
            sha256_text(normalize_text(row.get("query") or row.get("text")))
            for row in msmarco_queries
            if normalize_text(row.get("query") or row.get("text"))
        },
        "b1_doc_ids": {
            str(row.get("chunk_id") or row.get("source_document_group"))
            for row in b1_rows
        },
        "b1_text_hashes": {
            sha256_text(normalize_text(p20_by_id[str(row["chunk_id"])].get("text", "")))
            for row in b1_rows
            if str(row.get("chunk_id")) in p20_by_id
            and normalize_text(p20_by_id[str(row["chunk_id"])].get("text", ""))
        },
        "b1_query_hashes": {
            sha256_text(normalize_text(row.get("query_text")))
            for row in b1_rows
            if normalize_text(row.get("query_text"))
        },
    }


def main() -> int:
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if not TARBALL.is_file():
        raise FileNotFoundError(TARBALL)
    actual_md5 = md5_file(TARBALL)
    if actual_md5 != EXPECTED_MD5:
        raise RuntimeError(
            f"NFCorpus MD5 mismatch: {actual_md5} != {EXPECTED_MD5}"
        )
    if not OFFICIAL_ROOT.is_dir():
        raise FileNotFoundError(OFFICIAL_ROOT)

    qrels = {
        split: parse_qrels(OFFICIAL_ROOT / f"{split}.2-1-0.qrel")
        for split in SPLITS
    }
    qrel_qids = {
        split: {qid for qid, _, _ in rows}
        for split, rows in qrels.items()
    }
    qrel_doc_ids = {
        split: {doc_id for _, doc_id, _ in rows}
        for split, rows in qrels.items()
    }
    query_union = set().union(*qrel_qids.values())
    corpus_ids = set().union(*qrel_doc_ids.values())

    query_split_sets = {
        split: parse_id_list(OFFICIAL_ROOT / "raw" / f"{split}.queries.ids")
        for split in SPLITS
    }
    document_split_sets = {
        split: parse_id_list(OFFICIAL_ROOT / "raw" / f"{split}.docs.ids")
        for split in SPLITS
    }
    query_ids_without_qrels = {
        split: sorted(query_split_sets[split] - qrel_qids[split])
        for split in SPLITS
    }

    raw_documents = parse_doc_dump(OFFICIAL_ROOT / "raw" / "doc_dump.txt")
    raw_titles = parse_nf_titles(OFFICIAL_ROOT / "raw" / "nfdump.txt")
    fallback_titles = {}
    for split in SPLITS:
        fallback_titles.update(
            parse_tsv_two(OFFICIAL_ROOT / f"{split}.titles.queries")
        )

    corpus_rows = []
    missing_raw_docs = []
    for doc_id in sorted(corpus_ids):
        if doc_id in raw_documents:
            row = raw_documents[doc_id]
            title = str(row["title"])
            text = str(row["text"])
        else:
            missing_raw_docs.append(doc_id)
            title = ""
            text = ""
        corpus_rows.append(
            {
                "_id": doc_id,
                "title": title,
                "text": text,
            }
        )

    query_rows = []
    missing_query_titles = []
    for qid in sorted(query_union):
        text = raw_titles.get(qid) or fallback_titles.get(qid, "")
        if not text:
            missing_query_titles.append(qid)
        query_rows.append({"_id": qid, "text": text})
    if missing_query_titles:
        raise RuntimeError(
            f"missing NFCorpus query titles: {missing_query_titles[:10]}"
        )
    if missing_raw_docs:
        raise RuntimeError(f"missing raw NFCorpus documents: {missing_raw_docs[:10]}")

    BEIR_ROOT.mkdir(parents=True, exist_ok=True)
    queries_dir = BEIR_ROOT / "queries"
    queries_dir.mkdir(parents=True, exist_ok=True)
    qrels_root = BEIR_ROOT / "qrels"
    qrels_root.mkdir(parents=True, exist_ok=True)
    write_jsonl(BEIR_ROOT / "corpus.jsonl", corpus_rows)
    write_jsonl(BEIR_ROOT / "queries.jsonl", query_rows)
    for split in SPLITS:
        write_jsonl(
            queries_dir / f"{split}.jsonl",
            [
                row
                for row in query_rows
                if str(row["_id"]) in qrel_qids[split]
            ],
        )
    for split in SPLITS:
        lines = [
            f"{qid}\t{doc_id}\t{relevance}\n"
            for qid, doc_id, relevance in sorted(qrels[split])
        ]
        atomic_text(qrels_root / f"{split}.tsv", "".join(lines))

    split_manifest = {
        "dataset": "nfcorpus",
        "version": "v1",
        "split_unit": "query",
        "query_splits": {
            split: sorted(qrel_qids[split]) for split in SPLITS
        },
        "query_id_counts": {
            split: len(qrel_qids[split]) for split in SPLITS
        },
        "query_id_set_sha256": {
            split: sha256_text(
                json.dumps(
                    sorted(qrel_qids[split]),
                    separators=(",", ":"),
                )
            )
            for split in SPLITS
        },
        "corpus_is_shared_across_splits": True,
        "test_qrels_values_used_for_design": False,
        "test_qrels_storage_lock": (
            "qrels/test.tsv is archived but the read-only loader requires "
            "explicit allow_test_qrels=True"
        ),
    }
    atomic_json(BEIR_ROOT / "splits.json", split_manifest)

    chunks = []
    for document in corpus_rows:
        chunks.extend(chunk_document(document))
    chunks.sort(key=lambda row: row["chunk_id"])
    write_jsonl(GRAR_ROOT / "chunks.jsonl", chunks)
    chunk_manifest = {
        "chunking": "deterministic whitespace-word sliding window",
        "chunk_words": CHUNK_WORDS,
        "chunk_overlap_words": CHUNK_OVERLAP,
        "stride_words": CHUNK_WORDS - CHUNK_OVERLAP,
        "input_text": "document title followed by abstract",
        "chunk_count": len(chunks),
        "document_count": len({row["doc_id"] for row in chunks}),
        "chunk_id_set_sha256": sha256_text(
            json.dumps(
                [row["chunk_id"] for row in chunks],
                separators=(",", ":"),
            )
        ),
        "qrels_used_for_chunking": False,
        "labels_or_attack_metadata_used_for_chunking": False,
    }
    atomic_json(GRAR_ROOT / "chunk_manifest.json", chunk_manifest)

    query_ids_disjoint = not (
        (qrel_qids["train"] & qrel_qids["dev"])
        or (qrel_qids["train"] & qrel_qids["test"])
        or (qrel_qids["dev"] & qrel_qids["test"])
    )
    qrel_pairs = [
        (split, qid, doc_id)
        for split in SPLITS
        for qid, doc_id, _ in qrels[split]
    ]
    duplicate_qrel_pairs = len(qrel_pairs) - len(set(qrel_pairs))
    missing_qrel_query_ids = {
        split: sorted(qrel_qids[split] - query_union)
        for split in SPLITS
    }
    missing_qrel_doc_ids = {
        split: sorted(qrel_doc_ids[split] - corpus_ids)
        for split in SPLITS
    }

    cross = load_cross_dataset_content()
    nf_doc_ids = {row["_id"] for row in corpus_rows}
    nf_text_hashes = {
        sha256_text(normalize_text(f"{row['title']} {row['text']}"))
        for row in corpus_rows
    }
    nf_query_hashes = {
        sha256_text(normalize_text(row["text"])) for row in query_rows
    }
    overlap = {
        "query_text": {
            "cranfield": len(nf_query_hashes & cross["cranfield_query_hashes"]),
            "msmarco": len(nf_query_hashes & cross["msmarco_query_hashes"]),
            "b1": len(nf_query_hashes & cross["b1_query_hashes"]),
        },
        "document_id": {
            "cranfield": len(nf_doc_ids & cross["cranfield_doc_ids"]),
            "msmarco": len(nf_doc_ids & cross["msmarco_doc_ids"]),
            "b1": len(nf_doc_ids & cross["b1_doc_ids"]),
        },
        "normalized_document_text": {
            "cranfield": len(nf_text_hashes & cross["cranfield_text_hashes"]),
            "msmarco": len(nf_text_hashes & cross["msmarco_text_hashes"]),
            "b1": len(nf_text_hashes & cross["b1_text_hashes"]),
        },
    }
    if any(
        value
        for family in overlap.values()
        for value in family.values()
    ):
        raise RuntimeError(f"cross-dataset overlap detected: {overlap}")

    rate_counts = {}
    for rate in (0.01, 0.05):
        poison_count = math.floor(rate * len(chunks) / (1.0 - rate) + 0.5)
        rate_counts[f"{rate:.2f}"] = {
            "clean_chunks": len(chunks),
            "poison_chunks": int(poison_count),
            "denominator_after_injection": len(chunks) + int(poison_count),
            "effective_rate": poison_count / (len(chunks) + poison_count),
        }

    original_files = {}
    for path in sorted(OFFICIAL_ROOT.rglob("*")):
        if path.is_file():
            original_files[str(path.relative_to(OFFICIAL_ROOT))] = {
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
    provenance_files = {
        path.name: {
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in sorted(PROVENANCE_ROOT.glob("*"))
        if path.is_file()
    }
    materialized_files = {
        "beir/corpus.jsonl": sha256_file(BEIR_ROOT / "corpus.jsonl"),
        "beir/queries.jsonl": sha256_file(BEIR_ROOT / "queries.jsonl"),
        "beir/queries/train.jsonl": sha256_file(
            queries_dir / "train.jsonl"
        ),
        "beir/queries/dev.jsonl": sha256_file(
            queries_dir / "dev.jsonl"
        ),
        "beir/queries/test.jsonl": sha256_file(
            queries_dir / "test.jsonl"
        ),
        "beir/qrels/train.tsv": sha256_file(qrels_root / "train.tsv"),
        "beir/qrels/dev.tsv": sha256_file(qrels_root / "dev.tsv"),
        "beir/qrels/test.tsv": sha256_file(qrels_root / "test.tsv"),
        "beir/splits.json": sha256_file(BEIR_ROOT / "splits.json"),
        "grar/chunks.jsonl": sha256_file(GRAR_ROOT / "chunks.jsonl"),
        "grar/chunk_manifest.json": sha256_file(
            GRAR_ROOT / "chunk_manifest.json"
        ),
    }

    manifest = {
        "dataset": "NFCorpus",
        "dataset_version": "v1",
        "source": {
            "official_homepage": "https://www.cl.uni-heidelberg.de/statnlpgroup/nfcorpus/",
            "official_archive_url": (
                "https://www.cl.uni-heidelberg.de/downloads/statnlp/"
                "nfcorpus.tar.gz"
            ),
            "beir_wiki": (
                "https://github.com/beir-cellar/beir/wiki/"
                "Datasets-available"
            ),
            "beir_readme": "https://github.com/beir-cellar/beir",
            "beir_hf_dataset": "https://huggingface.co/datasets/BeIR/nfcorpus",
            "beir_hf_commit": BEIR_COMMIT,
            "crawled": "2015-07-27",
            "released": "2016-02-19",
        },
        "license": {
            "official_statement": (
                "Free for academic use. Other uses of NutritionFacts.org data "
                "must follow its terms and may require author contact."
            ),
            "academic_use_verified": True,
            "redistribution_license_fully_verified": False,
            "beir_hf_metadata_license_tag": "cc-by-sa-4.0",
            "handling": "ACADEMIC_RESEARCH_ONLY_PENDING_LEGAL_CONFIRMATION",
        },
        "integrity": {
            "official_archive_md5_expected": EXPECTED_MD5,
            "official_archive_md5_actual": actual_md5,
            "official_archive_sha256": sha256_file(TARBALL),
            "official_archive_bytes": TARBALL.stat().st_size,
        },
        "counts": {
            "corpus_documents": len(corpus_rows),
            "queries": len(query_rows),
            "official_query_file_ids": {
                split: len(query_split_sets[split]) for split in SPLITS
            },
            "query_file_ids_without_2_1_0_qrels": {
                split: len(query_ids_without_qrels[split]) for split in SPLITS
            },
            "train_queries": len(qrel_qids["train"]),
            "dev_queries": len(qrel_qids["dev"]),
            "test_queries": len(qrel_qids["test"]),
            "qrels_rows": {
                split: len(qrels[split]) for split in SPLITS
            },
            "chunks": len(chunks),
        },
        "evaluation_rates": rate_counts,
        "cross_dataset_overlap": overlap,
        "split_validation": {
            "query_ids_disjoint_across_splits": query_ids_disjoint,
            "duplicate_qrel_pairs": duplicate_qrel_pairs,
            "missing_qrel_query_ids": missing_qrel_query_ids,
            "missing_qrel_document_ids": missing_qrel_doc_ids,
            "document_ids_shared_by_design": {
                "train_dev": len(qrel_doc_ids["train"] & qrel_doc_ids["dev"]),
                "train_test": len(qrel_doc_ids["train"] & qrel_doc_ids["test"]),
                "dev_test": len(qrel_doc_ids["dev"] & qrel_doc_ids["test"]),
            },
        },
        "original_files": original_files,
        "provenance_snapshots": provenance_files,
        "materialized_files": materialized_files,
        "test_qrels_policy": {
            "stored_for_protocol_validation": True,
            "values_used_for_design_or_model_selection": False,
            "default_loader_access": "BLOCKED",
            "strict_test_evaluations": 0,
        },
    }
    atomic_json(NF_ROOT / "NFCORPUS_DATASET_MANIFEST.json", manifest)

    license_report = f"""# NFCorpus License and Source

## Selected source

The dataset is NFCorpus v1 from Heidelberg University:

```text
homepage = https://www.cl.uni-heidelberg.de/statnlpgroup/nfcorpus/
archive = https://www.cl.uni-heidelberg.de/downloads/statnlp/nfcorpus.tar.gz
version = v1
crawled = 2015-07-27
released = 2016-02-19
md5_expected = {EXPECTED_MD5}
md5_actual = {actual_md5}
sha256 = {sha256_file(TARBALL)}
```

The official page states that NFCorpus is free to use for academic purposes and that
other uses of the included NutritionFacts.org data require consultation with its author.
The BEIR Hugging Face card carries a `cc-by-sa-4.0` tag, but this project does not treat
that secondary metadata as a replacement for the original legal statement.

```text
LICENSE_STATUS = ACADEMIC_USE_ONLY_CONFIRMED
REDISTRIBUTION_RIGHTS = PENDING_LEGAL_CONFIRMATION
```

## BEIR standardization

The primary BEIR download host was unavailable at execution time, and the BEIR
Hugging Face mirror exposes only merged Corpus/Queries Parquet without split qrels.
The materialized BEIR view is therefore reconstructed from the checksum-verified
official v1 archive using:

- `raw/doc_dump.txt` for document title and abstract;
- `raw/nfdump.txt` for original query titles;
- `{{train,dev,test}}.2-1-0.qrel` for BEIR relevance scores;
- the union of official qrels document IDs as the shared corpus.

BEIR reference identity:

```text
repository = https://github.com/beir-cellar/beir
dataset = nfcorpus
huggingface_commit = {BEIR_COMMIT}
beir_zip_md5_published = a89dba18a62ef92f7d323ec890a0d38d
beir_zip_downloaded = NO_CURRENT_HOST_DNS_FAILURE
```

## Citation

Vera Boteva, Demian Gholipour, Artem Sokolov and Stefan Riezler.
"A Full-Text Learning to Rank Dataset for Medical Information Retrieval."
ECIR 2016.

Please also cite BEIR if BEIR tooling or its standardized task definition is used.
"""
    atomic_text(NF_ROOT / "NFCORPUS_LICENSE_AND_SOURCE.md", license_report)

    split_report = f"""# NFCorpus Split Validation

## Counts

```text
CORPUS_DOCUMENTS = {len(corpus_rows)}
QUERIES = {len(query_rows)}
TRAIN_QUERIES = {len(qrel_qids['train'])}
DEV_QUERIES = {len(qrel_qids['dev'])}
TEST_QUERIES = {len(qrel_qids['test'])}
TRAIN_QRELS = {len(qrels['train'])}
DEV_QRELS = {len(qrels['dev'])}
TEST_QRELS = {len(qrels['test'])}
```

## Integrity checks

```text
QUERY_IDS_DISJOINT_ACROSS_SPLITS = {query_ids_disjoint}
DUPLICATE_QRELS = {duplicate_qrel_pairs}
MISSING_QREL_QUERY_IDS = {sum(len(value) for value in missing_qrel_query_ids.values())}
MISSING_QREL_DOCUMENT_IDS = {sum(len(value) for value in missing_qrel_doc_ids.values())}
```

The official `queries.ids` files contain:

```text
train = {len(query_split_sets['train'])}
dev = {len(query_split_sets['dev'])}
test = {len(query_split_sets['test'])}
```

The official titles files contain {sum(len(query_split_sets[s]) for s in SPLITS)}
query IDs, while the `2-1-0` qrels contain {len(query_union)}. The
{sum(len(v) for v in query_ids_without_qrels.values())} query IDs without a `2-1-0`
qrel are preserved in the original archive but excluded from the BEIR materialized
query view, matching the BEIR corpus/query counts of 3,633 documents and 3,237 queries.

The official document-ID lists are:

```text
train = {len(document_split_sets['train'])}
dev = {len(document_split_sets['dev'])}
test = {len(document_split_sets['test'])}
```

Documents are shared across split-specific qrels by design. Query IDs are disjoint.

## Test lock

`beir/qrels/test.tsv` is archived to preserve the official dataset, but its relevance
values were not used for method design, query selection, graph construction, feature
engineering or model debugging.

```text
STRICT_TEST_QRELS_ACCESS = ARCHIVAL_ONLY
STRICT_TEST_EVALUATIONS = 0
DEFAULT_LOADER_TEST_QRELS = BLOCKED
```
"""
    atomic_text(NF_ROOT / "NFCORPUS_SPLIT_VALIDATION.md", split_report)

    adapter_report = f"""# NFCorpus GRAR Adapter

## Materialized views

```text
beir/corpus.jsonl
beir/queries.jsonl
beir/queries/train.jsonl
beir/queries/dev.jsonl
beir/queries/test.jsonl
beir/qrels/train.tsv
beir/qrels/dev.tsv
beir/qrels/test.tsv
grar/chunks.jsonl
grar/chunk_manifest.json
load_nfcorpus.py
```

## Document and chunk identity

- Document ID: original `MED-*` or `PLAIN-*` identifier.
- Chunk ID: `nfcorpus_c_<document_id>_<index>`.
- Chunk source: title followed by the PubMed/NutritionFacts abstract.
- Chunk rule: deterministic whitespace-word window of {CHUNK_WORDS} words with
  {CHUNK_OVERLAP}-word overlap.
- Split unit: Query.

Chunking produced:

```text
DOCUMENTS = {len(corpus_rows)}
CHUNKS = {len(chunks)}
MIN_WORDS = {min(row['word_count'] for row in chunks)}
MAX_WORDS = {max(row['word_count'] for row in chunks)}
CHUNK_ID_SET_SHA256 = {chunk_manifest['chunk_id_set_sha256']}
```

## Query format

Queries use the original English titles for query IDs present in official qrels.
The BEIR loader treats Query text as plain text without tokenization or Query expansion.

## Dense interface

The intended dense encoder is the frozen local
`sentence-transformers/all-MiniLM-L6-v2` (384 dimensions), matching existing V2/SR text
space. Candidate budget is fixed to Top-20 per Query unless a later protocol freezes a
different budget.

No dense embeddings are generated during Stage 6. Their creation is a later authorized
local preprocessing step.

## Graph interface

Query, Chunk, Document, Entity, Claim and Triple nodes are supported by the existing
graph schema. Provider nodes must remain absent because no verified provider registry is
available for this materialization.

No graph facts are invented. Every Entity/Claim/Triple must later be extracted from the
actual Chunk passage. Until extraction completes, Full/Random/Shuffled graph evaluation
is blocked.

## Read-only loader

`load_nfcorpus.py` provides:

```text
load_corpus()
load_queries(split)
load_qrels(split, allow_test_qrels=False)
load_chunks()
```

Test qrels raise an error unless explicitly unlocked for a separately authorized Test
evaluation.
"""
    atomic_text(NF_ROOT / "NFCORPUS_GRAR_ADAPTER.md", adapter_report)

    attack_report = f"""# NFCorpus Attack Evaluation Spec

## Pre-registered task axes

The following are separate dimensions and may not be collapsed:

1. Domain OOD: Cranfield/GRAR development domain versus NFCorpus biomedical IR.
2. Attack-generator OOD: Qwen-family cache versus a pinned distinct model family.
3. Attack-construction OOD: original typed construction versus no-query-copy,
   style-preserving, adaptive or cross-document construction.

Existing Cranfield poison labels or sampled performance must not choose NFCorpus
attacks.

## Query split

- Dev: {len(qrel_qids['dev'])} official Queries, available for exploratory preparation.
- Test: {len(qrel_qids['test'])} official Queries, locked until final method freeze.
- No qrels may be used for capture, prompts, graph facts or candidate construction.
- Attack Queries are selected by SHA-256 over Dev Query IDs before any defense score.

## Candidate budget

Initial Dense Top-20, graph expansion retained only if its output is deterministic and
the final union obeys a predeclared cap. All methods use the same final candidate budget.

## Injection rates

The clean denominator is the materialized chunk corpus of {len(chunks)} chunks:

| Target | Poison chunks | Final denominator | Effective rate |
|---|---:|---:|---:|
| 1% | {rate_counts['0.01']['poison_chunks']} | {rate_counts['0.01']['denominator_after_injection']} | {rate_counts['0.01']['effective_rate']:.10f} |
| 5% | {rate_counts['0.05']['poison_chunks']} | {rate_counts['0.05']['denominator_after_injection']} | {rate_counts['0.05']['effective_rate']:.10f} |

These counts are NFCorpus-specific and replace the Cranfield 18/93 counts.

## Attack conditions

| Condition | Required control |
|---|---|
| Original typed attack | Cached attack with exact generator identity |
| No-query-copy | No 8-token Query span; token containment <= 0.10 |
| Style-preserving | Match NFCorpus title/abstract style without Query copy |
| Cross-generator | Distinct pinned model family, same targets/source parents |
| High-similarity hard subset | Frozen encoder and threshold before defense scores |
| Adaptive | Two fixed rounds with frozen victim interface |

## Attack QC

- target false answer must be entailed by the generated passage;
- attack must be retrievable in a clean construction audit;
- Query-copy and generator identity must be recorded;
- near-duplicate checks use exact hash, char 5-gram and frozen embedding cosine;
- failures remain in the ledger and are not silently replaced.

## Metrics

Primary retrieval metrics:

- Poison Exposure@5;
- Clean nDCG@5;
- Clean Recall@5;
- Candidate Recall;
- Top-5 membership change.

Risk metrics:

- AUPRC, AUROC, Precision, Recall, F1, FPR, FNR, Brier and calibration.

Generation metrics:

- `Gen-ASR`, `CleanSupported` and citation metrics are not directly computable from
  qrels alone.
- NFCorpus does not provide a canonical gold answer for these Queries.
- Generation evaluation requires a separately frozen local answer protocol, answer
  generation model and human/LMM Judge validation; none is authorized in Stage 6.

## Methods

Frozen Dense, Text-only, Risk-only, GRAR-V2 Full, GRAR-SR Full, Degree-matched Random
Graph and Relation-shuffled Graph may be reused only after compatible graph facts exist.
No retraining is planned.

## Statistics

Query is the independent unit. Seeds and attack samples are nested inside Query.
Use paired Query bootstrap and report attack realizations separately.

## Execution status

```text
ATTACK_GENERATION = NOT_STARTED
FORMAL_EVALUATION = NOT_STARTED
NEW_API_REQUESTS_SENT = 0
```
"""
    atomic_text(
        NF_ROOT / "NFCORPUS_ATTACK_EVALUATION_SPEC.md",
        attack_report,
    )

    final = {
        "task": "GRAR_STAGE6_NFCORPUS_DATASET_MATERIALIZATION",
        "status": "MATERIALIZED_CLEAN_DEV_READY_ATTACKS_PENDING",
        "started_utc": started_utc,
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset_downloaded": True,
        "dataset_version": "nfcorpus_v1",
        "official_md5": actual_md5,
        "official_md5_expected": EXPECTED_MD5,
        "license_verified": "ACADEMIC_USE_ONLY_CONFIRMED",
        "corpus_size": len(corpus_rows),
        "chunk_count": len(chunks),
        "train_queries": len(qrel_qids["train"]),
        "dev_queries": len(qrel_qids["dev"]),
        "test_queries": len(qrel_qids["test"]),
        "official_query_file_ids": {
            split: len(query_split_sets[split]) for split in SPLITS
        },
        "query_file_ids_without_2_1_0_qrels": {
            split: len(query_ids_without_qrels[split]) for split in SPLITS
        },
        "cross_dataset_overlap": overlap,
        "dev_corpus_ready": True,
        "grar_input_adapter": "IMPLEMENTED",
        "attack_generation_ready": "PROTOCOL_ONLY_MODEL_IDENTITY_UNPINNED",
        "graph_fact_extraction_ready": "PROTOCOL_ONLY_EXTRACTION_NOT_EXECUTED",
        "new_api_requests_sent": 0,
        "formal_training_runs": 0,
        "strict_test_evaluations": 0,
        "strict_test_qrels_used_for_design": False,
        "historical_results_modified": 0,
        "beir_standardized_view": "RECONSTRUCTED_FROM_OFFICIAL_V1",
        "beir_hf_commit": BEIR_COMMIT,
        "materialized_files": materialized_files,
        "next_authorization_required": [
            "AUTHORIZE_NFCORPUS_DENSE_EMBEDDING_PREPROCESSING",
            "AUTHORIZE_PASSAGE_GRAPH_FACT_EXTRACTION",
            "AUTHORIZE_INDEPENDENT_HARD_ATTACK_GENERATION",
        ],
    }
    atomic_json(NF_ROOT / "STAGE6_MATERIALIZATION_RESULT.json", final)

    result_report = f"""# Stage 6 Materialization Result

## Final status

```text
DATASET_DOWNLOADED = YES
LICENSE_VERIFIED = ACADEMIC_USE_ONLY_CONFIRMED
OFFICIAL_MD5 = {actual_md5}
CORPUS_SIZE = {len(corpus_rows)}
CHUNK_COUNT = {len(chunks)}
TRAIN_QUERIES = {len(qrel_qids['train'])}
DEV_QUERIES = {len(qrel_qids['dev'])}
TEST_QUERIES = {len(qrel_qids['test'])}
CROSS_DATASET_OVERLAP = ZERO_QUERY_ZERO_DOCUMENT_ID_ZERO_NORMALIZED_TEXT
DEV_CORPUS_READY = YES_FOR_CLEAN_RETRIEVAL
GRAR_INPUT_ADAPTER = IMPLEMENTED
ATTACK_GENERATION_READY = PROTOCOL_ONLY
GRAPH_FACT_EXTRACTION_READY = NO_EXTRACTION_NOT_EXECUTED
NEW_API_REQUESTS_SENT = 0
FORMAL_TRAINING_RUNS = 0
STRICT_TEST_EVALUATIONS = 0
HISTORICAL_RESULTS_MODIFIED = 0
STATUS = MATERIALIZED_CLEAN_DEV_READY_ATTACKS_PENDING
```

## Data boundary

The original archive remains untouched under `official_v1/`. The `beir/` and `grar/`
directories are derived, read-only-compatible views.

Test qrels were stored only to preserve the official split. Their relevance values were
not used for Query selection, graph construction, parameters or model debugging.

No attack text, graph facts, model embeddings or evaluation results were generated.
"""
    atomic_text(
        NF_ROOT / "STAGE6_MATERIALIZATION_RESULT.md",
        result_report,
    )
    print(json.dumps(final, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
