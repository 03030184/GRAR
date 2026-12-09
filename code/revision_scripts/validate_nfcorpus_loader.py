from __future__ import annotations

import importlib.util
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[4]
NF_ROOT = (
    PROJECT_ROOT
    / "revisions"
    / "major_revision"
    / "REVIEWER_DRIVEN_REVISION_V1"
    / "datasets"
    / "nfcorpus_v1"
)
LOADER_PATH = NF_ROOT / "load_nfcorpus.py"


def main() -> int:
    spec = importlib.util.spec_from_file_location("nfcorpus_loader", LOADER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load NFCorpus loader")
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)

    corpus = loader.load_corpus()
    dev_queries = loader.load_queries("dev")
    dev_qrels = loader.load_qrels("dev")
    chunks = loader.load_chunks()
    manifest = loader.load_split_manifest()

    if len(corpus) != 3633:
        raise RuntimeError(f"unexpected corpus size: {len(corpus)}")
    if len(dev_queries) != 324:
        raise RuntimeError(f"unexpected Dev query count: {len(dev_queries)}")
    if set(dev_qrels) != set(dev_queries):
        raise RuntimeError("Dev query/qrels ID mismatch")
    if len(chunks) != 6798:
        raise RuntimeError(f"unexpected chunk count: {len(chunks)}")
    if not manifest["test_qrels_storage_lock"]:
        raise RuntimeError("missing Test lock marker")

    test_qrels_blocked = False
    try:
        loader.load_qrels("test", allow_strict_test=False)
    except PermissionError:
        test_qrels_blocked = True
    if not test_qrels_blocked:
        raise RuntimeError("Test qrels were not blocked by default")

    print(
        json.dumps(
            {
                "status": "PASS",
                "corpus": len(corpus),
                "dev_queries": len(dev_queries),
                "dev_qrels_queries": len(dev_qrels),
                "chunks": len(chunks),
                "test_qrels_default": "BLOCKED",
                "sample_document": "MED-10",
                "sample_title": corpus["MED-10"]["title"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
