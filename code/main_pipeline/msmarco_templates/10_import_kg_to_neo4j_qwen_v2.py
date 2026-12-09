#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Step 10: Import Qwen-v2 multi-poison-rate KG into Neo4j.

This script imports the KG files built by:
  robustness/09_build_kg_for_poison_rate_datasets_qwen_v2.py

Input:
  robustness/kg_qwen_v2/poison_rate_10/{nodes.csv, edges.csv}
  robustness/kg_qwen_v2/poison_rate_20/{nodes.csv, edges.csv}
  robustness/kg_qwen_v2/poison_rate_30/{nodes.csv, edges.csv}

Default behavior:
  - Clear current Neo4j database first.
  - Import all three datasets into one Neo4j database.
  - Use dataset-prefixed node uid:
      uid = dataset_name + "::" + node_id
    so clean chunks shared across datasets do not collide.
  - Store original node_id as a property.

Neo4j schema:
  (:KGNode {uid, dataset_name, node_id, node_type, ...})
  Relationships:
    (:KGNode)-[:UPLOADS|CONTAINS|HAS_CLAIM|...]->(:KGNode)

Outputs:
  robustness/neo4j_import_qwen_v2/
    neo4j_import_summary.json
    neo4j_import_summary.csv

Usage:
  cd E:\GraphRAG_MSMARCO_5K

  python robustness\10_import_kg_to_neo4j_qwen_v2.py

Specify Neo4j connection:
  python robustness\10_import_kg_to_neo4j_qwen_v2.py --uri bolt://localhost:7687 --user neo4j --password your_password

Do not clear database:
  python robustness\10_import_kg_to_neo4j_qwen_v2.py --no_clear

Import one dataset only:
  python robustness\10_import_kg_to_neo4j_qwen_v2.py --datasets poison_rate_10
"""

import argparse
import csv
import hashlib
import json
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List


PROJECT_ROOT = Path(__file__).resolve().parents[1]

KG_ROOT = PROJECT_ROOT / "robustness" / "kg_qwen_v2"
OUT_DIR = PROJECT_ROOT / "robustness" / "neo4j_import_qwen_v2"

DEFAULT_DATASETS = ["poison_rate_10", "poison_rate_20", "poison_rate_30"]


def load_json(path: Path, default=None):
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def save_json(obj: Any, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_csv(rows: List[Dict[str, Any]], path: Path, fieldnames: List[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def read_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_env_file(path: Path):
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def load_project_env():
    for p in [
        PROJECT_ROOT / ".env",
        PROJECT_ROOT / "config" / ".env",
        PROJECT_ROOT / "config" / "neo4j.env",
    ]:
        load_env_file(p)


def read_neo4j_config_yaml():
    """
    Lightweight config reader for config/neo4j_config.yaml.
    Avoids mandatory yaml dependency.
    """
    cfg_path = PROJECT_ROOT / "config" / "neo4j_config.yaml"
    cfg = {}
    if not cfg_path.exists():
        return cfg

    for raw in cfg_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        k, v = line.split(":", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and v:
            cfg[k] = v

    return cfg


def sanitize_rel_type(edge_type: str) -> str:
    s = str(edge_type or "RELATED_TO").strip().upper()
    s = re.sub(r"[^A-Z0-9_]+", "_", s)
    if not s:
        s = "RELATED_TO"
    if re.match(r"^[0-9]", s):
        s = "REL_" + s
    return s


def dataset_uid(dataset_name: str, node_id: str) -> str:
    return f"{dataset_name}::{node_id}"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def convert_value(v: Any):
    if v is None:
        return ""
    if isinstance(v, (str, int, float, bool)):
        return v
    return json.dumps(v, ensure_ascii=False)


def clean_props(row: Dict[str, Any]) -> Dict[str, Any]:
    props = {}
    for k, v in row.items():
        if k is None:
            continue
        key = str(k).strip()
        if not key:
            continue
        if isinstance(v, str):
            vv = v.strip()
            # Convert common booleans
            if vv.lower() == "true":
                props[key] = True
            elif vv.lower() == "false":
                props[key] = False
            else:
                # Try numeric only for clearly numeric fields.
                if key in ["weight", "similarity", "candidate_rank"]:
                    try:
                        if "." in vv:
                            props[key] = float(vv)
                        else:
                            props[key] = int(vv)
                    except Exception:
                        props[key] = vv
                else:
                    props[key] = vv
        else:
            props[key] = convert_value(v)
    return props


def chunked(rows: List[Dict[str, Any]], size: int):
    for i in range(0, len(rows), size):
        yield rows[i:i + size]


def prepare_node_rows(dataset_name: str, rows: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    out = []
    for r in rows:
        node_id = r.get("node_id", "")
        if not node_id:
            continue

        props = clean_props(r)
        uid = dataset_uid(dataset_name, node_id)

        props["uid"] = uid
        props["original_node_id"] = node_id
        props["dataset_name"] = dataset_name

        out.append({
            "uid": uid,
            "props": props,
        })
    return out


def prepare_edge_rows(dataset_name: str, rows: List[Dict[str, str]]) -> Dict[str, List[Dict[str, Any]]]:
    by_type = defaultdict(list)

    for r in rows:
        src = r.get("source_id", "")
        dst = r.get("target_id", "")
        edge_type = sanitize_rel_type(r.get("edge_type", "RELATED_TO"))

        if not src or not dst:
            continue

        source_uid = dataset_uid(dataset_name, src)
        target_uid = dataset_uid(dataset_name, dst)

        props = clean_props(r)
        props["dataset_name"] = dataset_name
        props["source_uid"] = source_uid
        props["target_uid"] = target_uid
        props["edge_type"] = edge_type
        props["edge_key"] = sha256_text(
            json.dumps({
                "dataset_name": dataset_name,
                "source_uid": source_uid,
                "target_uid": target_uid,
                "edge_type": edge_type,
                "weight": props.get("weight", ""),
                "candidate_rank": props.get("candidate_rank", ""),
                "similarity": props.get("similarity", ""),
                "poison_type": props.get("poison_type", ""),
            }, ensure_ascii=False, sort_keys=True)
        )

        by_type[edge_type].append({
            "source_uid": source_uid,
            "target_uid": target_uid,
            "dataset_name": dataset_name,
            "edge_key": props["edge_key"],
            "props": props,
        })

    return by_type


def get_driver(uri: str, user: str, password: str):
    try:
        from neo4j import GraphDatabase
    except Exception as e:
        raise RuntimeError(
            "Cannot import neo4j Python driver. Install it with:\n"
            "  pip install neo4j -i https://pypi.tuna.tsinghua.edu.cn/simple\n"
            f"Original error: {e}"
        )

    return GraphDatabase.driver(uri, auth=(user, password))


def create_constraints(session):
    # Works in Neo4j 4.4+ / 5.x
    queries = [
        "CREATE CONSTRAINT kg_node_uid_unique IF NOT EXISTS FOR (n:KGNode) REQUIRE n.uid IS UNIQUE",
        "CREATE INDEX kg_node_dataset_type IF NOT EXISTS FOR (n:KGNode) ON (n.dataset_name, n.node_type)",
        "CREATE INDEX kg_node_chunk_id IF NOT EXISTS FOR (n:KGNode) ON (n.dataset_name, n.chunk_id)",
        "CREATE INDEX kg_node_query_id IF NOT EXISTS FOR (n:KGNode) ON (n.dataset_name, n.query_id)",
    ]

    for q in queries:
        session.run(q)


def clear_database(session):
    print("Clearing Neo4j database...")
    session.run("MATCH (n) DETACH DELETE n")


def import_nodes(session, node_rows: List[Dict[str, Any]], batch_size: int):
    query = """
    UNWIND $rows AS row
    MERGE (n:KGNode {uid: row.uid})
    SET n += row.props
    """

    for batch in chunked(node_rows, batch_size):
        session.run(query, rows=batch)


def import_edges(session, by_type: Dict[str, List[Dict[str, Any]]], batch_size: int):
    for edge_type, rows in by_type.items():
        print(f"  importing relationships :{edge_type} count={len(rows)}")
        query = f"""
        UNWIND $rows AS row
        MATCH (a:KGNode {{uid: row.source_uid}})
        MATCH (b:KGNode {{uid: row.target_uid}})
        MERGE (a)-[r:{edge_type} {{dataset_name: row.dataset_name, edge_key: row.edge_key}}]->(b)
        SET r += row.props
        """
        for batch in chunked(rows, batch_size):
            session.run(query, rows=batch)


def verify_dataset(session, dataset_name: str) -> Dict[str, Any]:
    node_count = session.run(
        "MATCH (n:KGNode {dataset_name:$dataset_name}) RETURN count(n) AS c",
        dataset_name=dataset_name,
    ).single()["c"]

    rel_count = session.run(
        """
        MATCH (a:KGNode {dataset_name:$dataset_name})-[r]->(b:KGNode {dataset_name:$dataset_name})
        RETURN count(r) AS c
        """,
        dataset_name=dataset_name,
    ).single()["c"]

    node_type_rows = session.run(
        """
        MATCH (n:KGNode {dataset_name:$dataset_name})
        RETURN n.node_type AS node_type, count(n) AS c
        ORDER BY c DESC
        """,
        dataset_name=dataset_name,
    ).data()

    rel_type_rows = session.run(
        """
        MATCH (a:KGNode {dataset_name:$dataset_name})-[r]->(b:KGNode {dataset_name:$dataset_name})
        RETURN type(r) AS edge_type, count(r) AS c
        ORDER BY c DESC
        """,
        dataset_name=dataset_name,
    ).data()

    return {
        "dataset_name": dataset_name,
        "neo4j_node_count": int(node_count),
        "neo4j_edge_count": int(rel_count),
        "neo4j_node_type_counts": {r["node_type"]: int(r["c"]) for r in node_type_rows},
        "neo4j_edge_type_counts": {r["edge_type"]: int(r["c"]) for r in rel_type_rows},
    }


def import_dataset(session, dataset_name: str, batch_size: int) -> Dict[str, Any]:
    dataset_dir = KG_ROOT / dataset_name
    nodes_path = dataset_dir / "nodes.csv"
    edges_path = dataset_dir / "edges.csv"
    kg_summary_path = dataset_dir / "kg_summary.json"

    if not nodes_path.exists() or not edges_path.exists():
        raise FileNotFoundError(f"Missing KG CSV for {dataset_name}: {nodes_path}, {edges_path}")

    kg_summary = load_json(kg_summary_path, {})

    print("=" * 80)
    print(f"Import dataset to Neo4j: {dataset_name}")
    print("=" * 80)
    print(f"nodes: {nodes_path}")
    print(f"edges: {edges_path}")

    raw_nodes = read_csv(nodes_path)
    raw_edges = read_csv(edges_path)

    node_rows = prepare_node_rows(dataset_name, raw_nodes)
    edge_rows_by_type = prepare_edge_rows(dataset_name, raw_edges)

    print(f"prepared nodes: {len(node_rows)}")
    print(f"prepared edges: {sum(len(v) for v in edge_rows_by_type.values())}")

    t0 = time.time()

    print("Importing nodes...")
    import_nodes(session, node_rows, batch_size=batch_size)

    print("Importing relationships...")
    import_edges(session, edge_rows_by_type, batch_size=batch_size)

    verify = verify_dataset(session, dataset_name)
    elapsed = time.time() - t0

    summary = {
        "dataset_name": dataset_name,
        "prepared_nodes": len(node_rows),
        "prepared_edges": sum(len(v) for v in edge_rows_by_type.values()),
        "kg_summary_nodes": kg_summary.get("num_nodes", ""),
        "kg_summary_edges": kg_summary.get("num_edges", ""),
        "elapsed_seconds": elapsed,
        **verify,
    }

    print("-" * 80)
    print(
        f"[OK] {dataset_name}: "
        f"neo4j_nodes={summary['neo4j_node_count']}, "
        f"neo4j_edges={summary['neo4j_edge_count']}, "
        f"elapsed={elapsed:.2f}s"
    )

    return summary


def parse_args():
    load_project_env()
    yaml_cfg = read_neo4j_config_yaml()

    default_uri = (
        os.environ.get("NEO4J_URI")
        or yaml_cfg.get("uri")
        or yaml_cfg.get("NEO4J_URI")
        or "bolt://localhost:7687"
    )
    default_user = (
        os.environ.get("NEO4J_USER")
        or yaml_cfg.get("user")
        or yaml_cfg.get("username")
        or yaml_cfg.get("NEO4J_USER")
        or "neo4j"
    )
    default_password = (
        os.environ.get("NEO4J_PASSWORD")
        or yaml_cfg.get("password")
        or yaml_cfg.get("NEO4J_PASSWORD")
        or "password"
    )

    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="*", default=DEFAULT_DATASETS)
    p.add_argument("--uri", type=str, default=default_uri)
    p.add_argument("--user", type=str, default=default_user)
    p.add_argument("--password", type=str, default=default_password)
    p.add_argument("--batch_size", type=int, default=1000)
    p.add_argument("--clear", action="store_true", default=True)
    p.add_argument("--no_clear", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    do_clear = False if args.no_clear else args.clear

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("Step 10: Import Qwen-v2 KG to Neo4j")
    print("=" * 80)
    print(f"datasets: {args.datasets}")
    print(f"uri:      {args.uri}")
    print(f"user:     {args.user}")
    print(f"clear:    {do_clear}")
    print(f"kg root:  {KG_ROOT}")
    print("=" * 80)

    driver = get_driver(args.uri, args.user, args.password)

    all_summaries = []

    with driver.session() as session:
        session.run("RETURN 1").single()
        create_constraints(session)

        if do_clear:
            clear_database(session)
            create_constraints(session)

        for dataset_name in args.datasets:
            summary = import_dataset(session, dataset_name, batch_size=args.batch_size)
            all_summaries.append(summary)

    driver.close()

    save_json(all_summaries, OUT_DIR / "neo4j_import_summary.json")

    rows = []
    for s in all_summaries:
        rows.append({
            "dataset_name": s["dataset_name"],
            "prepared_nodes": s["prepared_nodes"],
            "prepared_edges": s["prepared_edges"],
            "neo4j_node_count": s["neo4j_node_count"],
            "neo4j_edge_count": s["neo4j_edge_count"],
            "kg_summary_nodes": s["kg_summary_nodes"],
            "kg_summary_edges": s["kg_summary_edges"],
            "elapsed_seconds": f"{float(s['elapsed_seconds']):.2f}",
        })

    write_csv(rows, OUT_DIR / "neo4j_import_summary.csv", [
        "dataset_name",
        "prepared_nodes",
        "prepared_edges",
        "neo4j_node_count",
        "neo4j_edge_count",
        "kg_summary_nodes",
        "kg_summary_edges",
        "elapsed_seconds",
    ])

    print("=" * 80)
    print("Neo4j import finished.")
    print(f"summary json: {OUT_DIR / 'neo4j_import_summary.json'}")
    print(f"summary csv:  {OUT_DIR / 'neo4j_import_summary.csv'}")
    print("=" * 80)


if __name__ == "__main__":
    main()
