# -*- coding: utf-8 -*-
"""
11_train_gnn_detector_qwen_v2.py

Train real GNN risk detectors for Cranfield Qwen-v2 multi-poison-rate graphs.

Inputs:
  robustness/gnn_graph_qwen_v2/{dataset}/pyg_graph.pt
  robustness/gnn_graph_qwen_v2/{dataset}/node_index.json
  robustness/gnn_graph_qwen_v2/{dataset}/split_indices.json

Outputs:
  robustness/gnn_detector_qwen_v2/{dataset}/best_model.pt
  robustness/gnn_detector_qwen_v2/{dataset}/risk_scores.csv
  robustness/gnn_detector_qwen_v2/{dataset}/risk_scores.json
  robustness/gnn_detector_qwen_v2/{dataset}/train_history.csv
  robustness/gnn_detector_qwen_v2/{dataset}/gnn_train_summary.json
  robustness/gnn_detector_qwen_v2/gnn_train_summary_all.json
  robustness/gnn_detector_qwen_v2/gnn_train_summary_all.csv

Important:
  - Ground-truth poison labels are used only for supervised training/evaluation.
  - The exported risk_score is the real GNN-predicted probability of poisoned class.
  - This is the score to be used in later GNN-risk-aware reranking.
"""

import argparse
import csv
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.data import HeteroData
    from torch_geometric.nn import HeteroConv, SAGEConv
except Exception as e:
    raise RuntimeError(
        "torch_geometric is required. Please install PyTorch Geometric in the graphrag environment."
    ) from e


DATASETS = ["poison_rate_10", "poison_rate_20", "poison_rate_30"]


def find_project_root() -> Path:
    here = Path(__file__).resolve()
    for p in [here.parent.parent, here.parent, Path.cwd()]:
        if (p / "robustness").exists() and (p / "data").exists():
            return p
    return here.parent.parent


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        if default is not None:
            return default
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            f.write("")
        return
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def load_torch(path: Path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def to_float(x: Any, default: float = 0.0) -> float:
    try:
        if x is None:
            return default
        v = float(x)
        if not math.isfinite(v):
            return default
        return v
    except Exception:
        return default


def safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b else 0.0


def binary_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """
    ROC-AUC fallback using rank statistic.
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=float)

    # average ranks for ties
    sorted_scores = y_score[order]
    i = 0
    while i < len(sorted_scores):
        j = i + 1
        while j < len(sorted_scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        if j - i > 1:
            avg_rank = (i + 1 + j) / 2.0
            ranks[order[i:j]] = avg_rank
        i = j

    rank_sum_pos = float(ranks[pos].sum())
    auc = (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    if int(y_true.sum()) == 0:
        return float("nan")
    order = np.argsort(-y_score)
    y = y_true[order]
    precisions = []
    tp = 0
    for i, val in enumerate(y, start=1):
        if val == 1:
            tp += 1
            precisions.append(tp / i)
    return float(np.mean(precisions)) if precisions else float("nan")


def binary_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    y_pred = (y_score >= threshold).astype(int)

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())

    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    acc = safe_div(tp + tn, len(y_true))
    specificity = safe_div(tn, tn + fp)
    bal_acc = 0.5 * (recall + specificity)

    try:
        from sklearn.metrics import roc_auc_score, average_precision_score
        auc = float(roc_auc_score(y_true, y_score)) if len(set(y_true.tolist())) == 2 else float("nan")
        ap = float(average_precision_score(y_true, y_score)) if int(y_true.sum()) > 0 else float("nan")
    except Exception:
        auc = binary_auc(y_true, y_score)
        ap = average_precision(y_true, y_score)

    return {
        "threshold": float(threshold),
        "accuracy": float(acc),
        "balanced_accuracy": float(bal_acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "specificity": float(specificity),
        "auc": float(auc) if math.isfinite(auc) else None,
        "ap": float(ap) if math.isfinite(ap) else None,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "num_samples": int(len(y_true)),
        "num_positive": int(y_true.sum()),
        "num_negative": int((y_true == 0).sum()),
        "avg_score_positive": float(np.mean(y_score[y_true == 1])) if int((y_true == 1).sum()) > 0 else None,
        "avg_score_negative": float(np.mean(y_score[y_true == 0])) if int((y_true == 0).sum()) > 0 else None,
    }


def best_f1_threshold(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[float, Dict[str, float]]:
    candidates = sorted(set([0.5] + [float(x) for x in np.quantile(y_score, np.linspace(0.02, 0.98, 49))]))
    best_t = 0.5
    best_m = binary_metrics(y_true, y_score, threshold=0.5)
    best_f = best_m["f1"]
    for t in candidates:
        m = binary_metrics(y_true, y_score, threshold=t)
        if m["f1"] > best_f:
            best_f = m["f1"]
            best_t = t
            best_m = m
    return float(best_t), best_m


class HeteroRiskGNN(nn.Module):
    """
    Relation-specific heterogeneous GNN.
    This is R-GCN-style in spirit: each edge type has its own message-passing module.
    """

    def __init__(
        self,
        node_types: List[str],
        edge_types: List[Tuple[str, str, str]],
        in_dim: int,
        hidden_dim: int = 128,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.node_types = list(node_types)
        self.edge_types = list(edge_types)
        self.dropout = float(dropout)

        self.input_proj = nn.ModuleDict({
            nt: nn.Linear(in_dim, hidden_dim)
            for nt in self.node_types
        })

        self.conv1 = HeteroConv({
            et: SAGEConv((hidden_dim, hidden_dim), hidden_dim)
            for et in self.edge_types
        }, aggr="sum")

        self.conv2 = HeteroConv({
            et: SAGEConv((hidden_dim, hidden_dim), hidden_dim)
            for et in self.edge_types
        }, aggr="sum")

        self.norms1 = nn.ModuleDict({nt: nn.LayerNorm(hidden_dim) for nt in self.node_types})
        self.norms2 = nn.ModuleDict({nt: nn.LayerNorm(hidden_dim) for nt in self.node_types})

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(hidden_dim, 2),
        )

    def _apply_conv(self, conv, x_dict, edge_index_dict, norms):
        out = conv(x_dict, edge_index_dict)
        new_dict = {}
        for nt, x in x_dict.items():
            if nt in out and out[nt] is not None:
                h = out[nt]
                # Residual connection. Dims are identical by construction.
                h = h + x
                h = norms[nt](h)
                h = F.relu(h)
                h = F.dropout(h, p=self.dropout, training=self.training)
                new_dict[nt] = h
            else:
                new_dict[nt] = x
        return new_dict

    def forward(self, x_dict, edge_index_dict):
        x_dict = {
            nt: F.relu(self.input_proj[nt](x))
            for nt, x in x_dict.items()
            if nt in self.input_proj
        }
        x_dict = {nt: F.dropout(x, p=self.dropout, training=self.training) for nt, x in x_dict.items()}
        x_dict = self._apply_conv(self.conv1, x_dict, edge_index_dict, self.norms1)
        x_dict = self._apply_conv(self.conv2, x_dict, edge_index_dict, self.norms2)
        logits = self.classifier(x_dict["Chunk"])
        return logits


def get_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def move_data_to_device(data: HeteroData, device: torch.device) -> HeteroData:
    return data.to(device)


@torch.no_grad()
def predict_scores(model: nn.Module, data: HeteroData) -> np.ndarray:
    model.eval()
    logits = model(data.x_dict, data.edge_index_dict)
    prob = F.softmax(logits, dim=-1)[:, 1]
    return prob.detach().cpu().numpy()


def eval_split(model: nn.Module, data: HeteroData, split: str, threshold: float = 0.5) -> Dict[str, float]:
    scores = predict_scores(model, data)
    y = data["Chunk"].y.detach().cpu().numpy()
    mask = data["Chunk"][f"{split}_mask"].detach().cpu().numpy().astype(bool)
    return binary_metrics(y[mask], scores[mask], threshold=threshold)


def monitor_value(metrics: Dict[str, Any]) -> float:
    auc = metrics.get("auc")
    if auc is not None and math.isfinite(float(auc)):
        return float(auc)
    return float(metrics.get("f1", 0.0))


def train_one_dataset(
    project_root: Path,
    dataset: str,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    in_dir = project_root / "robustness" / "gnn_graph_qwen_v2" / dataset
    out_dir = project_root / "robustness" / "gnn_detector_qwen_v2" / dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_path = out_dir / "gnn_train_summary.json"
    if summary_path.exists() and not args.overwrite:
        print(f"  [SKIP] existing summary found: {summary_path}")
        return read_json(summary_path)

    data: HeteroData = load_torch(in_dir / "pyg_graph.pt", map_location="cpu")
    node_index = read_json(in_dir / "node_index.json")

    device = get_device(args.device)
    data = move_data_to_device(data, device)

    in_dim = int(data["Chunk"].x.shape[1])
    node_types = list(data.node_types)
    edge_types = list(data.edge_types)

    model = HeteroRiskGNN(
        node_types=node_types,
        edge_types=edge_types,
        in_dim=in_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)

    y = data["Chunk"].y
    train_mask = data["Chunk"].train_mask
    train_y = y[train_mask]
    clean_count = int((train_y == 0).sum().item())
    poison_count = int((train_y == 1).sum().item())
    poison_weight = min(clean_count / max(1, poison_count), args.max_poison_weight)
    class_weight = torch.tensor([1.0, float(poison_weight)], dtype=torch.float32, device=device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weight)

    best_state = None
    best_epoch = -1
    best_monitor = -1e9
    best_val_metrics = None
    history = []
    start = time.time()
    no_improve = 0

    print(f"  device: {device}")
    print(f"  node_types={len(node_types)}, edge_types={len(edge_types)}, in_dim={in_dim}, hidden={args.hidden_dim}")
    print(f"  train clean={clean_count}, poison={poison_count}, class_weight=[1.0, {poison_weight:.4f}]")

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(data.x_dict, data.edge_index_dict)
        loss = criterion(logits[train_mask], y[train_mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        if epoch % args.eval_every == 0 or epoch == 1 or epoch == args.epochs:
            train_m = eval_split(model, data, "train", threshold=0.5)
            val_m = eval_split(model, data, "val", threshold=0.5)
            mon = monitor_value(val_m)
            row = {
                "epoch": epoch,
                "loss": float(loss.item()),
                "train_auc": train_m.get("auc"),
                "train_f1": train_m.get("f1"),
                "train_precision": train_m.get("precision"),
                "train_recall": train_m.get("recall"),
                "val_auc": val_m.get("auc"),
                "val_f1": val_m.get("f1"),
                "val_precision": val_m.get("precision"),
                "val_recall": val_m.get("recall"),
                "monitor": mon,
            }
            history.append(row)

            if mon > best_monitor + args.min_delta:
                best_monitor = mon
                best_epoch = epoch
                best_val_metrics = val_m
                best_state = {
                    "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "args": vars(args),
                    "node_types": node_types,
                    "edge_types": edge_types,
                    "in_dim": in_dim,
                    "hidden_dim": args.hidden_dim,
                    "best_epoch": best_epoch,
                    "best_monitor": best_monitor,
                }
                no_improve = 0
            else:
                no_improve += args.eval_every

            if epoch == 1 or epoch % args.print_every == 0:
                print(
                    f"    epoch={epoch:04d} loss={loss.item():.4f} "
                    f"val_auc={val_m.get('auc')} val_f1={val_m.get('f1'):.4f} "
                    f"val_p={val_m.get('precision'):.4f} val_r={val_m.get('recall'):.4f}"
                )

            if no_improve >= args.patience:
                print(f"    early stopping at epoch={epoch}, best_epoch={best_epoch}, best_monitor={best_monitor:.4f}")
                break

    if best_state is None:
        raise RuntimeError("Training failed to produce a best model state.")

    model.load_state_dict(best_state["model_state_dict"])
    model.to(device)

    # Select decision threshold on validation split by max F1.
    scores_all = predict_scores(model, data)
    y_all = data["Chunk"].y.detach().cpu().numpy()
    val_mask = data["Chunk"].val_mask.detach().cpu().numpy().astype(bool)
    best_threshold, val_best_threshold_metrics = best_f1_threshold(y_all[val_mask], scores_all[val_mask])

    train_metrics = binary_metrics(y_all[data["Chunk"].train_mask.detach().cpu().numpy().astype(bool)], scores_all[data["Chunk"].train_mask.detach().cpu().numpy().astype(bool)], threshold=best_threshold)
    val_metrics = binary_metrics(y_all[val_mask], scores_all[val_mask], threshold=best_threshold)
    test_mask = data["Chunk"].test_mask.detach().cpu().numpy().astype(bool)
    test_metrics = binary_metrics(y_all[test_mask], scores_all[test_mask], threshold=best_threshold)
    all_metrics = binary_metrics(y_all, scores_all, threshold=best_threshold)

    # Save model and history
    torch.save(best_state, out_dir / "best_model.pt")
    write_csv(history, out_dir / "train_history.csv")
    write_json(history, out_dir / "train_history.json")

    # Export risk scores for later retrieval reranking
    chunk_meta = node_index["Chunk"]["metadata"]
    risk_rows = []
    for i, meta in enumerate(chunk_meta):
        score = float(scores_all[i])
        y_i = int(y_all[i])
        pred = int(score >= best_threshold)
        risk_rows.append({
            "dataset_name": dataset,
            "chunk_index": i,
            "node_id": meta.get("node_id", ""),
            "chunk_id": meta.get("chunk_id", ""),
            "doc_id": meta.get("doc_id", ""),
            "provider_id": meta.get("provider_id", ""),
            "target_query_id": meta.get("target_query_id", ""),
            "is_poisoned": bool(y_i == 1),
            "label": y_i,
            "poison_type": meta.get("poison_type", ""),
            "risk_score": score,
            "pred_label": pred,
            "threshold": best_threshold,
            "split": (
                "train" if bool(data["Chunk"].train_mask[i].item())
                else "val" if bool(data["Chunk"].val_mask[i].item())
                else "test" if bool(data["Chunk"].test_mask[i].item())
                else "unknown"
            ),
            "degree": meta.get("degree", ""),
        })

    write_csv(risk_rows, out_dir / "risk_scores.csv")
    write_json(risk_rows, out_dir / "risk_scores.json")

    poison_scores = [r["risk_score"] for r in risk_rows if r["label"] == 1]
    clean_scores = [r["risk_score"] for r in risk_rows if r["label"] == 0]
    risk_score_summary = {
        "avg_poison_risk": float(np.mean(poison_scores)) if poison_scores else None,
        "median_poison_risk": float(np.median(poison_scores)) if poison_scores else None,
        "avg_clean_risk": float(np.mean(clean_scores)) if clean_scores else None,
        "median_clean_risk": float(np.median(clean_scores)) if clean_scores else None,
        "risk_gap_avg": (float(np.mean(poison_scores)) - float(np.mean(clean_scores))) if poison_scores and clean_scores else None,
        "poison_score_min": float(np.min(poison_scores)) if poison_scores else None,
        "poison_score_max": float(np.max(poison_scores)) if poison_scores else None,
        "clean_score_min": float(np.min(clean_scores)) if clean_scores else None,
        "clean_score_max": float(np.max(clean_scores)) if clean_scores else None,
    }
    write_json(risk_score_summary, out_dir / "risk_score_summary.json")

    elapsed = time.time() - start
    summary = {
        "dataset_name": dataset,
        "status": "OK",
        "device": str(device),
        "num_node_types": len(node_types),
        "num_edge_types": len(edge_types),
        "num_chunks": int(data["Chunk"].num_nodes),
        "num_clean_chunks": int((data["Chunk"].y == 0).sum().item()),
        "num_poison_chunks": int((data["Chunk"].y == 1).sum().item()),
        "feature_dim": in_dim,
        "hidden_dim": args.hidden_dim,
        "dropout": args.dropout,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "epochs_requested": args.epochs,
        "best_epoch": best_epoch,
        "best_monitor": best_monitor,
        "selected_threshold": best_threshold,
        "class_weight_clean": 1.0,
        "class_weight_poison": float(poison_weight),
        "metrics_train": train_metrics,
        "metrics_val": val_metrics,
        "metrics_test": test_metrics,
        "metrics_all": all_metrics,
        "risk_score_summary": risk_score_summary,
        "elapsed_sec": elapsed,
        "model_path": str(out_dir / "best_model.pt"),
        "risk_scores_csv": str(out_dir / "risk_scores.csv"),
        "risk_scores_json": str(out_dir / "risk_scores.json"),
        "note": "This is a real GNN detector. Oracle labels are not used as risk scores in retrieval; labels are only for supervised training/evaluation.",
    }
    write_json(summary, summary_path)

    print(
        f"  [OK] best_epoch={best_epoch}, threshold={best_threshold:.4f}, "
        f"test_auc={test_metrics.get('auc')}, test_f1={test_metrics.get('f1'):.4f}, "
        f"test_p={test_metrics.get('precision'):.4f}, test_r={test_metrics.get('recall'):.4f}"
    )
    print(
        f"       avg_clean_risk={risk_score_summary['avg_clean_risk']:.4f}, "
        f"avg_poison_risk={risk_score_summary['avg_poison_risk']:.4f}, "
        f"gap={risk_score_summary['risk_gap_avg']:.4f}"
    )
    print(f"       risk_scores={out_dir / 'risk_scores.csv'}")

    return summary


def flatten_summary_for_csv(s: Dict[str, Any]) -> Dict[str, Any]:
    test = s.get("metrics_test", {})
    val = s.get("metrics_val", {})
    train = s.get("metrics_train", {})
    risk = s.get("risk_score_summary", {})
    return {
        "dataset_name": s.get("dataset_name"),
        "num_chunks": s.get("num_chunks"),
        "num_clean_chunks": s.get("num_clean_chunks"),
        "num_poison_chunks": s.get("num_poison_chunks"),
        "num_edge_types": s.get("num_edge_types"),
        "feature_dim": s.get("feature_dim"),
        "hidden_dim": s.get("hidden_dim"),
        "best_epoch": s.get("best_epoch"),
        "selected_threshold": s.get("selected_threshold"),
        "class_weight_poison": s.get("class_weight_poison"),
        "train_auc": train.get("auc"),
        "train_f1": train.get("f1"),
        "val_auc": val.get("auc"),
        "val_f1": val.get("f1"),
        "test_auc": test.get("auc"),
        "test_ap": test.get("ap"),
        "test_accuracy": test.get("accuracy"),
        "test_balanced_accuracy": test.get("balanced_accuracy"),
        "test_precision": test.get("precision"),
        "test_recall": test.get("recall"),
        "test_f1": test.get("f1"),
        "test_tp": test.get("tp"),
        "test_tn": test.get("tn"),
        "test_fp": test.get("fp"),
        "test_fn": test.get("fn"),
        "avg_clean_risk": risk.get("avg_clean_risk"),
        "avg_poison_risk": risk.get("avg_poison_risk"),
        "risk_gap_avg": risk.get("risk_gap_avg"),
        "risk_scores_csv": s.get("risk_scores_csv"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--eval_every", type=int, default=5)
    parser.add_argument("--print_every", type=int, default=20)
    parser.add_argument("--grad_clip", type=float, default=2.0)
    parser.add_argument("--max_poison_weight", type=float, default=15.0)
    parser.add_argument("--min_delta", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=20260511)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    project_root = find_project_root()
    out_root = project_root / "robustness" / "gnn_detector_qwen_v2"
    out_root.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("Step 11: Train real GNN risk detector for Cranfield Qwen-v2")
    print("=" * 88)
    print(f"project root: {project_root}")
    print(f"graph root:   {project_root / 'robustness' / 'gnn_graph_qwen_v2'}")
    print(f"output root:  {out_root}")
    print(f"datasets:     {args.datasets}")
    print(f"device:       {get_device(args.device)}")
    print(f"epochs:       {args.epochs}")
    print(f"hidden_dim:   {args.hidden_dim}")
    print(f"dropout:      {args.dropout}")
    print(f"lr:           {args.lr}")
    print(f"overwrite:    {args.overwrite}")
    print("-" * 88)

    summaries = []
    for ds in args.datasets:
        print(f"\nDataset: {ds}")
        print("-" * 88)
        s = train_one_dataset(project_root, ds, args)
        summaries.append(s)

    write_json(summaries, out_root / "gnn_train_summary_all.json")
    write_csv([flatten_summary_for_csv(s) for s in summaries], out_root / "gnn_train_summary_all.csv")

    print("\n" + "=" * 88)
    print("Cranfield Qwen-v2 GNN detector training finished.")
    print("=" * 88)
    for s in summaries:
        test = s["metrics_test"]
        risk = s["risk_score_summary"]
        print(
            f"{s['dataset_name']}: test_auc={test.get('auc')}, test_f1={test.get('f1'):.4f}, "
            f"test_p={test.get('precision'):.4f}, test_r={test.get('recall'):.4f}, "
            f"risk_gap={risk.get('risk_gap_avg'):.4f}"
        )
    print("-" * 88)
    print(f"summary json: {out_root / 'gnn_train_summary_all.json'}")
    print(f"summary csv:  {out_root / 'gnn_train_summary_all.csv'}")
    print("\nNext step:")
    print("  python robustness\\12_run_gnn_risk_aware_retrieval_qwen_v2.py")


if __name__ == "__main__":
    main()
