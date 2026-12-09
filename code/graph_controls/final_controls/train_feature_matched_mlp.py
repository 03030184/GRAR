from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parent
NOQ = ROOT.parents[4] / "revisions" / "major_revision" / "REVIEWER_DRIVEN_REVISION_V1" / "experiments" / "cranfield_no_qrels_ablation_v1" / "processed" / "poison_rate_20_noqrels"
OUT = ROOT / "outputs" / "feature_matched_mlp"

SEEDS = [42, 43, 44]


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def auc(y, s):
    y = np.asarray(y, int); s = np.asarray(s, float)
    pos = s[y == 1]; neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    order = np.argsort(s); ranks = np.empty_like(order, float); ranks[order] = np.arange(1, len(s)+1)
    return float((ranks[y == 1].sum() - len(pos)*(len(pos)+1)/2) / (len(pos)*len(neg)))


def ap(y, s):
    y = np.asarray(y, int); s = np.asarray(s, float)
    order = np.argsort(-s); ys = y[order]; tp = 0; prec = []; total = ys.sum()
    if total == 0: return 0.0
    for i, yy in enumerate(ys, 1):
        if yy == 1:
            tp += 1; prec.append(tp / i)
    return float(np.mean(prec)) if prec else 0.0


def thr_metrics(y, s, t):
    pred = (np.asarray(s) >= t).astype(int); y = np.asarray(y, int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    p = tp/max(1,tp+fp); r = tp/max(1,tp+fn); f1 = 2*p*r/max(1e-12,p+r)
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def choose_thr(y, s):
    best_t, best_f1 = 0.5, -1
    for t in np.linspace(0.01, 0.99, 99):
        m = thr_metrics(y, s, float(t))
        if m["f1"] > best_f1:
            best_f1 = m["f1"]; best_t = float(t)
    return best_t


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    x = np.load(NOQ / "node_features.npy").astype(np.float32)
    labels = np.load(NOQ / "node_labels.npy")
    chunk_mask = np.load(NOQ / "chunk_mask.npy").astype(bool)
    train_mask = np.load(NOQ / "train_mask.npy").astype(bool)
    val_mask = np.load(NOQ / "val_mask.npy").astype(bool)
    test_mask = np.load(NOQ / "test_mask.npy").astype(bool)
    ci = np.where(chunk_mask)[0]
    X = x[ci]
    y = labels[ci]
    tr = train_mask[ci]; va = val_mask[ci]; te = test_mask[ci]
    chunk_ids = json.loads((NOQ / "chunk_ids.json").read_text(encoding="utf-8"))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    Xt = torch.tensor(X, dtype=torch.float32, device=device)
    yt = torch.tensor(y.astype(np.float32), dtype=torch.float32, device=device)

    seed_rows = []
    risk_stack = []
    for seed in SEEDS:
        set_seed(seed)
        model = nn.Sequential(
            nn.Linear(X.shape[1], 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 1),
        ).to(device)
        pos = float((y[tr] == 1).sum()); neg = float((y[tr] == 0).sum())
        pw = torch.tensor([neg/max(1,pos)], device=device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        best = None; best_val = float("inf"); patience = 0; best_epoch = 0
        for epoch in range(1, 81):
            model.train(); opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(Xt[tr]).squeeze(-1), yt[tr], pos_weight=pw)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
            model.eval()
            with torch.no_grad():
                vl = F.binary_cross_entropy_with_logits(model(Xt[va]).squeeze(-1), yt[va], pos_weight=pw).item()
            if vl < best_val:
                best_val = vl; best_epoch = epoch; patience = 0
                best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                patience += 1
            if patience >= 12:
                break
        model.load_state_dict(best)
        model.eval()
        with torch.no_grad():
            prob = torch.sigmoid(model(Xt).squeeze(-1)).cpu().numpy()
        risk_stack.append(prob)
        t = choose_thr(y[va], prob[va])
        tm = thr_metrics(y[te], prob[te], t)
        seed_rows.append({"seed": seed, "best_epoch": best_epoch, "best_val_loss": best_val, "threshold": t,
                          "auc": auc(y[te], prob[te]), "ap": ap(y[te], prob[te]), **tm})
        torch.save({"seed": seed, "model_state_dict": model.state_dict(), "threshold": t}, OUT / f"mlp_seed_{seed}.pt")

    risk_mean = np.stack(risk_stack, axis=1).mean(axis=1)
    risk_std = np.stack(risk_stack, axis=1).std(axis=1)
    with (OUT / "risk_scores.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dataset_name","chunk_id","risk_score","risk_std","label","is_poisoned","poison_type","target_query_id"])
        w.writeheader()
        for i in range(len(ci)):
            w.writerow({"dataset_name":"poison_rate_20","chunk_id": chunk_ids[i], "risk_score": float(risk_mean[i]),
                        "risk_std": float(risk_std[i]), "label": int(y[i]), "is_poisoned": bool(y[i]==1),
                        "poison_type":"", "target_query_id":""})
    summary = {"dataset_name":"poison_rate_20","feature_dim":int(X.shape[1]),"seeds":SEEDS,"seed_summaries":[
        {"seed": s["seed"], "best_epoch": s["best_epoch"], "best_val_loss": s["best_val_loss"], "threshold": s["threshold"],
         "split_metrics": {"test": {"auc": s["auc"], "ap": s["ap"], "precision": s["precision"], "recall": s["recall"],
                                    "f1": s["f1"], "tp": s["tp"], "fp": s["fp"], "tn": s["tn"], "fn": s["fn"], "threshold": s["threshold"]}}}
        for s in seed_rows]}
    (OUT / "gnn_detection_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
