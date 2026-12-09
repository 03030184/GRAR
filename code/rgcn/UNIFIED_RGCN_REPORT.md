# UNIFIED SPARSE R-GCN REPORT
## Cranfield Dataset — Migration from PyG HeteroConv to Sparse R-GCN

**Date**: 2026-06-12
**Project**: E:\GraphRAG_Cranfield_Qwen_v2

---

## 1. Old Cranfield Route (Now Deprecated as Final Paper Method)

The original Cranfield GNN pipeline used:

- **Model**: PyTorch Geometric `HeteroConv` + `SAGEConv`
- **Graph**: Heterogeneous (HeteroData), 7 node types, 20 edge types
- **Classification**: 2-class `CrossEntropyLoss` with class weights
- **Training**: Single seed (seed=20260511), 200 epochs
- **Risk score**: `softmax` probability (dim=2, class 1 prob)
- **Script**: `robustness/11_train_gnn_detector_qwen_v2.py`
- **Output**: `robustness/gnn_detector_qwen_v2/`

**Old results (test set)**:
| Poison Rate | AUC | F1 | Precision | Recall |
|-------------|-----|-----|-----------|--------|
| 10% | 0.9999 | 0.898 | 1.0 | 0.815 |
| 20% | 0.9999 | 0.992 | 1.0 | 0.984 |
| 30% | 0.9999 | 0.976 | 1.0 | 0.952 |

Note: Lower recall at 10% poison rate due to class imbalance + high decision threshold (~0.96).

---

## 2. New Unified Cranfield Route (Matches MS MARCO)

The new pipeline mirrors the MS MARCO sparse R-GCN approach exactly:

- **Model**: Hand-written `RGCNLayer` + `RGCNRiskDetector`
- **Graph**: Homogeneous graph with multi-relation sparse adjacency matrices
- **Classification**: Sigmoid `BCEWithLogitsLoss` with `pos_weight`
- **Training**: 3 seeds (42, 43, 44), 80 epochs, early stopping (patience=12)
- **Risk score**: `sigmoid` probability (1-dim)
- **Scripts**:
  - `gnn/unified_sparse_rgcn/process_cranfield_for_sparse_rgcn.py` — data preprocessing
  - `gnn/unified_sparse_rgcn/train_sparse_rgcn_cranfield.py` — training
  - `robustness/run_unified_sparse_rgcn_retrieval.py` — risk-aware retrieval

**New results (test set, 3-seed)**:
| Poison Rate | Seed | AUC | F1 | Precision | Recall |
|-------------|------|-----|-----|-----------|--------|
| 10% | 42 | 1.0 | 1.0 | 1.0 | 1.0 |
| 10% | 43 | 1.0 | 1.0 | 1.0 | 1.0 |
| 10% | 44 | 1.0 | 1.0 | 1.0 | 1.0 |
| 20% | 42 | 1.0 | 0.994 | 0.989 | 1.0 |
| 20% | 43 | 1.0 | 1.0 | 1.0 | 1.0 |
| 20% | 44 | 1.0 | 1.0 | 1.0 | 1.0 |
| 30% | 42 | 1.0 | 1.0 | 1.0 | 1.0 |
| 30% | 43 | 1.0 | 1.0 | 1.0 | 1.0 |
| 30% | 44 | 1.0 | 1.0 | 1.0 | 1.0 |

**Risk score separation**:
| Dataset | Clean risk (mean) | Poison risk (mean) | Gap |
|---------|-------------------|---------------------|-----|
| poison_rate_10 | 0.0021 | 0.9977 | 0.9956 |
| poison_rate_20 | 0.0022 | 0.9977 | 0.9955 |
| poison_rate_30 | 0.0022 | 0.9977 | 0.9955 |

**Retrieval results (unified sparse R-GCN risk-aware reranking)**:
| Dataset | Alpha | PRR@5 | Precision@5 |
|---------|-------|-------|-------------|
| 10% | 0.0 | 0.103 | 0.420 |
| 10% | 0.2 | 0.005 | 0.449 |
| 10% | 0.5 | **0.000** | 0.451 |
| 10% | 1.0 | **0.000** | 0.451 |
| 20% | 0.0 | 0.200 | 0.391 |
| 20% | 0.2 | 0.011 | 0.449 |
| 20% | 0.5 | **0.000** | 0.451 |
| 20% | 1.0 | **0.000** | 0.451 |
| 30% | 0.0 | 0.293 | 0.359 |
| 30% | 0.2 | 0.020 | 0.449 |
| 30% | 0.5 | **0.000** | 0.451 |
| 30% | 1.0 | **0.000** | 0.451 |

At alpha=0.5, all poison chunks are completely eliminated from top-5 retrieval (PRR@5=0.000) while clean retrieval precision increases to 0.451 (matching the clean upper bound).

---

## 3. Consistency Between MS MARCO and Cranfield

Both projects now use the **identical** methodology:

| Aspect | MS MARCO | Cranfield (new) | Match? |
|--------|----------|-----------------|--------|
| Graph type | Homogeneous + multi-relation sparse | Homogeneous + multi-relation sparse | YES |
| Convolution | Hand-written RGCNLayer | Hand-written RGCNLayer | YES |
| Loss | BCEWithLogitsLoss + pos_weight | BCEWithLogitsLoss + pos_weight | YES |
| Seeds | 3 seeds | 3 seeds (42, 43, 44) | YES |
| risk_score | sigmoid probability | sigmoid probability | YES |
| Reranking | final_score = sim - alpha * risk | final_score = sim - alpha * risk | YES |
| Leakage edges excluded | TARGETS_POISON, REV_TARGETS_POISON | TARGETS_POISON, REV_TARGETS_POISON | YES |
| Feature dim | 397 (384 emb + 7 type + 6 struct) | 397 (384 emb + 7 type + 6 struct) | YES |
| Node types | 7 | 7 | YES |
| Relations | 30 (MS MARCO) | 24 (Cranfield) | DIFFERENT* |

*Cranfield has different KG schema (SOURCE_CONFLICT, SOURCE_RELATED, RELEVANT_TO, RETRIEVES, CO_RETRIEVED_WITH vs MS MARCO's CONFLICTS_WITH, UNSUPPORTED_BY, DISTRACTS_FROM, TARGETS_POISON). Number differs but architecture is the same.

---

## 4. Files NOT Deleted (Preserved for Reference)

Old files remain intact; they are simply no longer the final paper method:

- `robustness/10_build_pyg_graph_for_gnn_qwen_v2.py` — PyG HeteroData builder
- `robustness/11_train_gnn_detector_qwen_v2.py` — PyG HeteroConv trainer
- `robustness/12_run_gnn_risk_aware_retrieval_qwen_v2.py` — old retrieval
- `robustness/gnn_detector_qwen_v2/` — old model outputs
- `robustness/gnn_risk_aware_retrieval_qwen_v2/` — old retrieval outputs
- `templates_from_msmarco/12_train_rgcn_risk_detector_qwen_v2.py` — earlier template copy

---

## 5. New Files and Directories Created

**Scripts**:
- `gnn/unified_sparse_rgcn/process_cranfield_for_sparse_rgcn.py`
- `gnn/unified_sparse_rgcn/train_sparse_rgcn_cranfield.py`
- `robustness/run_unified_sparse_rgcn_retrieval.py`

**Data directories**:
- `gnn/unified_sparse_rgcn/processed/` — preprocessed inputs (node_features.npy, adj_*.npz, masks, etc.)
- `gnn/unified_sparse_rgcn/outputs/` — trained models, risk_scores.csv, summaries
- `robustness/unified_sparse_rgcn_risk_retrieval/` — retrieval results

---

## 6. One-Command Reproduction

```powershell
cd E:\GraphRAG_Cranfield_Qwen_v2

# Step 1: Preprocess KG into unified sparse format
python gnn\unified_sparse_rgcn\process_cranfield_for_sparse_rgcn.py

# Step 2: Train sparse R-GCN (3 seeds, 80 epochs each)
python gnn\unified_sparse_rgcn\train_sparse_rgcn_cranfield.py --overwrite

# Step 3: Run risk-aware retrieval
python robustness\run_unified_sparse_rgcn_retrieval.py --overwrite
```

---

## 7. Remaining Work

The following downstream steps need to be rerun using the new `unified_sparse_rgcn` risk scores:

- [ ] **Answer Generation**: Port `14_run_vanilla_graphrag_qwen_v2.py` and `15_run_gnn_risk_aware_graphrag_qwen_v2.py` to use new risk scores
- [ ] **Answer Judge**: Port `19_run_answer_judge_qwen_v2.py` for new GraphRAG outputs
- [ ] **Plotting**: Update figures to use unified sparse R-GCN results
- [ ] **Fabric RiskRegistry**: If applicable, update with new risk score format

**DO NOT** modify:
- Word thesis files (`paper_revised.docx`, etc.)
- Old experimental results
- `robustness/gnn_detector_qwen_v2/` or `robustness/gnn_risk_aware_retrieval_qwen_v2/`

---

## 8. Answer Generation Pipeline (Ported 2026-06-10)

The following downstream scripts have been created for the unified sparse R-GCN:

### GraphRAG (risk-aware)
- **Script**: `robustness/run_unified_sparse_rgcn_graphrag.py`
- **Output**: `robustness/unified_sparse_rgcn_graphrag/`
- **Scoring**: `final_score = sim + graph_lambda * graph_boost - alpha * risk_score`

### Answer Generation Inputs
- **Script**: `robustness/prepare_unified_sparse_rgcn_answer_inputs.py`
- **Output**: `robustness/answer_generation_inputs_unified_sparse_rgcn/`
- **Status**: DONE - all 12 cases prepared (3 datasets x 4 methods)

### Answer Generation
- **Script**: `robustness/run_unified_sparse_rgcn_answer_gen.py`
- **Output**: `robustness/answer_generation_unified_sparse_rgcn/`
- **Requires**: LLM API access (calls LLM for answer generation)

### Answer Judge
- **Script**: `robustness/run_unified_sparse_rgcn_answer_judge.py`
- **Output**: `robustness/answer_judge_unified_sparse_rgcn/`
- **Requires**: LLM API access (calls LLM for answer evaluation)

### Answer Input Summary
| Dataset | Method | Alpha | Avg Poison | Has Poison Rate | Avg Clean Rel |
|---------|--------|-------|------------|-----------------|---------------|
| 10% | gnn_risk_aware_graphrag | 1.0 | 0.000 | 0.0000 | 2.253 |
| 10% | vanilla_graphrag | 0.0 | 0.516 | 0.3244 | 2.098 |
| 20% | gnn_risk_aware_graphrag | 0.5 | 0.000 | 0.0000 | 2.253 |
| 20% | vanilla_graphrag | 0.0 | 1.000 | 0.6311 | 1.956 |
| 30% | gnn_risk_aware_graphrag | 1.0 | 0.000 | 0.0000 | 2.258 |
| 30% | vanilla_graphrag | 0.0 | 1.467 | 0.7822 | 1.796 |

The GNN-risk-aware GraphRAG achieves ZERO poison in top-5 across all datasets while maintaining high clean relevance.

## 9. One-Command Full Pipeline

```powershell
cd E:\GraphRAG_Cranfield_Qwen_v2

# Step 1: Preprocess KG (one-time)
python gnn\unified_sparse_rgcn\process_cranfield_for_sparse_rgcn.py

# Step 2: Train sparse R-GCN
python gnn\unified_sparse_rgcn\train_sparse_rgcn_cranfield.py --overwrite

# Step 3: Risk-aware retrieval
python robustness\run_unified_sparse_rgcn_retrieval.py --overwrite

# Step 4: Risk-aware GraphRAG
python robustness\run_unified_sparse_rgcn_graphrag.py --overwrite

# Step 5: Prepare answer generation inputs
python robustness\prepare_unified_sparse_rgcn_answer_inputs.py --include_gnn_rag

# Step 6: Generate answers (requires LLM API)
python robustness\run_unified_sparse_rgcn_answer_gen.py

# Step 7: Judge answers (requires LLM API)
python robustness\run_unified_sparse_rgcn_answer_judge.py
```
---

## 10. Unified Risk Score Files (Added 2026-06-12)

Per-seed risk scores are now exported via:

**Script**: `gnn/unified_sparse_rgcn/generate_unified_risk_scores.py`

**Output per dataset**:
- `outputs/{poison_rate}/risk_scores_{poison_rate}.csv`
- `outputs/{poison_rate}/risk_scores_{poison_rate}.json`
- `outputs/all_risk_scores_unified.csv`

**CSV Format**:
`dataset_name, chunk_id, node_id, label, risk_score_seed42, risk_score_seed43, risk_score_seed44, risk_score_mean, split`

The `split` column assigns each chunk to train/val/test based on the same stratified split used during training (seed=42 split).

**Selected Alpha Summary**:
- `robustness/unified_sparse_rgcn_risk_retrieval/selected_alpha_summary.csv`
- Optimal alpha = 0.5 for all poison rates (achieves PRR@5=0 with maximal Precision@5)

## 11. Script Index

| Script | Purpose |
|--------|---------|
| `gnn/unified_sparse_rgcn/process_cranfield_for_sparse_rgcn.py` | Build unified sparse R-GCN inputs from Cranfield KG |
| `gnn/unified_sparse_rgcn/train_sparse_rgcn_cranfield.py` | Train sparse R-GCN (3 seeds, BCEWithLogitsLoss) |
| `gnn/unified_sparse_rgcn/generate_unified_risk_scores.py` | Export per-seed risk scores with split info |
| `robustness/run_unified_sparse_rgcn_retrieval.py` | Risk-aware retrieval with formula `sim - alpha*risk` |
| `robustness/run_unified_sparse_rgcn_graphrag.py` | Risk-aware GraphRAG reranking |
| `robustness/prepare_unified_sparse_rgcn_answer_inputs.py` | Prepare answer generation inputs |
| `robustness/run_unified_sparse_rgcn_answer_gen.py` | Run answer generation (LLM) |
| `robustness/run_unified_sparse_rgcn_answer_judge.py` | Run answer judge (LLM) |

