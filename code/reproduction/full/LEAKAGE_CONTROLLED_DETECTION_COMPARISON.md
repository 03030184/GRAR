# Leakage-Controlled Detection Comparison

Date: 2026-12-01  
Purpose: compare the reported R-GCN, the leakage-controlled graphs, and the text-only
MLP baseline. All numbers are mean test AP over 3 seeds unless noted.

## Cranfield

| Rate | Original reported | qrels-free R-GCN | text-struct R-GCN* | semantic-only R-GCN | text MLP |
|---|---|---|---|---|---|
| 1% | 0.2933 | 0.3086 | 0.3744 | **0.0772** | **0.3669** |
| 5% | 0.9714 | 0.9675 | 0.9705 | **0.8633** | **0.9404** |
| 10% | 0.9970 | 0.9950 | 0.9948 | **0.9808** | **0.9922** |
| 20% | 0.9995 | 0.9985 | 0.9987 | **0.9919** | **0.9968** |
| 30% | 0.9997 | 0.9988 | 0.9988 | **0.9959** | **0.9984** |

Original 1%/5% values are the existing no-qrels runs; 10/20/30 include qrels in the graph.

## MS MARCO-5K

| Rate | Original reported | UPLOADS/MENTIONS removed | text-struct R-GCN* | semantic-only R-GCN | text MLP |
|---|---|---|---|---|---|
| 1% | 1.0000 | 0.8377 | 0.8016 | **0.0414** | **0.2173** |
| 5% | 1.0000 | 1.0000 | 1.0000 | **0.0987** | **0.4637** |
| 10% | 1.0000 | 1.0000 | 1.0000 | **0.3888** | **0.7367** |
| 20% | 1.0000 | 1.0000 | 1.0000 | **0.7391** | **0.8273** |
| 30% | 1.0000 | 1.0000 | 1.0000 | **0.8698** | **0.9016** |

MS MARCO text-struct at 1% is the degree-matched graph; 5-30% are the same 1.0 under
degree matching.

\* `text-struct` is not a clean content graph. Poison claim/triple nodes have different
degree from clean nodes (MS MARCO 5%: claim 3 vs 1.55, triple 4 vs 2.52; Cranfield 5%:
claim 4 vs 6, triple 6 vs 8) and non-chunk nodes have no text embeddings. The R-GCN can
read construction topology. Report it only as a structure-aware upper bound.

## What the fair comparison shows

1. **The original MS MARCO 1.0000 is leakage.** It is not reproducible under any
   content-only graph.
2. **The text-only MLP beats the semantic graph R-GCN at every rate on both datasets.**
   On MS MARCO 1%: MLP 0.217 vs semantic R-GCN 0.041; 5%: 0.464 vs 0.099. On Cranfield
   1%: 0.367 vs 0.077; 5%: 0.940 vs 0.863.
3. **The heterogeneous claim/triple graph does not add value in its current form.** Its
   apparent advantage comes from qrels/provider/claim-degree artifacts, not claim text
   content. Non-chunk nodes carry no text embeddings, so the graph cannot read claim
   semantics.
4. **The current paper claim ("graph risk detector outperforms text baselines") is not
   supported by leakage-controlled experiments.** At high poison rates the graph is
   roughly comparable to MLP; at low rates it is worse.

## Implications

- Do not submit the current MS MARCO 1.0000 or Cranfield 0.999 claims.
- A defensible revision either:
  (a) reframes the contribution as a leakage audit / prevalence-dependent benchmark and
      reports the text MLP as the stronger baseline, or
  (b) redesigns the graph so non-chunk nodes carry text embeddings and the graph is
      constructed without poison-pipeline degree artifacts, then demonstrates a real
      gain over the MLP.
- The current graph architecture cannot support claim (b) as-is; adding claim/triple
  text features is the minimum required change.

## Files

- `MSMARCO_LEAKAGE_AUDIT.md`, `CRANFIELD_LEAKAGE_AUDIT.md`
- `msmarco/rgcn_content/`, `msmarco/rgcn_text_struct_matched/`
- `cranfield_controls/outputs_semantic_knn/`, `cranfield/mlp/`
- `gnn/unified_sparse_rgcn/outputs/*/mlp_textonly/`
