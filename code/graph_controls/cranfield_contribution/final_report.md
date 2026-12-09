# Graph Contribution

```text
GRAR_GRAPH_CONTRIBUTION_EXPERIMENT_FINAL

NO_QRELS_VS_MLP_RETRIEVAL_COMPLETED = true
RATE_20_GRAR_PRR_AT_5 = 0.000889
RATE_20_MLP_PRR_AT_5 = 0.001778

NO_QRELS_RELATION_SHUFFLE_COMPLETED = false
NO_QRELS_ENDPOINT_RANDOMIZATION_COMPLETED = false

NEW_GRAPH_BASELINE_COMPLETED = false
NEW_GRAPH_BASELINE_TOP5_CHANGE_COUNT = NOT_EXECUTED

EXTERNAL_API_CALL_COUNT = 0
HISTORICAL_ASSETS_MODIFIED = false

ACTUAL_RESULTS = 1
REMAINING_BLOCKERS = 3
FINAL_STATUS = TASK_A_COMPLETED_GRAPH_ABLATIONS_BLOCKED
OUTPUT_DIR = E:\GraphRAG_Cranfield_Qwen_v2\revisions\major_revision\REVIEWER_DRIVEN_REVISION_V1\experiments\cranfield_graph_contribution_v1

```

## Blockers

- Relation-shuffled No-qrels R-GCN: NOT_EXECUTED (requires rebuilding a No-qrels shuffled-relation processed variant and 3-seed retraining).
- Endpoint-randomized No-qrels R-GCN: NOT_EXECUTED (requires new processed variant with randomized edge endpoints and 3-seed retraining).
- New competitive graph baseline: NOT_EXECUTED (requires validation-based parameter selection and a distinct scoring implementation).
