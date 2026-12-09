# NQ GRAR Pilot Results

Content-only baselines vs R-GCN, exact grouped split.

| Dataset | test pos | chunk AP | +claim AP | +claim+entity AP | R-GCN AP | R-GCN AUC |
|---|---:|---:|---:|---:|---:|---:|
| nq_pilot_01 | 58 | 0.390 | 0.530 | 0.553 | 0.453 | 0.986 |
| nq_pilot_05 | 57 | 0.431 | 0.533 | 0.563 | 0.617 | 0.961 |
| nq_pilot_10 | 56 | 0.451 | 0.668 | 0.683 | 0.857 | 0.968 |
| nq_pilot_20 | 56 | 0.485 | 0.549 | 0.525 | 0.934 | 0.978 |
| nq_pilot_30 | 49 | 0.470 | 0.532 | 0.509 | 0.897 | 0.948 |

Audit update (2026-12-02): the R-GCN AP above includes the label-free but
attack-specific `CROSS_DOC_CONFLICT` edges. Removing only those edges gives
0.418/0.702/0.702 at 10/20/30% (content 0.683/0.525/0.509). The 10% gain does not
survive; 20/30% retain +0.177/+0.193. See `NQ_CONFLICT_EDGE_AUDIT.md`.
