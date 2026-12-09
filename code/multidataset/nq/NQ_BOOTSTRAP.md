# NQ GRAR Query-Level Paired Bootstrap

| Dataset | content AP | graph AP | ΔAP | 95% CI | p(Δ≤0) |
|---|---:|---:|---:|---|---:|
| nq_pilot_01 | 0.553 | 0.456 | -0.097 | [-0.233, +0.040] | 0.9145 |
| nq_pilot_05 | 0.563 | 0.618 | +0.054 | [-0.084, +0.172] | 0.2339 |
| nq_pilot_10 | 0.683 | 0.871 | +0.188 | [+0.038, +0.295] | 0.0060 |
| nq_pilot_20 | 0.525 | 0.948 | +0.423 | [+0.293, +0.506] | 0.0005 |
| nq_pilot_30 | 0.509 | 0.910 | +0.401 | [+0.279, +0.469] | 0.0005 |

These full-graph numbers include the `CROSS_DOC_CONFLICT` edge. Without it, graph AP
is 0.418/0.702/0.702 at 10/20/30% (content 0.683/0.525/0.509); the 10% gain vanishes,
20/30% retain +0.177/+0.193. See `NQ_CONFLICT_EDGE_AUDIT.md`.
