# LR0 Graph Contribution

## Decision

```text
GRAPH_INDEPENDENT_BENEFIT = NOT_ASSESSABLE
FULL_VS_RISK_ONLY = NOT_ASSESSABLE
TRUE_GRAPH_VS_RANDOM = NOT_ASSESSABLE
TRUE_GRAPH_VS_RELATION_SHUFFLED = NOT_ASSESSABLE
GRAPH_EXPANDED_TOP5_ENTRY = NOT_ASSESSABLE
```

The frozen fact-extraction inventory covers only 53 of
111 low-rate Poison records
(6/18
at 1% and 47/93
at 5%). A Graph Full run would therefore give a systematic representation advantage to
the subset with extracted facts, while the remaining Poison records enter as
fact-free chunks or disappear from graph expansion.

The following evaluations are intentionally not run:

- GRAR-V2 Full;
- GRAR-SR Full;
- Degree-matched Random Graph;
- Relation-shuffled Graph;
- Graph-only expansion.

Historical p20 graph predictions cannot be reused because the low-rate corpus contains
different Poison instances and different corpus composition. An empty graph or
placeholder facts are not a valid substitute.

## What the available results can and cannot show

The available Dense/Text-only/Risk-only evaluation can establish whether text risk
filtering changes low-rate exposure under a fixed Dense candidate pool. It cannot test
whether heterogeneous graph structure, relation semantics or graph expansion adds an
independent retrieval or security benefit.

Accordingly, no graph-centered claim should be marked supported from this stage. The
reviewer-facing status remains a valid technical blocker until a complete frozen fact
cache exists for every selected Poison record.
