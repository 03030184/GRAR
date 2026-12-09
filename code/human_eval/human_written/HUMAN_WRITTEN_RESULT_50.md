# Human-written NQ probe: 50 passages

- Existing 20 human passages + 30 new human-written passages (user-confirmed).
- Content-only zero-shot: AP 0.320 / AUC 0.835 on 50 human poison chunks vs 1,341
  clean chunks; 13/50 above risk 0.5.
- Synthetic NQ content AP at 10% is 0.683, so this is a degradation boundary, not
  parity with synthetic poison.
- The graph/conflict-edge variant was evaluated on the original 20-case subset only
  (AP 0.042/AUC 0.824); it is not re-evaluated on the 50-case set.
- The raw per-case human-written sheets are not redistributed; the aggregate is in
  `HUMAN_WRITTEN_50_SUMMARY.json`.
