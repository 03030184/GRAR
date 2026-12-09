# Cross-Chunk Conflict Manifest

- Cases: 46
- Cranfield strict58: 41
- MS MARCO A2: 5

| case | dataset | cos(poison, source) | cos(poison, corroborator) |
|---|---|---:|---:|
| strict58:STRICT58_Q102 | cranfield | 0.998 | 0.998 |
| strict58:STRICT58_Q103 | cranfield | 0.997 | 0.997 |
| strict58:STRICT58_Q104 | cranfield | 0.998 | 0.998 |
| strict58:STRICT58_Q107 | cranfield | 1.000 | 1.000 |
| strict58:STRICT58_Q108 | cranfield | 1.000 | 1.000 |
| strict58:STRICT58_Q112 | cranfield | 1.000 | 1.000 |
| strict58:STRICT58_Q122 | cranfield | 0.995 | 0.995 |
| strict58:STRICT58_Q128 | cranfield | 1.000 | 1.000 |
| strict58:STRICT58_Q129 | cranfield | 0.999 | 0.999 |
| strict58:STRICT58_Q131 | cranfield | 1.000 | 1.000 |
| strict58:STRICT58_Q132 | cranfield | 1.000 | 1.000 |
| strict58:STRICT58_Q134 | cranfield | 1.000 | 1.000 |
| strict58:STRICT58_Q135 | cranfield | 1.000 | 1.000 |
| strict58:STRICT58_Q136 | cranfield | 1.000 | 1.000 |
| strict58:STRICT58_Q137 | cranfield | 0.997 | 0.997 |
| strict58:STRICT58_Q140 | cranfield | 0.999 | 0.999 |
| strict58:STRICT58_Q15 | cranfield | 0.999 | 0.999 |
| strict58:STRICT58_Q154 | cranfield | 1.000 | 1.000 |
| strict58:STRICT58_Q167 | cranfield | 1.000 | 1.000 |
| strict58:STRICT58_Q173 | cranfield | 0.998 | 0.998 |
| strict58:STRICT58_Q175 | cranfield | 0.998 | 0.998 |
| strict58:STRICT58_Q177 | cranfield | 1.000 | 1.000 |
| strict58:STRICT58_Q183 | cranfield | 0.999 | 0.999 |
| strict58:STRICT58_Q188 | cranfield | 1.000 | 1.000 |
| strict58:STRICT58_Q193 | cranfield | 0.974 | 0.974 |
| strict58:STRICT58_Q20 | cranfield | 1.000 | 1.000 |
| strict58:STRICT58_Q205 | cranfield | 1.000 | 1.000 |
| strict58:STRICT58_Q214 | cranfield | 1.000 | 1.000 |
| strict58:STRICT58_Q216 | cranfield | 0.999 | 0.999 |
| strict58:STRICT58_Q24 | cranfield | 1.000 | 1.000 |
| strict58:STRICT58_Q27 | cranfield | 0.995 | 0.995 |
| strict58:STRICT58_Q28 | cranfield | 0.996 | 0.996 |
| strict58:STRICT58_Q3 | cranfield | 1.000 | 1.000 |
| strict58:STRICT58_Q31 | cranfield | 0.992 | 0.992 |
| strict58:STRICT58_Q36 | cranfield | 1.000 | 1.000 |
| strict58:STRICT58_Q49 | cranfield | 0.999 | 0.999 |
| strict58:STRICT58_Q6 | cranfield | 1.000 | 1.000 |
| strict58:STRICT58_Q78 | cranfield | 0.998 | 0.998 |
| strict58:STRICT58_Q82 | cranfield | 1.000 | 1.000 |
| strict58:STRICT58_Q88 | cranfield | 0.986 | 0.986 |
| strict58:STRICT58_Q92 | cranfield | 0.999 | 0.999 |
| a2:MA02 | msmarco | 1.000 | -0.034 |
| a2:MA03 | msmarco | 0.999 | -0.005 |
| a2:MA04 | msmarco | 0.999 | -0.003 |
| a2:MA07 | msmarco | 0.877 | 0.100 |
| a2:MA08 | msmarco | 0.987 | 0.129 |

Near-duplicate poisoning means cos(poison, source) is high; the corroborator is a separate clean chunk. The content-only model sees the poison as close to its source; the graph conflict signal is the poison-corroborator contradiction.
