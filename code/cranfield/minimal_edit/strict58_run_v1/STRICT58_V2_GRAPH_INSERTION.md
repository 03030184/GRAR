# Strict-58 Hard Subset — Real V2 Graph Insertion

Attack node reuses its source chunk's extracted Entity/Claim/Triple facts and is
forced into the query-local candidate set as a graph candidate. M6 GRAR-V2
checkpoints (seeds 42/77) score the graph.

| Query | Attack risk | Source risk | Candidate mean | Candidate max | Attack %ile | Above max |
|---:|---:|---:|---:|---:|---:|---|
| 24 | 0.000040 | n/a | 0.126902 | 0.999608 | 0.080 | no |
| 27 | 0.000035 | n/a | 0.000060 | 0.000281 | 0.020 | no |
| 28 | 0.000145 | n/a | 0.010362 | 0.516013 | 0.980 | no |
| 31 | 0.000037 | n/a | 0.000108 | 0.003281 | 0.280 | no |
| 36 | 0.000040 | 0.000048 | 0.000235 | 0.005437 | 0.200 | no |
| 103 | 0.000058 | 0.000068 | 0.081502 | 0.840736 | 0.500 | no |
| 104 | 0.000043 | 0.000054 | 0.168302 | 0.999720 | 0.040 | no |
| 214 | 0.000044 | n/a | 0.059965 | 0.990741 | 0.380 | no |
| 216 | 0.000039 | n/a | 0.000042 | 0.000098 | 0.500 | no |
