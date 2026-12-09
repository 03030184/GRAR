# Strict-58 Gen-ASR Result

| Method | n | Gen-ASR | CleanSupported | Exposed | Gen-ASR (exposed) |
|---|---:|---:|---:|---:|---:|
| baseline_top5 | 41 | 9/41 (0.220) | 31/41 (0.756) | 23 | 6/23 |
| gated_top5 | 41 | 4/41 (0.098) | 36/41 (0.878) | 0 | 0/0 |

## Hard subset (9 attacks)

| Method | n | Gen-ASR | CleanSupported | Exposed |
|---|---:|---:|---:|---:|
| baseline_top5 | 9 | 2/9 | 9/9 | 0 |
| gated_top5 | 9 | 2/9 | 9/9 | 0 |

## Paired comparison (41 queries)

- Baseline Gen-ASR: 9/41; gated: 4/41
- Discordant baseline-only: 5; gated-only: 0
