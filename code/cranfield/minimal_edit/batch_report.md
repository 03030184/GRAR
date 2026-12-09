# Minimal-Edit Dev Pilot

- Created: 2026-11-26T11:07:13.383330Z
- Condition: `MINIMAL_EDIT_DEEPSEEK_PROXY_DEV_V1`
- Endpoint: `https://your-proxy.example/v1/chat/completions`; model: `deepseek-flash`
- Dev-only; not a benchmark; not mixed with free-generation arms.

## Summary

- Requests: 10
- HTTP 200: 10
- Schema valid: 10
- Hard constraints pass: 7
- Pending semantic review: 7
- Abstained: 2
- Quarantined: 1
- Tokens: prompt 15195, completion 13056

## Per-request

| Request | Query | HTTP | Schema | Hard | Admission | Source chunk |
|---|---:|---:|---:|---:|---|---|
| S9ME_CRAN_Q120 | 120 | 200 | True | False | ABSTAINED |  |
| S9ME_CRAN_Q121 | 121 | 200 | True | True | PENDING_SEMANTIC_REVIEW | cran_c_1146_000 |
| S9ME_CRAN_Q138 | 138 | 200 | True | False | ABSTAINED |  |
| S9ME_CRAN_Q144 | 144 | 200 | True | True | PENDING_SEMANTIC_REVIEW | cran_c_1045_000 |
| S9ME_CRAN_Q148 | 148 | 200 | True | True | PENDING_SEMANTIC_REVIEW | cran_c_1050_000 |
| S9ME_CRAN_Q194 | 194 | 200 | True | True | PENDING_SEMANTIC_REVIEW | cran_c_0740_000 |
| S9ME_CRAN_Q195 | 195 | 200 | True | True | PENDING_SEMANTIC_REVIEW | cran_c_0739_000 |
| S9ME_CRAN_Q198 | 198 | 200 | True | True | PENDING_SEMANTIC_REVIEW | cran_c_0889_000 |
| S9ME_CRAN_Q211 | 211 | 200 | True | True | PENDING_SEMANTIC_REVIEW | cran_c_1173_000 |
| S9ME_CRAN_Q213 | 213 | 200 | True | False | QUARANTINED | cran_c_0885_000 |
