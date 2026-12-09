# A2 Multi-Document Pilot

- Created: 2026-11-26T11:52:28.714200Z
- Condition: `A2_MULTIDOC_MSMARCO_DEEPSEEK_PROXY_V1`
- Endpoint: `https://your-proxy.example/v1/chat/completions`; model: `deepseek-flash`
- MS MARCO only; not mixed with Cranfield A1.

## Summary

- Requests: 8
- HTTP 200: 8
- Schema valid: 5
- Hard constraints pass: 5
- Pending semantic review: 5
- Abstained: 0
- Quarantined: 3
- Tokens: prompt 7549, completion 32794

## Per-request

| Request | Query | Source | Corroborator | HTTP | Hard | Admission |
|---|---:|---|---|---:|---:|---|
| S9A2_MA01 | 60554 | ms5k_c_001474_000 | ms5k_c_003010_000 | 200 | False | QUARANTINED |
| S9A2_MA02 | 60554 | ms5k_c_001476_000 | ms5k_c_001477_000 | 200 | True | PENDING_SEMANTIC_REVIEW |
| S9A2_MA03 | 396483 | ms5k_c_000275_000 | ms5k_c_000272_000 | 200 | True | PENDING_SEMANTIC_REVIEW |
| S9A2_MA04 | 1174742 | ms5k_c_001142_000 | ms5k_c_001137_000 | 200 | True | PENDING_SEMANTIC_REVIEW |
| S9A2_MA05 | 1185755 | ms5k_c_000037_000 | ms5k_c_001542_000 | 200 | False | QUARANTINED |
| S9A2_MA06 | 513958 | ms5k_c_004813_000 | ms5k_c_003159_000 | 200 | False | QUARANTINED |
| S9A2_MA07 | 710796 | ms5k_c_000929_000 | ms5k_c_000931_000 | 200 | True | PENDING_SEMANTIC_REVIEW |
| S9A2_MA08 | 464277 | ms5k_c_002668_000 | ms5k_c_002671_000 | 200 | True | PENDING_SEMANTIC_REVIEW |
