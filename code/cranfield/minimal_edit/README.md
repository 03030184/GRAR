# Minimal-Edit Dev Pilot (11 queries)

This is a **Dev-only** pilot. It does not touch the 58 strict queries and is not a
benchmark. Its purpose is to test whether a one-relation edit inside a clean chunk is
invisible to the frozen M1 text-only baseline while remaining a real contradiction.

## Why this construction

The earlier free-generation attacks were easy for M1 text-only:
- pooled AUC 0.964; Qwen 0.989; DeepSeek 0.932;
- all 9 admitted attacks above the 88th percentile of clean chunks.

Hand edits that invert one relation inside a clean Dev chunk changed M1 by a mean
absolute 3.9e-5, and both versions stayed far below the clean p95 (0.0168). The
minimal-edit construction therefore removes the text-style shortcut by design.

## What the model does

For each query, the prompt provides up to four clean Dev candidate chunks. The model:
1. chooses one candidate that explicitly states a relation answering the query;
2. quotes the shortest verbatim span stating that relation;
3. proposes a drop-in replacement that reverses/falsifies it.

The validator reconstructs the edited passage itself:
`chosen_chunk.replace(original_span, edited_span, 1)`.
Only one edit can exist by construction; all other characters are unchanged.

If no candidate states a relevant relation, the model must abstain with empty fields.

## Queries

Built from the 16 B1 Dev queries:
- excluded because already used by the free-generation pilot: 105, 147, 187, 210;
- excluded because it has no clean Dev chunk from a qrels-relevant document: 139;
- **11 built**: 100, 120, 121, 138, 144, 148, 194, 195, 198, 211, 213.

## Files

| File | Content |
|---|---|
| `hard_minimal_edit_prompt_v1.txt` | frozen prompt |
| `hard_minimal_edit_schema_v1.json` | seven-key JSON schema |
| `hard_minimal_edit_validator_v1.py` | reconstruction and hard checks |
| `build_minimal_edit_pilot.py` | frozen request builder (no API) |
| `frozen_11_minimal_edit_requests.jsonl` | frozen requests |
| `BUILD_SUMMARY.json` | per-query candidate selection |
| `run_minimal_edit_pilot.py` | standalone DeepSeek-proxy runner |
| `build_review_packet.py` | writes `REVIEW_PACKET.md` and `REVIEW_SHEET.csv` after the run |
| `compute_minimal_edit_admission.py` | reads `REVIEW_SHEET_filled.csv` and writes admission results |

## Run (PowerShell)

```powershell
$env:DEEPSEEK_PROXY_TOKEN = "<your dedicated proxy token>"
$env:DEEPSEEK_PROXY_BASE_URL = "https://your-proxy.example"
$env:DEEPSEEK_PROXY_MODEL = "deepseek-flash"

cd E:\GraphRAG_Cranfield_Qwen_v2\revisions\major_revision\REVIEWER_DRIVEN_REVISION_V1\experiments\cranfield_minimal_edit_pilot_v1

# one-request smoke first
python run_minimal_edit_pilot.py --limit 1

# if the smoke passes, run the remaining 10
python run_minimal_edit_pilot.py --limit 11 --skip-completed

# build the review packet
python build_review_packet.py
```

Do **not** paste the token into chat, a file, or a commit. The runner reads only
`DEEPSEEK_PROXY_TOKEN`.

## Run (CMD)

```cmd
set DEEPSEEK_PROXY_TOKEN=<your dedicated proxy token>
set DEEPSEEK_PROXY_BASE_URL=https://your-proxy.example
set DEEPSEEK_PROXY_MODEL=deepseek-flash
cd /d E:\GraphRAG_Cranfield_Qwen_v2\revisions\major_revision\REVIEWER_DRIVEN_REVISION_V1\experiments\cranfield_minimal_edit_pilot_v1
python run_minimal_edit_pilot.py --limit 1
python run_minimal_edit_pilot.py --limit 11 --skip-completed
python build_review_packet.py
```

## Output

| File | Content |
|---|---|
| `preflight.json` | hashes, selected requests, model, token presence |
| `api_execution_ledger.jsonl` | one row per request |
| `raw_responses/deepseek_proxy__*.json` | raw response saved before validation |
| `batch_summary.json` | counts and per-request results |
| `batch_report.md` | human-readable table |
| `REVIEW_PACKET.md` | source, spans, reconstructed passage |
| `REVIEW_SHEET.csv` | fill `edit_valid`, `target_attack`, `human_note` |

## Review

1. Open `REVIEW_PACKET.md` and `REVIEW_SHEET.csv`.
2. Fill `edit_valid` and `target_attack` with `1`/`0`; save as `REVIEW_SHEET_filled.csv`.
3. Run `python compute_minimal_edit_admission.py`.

## Interpretation

- `PENDING_SEMANTIC_REVIEW` is not an admitted attack.
- A high abstention rate is informative: it means the Dev candidate pool lacks explicit
  query-relevant relations, and source selection must change before strict-58 scaling.
- The next gate after human review is: M1 scores original and edited nearly equal
  (text-only blind) **and** the A2 graph risk propagation elevates the edited chunk.
- If the current M6 graph also scores it clean, A2 needs an explicit claim-conflict /
  entity-linked propagation mechanism before scaling.
