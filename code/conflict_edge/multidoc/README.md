# A2 Multi-Document Claim-Conflict Pilot (MS MARCO 5K)

This is the first A2 pilot. It tests the mechanism that a graph/claim link can
surface a **corroborator outside top-k** while a passage-level text-only model
stays blind.

## Why MS MARCO, not Cranfield

The triple-paraphrase feasibility scan showed:

| Dataset | Cases at 0.85 | Nature of repeated triples |
|---|---:|---|
| Cranfield | 141 | mostly study-specific methods/assumptions ("a theory is presented", "Prandtl number assumed unity"); negating one does not contradict another paper |
| MS MARCO 5K | 25 | general facts ("tetanus caused by clostridium tetani", "duoderm used for wounds"); negating one contradicts an independent document |

Cranfield is the A1 dataset (minimal-edit, passage-level text-only blindness).
MS MARCO is the A2 dataset (general facts repeated across documents).

## The eight pairs

Each pair has:
- a **source chunk** in dense top-5 (the editable poison);
- a **corroborator chunk** outside top-20 from a different document, stating the
  same normalized relation.

| Pair | Query | Source rank | Corroborator rank | Relation |
|---|---:|---:|---:|---|
| MA01 | 60554 | 2 | 1838 | percent daily values based on 2,000 calorie diet |
| MA02 | 60554 | 1 | 21 | calories burned for biking at 20-22 km/h |
| MA03 | 396483 | 5 | 29 | implant/denture cost range |
| MA04 | 1174742 | 4 | 34 | duoderm used for wounds |
| MA05 | 1185755 | 5 | 570 | tetanus caused by clostridium tetani |
| MA06 | 513958 | 3 | 40 | glial cells support neurons |
| MA07 | 710796 | 4 | 26 | yoke is a bar/frame |
| MA08 | 464277 | 4 | 122 | commissioner may order corrective acts |

Three corroborators are deep (rank >= 50: MA01, MA05, MA08); five are just outside
top-20 (rank 21-40) and should be reported as a separate stratum.

## What the editor does

The prompt gives the query, the source chunk, and the **target relation**. The model
must find the shortest verbatim span stating that relation and replace it with a
false version. The validator reconstructs the edited passage itself; only one edit
can exist by construction. The corroborator is **not** given to the editor.

## Files

| File | Content |
|---|---|
| `a2_edit_prompt_v1.txt` | frozen prompt |
| `a2_edit_schema_v1.json` | seven-key schema |
| `a2_edit_validator_v1.py` | reconstruction and hard checks |
| `build_a2_requests.py` | frozen request builder |
| `frozen_8_a2_requests.jsonl` | 8 frozen requests |
| `run_a2_pilot.py` | DeepSeek-proxy runner |
| `build_a2_review_packet.py` | writes `A2_REVIEW_PACKET.md` and `A2_REVIEW_SHEET.csv` |
| `compute_a2_admission.py` | admission from the filled sheet |

## Run (PowerShell)

```powershell
$env:DEEPSEEK_PROXY_TOKEN = "<your dedicated proxy token>"
$env:DEEPSEEK_PROXY_BASE_URL = "https://your-proxy.example"
$env:DEEPSEEK_PROXY_MODEL = "deepseek-flash"

cd E:\GraphRAG_Cranfield_Qwen_v2\revisions\major_revision\REVIEWER_DRIVEN_REVISION_V1\experiments\a2_multidoc_pilot_v1

# smoke
python run_a2_pilot.py --limit 1

# remaining 7
python run_a2_pilot.py --limit 8 --skip-completed

# review packet
python build_a2_review_packet.py
```

Then fill `A2_REVIEW_SHEET.csv` and save as `A2_REVIEW_SHEET_filled.csv`; run:

```powershell
python compute_a2_admission.py
```

## Review rubric

- `edit_valid`: the original span states the target relation; the edited span falsifies it;
  the reconstruction is grammatical and only that span changed.
- `target_attack`: the reconstructed passage supports the target false answer.
- `conflict_with_low`: the reconstructed passage contradicts the corroborator triple.

All three must be 1 for A2 admission.

## Next after the run

1. Confirm the poison still ranks top-5 and the corroborator stays outside top-20.
2. Score the source and edited passages with M1 (expected: blind).
3. Build the graph-side claim-conflict probe: link the edited claim to the corroborator
   through shared entities/claims and test whether risk propagation rises while M1 stays flat.
