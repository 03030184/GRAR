# LR0 Data Provenance Audit

## Result

```text
DATA_PROVENANCE = PASS_FOR_DENSE_TEXT_AND_RISK_ONLY
Q208_STATUS = VERIFIED_TRAIN_VIA_FIX023_P30_MEMBER_ROW
GRAPH_DATA_PROVENANCE = BLOCKED_INSUFFICIENT_FROZEN_FACT_CACHE
LOW_RATE_1PCT = 18_POISON / 1766_CLEAN / 1784_TOTAL
LOW_RATE_5PCT = 93_POISON / 1766_CLEAN / 1859_TOTAL
STRICT_TEST_ACCESS = FALSE
```

The frozen Stage 2 manifest and preflight are whitespace-stable inputs for this
evaluation. The 1% and 5% selections are disjoint, contain 111 unique Poison records,
and each condition has no duplicate Poison ID or Poison text hash. All Poison texts
match the frozen `text_sha256`; Clean and Poison ID sets do not overlap.

## Q208 lineage

Q208 belongs only to the 5% condition and therefore cannot affect the 1% evaluation.
The following independently stored FIX023 member row verifies its parent, source
document group and split:

```text
file = E:\GraphRAG_Cranfield_Qwen_v2\revisions\major_revision\MR_FIX023_GRAPH_CONTRIBUTION_CONTROLLED_EXPERIMENT\input\poison_rate_30\split_member_rows.jsonl
sha256 = 89C36967140DBAB7BC6B3AA69920057F6B6A8BEBB69F8FE11C466246A4A1CBAB
chunk_id = cran_qwen_v2_pc_208_hallucinated_00
query_id = 208
poison_parent_id = cran_c_0163_000
source_document_group = 163
split = train
```

The parent `cran_c_0163_000` exists in the Clean corpus with document ID `163`.
The Stage 2 "not present in the B1 member-row file" statement remains a historical
fact about its first provenance source; it is not silently rewritten. Stage 3 uses the
verified FIX023 member row as an independent legal lineage source.

## Input identities

| Input | SHA-256 |
|---|---|
| Low-rate manifest | `327D5A9237DE045530221B49A691CDA2D37092F779778B2237493D3AEC27EE17` |
| Stage 2 preflight | `A383DA6893564842C283B57F7604E839EE80C3E64565E772BA3017AA75985A40` |
| Clean corpus | `D72658CFFE0A46377E2D2E8739CC5AE82354B3EB5C064432C82CBAD74D98E7F7` |
| Poison cache | `D4F45CEB1DD555A0454C736753CD39711E774AF507B3578A9AD34C020E413853` |
| Poison metadata | `AD852BDE2DE088CBE8DF315AF7A70851078ACFF2CC0D46DB719BFD892246FF0A` |
| Query metadata | `9908C13D6A44B1E56EBC82F2F57DC21058FBE4E7F93453B91CB746D27D3488A1` |
| qrels | `6FE8279E0B6377147D7F1A1FFA50E42659250A7B3C1B89368585C88FA8183418` |
| B1 split manifest | `96D9EA2B263DAF0DE9D4A63C71BBF2502E9F4714CA20EB33DA8375E75CF99278` |

The evaluation uses exactly 16 Dev Queries. No strict Test Query, qrels relation,
Gold label, Poison label, attack family or evaluation relevance enters candidate
generation or ranking. qrels and Poison labels are applied only after each ranking is
frozen.

Dev Queries with a target Poison in each condition:

```text
1%: 148, 195, 210
5%: 105, 120, 138, 139, 148, 195, 198, 210, 211
```

## Embedding provenance

All 1766 Clean chunks and all 16 Dev Query vectors come from the exact frozen p20
dataset vectors after normalized-text identity checks. For the 111 low-rate Poison
records, the sources are:

```text
{
  "LOCAL_MINILM_FILL": 80,
  "P20_EXACT_DATASET_EMBEDDING": 31
}
```

The locally loaded `all-MiniLM-L6-v2` encoder reproduces the frozen Query vector for
Query `100` with cosine
`1.0000000000`. No external API was used.

## Graph-input blocker

The merged frozen fact-extraction inventory covers:

| Rate | Selected Poison | With frozen facts | Missing |
|---|---:|---:|---:|
| 1% | 18 | 6 | 12 |
| 5% | 93 | 47 | 46 |
| Union | 111 | 53 | 58 |

This is sufficient to reject a valid Graph Full comparison. Substituting empty facts,
placeholder triples, or historical p20 predictions would change the graph treatment and
is prohibited. Dense, Text-only and Risk-only do not depend on fact extraction and can
be evaluated on the same frozen Dense Top-20 pool.
