# evidenceaudit_msmarco chaincode

This is a clean Go chaincode for the final MS MARCO-5K / Qianwen 3.6 Flash audit run.

It supports:
- RegisterEvidenceBatch(key, value)
- RegisterRiskBatch(key, value)
- RegisterRetrievalBatch(key, value)
- RegisterAnswerCitationBatch(key, value)
- RegisterAuditManifest(key, value)
- QueryRecord(key)
- RecordExists(key)
- GetRecordHistory(key)

The generated payload file should contain records like:

```json
{
  "function": "RegisterEvidenceBatch",
  "args": ["batch::<run_id>::EvidenceRegistry::00001", "{\"record_type\":\"EvidenceRegistry\", ...}"]
}
```
