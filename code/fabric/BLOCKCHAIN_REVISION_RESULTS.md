# Blockchain Audit Revision (2026-12-03)

Trigger: Reviewer 2 item 4, Reviewer 3 item 4/recommendation 4 and item 12,
Reviewer 4 item 6, Reviewer 5 item 7/Major Concern 11 and Concern 10/12.

Decision: keep the Fabric attachment but demote it to an optional,
defense-decoupled tamper-evident audit attachment. It is no longer one of the
paper's contributions and no BFT/insider-defense claim is made.

## Experiments

Script: `run_audit_experiments.py`  
Results: `AUDIT_EXPERIMENT_RESULTS.json`

### 1. Real batch verification and post-hoc experimental-record tampering

Using the 85 Cranfield batch commitments and the 84 non-manifest raw batches:

| Record type | Batches verified | Tampered | Detected |
|---|---:|---:|---:|
| EvidenceRegistry | 8 | 8 | 8 |
| RiskRegistry | 22 | 22 | 22 |
| RetrievalLog | 27 | 27 | 27 |
| AnswerCitationLog | 27 | 27 | 27 |
| **Total** | **84** | **84** | **84** |

The AnswerCitationLog tamper flips the metric-bearing `gen_asr` field in one
record and recomputes the local batch commitment; the on-chain commitment no
longer matches. This is the post-hoc experimental-record scenario requested by
Reviewer 3. It demonstrates integrity detection, not semantic truth: an
authorized writer can still commit a false value.

### 2. Signed append-only log versus Fabric

Same 212 batch commitments (85 Cranfield + 127 MS MARCO-5K):

| Mechanism | Per-batch latency | Throughput | Bytes/batch |
|---|---:|---:|---:|
| Hyperledger Fabric (measured test network) | p50 203.5--215.0 ms | ~1.4 batches/s | 812 payload |
| SHA-256 chain + Ed25519 sign/verify | mean 0.106 ms (median 0.104, p95 0.111) | ~9,400 batches/s | 192 |

Interpretation: a conventional signed append-only log provides the same
tamper-evidence under a single-key trust model at much lower overhead. Fabric is
not mathematically required for integrity; its additional value is
multi-organization identity, endorsement, and ordering. The paper therefore does
not claim that BFT consensus is necessary.

### 3. Third-party recomputation boundary

On-chain records contain hashes and metadata, not the metric-bearing raw
records. A third party can verify that an off-chain bundle matches the
commitments, but cannot recompute PRR@5 or Gen-ASR from commitments alone. The
paper now states this and provides the off-chain audit records.

### 4. Audit scale extrapolation

MS MARCO-5K-like corpus; evidence/risk records scale with corpus size, query
records held fixed; 812-byte average batch payload and 1.4 batches/s measured
Fabric rate.

| Chunks | Batches | On-chain size | Fabric write (single client) |
|---:|---:|---:|---:|
| 5,000 | 127 | 101.8 KB | 1.5 min |
| 50,000 | 774 | 620.1 KB | 9.2 min |
| 100,000 | 1,493 | 1,196.2 KB | 17.8 min |
| 1,000,000 | 14,434 | 11,564.4 KB | 171.8 min |

Storage is small; the practical ceiling is write throughput/parallelism.

## 5. Real Fabric endorsement and revocation tests (2026-12-03)

Environment: WSL Ubuntu, Fabric 2.5 test-network rebuilt from scratch, chaincode
`evidenceaudit_test`, policy `AND('Org1MSP.peer','Org2MSP.peer')`, both peers and
orderer running.

| Test | Result |
|---|---|
| Org1 admin + Org1 endorsement only | INVALID: `ENDORSEMENT_POLICY_FAILURE` |
| Org2 admin + Org2 endorsement only | INVALID: `ENDORSEMENT_POLICY_FAILURE` |
| Org1 admin + both endorsements | VALID, committed |
| Org1 User1 (non-admin) + both endorsements | VALID, committed |
| Org2 User1 (non-admin) + both endorsements | VALID, committed |
| Wrong record type | chaincode rejection (`record type mismatch`) |
| Fake/self-signed MSP identity | rejected locally (`KeyMaterial not found in SigningIdentityInfo`) |
| Org1 CA-signed expired client certificate | rejected locally (`certificate has expired`) |
| Local peer-MSP CRL for User1 | not enforced at validation; Fabric validates against the channel MSP, not the local peer MSP |
| **Channel-MSP CRL for Org1 User1** | **User1 rejected at proposal validation (`The certificate has been revoked`); Org1 admin still commits VALID with both endorsements** |

Key finding: the chaincode has **no caller-level authorization** beyond Fabric MSP
membership. Any valid Org1/Org2 user with both org endorsements can submit; a
compromised client that can obtain both endorsements is not stopped by the chaincode.
The endorsement policy itself works (single-Org transactions are invalidated), but it
is an org-level policy, not a user-level ACL.

Channel-MSP revocation was executed as follows. An Org1 CA CRL revoking the User1
certificate was generated with an Authority Key Identifier matching the CA's Subject
Key Identifier (Fabric rejects CRLs without this extension), inserted as a
base64-encoded PEM into
`channel_group.groups.Application.groups.Org1MSP.values.MSP.value.config.revocation_list`,
and committed through a `common.ConfigUpdate` envelope signed by both Org1 and Org2
admins. The committed config was re-fetched and showed one revocation entry with the
User1 serial. The revoked User1 proposal then failed at the endorser with
`access denied: identity is not valid` / `The certificate has been revoked`, while the
Org1 admin transaction committed VALID on both peers. This is an operational identity
control for a known compromised client; it does not provide caller-level ACLs,
compromised-peer resistance, or key-management security.

Logs: `FABRIC_SECURITY_TESTS.log` (endorsement, ACL, fake identity) and
`FABRIC_CHANNEL_MSP_REVOCATION.log` (CRL config update and revoked-identity test).

## Manuscript changes

- Abstract: optional, defense-decoupled attachment; no truthfulness or
  compromised-writer guarantee.
- Introduction: removed blockchain from the three-contribution list; added an
  unnumbered "in addition" paragraph explicitly not counted as a contribution.
- Section 3.6: renamed "Optional Blockchain Audit Attachment"; states it does not
  participate in retrieval/risk/ranking/generation and does not establish truth
  or protect against compromised writers/peers/identities.
- Section 4.11: renamed "Optional Blockchain Audit and Traceability Verification";
  added the 84/84 post-hoc tamper test, the live Fabric endorsement tests
  (single-Org invalidated, dual-Org valid, non-admin User1 can commit), the
  channel-MSP CRL revocation test, the signed-log comparison (Table 9), the
  third-party recomputation boundary, the remaining key/peer/endorsement boundary,
  and the scale extrapolation (Table 10).
- Discussion: five limitations instead of four; fifth covers the audit
  attachment's untested security boundaries.
- Conclusion and audit-verification paragraph: optional attachment, not a
  security contribution.
- Related-work roadmap wording changed from "blockchain audit recording
  mechanism" to optional audit attachment.

## Not tested (explicit boundary)

- Compromised peers, key management, and adversarial endorsement policies.
  Non-admin Org1/Org2 users **can** commit with both endorsements (no caller-level
  ACL), and this is reported; channel-MSP revocation of a known compromised client
  identity is now tested and reported.
- Truthfulness of off-chain records; the Fabric attachment is not a source of
  evidence truth.
- BFT/consensus security; the paper now explicitly declines this claim.
