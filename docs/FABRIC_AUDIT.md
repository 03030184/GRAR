# Fabric audit attachment: tested scope

GRAR's Fabric component is an **optional, defense-decoupled tamper-evident audit
attachment**. It records commitments and metadata for evidence, risk scores,
retrieval logs, and citations. It does not participate in online risk
estimation, re-ranking, or answer generation.

## What is included

- `code/fabric/chaincode/evidenceaudit_msmarco/` — Go chaincode
  (`main.go`, `go.mod`, `go.sum`);
- `code/fabric/deploy_fabric_audit.sh` — deployment on a local Fabric
  `test-network`;
- `code/fabric/fabric_security_tests.sh` — endorsement/authorization checks;
- `code/fabric/fabric_revocation_test.sh`,
  `fabric_channel_msp_revocation_test.sh`,
  `fabric_expired_identity_test.sh` — identity/CRL tests;
- `code/fabric/run_audit_experiments.py` — audit write/verify experiments;
- `code/fabric/BLOCKCHAIN_REVISION_RESULTS.md` — reported results and scope.

## Tested configuration

The reported tests used Hyperledger Fabric 2.5 with the `test-network`:

- channel: `mychannel`;
- chaincode: `evidenceaudit_test`;
- endorsement policy:
  `AND('Org1MSP.peer','Org2MSP.peer')`;
- channel MSP CRL-based revocation and expired-identity checks.

## What is not claimed

The tests demonstrate integrity checking, endorsement enforcement, and
revocation behavior in a local permissioned test network. They do **not**
demonstrate:

- Byzantine fault tolerance;
- protection against compromised peers, ordering nodes, or administrators;
- a complete key-management or production identity lifecycle;
- equivalence to a production audit service.

The manuscript frames the component as tamper-evident audit recording, not as a
general solution to RAG trustworthiness. Any deployment must supply its own
certificate authority, MSP, channel, and key-management configuration.

## Reproduction

The deployment scripts assume a local `fabric-samples` checkout:

```bash
export FABRIC_SAMPLES="$HOME/fabric-samples"
# start the test network and create/join mychannel first
bash code/fabric/deploy_fabric_audit.sh
bash code/fabric/fabric_security_tests.sh
```

The scripts use `$HOME/fabric-samples` by default after path sanitization; edit
them if your checkout is elsewhere. The chaincode path is resolved relative to
`code/fabric/chaincode/evidenceaudit_msmarco`.
