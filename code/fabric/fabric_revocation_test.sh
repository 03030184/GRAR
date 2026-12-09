#!/usr/bin/env bash
set -u
export DOCKER_HOST=unix:///var/run/docker.sock
export FABRIC_CFG_PATH=$HOME/fabric-samples/config
export PATH=$HOME/fabric-samples/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
TN=$HOME/fabric-samples/test-network
TS=$(date +%s)
ORDERER_CA="$TN/organizations/ordererOrganizations/example.com/orderers/orderer.example.com/msp/tlscacerts/tlsca.example.com-cert.pem"
ORG1_CA="$TN/organizations/peerOrganizations/org1.example.com/peers/peer0.org1.example.com/tls/ca.crt"
ORG2_CA="$TN/organizations/peerOrganizations/org2.example.com/peers/peer0.org2.example.com/tls/ca.crt"
ORG1_ADMIN="$TN/organizations/peerOrganizations/org1.example.com/users/Admin@org1.example.com/msp"
ORG1_USER="$TN/organizations/peerOrganizations/org1.example.com/users/User1@org1.example.com/msp"

set_org1() {
  export CORE_PEER_TLS_ENABLED=true
  export CORE_PEER_LOCALMSPID=Org1MSP
  export CORE_PEER_TLS_ROOTCERT_FILE="$ORG1_CA"
  export CORE_PEER_MSPCONFIGPATH="$1"
  export CORE_PEER_ADDRESS=localhost:7051
}
invoke() {
  local key="$1" value="$2"
  local vjson
  vjson=$(printf '%s' "$value" | python3 -c 'import json,sys; print(json.dumps(sys.stdin.read()))')
  peer chaincode invoke -o localhost:7050 --ordererTLSHostnameOverride orderer.example.com --tls --cafile "$ORDERER_CA" -C mychannel -n evidenceaudit_test --peerAddresses localhost:7051 --tlsRootCertFiles "$ORG1_CA" --peerAddresses localhost:9051 --tlsRootCertFiles "$ORG2_CA" --waitForEvent --waitForEventTimeout 10s -c "{\"Args\":[\"RegisterEvidenceBatch\",\"$key\",$vjson]}" >/tmp/rev_invoke_out 2>&1
  echo "rc=$?"
  tail -5 /tmp/rev_invoke_out
}
V=$(printf '{"record_type":"EvidenceRegistry","batch_id":"rev_%s","batch_hash":"revhash","audit_version":"v1","run_id":"revtest","num_records":1}' "$TS")

echo "=== revoked User1, both endorsements (expect identity revocation rejection)"
set_org1 "$ORG1_USER"
invoke "batch::rev::user1::$TS" "$V"

echo "=== Org1 admin, both endorsements (expect success; admin not revoked)"
set_org1 "$ORG1_ADMIN"
invoke "batch::rev::admin::$TS" "$V"
