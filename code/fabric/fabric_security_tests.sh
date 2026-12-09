#!/usr/bin/env bash
set -u
export DOCKER_HOST=unix:///var/run/docker.sock
export PATH=$HOME/fabric-samples/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export FABRIC_CFG_PATH=$HOME/fabric-samples/config
TN=$HOME/fabric-samples/test-network
cd "$TN" || exit 1
CHANNEL=mychannel
CC=evidenceaudit_test
RUN=$(date +%s)
ORDERER=localhost:7050
ORDERER_CA="$TN/organizations/ordererOrganizations/example.com/orderers/orderer.example.com/msp/tlscacerts/tlsca.example.com-cert.pem"
ORG1_CA="$TN/organizations/peerOrganizations/org1.example.com/peers/peer0.org1.example.com/tls/ca.crt"
ORG2_CA="$TN/organizations/peerOrganizations/org2.example.com/peers/peer0.org2.example.com/tls/ca.crt"
ORG1_ADMIN="$TN/organizations/peerOrganizations/org1.example.com/users/Admin@org1.example.com/msp"
ORG2_ADMIN="$TN/organizations/peerOrganizations/org2.example.com/users/Admin@org2.example.com/msp"
ORG1_USER="$TN/organizations/peerOrganizations/org1.example.com/users/User1@org1.example.com/msp"
ORG2_USER="$TN/organizations/peerOrganizations/org2.example.com/users/User1@org2.example.com/msp"

set_org1() {
  export CORE_PEER_TLS_ENABLED=true
  export CORE_PEER_LOCALMSPID=Org1MSP
  export CORE_PEER_TLS_ROOTCERT_FILE="$ORG1_CA"
  export CORE_PEER_MSPCONFIGPATH="${1:-$ORG1_ADMIN}"
  export CORE_PEER_ADDRESS=localhost:7051
}
set_org2() {
  export CORE_PEER_TLS_ENABLED=true
  export CORE_PEER_LOCALMSPID=Org2MSP
  export CORE_PEER_TLS_ROOTCERT_FILE="$ORG2_CA"
  export CORE_PEER_MSPCONFIGPATH="${1:-$ORG2_ADMIN}"
  export CORE_PEER_ADDRESS=localhost:9051
}
payload() {
  printf '{"record_type":"%s","batch_id":"%s","batch_hash":"%s","audit_version":"v1","run_id":"security_test","num_records":1}' "$1" "$2" "$3"
}
invoke() {
  local key="$1" value="$2" o1="$3" o2="$4"
  local args=(-o "$ORDERER" --ordererTLSHostnameOverride orderer.example.com --tls --cafile "$ORDERER_CA" -C "$CHANNEL" -n "$CC" --waitForEvent --waitForEventTimeout 10s)
  if [ "$o1" = "1" ]; then args+=(--peerAddresses localhost:7051 --tlsRootCertFiles "$ORG1_CA"); fi
  if [ "$o2" = "1" ]; then args+=(--peerAddresses localhost:9051 --tlsRootCertFiles "$ORG2_CA"); fi
  peer chaincode invoke "${args[@]}" -c "{\"Args\":[\"RegisterEvidenceBatch\",\"$key\",$(printf '%s' "$value" | python3 -c 'import json,sys; print(json.dumps(sys.stdin.read()))')]}" >/tmp/invoke_out 2>&1
  local rc=$?
  echo "rc=$rc"
  tail -4 /tmp/invoke_out | sed 's/^/  /'
}

echo "=== 1) Org1 admin, Org1 endorsement only (expect policy failure)"
set_org1 "$ORG1_ADMIN"
invoke "batch::sec::org1only::${RUN}" "$(payload EvidenceRegistry sec_org1only_${RUN} hash1)" 1 0
echo "=== 2) Org2 admin, Org2 endorsement only (expect policy failure)"
set_org2 "$ORG2_ADMIN"
invoke "batch::sec::org2only::${RUN}" "$(payload EvidenceRegistry sec_org2only_${RUN} hash2)" 0 1
echo "=== 3) Org1 admin, both endorsements (expect success)"
set_org1 "$ORG1_ADMIN"
invoke "batch::sec::both::${RUN}" "$(payload EvidenceRegistry sec_both_${RUN} hash3)" 1 1
echo "=== 4) Org1 User1 (non-admin), both endorsements (expect success if no caller ACL)"
set_org1 "$ORG1_USER"
invoke "batch::sec::user1::${RUN}" "$(payload EvidenceRegistry sec_user1_${RUN} hash4)" 1 1
echo "=== 5) Org2 User1 (non-admin), both endorsements (expect success if no caller ACL)"
set_org2 "$ORG2_USER"
invoke "batch::sec::user2::${RUN}" "$(payload EvidenceRegistry sec_user2_${RUN} hash5)" 1 1
echo "=== 6) Wrong record type (expect chaincode validation failure)"
set_org1 "$ORG1_ADMIN"
invoke "batch::sec::badtype::${RUN}" "$(payload RiskRegistry sec_badtype_${RUN} hash6)" 1 1
echo "=== 7) Query a committed record (expect success)"
peer chaincode query -C "$CHANNEL" -n "$CC" -c "{\"Args\":[\"RecordExists\",\"batch::sec::both::${RUN}\"]}" | tail -2

echo "=== 8) Unauthorized/fake MSP identity, both endorsements (expect peer MSP rejection)"
FAKE=/tmp/fake_msp
rm -rf "$FAKE"; mkdir -p "$FAKE"/{keystore,signcerts,cacerts,admincerts,tlscacerts}
openssl req -x509 -newkey rsa:2048 -nodes -keyout "$FAKE/keystore/key.pem" -out "$FAKE/signcerts/cert.pem" -subj "/CN=fake-user" -days 1 >/dev/null 2>&1
cp "$FAKE/keystore/key.pem" "$FAKE/keystore/priv_sk"
cp "$FAKE/signcerts/cert.pem" "$FAKE/cacerts/ca.crt"
cp "$FAKE/signcerts/cert.pem" "$FAKE/admincerts/admin.crt"
cp "$FAKE/signcerts/cert.pem" "$FAKE/tlscacerts/ca.crt"
printf 'NodeOUs:\n  Enable: false\n' > "$FAKE/config.yaml"
set_org1 "$FAKE"
invoke "batch::sec::fake::${RUN}" "$(payload EvidenceRegistry sec_fake_${RUN} hash8)" 1 1
