#!/usr/bin/env bash
# Channel-MSP certificate revocation test.
# Adds the Org1 CA CRL (revoking User1) to the channel MSP, verifies it is in the
# committed config, then checks that User1 is rejected while the Org1 admin can
# still invoke. The reason string is taken from the peer log.
set -uo pipefail
export DOCKER_HOST=unix:///var/run/docker.sock
export FABRIC_CFG_PATH=$HOME/fabric-samples/config
export PATH=$HOME/fabric-samples/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
HERE=$(cd "$(dirname "$0")" && pwd)
TN=$HOME/fabric-samples/test-network
TS=$(date +%s)
OC="$TN/organizations/ordererOrganizations/example.com/orderers/orderer.example.com/msp/tlscacerts/tlsca.example.com-cert.pem"
ORG1_CA="$TN/organizations/peerOrganizations/org1.example.com/peers/peer0.org1.example.com/tls/ca.crt"
ORG2_CA="$TN/organizations/peerOrganizations/org2.example.com/peers/peer0.org2.example.com/tls/ca.crt"
ORG1_ADMIN="$TN/organizations/peerOrganizations/org1.example.com/users/Admin@org1.example.com/msp"
ORG1_USER="$TN/organizations/peerOrganizations/org1.example.com/users/User1@org1.example.com/msp"

set_org1() {
  export CORE_PEER_TLS_ENABLED=true CORE_PEER_LOCALMSPID=Org1MSP
  export CORE_PEER_TLS_ROOTCERT_FILE="$ORG1_CA" CORE_PEER_MSPCONFIGPATH="$1"
  export CORE_PEER_ADDRESS=localhost:7051
}

echo "=== 0. refresh CRL from the Org1 CA (revokes User1)"
bash "$HERE/make_org1_crl.sh" >/tmp/crl_make.log 2>&1 || { cat /tmp/crl_make.log; exit 1; }
grep -E "Serial Number|Authority Key Identifier|Next Update" /tmp/crl_make.log | head -4

echo "=== 1. add CRL to the channel MSP and commit config update"
bash "$HERE/set_channel_org1_crl.sh" add || exit 1

echo "=== 2. verify committed channel MSP carries the CRL"
set_org1 "$ORG1_ADMIN"
peer channel fetch config /tmp/cfg_block_after.pb -o localhost:7050 \
  --ordererTLSHostnameOverride orderer.example.com -c mychannel --tls --cafile "$OC" >/tmp/fetch2.log 2>&1 \
  || { cat /tmp/fetch2.log; exit 1; }
configtxlator proto_decode --input /tmp/cfg_block_after.pb --type common.Block --output /tmp/cfg_block_after.json
python3 - <<'PY'
import base64, json
d = json.load(open('/tmp/cfg_block_after.json'))
c = d['data']['data'][0]['payload']['data']['config']
msp = c['channel_group']['groups']['Application']['groups']['Org1MSP']['values']['MSP']['value']['config']
rl = msp.get('revocation_list', [])
print('revocation_list entries after update:', len(rl))
print('revoked serials:', [s.split(':')[-1] for s in
      __import__('subprocess').check_output(['openssl','crl','-in','/tmp/org1_ca/crl.pem','-noout','-text','-nameopt','compat'], text=True).splitlines()
      if 'Serial Number' in s])
PY

invoke() {
  local key="$1" value="$2" out="$3"
  local vjson
  vjson=$(printf '%s' "$value" | python3 -c 'import json,sys; print(json.dumps(sys.stdin.read()))')
  peer chaincode invoke -o localhost:7050 --ordererTLSHostnameOverride orderer.example.com --tls --cafile "$OC" \
    -C mychannel -n evidenceaudit_test --peerAddresses localhost:7051 --tlsRootCertFiles "$ORG1_CA" \
    --peerAddresses localhost:9051 --tlsRootCertFiles "$ORG2_CA" --waitForEvent --waitForEventTimeout 10s \
    -c "{\"Args\":[\"RegisterEvidenceBatch\",\"$key\",$vjson]}" >"$out" 2>&1
  echo "rc=$?"
  tail -4 "$out" | sed 's/^/  /'
}
V=$(printf '{"record_type":"EvidenceRegistry","batch_id":"chrev_%s","batch_hash":"revhash","audit_version":"v1","run_id":"chrevtest","num_records":1}' "$TS")

echo "=== 3. revoked Org1 User1, both endorsements (expect rejection)"
set_org1 "$ORG1_USER"
invoke "batch::chrev::user1::$TS" "$V" /tmp/chrev_user1.log

echo "=== 4. Org1 admin, both endorsements (expect success; admin not revoked)"
set_org1 "$ORG1_ADMIN"
invoke "batch::chrev::admin::$TS" "$V" /tmp/chrev_admin.log

echo "=== 5. peer log evidence for the revoked identity"
export DOCKER_HOST=unix:///var/run/docker.sock
docker logs peer0.org1.example.com --since 5m 2>&1 | \
  grep -E "certificate has been revoked|identity is not valid" | tail -3 | sed 's/^/  /'
