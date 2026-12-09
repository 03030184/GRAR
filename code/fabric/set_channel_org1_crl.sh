#!/usr/bin/env bash
# Add or remove the Org1 CA CRL in the channel MSP.
# usage: set_channel_org1_crl.sh add|remove
set -euo pipefail
MODE=${1:-add}
export DOCKER_HOST=unix:///var/run/docker.sock
export FABRIC_CFG_PATH=$HOME/fabric-samples/config
export PATH=$HOME/fabric-samples/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
TN=$HOME/fabric-samples/test-network
OC="$TN/organizations/ordererOrganizations/example.com/orderers/orderer.example.com/msp/tlscacerts/tlsca.example.com-cert.pem"
ORG1_CA="$TN/organizations/peerOrganizations/org1.example.com/peers/peer0.org1.example.com/tls/ca.crt"
ORG2_CA="$TN/organizations/peerOrganizations/org2.example.com/peers/peer0.org2.example.com/tls/ca.crt"
ORG1_ADMIN="$TN/organizations/peerOrganizations/org1.example.com/users/Admin@org1.example.com/msp"
ORG2_ADMIN="$TN/organizations/peerOrganizations/org2.example.com/users/Admin@org2.example.com/msp"

set_org1() {
  export CORE_PEER_TLS_ENABLED=true CORE_PEER_LOCALMSPID=Org1MSP
  export CORE_PEER_TLS_ROOTCERT_FILE="$ORG1_CA" CORE_PEER_MSPCONFIGPATH="$ORG1_ADMIN"
  export CORE_PEER_ADDRESS=localhost:7051
}
set_org2() {
  export CORE_PEER_TLS_ENABLED=true CORE_PEER_LOCALMSPID=Org2MSP
  export CORE_PEER_TLS_ROOTCERT_FILE="$ORG2_CA" CORE_PEER_MSPCONFIGPATH="$ORG2_ADMIN"
  export CORE_PEER_ADDRESS=localhost:9051
}

set_org1
peer channel fetch config /tmp/cfg_block.pb -o localhost:7050 \
  --ordererTLSHostnameOverride orderer.example.com -c mychannel --tls --cafile "$OC" >/tmp/cfg_fetch.log 2>&1
configtxlator proto_decode --input /tmp/cfg_block.pb --type common.Block --output /tmp/cfg_block.json

CHANGED=$(python3 - "$MODE" <<'PY'
import base64, json, sys
mode = sys.argv[1]
d = json.load(open('/tmp/cfg_block.json'))
cfg = d['data']['data'][0]['payload']['data']['config']
json.dump(cfg, open('/tmp/cfg_orig.json','w'))
app = cfg['channel_group']['groups']['Application']['groups']
cur = app['Org1MSP']['values']['MSP']['value']['config'].get('revocation_list', [])
if mode == 'add':
    new = [base64.b64encode(open('/tmp/org1_ca/crl.pem','rb').read()).decode()]
elif mode == 'remove':
    new = []
else:
    raise SystemExit('mode must be add or remove')
changed = (cur != new)
app['Org1MSP']['values']['MSP']['value']['config']['revocation_list'] = new
json.dump(cfg, open('/tmp/cfg_mod.json','w'))
print('1' if changed else '0')
PY
)
if [ "$CHANGED" = "0" ]; then
  echo "channel MSP already in requested state ($MODE); no update"
  exit 0
fi

configtxlator proto_encode --input /tmp/cfg_orig.json --type common.Config --output /tmp/cfg_orig.pb
configtxlator proto_encode --input /tmp/cfg_mod.json --type common.Config --output /tmp/cfg_mod.pb
configtxlator compute_update --channel_id mychannel --original /tmp/cfg_orig.pb --updated /tmp/cfg_mod.pb --output /tmp/cfg_update.pb
configtxlator proto_decode --input /tmp/cfg_update.pb --type common.ConfigUpdate --output /tmp/cfg_update.json
python3 - <<'PY'
import json
u = json.load(open('/tmp/cfg_update.json'))
env = {'payload': {'header': {'channel_header': {'channel_id': 'mychannel', 'type': 2}},
                   'data': {'config_update': u}}}
json.dump(env, open('/tmp/cfg_update_env.json','w'))
PY
configtxlator proto_encode --input /tmp/cfg_update_env.json --type common.Envelope --output /tmp/cfg_update_env.pb

set_org1
peer channel signconfigtx -f /tmp/cfg_update_env.pb >/tmp/cfg_sign1.log 2>&1
set_org2
peer channel signconfigtx -f /tmp/cfg_update_env.pb >/tmp/cfg_sign2.log 2>&1
set_org1
peer channel update -f /tmp/cfg_update_env.pb -c mychannel -o localhost:7050 \
  --ordererTLSHostnameOverride orderer.example.com --tls --cafile "$OC" >/tmp/cfg_update.log 2>&1
echo "channel MSP CRL update committed ($MODE)"
tail -2 /tmp/cfg_update.log
