#!/usr/bin/env bash
set -e
export DOCKER_HOST=unix:///var/run/docker.sock
export FABRIC_CFG_PATH=$HOME/fabric-samples/config
export PATH=$HOME/fabric-samples/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
TN=$HOME/fabric-samples/test-network
export CORE_PEER_TLS_ENABLED=true
export CORE_PEER_LOCALMSPID=Org1MSP
export CORE_PEER_TLS_ROOTCERT_FILE=$TN/organizations/peerOrganizations/org1.example.com/peers/peer0.org1.example.com/tls/ca.crt
export CORE_PEER_MSPCONFIGPATH=$TN/organizations/peerOrganizations/org1.example.com/users/Admin@org1.example.com/msp
export CORE_PEER_ADDRESS=localhost:7051
OC=$TN/organizations/ordererOrganizations/example.com/orderers/orderer.example.com/msp/tlscacerts/tlsca.example.com-cert.pem
peer channel fetch config /tmp/config_block.pb -o localhost:7050 --ordererTLSHostnameOverride orderer.example.com -c mychannel --tls --cafile "$OC"
configtxlator proto_decode --input /tmp/config_block.pb --type common.Block --output /tmp/config_block.json
python3 - <<'PY'
import json
d=json.load(open('/tmp/config_block.json'))
c=d['data']['data'][0]['payload']['data']['config']
app=c['channel_group']['groups']['Application']['groups']
print('orgs',list(app.keys()))
org=app['Org1MSP']['values']['MSP']['value']
print('msp keys',list(org.keys()))
print(json.dumps(org,indent=1)[:3000])
PY
