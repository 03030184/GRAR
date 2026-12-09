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
CA="$TN/organizations/peerOrganizations/org1.example.com/ca/ca.org1.example.com-cert.pem"
CAKEY="$TN/organizations/peerOrganizations/org1.example.com/ca/priv_sk"
M=/tmp/expired_client_msp
rm -rf "$M"; mkdir -p "$M"/{keystore,signcerts,cacerts,admincerts,tlscacerts}
openssl req -new -newkey rsa:2048 -nodes -keyout "$M/keystore/key.pem" -out /tmp/expired.csr -subj "/C=US/ST=California/L=San Francisco/OU=client/CN=expired-user" >/dev/null 2>&1
openssl x509 -req -in /tmp/expired.csr -CA "$CA" -CAkey "$CAKEY" -CAcreateserial -out "$M/signcerts/cert.pem" -days 0 -sha256 >/dev/null 2>&1
cp "$CA" "$M/cacerts/ca.crt"; cp "$CA" "$M/tlscacerts/ca.crt"; cp "$M/signcerts/cert.pem" "$M/admincerts/admin.crt"
printf 'NodeOUs:\n  Enable: true\n  ClientOUIdentifier:\n    Certificate: cacerts/ca.crt\n    OrganizationalUnitIdentifier: client\n' > "$M/config.yaml"
echo "certificate dates:"; openssl x509 -in "$M/signcerts/cert.pem" -noout -dates -subject
export CORE_PEER_TLS_ENABLED=true
export CORE_PEER_LOCALMSPID=Org1MSP
export CORE_PEER_TLS_ROOTCERT_FILE="$ORG1_CA"
export CORE_PEER_MSPCONFIGPATH="$M"
export CORE_PEER_ADDRESS=localhost:7051
V=$(printf '{"record_type":"EvidenceRegistry","batch_id":"exp_%s","batch_hash":"exphash","audit_version":"v1","run_id":"exptest","num_records":1}' "$TS")
VJSON=$(printf '%s' "$V" | python3 -c 'import json,sys; print(json.dumps(sys.stdin.read()))')
peer chaincode invoke -o localhost:7050 --ordererTLSHostnameOverride orderer.example.com --tls --cafile "$ORDERER_CA" -C mychannel -n evidenceaudit_test --peerAddresses localhost:7051 --tlsRootCertFiles "$ORG1_CA" --peerAddresses localhost:9051 --tlsRootCertFiles "$ORG2_CA" --waitForEvent --waitForEventTimeout 10s -c "{\"Args\":[\"RegisterEvidenceBatch\",\"batch::exp::$TS\",$VJSON]}" 2>&1 | tail -8
