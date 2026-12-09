#!/usr/bin/env bash
set -u

PROJECT_ROOT="${GRAR_ROOT:-$(pwd)}"
TEST_NETWORK="$HOME/fabric-samples/test-network"

INPUT_FILE="$PROJECT_ROOT/fabric_cranfield/chaincode_input_v4/cranfield_small_batches_for_fabric_legacy_compatible_v2.jsonl"
LOG_DIR="$PROJECT_ROOT/fabric_cranfield/logs"
LOG_FILE="$LOG_DIR/upload_cranfield_batches_to_fabric_v3.log"
SUMMARY_FILE="$LOG_DIR/upload_cranfield_batches_v3_summary.txt"

CHANNEL_NAME="mychannel"
CHAINCODE_NAME="evidenceaudit_cranfield_v3"

mkdir -p "$LOG_DIR"

echo "================================================================================" | tee "$LOG_FILE"
echo "Upload Cranfield Qwen-v2 audit batches to Fabric v3" | tee -a "$LOG_FILE"
echo "================================================================================" | tee -a "$LOG_FILE"
echo "PROJECT_ROOT=$PROJECT_ROOT" | tee -a "$LOG_FILE"
echo "INPUT_FILE=$INPUT_FILE" | tee -a "$LOG_FILE"
echo "TEST_NETWORK=$TEST_NETWORK" | tee -a "$LOG_FILE"
echo "CHANNEL_NAME=$CHANNEL_NAME" | tee -a "$LOG_FILE"
echo "CHAINCODE_NAME=$CHAINCODE_NAME" | tee -a "$LOG_FILE"
echo "--------------------------------------------------------------------------------" | tee -a "$LOG_FILE"

if [ ! -f "$INPUT_FILE" ]; then
  echo "[ERROR] input file not found: $INPUT_FILE" | tee -a "$LOG_FILE"
  exit 1
fi

cd "$TEST_NETWORK" || exit 1

export PATH=${PWD}/../bin:$PATH
export FABRIC_CFG_PATH=${PWD}/../config/

export CORE_PEER_TLS_ENABLED=true
export CORE_PEER_LOCALMSPID="Org1MSP"
export CORE_PEER_TLS_ROOTCERT_FILE=${PWD}/organizations/peerOrganizations/org1.example.com/peers/peer0.org1.example.com/tls/ca.crt
export CORE_PEER_MSPCONFIGPATH=${PWD}/organizations/peerOrganizations/org1.example.com/users/Admin@org1.example.com/msp
export CORE_PEER_ADDRESS=localhost:7051

export ORDERER_CA=${PWD}/organizations/ordererOrganizations/example.com/orderers/orderer.example.com/msp/tlscacerts/tlsca.example.com-cert.pem
export PEER0_ORG1_CA=${PWD}/organizations/peerOrganizations/org1.example.com/peers/peer0.org1.example.com/tls/ca.crt
export PEER0_ORG2_CA=${PWD}/organizations/peerOrganizations/org2.example.com/peers/peer0.org2.example.com/tls/ca.crt

TOTAL=$(wc -l < "$INPUT_FILE" | tr -d ' ')
SUCCESS=0
SKIPPED=0
FAILED=0

echo "total batches=$TOTAL" | tee -a "$LOG_FILE"
echo "--------------------------------------------------------------------------------" | tee -a "$LOG_FILE"

for SEQ in $(seq 1 "$TOTAL"); do
  TMP_JSON="/tmp/cranfield_v3_batch_${SEQ}.json"
  TMP_INFO="/tmp/cranfield_v3_batch_${SEQ}.info"

  python3 - "$INPUT_FILE" "$SEQ" "$TMP_JSON" "$TMP_INFO" <<'PY'
import json
import sys
from pathlib import Path

input_file = Path(sys.argv[1])
seq = int(sys.argv[2])
tmp_json = Path(sys.argv[3])
tmp_info = Path(sys.argv[4])

line = input_file.read_text(encoding="utf-8").splitlines()[seq - 1]
row = json.loads(line)

invoke = {
    "Args": [
        row["fabric_invoke"]["function"],
        row["fabric_invoke"]["args"][0],
        row["fabric_invoke"]["args"][1],
    ]
}

tmp_json.write_text(json.dumps(invoke, ensure_ascii=False), encoding="utf-8")

info = {
    "seq": row.get("seq"),
    "record_type": row.get("record_type"),
    "register_function": row.get("register_function"),
    "batch_id": row.get("batch_id"),
    "record_count": row.get("record_count"),
    "batch_commitment": row.get("batch_commitment"),
    "merkle_root": row.get("merkle_root"),
}
tmp_info.write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
PY

  BATCH_ID=$(python3 -c "import json; print(json.load(open('$TMP_INFO',encoding='utf-8'))['batch_id'])")
  RECORD_TYPE=$(python3 -c "import json; print(json.load(open('$TMP_INFO',encoding='utf-8'))['record_type'])")
  FUNC=$(python3 -c "import json; print(json.load(open('$TMP_INFO',encoding='utf-8'))['register_function'])")
  RECORD_COUNT=$(python3 -c "import json; print(json.load(open('$TMP_INFO',encoding='utf-8'))['record_count'])")

  echo "[${SEQ}/${TOTAL}] type=${RECORD_TYPE} func=${FUNC} batch=${BATCH_ID} records=${RECORD_COUNT}" | tee -a "$LOG_FILE"

  EXISTS=$(peer chaincode query \
    -C "$CHANNEL_NAME" \
    -n "$CHAINCODE_NAME" \
    -c "{\"Args\":[\"RecordExists\",\"$BATCH_ID\"]}" 2>/dev/null)

  if echo "$EXISTS" | grep -q "true"; then
    echo "  [SKIP] already exists on chain: $BATCH_ID" | tee -a "$LOG_FILE"
    SKIPPED=$((SKIPPED + 1))
    continue
  fi

  peer chaincode invoke \
    -o localhost:7050 \
    --ordererTLSHostnameOverride orderer.example.com \
    --tls \
    --cafile "$ORDERER_CA" \
    -C "$CHANNEL_NAME" \
    -n "$CHAINCODE_NAME" \
    --peerAddresses localhost:7051 \
    --tlsRootCertFiles "$PEER0_ORG1_CA" \
    --peerAddresses localhost:9051 \
    --tlsRootCertFiles "$PEER0_ORG2_CA" \
    -c "$(cat "$TMP_JSON")" >> "$LOG_FILE" 2>&1

  STATUS=$?

  if [ "$STATUS" -eq 0 ]; then
    echo "  [OK] invoke successful: $BATCH_ID" | tee -a "$LOG_FILE"
    SUCCESS=$((SUCCESS + 1))
  else
    echo "  [ERROR] invoke failed: $BATCH_ID" | tee -a "$LOG_FILE"
    FAILED=$((FAILED + 1))
    echo "--------------------------------------------------------------------------------" | tee -a "$LOG_FILE"
    echo "Last 60 log lines:" | tee -a "$LOG_FILE"
    tail -n 60 "$LOG_FILE"
    break
  fi

  sleep 1
done

echo "================================================================================" | tee -a "$LOG_FILE"
echo "Upload finished" | tee -a "$LOG_FILE"
echo "total=$TOTAL" | tee -a "$LOG_FILE"
echo "success=$SUCCESS" | tee -a "$LOG_FILE"
echo "skipped=$SKIPPED" | tee -a "$LOG_FILE"
echo "failed=$FAILED" | tee -a "$LOG_FILE"
echo "================================================================================" | tee -a "$LOG_FILE"

{
  echo "total=$TOTAL"
  echo "success=$SUCCESS"
  echo "skipped=$SKIPPED"
  echo "failed=$FAILED"
  echo "log_file=$LOG_FILE"
} > "$SUMMARY_FILE"

cat "$SUMMARY_FILE"
