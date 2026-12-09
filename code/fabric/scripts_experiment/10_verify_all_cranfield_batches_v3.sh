#!/usr/bin/env bash
set -u

PROJECT_ROOT="${GRAR_ROOT:-$(pwd)}"
TEST_NETWORK="$HOME/fabric-samples/test-network"
INPUT_FILE="$PROJECT_ROOT/fabric_cranfield/chaincode_input_v4/cranfield_small_batches_for_fabric_legacy_compatible_v2.jsonl"
LOG_DIR="$PROJECT_ROOT/fabric_cranfield/logs"
VERIFY_LOG="$LOG_DIR/verify_all_cranfield_batches_v3.log"
VERIFY_SUMMARY="$LOG_DIR/verify_all_cranfield_batches_v3_summary.txt"

CHANNEL_NAME="mychannel"
CHAINCODE_NAME="evidenceaudit_cranfield_v3"

mkdir -p "$LOG_DIR"

cd "$TEST_NETWORK" || exit 1

export PATH=${PWD}/../bin:$PATH
export FABRIC_CFG_PATH=${PWD}/../config/
export CORE_PEER_TLS_ENABLED=true
export CORE_PEER_LOCALMSPID="Org1MSP"
export CORE_PEER_TLS_ROOTCERT_FILE=${PWD}/organizations/peerOrganizations/org1.example.com/peers/peer0.org1.example.com/tls/ca.crt
export CORE_PEER_MSPCONFIGPATH=${PWD}/organizations/peerOrganizations/org1.example.com/users/Admin@org1.example.com/msp
export CORE_PEER_ADDRESS=localhost:7051

TOTAL=$(wc -l < "$INPUT_FILE" | tr -d ' ')
FOUND=0
MISSING=0

echo "Verify all Cranfield v3 batches" | tee "$VERIFY_LOG"
echo "total=$TOTAL" | tee -a "$VERIFY_LOG"

for SEQ in $(seq 1 "$TOTAL"); do
  BATCH_ID=$(python3 - "$INPUT_FILE" "$SEQ" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
seq = int(sys.argv[2])
row = json.loads(p.read_text(encoding="utf-8").splitlines()[seq - 1])
print(row["batch_id"])
PY
)

  EXISTS=$(peer chaincode query \
    -C "$CHANNEL_NAME" \
    -n "$CHAINCODE_NAME" \
    -c "{\"Args\":[\"RecordExists\",\"$BATCH_ID\"]}" 2>/dev/null)

  if echo "$EXISTS" | grep -q "true"; then
    echo "[OK] $SEQ/$TOTAL $BATCH_ID" | tee -a "$VERIFY_LOG"
    FOUND=$((FOUND + 1))
  else
    echo "[MISSING] $SEQ/$TOTAL $BATCH_ID result=$EXISTS" | tee -a "$VERIFY_LOG"
    MISSING=$((MISSING + 1))
  fi
done

{
  echo "total=$TOTAL"
  echo "found=$FOUND"
  echo "missing=$MISSING"
  echo "log_file=$VERIFY_LOG"
} > "$VERIFY_SUMMARY"

cat "$VERIFY_SUMMARY"
