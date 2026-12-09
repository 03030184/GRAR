#!/usr/bin/env bash
# 12_benchmark_batch_write_latency.sh
#
# Fabric batch-write latency/throughput benchmark at S/M/L scales (Package D).
# Runs INSIDE WSL Ubuntu: for each scale, invokes RegisterEvidenceBatch for
# every batch in perf_{S,M,L}.jsonl via the peer CLI (Org1 peer0), timing each
# invoke round-trip with no sleep between calls (single client, sequential).
#
# Usage (from Windows Git Bash):
#   wsl -e bash -c "cd $HOME/fabric-samples/test-network && \
#       bash ${GRAR_ROOT:-$(pwd)}/fabric_cranfield/scripts/12_benchmark_batch_write_latency.sh"
set -u

PROJECT_ROOT="${GRAR_ROOT:-$(pwd)}"
TEST_NETWORK="$HOME/fabric-samples/test-network"
INPUT_DIR="$PROJECT_ROOT/fabric_cranfield/benchmark_inputs"
LOG_DIR="$PROJECT_ROOT/fabric_cranfield/logs/benchmark_$(date +%Y%m%d_%H%M%S)"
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

# warm-up: one query so the chaincode container / connection is hot
peer chaincode query -C "$CHANNEL_NAME" -n "$CHAINCODE_NAME" \
  -c '{"Args":["RecordExists","evidence_batch_0001"]}' > /dev/null 2>&1

for SCALE in S M L; do
  INPUT_FILE="$INPUT_DIR/perf_${SCALE}.jsonl"
  CSV_OUT="$LOG_DIR/perf_${SCALE}_latency.csv"
  SUMMARY="$LOG_DIR/perf_${SCALE}_summary.txt"
  echo "scale,seq,batch_id,record_count,latency_ms,status" > "$CSV_OUT"
  TOTAL=$(wc -l < "$INPUT_FILE" | tr -d ' ')

  echo "=== scale=$SCALE total=$TOTAL ==="
  START_ALL=$(date +%s%N)
  for SEQ in $(seq 1 "$TOTAL"); do
    BATCH_ID=$(python3 - "$INPUT_FILE" "$SEQ" <<'PY'
import json, sys
row = json.loads(open(sys.argv[1], encoding="utf-8").read().splitlines()[int(sys.argv[2]) - 1])
print(row["batch_id"])
PY
)
    FUNC=$(python3 - "$INPUT_FILE" "$SEQ" <<'PY'
import json, sys
row = json.loads(open(sys.argv[1], encoding="utf-8").read().splitlines()[int(sys.argv[2]) - 1])
print(row["fabric_invoke"]["function"])
PY
)
    ARG1=$(python3 - "$INPUT_FILE" "$SEQ" <<'PY'
import json, sys
row = json.loads(open(sys.argv[1], encoding="utf-8").read().splitlines()[int(sys.argv[2]) - 1])
print(row["fabric_invoke"]["args"][0])
PY
)
    ARG2=$(python3 - "$INPUT_FILE" "$SEQ" <<'PY'
import json, sys
row = json.loads(open(sys.argv[1], encoding="utf-8").read().splitlines()[int(sys.argv[2]) - 1])
print(row["fabric_invoke"]["args"][1])
PY
)
    RECORD_COUNT=$(python3 - "$INPUT_FILE" "$SEQ" <<'PY'
import json, sys
row = json.loads(open(sys.argv[1], encoding="utf-8").read().splitlines()[int(sys.argv[2]) - 1])
print(row["record_count"])
PY
)
    INVOKE_JSON=$(mktemp)
    python3 - "$FUNC" "$ARG1" "$ARG2" "$INVOKE_JSON" <<'PY'
import json, sys
invoke = {"Args": [sys.argv[1], sys.argv[2], sys.argv[3]]}
open(sys.argv[4], "w", encoding="utf-8").write(json.dumps(invoke))
PY

    T0=$(date +%s%N)
    if peer chaincode invoke \
        -o localhost:7050 \
        --ordererTLSHostnameOverride orderer.example.com \
        --tls \
        --cafile "${PWD}/organizations/ordererOrganizations/example.com/orderers/orderer.example.com/msp/tlscacerts/tlsca.example.com-cert.pem" \
        -C "$CHANNEL_NAME" -n "$CHAINCODE_NAME" \
        --peerAddresses localhost:7051 \
        --tlsRootCertFiles "${PWD}/organizations/peerOrganizations/org1.example.com/peers/peer0.org1.example.com/tls/ca.crt" \
        -c "$(cat "$INVOKE_JSON")" > "$LOG_DIR/invoke_out.txt" 2>&1; then
      STATUS="OK"
    else
      STATUS="FAIL"
    fi
    T1=$(date +%s%N)
    LATENCY_MS=$(( (T1 - T0) / 1000000 ))
    echo "$SCALE,$SEQ,$BATCH_ID,$RECORD_COUNT,$LATENCY_MS,$STATUS" >> "$CSV_OUT"
    rm -f "$INVOKE_JSON"
    echo "  [$SEQ/$TOTAL] $BATCH_ID: ${LATENCY_MS}ms $STATUS"
  done
  END_ALL=$(date +%s%N)
  TOTAL_S=$(( (END_ALL - START_ALL) / 1000000000 ))

  python3 - "$CSV_OUT" "$TOTAL_S" "$SUMMARY" <<'PY'
import csv, statistics, sys
csv_path, total_s, summary_path = sys.argv[1], float(sys.argv[2]), sys.argv[3]
rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
lats = sorted(float(r["latency_ms"]) for r in rows if r["status"] == "OK")
fails = sum(1 for r in rows if r["status"] != "OK")
def pct(p):
    k = (len(lats) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(lats) - 1)
    return lats[lo] + (lats[hi] - lats[lo]) * (k - lo)
mean = statistics.mean(lats) if lats else 0
lines = [
    f"scale={csv_path.split('_')[-2]}",
    f"batches={len(rows)} ok={len(lats)} fail={fails}",
    f"latency_ms mean={mean:.1f} p50={pct(0.5):.1f} p95={pct(0.95):.1f} p99={pct(0.99):.1f} min={lats[0]:.1f} max={lats[-1]:.1f}" if lats else "no ok rows",
    f"wall_seconds={total_s:.1f} throughput_batches_s={len(lats)/total_s:.3f}" if total_s > 0 else "",
]
open(summary_path, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
PY
done

echo "results: $LOG_DIR"
