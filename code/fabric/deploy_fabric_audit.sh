#!/usr/bin/env bash
set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export DOCKER_HOST=unix:///var/run/docker.sock
export PATH=$HOME/fabric-samples/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
cd $HOME/fabric-samples/test-network
./network.sh deployCC \
  -c mychannel \
  -ccn evidenceaudit_test \
  -ccp "$SCRIPT_DIR/chaincode/evidenceaudit_msmarco" \
  -ccl go \
  -ccv 1.0 \
  -ccs 1 \
  -ccep "AND('Org1MSP.peer','Org2MSP.peer')"
