#!/bin/bash
set -euo pipefail
source setup.sh
tag=$1;gpu=$2;job=$3;key=$4;shift 4
export CUDA_VISIBLE_DEVICES="$gpu" R8_TAG="$tag"
test -f "code/$job.py"; test ! -f "logs/$tag.exit"
function finish() { ret=$?;echo "$ret" >"$W/logs/$tag.exit"; }
trap finish EXIT
exe="$P"
if [[ $job == q8* ]];then exe="${QPYTHON:-$C/qpython}";fi
date -u
sha256sum code/*.py >"receipts/$tag.sha256"
echo "$job" "$key" "$@"
prepare "$key"
"$exe" -u -B "$W/code/$job.py" "$key" "$@"
date -u
