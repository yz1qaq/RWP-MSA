#!/bin/bash
set -euo pipefail
umask 077
# EXPT is a fresh directory with setup.sh and code/ from the R8 extension plus code/paired_units.py.
cd "$EXPT"
# Per-directory paths must be canonical for the base study_host() invariant.
export CUDA_VISIBLE_DEVICES="$1" C="$(dirname "$RUN_BASE")"
: "$RUN_BASE" "$CREMA_RUN" "$ASSET_BASE"
export P="$ENCODER_PYTHON"
tag=$2
key=$3
phase=$4
previous=$5
out="$EXPT/results/$tag/$phase/$key"
test ! -e "$out"
log="$EXPT/logs/$tag-$phase-$key"
test ! -e "$log.log"
trap 'rc=$?; echo "$rc" >"$log.exit"' EXIT
exec >"$log.log" 2>&1
date -u
source setup.sh
prepare "$key"
sha256sum "$EXPT"/study/*.py "$EXPT"/study/*.sh "$EXPT"/code/*.py >"$log.files"
"$P" -B -u "$EXPT/study/followup.py" "$key" "$previous" "$out" "$phase"
date -u
