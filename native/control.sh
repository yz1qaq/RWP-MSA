#!/usr/bin/env bash
# Read previously generated, private follow-up states. New results go under dest.
set -euo pipefail
dest=$PWD
task=$1
shift
cd "$MATRIX"
source setup.sh
case "$task" in
    span)
        for key in "$@"; do
            prepare "$key"
            "$ENCODER_PYTHON" -u -B "$dest/code/span_test.py" "$key" "$MATRIX/runs" "$dest"
        done
        ;;
    illustration)
        prepare sims2
        "$ENCODER_PYTHON" -u -B "$dest/code/illustration.py" "$MATRIX/runs" "$dest"
        ;;
    decoder)
        prepare standard
        "$DECODER_PYTHON" -u -B "$dest/code/qprobe.py" "$dest"
        ;;
    *) echo "Unexpected replay task $task" >&2; exit 2 ;;
esac
