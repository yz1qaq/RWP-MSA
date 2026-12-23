#!/usr/bin/env bash
# Start from a completed "reproduce.py full" workspace. Keep all new outputs private.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
addon="$here/addon"
if [[ $# == 1 && $1 == --plan ]]; then
    python3 -B "$addon/replay.py" --plan
    printf '%s\n' 'Then run assignment and bound checks, compare 121 aggregates,' \
        'and run 17 transfer, placement and baseline jobs, comparing 23 CSVs.'
    exit 0
fi
[[ $# == 0 ]] || { echo 'Usage: bash followup/replay_all.sh [--plan]' >&2; exit 2; }
: "${ENCODER_PYTHON:?Absolute path to the encoder interpreter}"
: "${DECODER_PYTHON:?Absolute path to the decoder interpreter}"
: "${ASSETS:?Use the same asset tree as the base run}"
: "${BASE_RUN:?Directory from a completed full base run}"
: "${OUT:?New directory outside the repository, asset and base trees}"
export PAIR_PYTHON="${PAIR_PYTHON:-$ENCODER_PYTHON}"
export GPUS="${GPUS:-0}"
export CREMA_RUN="${CREMA_RUN:-$BASE_RUN}"
export TRAINED_PATCH_ROOT="${TRAINED_PATCH_ROOT:-$BASE_RUN/controls/patches/neural}"
export ENCODER_PYTHON DECODER_PYTHON ASSETS BASE_RUN
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset PYTHONOPTIMIZE PYTHONPATH
# Path.absolute is deliberate for executables. Resolving venv symlinks loses that venv.
python3 -B - "$here" "$OUT" "$GPUS" <<'PY'
import os
import re
import sys
from pathlib import Path

def fail(message):
    raise SystemExit(message)

repo, dest, ids = Path(sys.argv[1]).parent, Path(sys.argv[2]), sys.argv[3].split(',')
if any(not re.fullmatch(r'0|[1-9][0-9]*', x) for x in ids) or len(ids) != len(set(ids)):
    fail("GPUS must contain distinct device numbers such as 0 or 0,1")
for name in ("ENCODER_PYTHON", "DECODER_PYTHON", "PAIR_PYTHON"):
    p = Path(os.environ[name])
    if not p.is_absolute() or not p.is_file() or not os.access(p, os.X_OK):
        fail("Expected an absolute executable path for " + name)
if not dest.is_absolute() or dest.is_symlink() or dest.exists() or not dest.parent.is_dir():
    fail("OUT must be new and absolute with an existing parent")
inputs = [repo]
for name in ("ASSETS", "BASE_RUN", "CREMA_RUN", "TRAINED_PATCH_ROOT"):
    p = Path(os.environ[name])
    if not p.is_absolute() or not p.is_dir():
        fail("Expected an absolute directory for " + name)
    inputs.append(p.resolve())
if any(dest.resolve().is_relative_to(p) for p in inputs):
    fail("OUT must be outside the checkout and input trees")
for corpus in ("sims2", "mosei", "meld"):
    for method in ("lora", "late", "mag"):
        for seed in ("17", "31", "47"):
            sub = Path(corpus) / method / seed
            for f in (Path(os.environ["BASE_RUN"]) / "controls/patches/neural" / sub / "locked.json",
                      Path(os.environ["TRAINED_PATCH_ROOT"]) / sub / "model.safetensors"):
                if not f.is_file():
                    fail(f"Missing {f}. Keep the trained controls from the full run.")
PY
"$ENCODER_PYTHON" -B "$here/verify.py" >/dev/null
"$PAIR_PYTHON" -B -c 'import numpy'
mkdir "$OUT"
OUT=$(cd "$OUT" && pwd -P)
export WORK_R8="$OUT/matrix" PAIRS="$OUT/assignments" BOUNDS="$OUT/bounds" FRESH="$OUT/transfer"
common=(--base "$BASE_RUN" --assets "$ASSETS" --crema-run "$CREMA_RUN"
        --encoder-python "$ENCODER_PYTHON" --work "$WORK_R8")
device=${GPUS%%,*}
echo "1/4  Calibration, layouts and decoder controls"
"$ENCODER_PYTHON" -B "$addon/replay.py" "${common[@]}" \
    --decoder-python "$DECODER_PYTHON" --device "$GPUS"
echo "2/4  Conflicts, pair assignment and bounds"
"$ENCODER_PYTHON" -B "$addon/run_extra.py" "${common[@]}" --output "$PAIRS" --device "$device"
"$ENCODER_PYTHON" -B "$addon/run_bound.py" "${common[@]}" --extra "$PAIRS" \
    --output "$BOUNDS" --device "$device"
echo "3/4  Compare the new calibration and intervention summaries"
"$ENCODER_PYTHON" -B "$addon/verify_reference.py" --work "$WORK_R8" \
    --joined "$PAIRS/joined" --extra "$PAIRS" --bounds "$BOUNDS" \
    --json "$OUT/matrix-comparison.json" > "$OUT/matrix-check.log"
echo "4/4  Half-response, transfer, placement and text controls"
bash "$here/run_followup.sh"
printf 'See %s and %s\n' "$OUT/matrix-comparison.json" "$FRESH/comparison.json"
