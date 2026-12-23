#!/usr/bin/env bash
# Replay the physical interventions from an existing v1.1.0 + R8 run.
set -euo pipefail
umask 077
ROOT=$(cd "$(dirname "$0")" && pwd -P)
: "${ENCODER_PYTHON:?Provide the absolute path of the v1.1.0 encoder interpreter}"
: "${BASE_RUN:?Provide the verified v1.1.0 working directory}"
: "${ASSETS:?Provide the assets directory}"
: "${WORK_R8:?Provide the replay.py work directory}"
: "${PAIRS:?Provide the run_extra.py directory}"
: "${BOUNDS:?Provide the run_bound.py directory}"
: "${FRESH:?Provide an unused output directory}"
: "${GPUS:?Set GPUS to a CUDA device number or a comma-separated list}"
export PAIR_PYTHON="${PAIR_PYTHON:-$ENCODER_PYTHON}"
export CREMA_RUN="${CREMA_RUN:-$BASE_RUN}"
export TRAINED_PATCH_ROOT="${TRAINED_PATCH_ROOT:-$BASE_RUN/controls/patches/neural}"
export ENCODER_PYTHON OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for v in ENCODER_PYTHON PAIR_PYTHON BASE_RUN CREMA_RUN ASSETS WORK_R8 PAIRS BOUNDS FRESH TRAINED_PATCH_ROOT;do
    [[ "${!v}" == /* ]] || { echo "Use an absolute path for $v." >&2;exit 2; }
done
test -x "$ENCODER_PYTHON"
test -x "$PAIR_PYTHON"
test -d "$BASE_RUN/controls/code"
test -d "$ASSETS"
test -d "$CREMA_RUN/base"
test -d "$TRAINED_PATCH_ROOT"
test -d "$WORK_R8/runs/matrix"
test -f "$PAIRS/joined/conflict_counts.csv"
test -f "$BOUNDS/bound_pairs.csv"
[[ "$GPUS" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo 'Expected decimal CUDA device indices.' >&2;exit 2; }
IFS=, read -r -a devices <<< "$GPUS"
[[ $(printf '%s\n' "${devices[@]}" | sort -u | wc -l) -eq ${#devices[@]} ]] || exit 2
test ! -e "$FRESH" && test ! -L "$FRESH" || { echo 'Output exists. Choose a new FRESH.' >&2; exit 2; }
export RUN_BASE="$(realpath -e "$BASE_RUN")"
export CREMA_RUN="$(realpath -e "$CREMA_RUN")"
export ASSET_BASE="$(realpath -e "$ASSETS")"
export TRAINED_PATCH_ROOT="$(realpath -e "$TRAINED_PATCH_ROOT")"
mkdir "$FRESH"
export EXPT="$(realpath -e "$FRESH")/new"
mkdir "$EXPT" "$EXPT/code" "$EXPT/logs"
cp "$ROOT"/addon/code/*.py "$ROOT"/addon/paired_units.py "$EXPT/code/"
cp "$ROOT/addon/setup.sh" "$EXPT/"
cp -R "$ROOT/transfer/study" "$EXPT/"
cp "$ROOT/run_one.sh" "$EXPT/study/"
cd "$FRESH"
"$PAIR_PYTHON" -B "$ROOT/pairs/verify_pairs.py" --work "$WORK_R8" \
    --base "$BASE_RUN" --joined "$PAIRS/joined" --bound "$BOUNDS" --output "$FRESH/pairs"
worker() {
    local pos=$1 gpu=$2 run=0 phase key
    local keys=()
    for phase in grid slots other;do
        keys=(sims2 mosei meld)
        if [[ "$phase" != other ]];then keys+=(crema sims2_group5 sims2_new5 meld_group5);fi
        for key in "${keys[@]}";do
            if ((run % ${#devices[@]} == pos));then
                printf 'device %s | %s | %s\n' "$gpu" "$phase" "$key"
                bash "$EXPT/study/run_one.sh" "$gpu" primary "$key" "$phase" "$WORK_R8" || return $?
            fi
            run=$((run+1))
        done
    done
}
pids=()
for pos in "${!devices[@]}";do
    worker "$pos" "${devices[pos]}" &
    pids+=($!)
done
bad=0
for p in "${pids[@]}";do wait "$p" || bad=1;done
if ((bad));then echo 'Inspect the new/logs directory.' >&2;exit 3;fi
raw="$EXPT/results/primary"
"$ENCODER_PYTHON" -B "$EXPT/study/report10.py" "$raw" "$FRESH/first"
"$ENCODER_PYTHON" -B "$EXPT/study/extension10.py" "$raw" "$FRESH/first" "$FRESH/extra0"
mkdir "$FRESH/six"
for key in sims2 mosei meld;do cp "$raw/other/$key/0/six.csv" "$FRESH/six/$key.csv";done
"$ENCODER_PYTHON" -B "$ROOT/compare.py" "$FRESH"
