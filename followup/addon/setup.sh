set -euo pipefail
umask 077
export W=$PWD
export RUN_BASE=${RUN_BASE:-"$C/rebuild"} ASSET_BASE=${ASSET_BASE:-"$C/assets"}
export CREMA_RUN=${CREMA_RUN:-"$C/crema-clean"}
export CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER:-FASTEST_FIRST}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUBLAS_WORKSPACE_CONFIG=':4096:8'
mkdir -p code logs tables runs temp receipts
export TMPDIR="$W/temp"
prepare() {
    local root="$RUN_BASE"
    if [ "$1" = crema ];then root="$CREMA_RUN";fi
    export B="$root/base" R="$root/matched" Z="$root/withdrawal" F="$RUN_BASE/controls" R6="$RUN_BASE/decoder"
    export WSP_ROOT="$B" WSP_EN="$ASSET_BASE/bert-base-uncased" WSP_ZH="$ASSET_BASE/chinese-roberta-wwm-ext" QWEN_ROOT="$ASSET_BASE/Qwen3-8B"
    export HF_HOME="$W/temp/hf" TORCH_HOME="$W/temp/torch"
    export PYTHONPATH="$W/code:$R6/code:$F/code:$Z/code:$R/code:$B/classic/code:$B/src"
    cd "$B/classic"
}
prepare none
cd "$W"
