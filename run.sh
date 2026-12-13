#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

mode=${1:-all}
if [[ $# -gt 1 || ! "$mode" =~ ^(all|data|answer)$ ]]; then
    echo "Использование: bash run.sh [data|answer]" >&2
    exit 2
fi

require_file() {
    if [[ ! -s "$1" ]]; then
        echo "Не найден $1" >&2
        exit 1
    fi
}

require_file data/val.csv
require_file data/test.csv
if [[ $mode == answer ]]; then
    require_file runs/services_val.csv
    require_file runs/services_test.csv
else
    require_file data/train.csv
fi

mkdir -p runs/executed
export OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export JUPYTER_PREFER_ENV_PATH=1

extra=()
notebook() {
    local path="solution/$1.ipynb"
    local output="${1}${2:-}.ipynb"
    echo "▶ $path"
    uv run --locked "${extra[@]}" python -m jupyter nbconvert \
        --to notebook --execute --ExecutePreprocessor.kernel_name=python3 \
        --ExecutePreprocessor.timeout=-1 \
        --output-dir=runs/executed --output="$output" "$path"
}

if [[ $mode != answer ]]; then
    notebook 00_prepare_data
    if [[ $mode == data ]]; then
        exit 0
    fi

    extra=(--extra encoders)
    notebook 01_rubert
    notebook 02_candidates
    notebook 03_boundaries
    FIT=train notebook 04_modernbert _train
    FIT=train_val notebook 04_modernbert _train_val
    notebook 05_review

    extra=(--extra qwen)
    notebook 06_qwen
    extra=(--extra qlora)
    notebook 07_qlora
    notebook 08_services
fi

notebook 09_answer
require_file runs/answer.csv
echo "Готово — runs/answer.csv"
