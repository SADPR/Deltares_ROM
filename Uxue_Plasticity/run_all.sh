#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./env.sh
run_dir="results/kratos_j2"
if [[ "${1-}" == "--output" ]]; then
    run_dir="${2:?Specify an output directory}"
    shift 2
fi
if [[ -e "$run_dir" || -e "${run_dir}.log" ]]; then
    printf 'The run directory or log already exists at %s. Use --output to select a new path.\n' "$run_dir" >&2
    exit 1
fi
mkdir -p -- "$(dirname -- "$run_dir")"
ulimit -c 0
python3 -B -u run_prom_kratos.py --output "$run_dir" "$@" 2>&1 | tee "${run_dir}.log"
python3 -B plot_kratos.py "$run_dir"
