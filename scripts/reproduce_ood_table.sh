#!/usr/bin/env bash
# Run the selected Noema checkpoint on both blocks of the supplementary OOD table.
set -euo pipefail
umask 077
usage() { echo "Usage: bash scripts/reproduce_ood_table.sh [new-output-directory]"; }
if [[ ${1:-} == -h || ${1:-} == --help ]]; then usage; exit 0; fi
if (( $# > 1 )); then usage >&2; exit 2; fi
cd -- "$(dirname -- "$0")/.."
out=${1:-outputs/ood-table}
if [[ -e "$out" ]]; then echo "Choose a new output directory. $out already exists." >&2; exit 1; fi
python scripts/checkpoint.py laion --download
python scripts/prepare_data.py laion check
mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out"
for split in ood test_4rep; do
    python src/test_fourm.py --config configs/laion.yaml --ckpt checkpoints/laion/ema_model.pt \
        --evaluation-split "$split" --output_dir "$out/$split" --require_five_tasks --paper-artifacts
done
python scripts/ood_table.py score --evaluation "$out" --output "$out/scores.json"
