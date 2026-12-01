#!/usr/bin/env bash
# Run from the installed experiment environment after preparing the dataset.
set -euo pipefail
umask 077
usage() { echo "Usage: bash scripts/reproduce_tables.sh {1|23} {nsd|laion|vif} [new-output-directory]"; }
if [[ ${1:-} == -h || ${1:-} == --help ]]; then usage; exit 0; fi
if (( $# < 2 || $# > 3 )); then usage >&2; exit 2; fi
table=$1
shift
cd -- "$(dirname -- "$0")/.."
case "$1" in
    nsd)
        dataset=nsd
        weights=checkpoints/nsd/best_model.pt
        refs=data/references/fmri_cococap.json
        ;;
    laion|vif)
        dataset=laion
        weights=checkpoints/laion/ema_model.pt
        refs=data/stimuli/task-images_desc-captions.csv
        ;;
    *) usage >&2; exit 2 ;;
esac
case "$table" in
    1)
        folder=table1
        compare=compare-table1
        checkpoint_flags=()
        ;;
    23)
        folder=tables23
        compare=compare-tables23
        checkpoint_flags=(--tables23)
        weights="checkpoints/$dataset/tables23_ema_model.pt"
        ;;
    *) usage >&2; exit 2 ;;
esac
out=${2:-outputs/$folder/$dataset}
if [[ -e "$out" ]]; then
    echo "Choose a new output directory. $out already exists." >&2
    exit 1
fi
if [[ ! -s "$refs" ]]; then
    echo "Missing $refs. Follow the caption reference step in docs/evaluation.md." >&2
    exit 1
fi
python scripts/checkpoint.py "$dataset" "${checkpoint_flags[@]}" --download
python scripts/prepare_data.py "$dataset" check
mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out"
python src/test_fourm.py --config "configs/$dataset.yaml" --ckpt "$weights" \
    --output_dir "$out" --require_five_tasks --paper-artifacts
python scripts/paper_scores.py score --dataset "$dataset" --evaluation "$out" \
    --references "$refs" --output "$out/scores.json"
python scripts/paper_scores.py "$compare" "$out/scores.json"
