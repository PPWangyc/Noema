#!/usr/bin/env bash
# Run from the installed experiment environment with the LAION-fMRI data prepared.
set -euo pipefail
umask 077
usage() { echo "Usage: bash scripts/reproduce_ood_figure.sh [new-output-directory]"; }
if [[ ${1:-} == -h || ${1:-} == --help ]]; then usage; exit 0; fi
if (( $# > 1 )); then usage >&2; exit 2; fi
cd -- "$(dirname -- "$0")/.."
out=${1:-outputs/ood-figure}
mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out" || { echo "Choose a new output directory for this run." >&2; exit 1; }
python scripts/checkpoint.py laion --download
python scripts/prepare_data.py laion check
for subject in sub-01 sub-03 sub-05 sub-06 sub-07; do
    python scripts/analyses/ood_panel.py forward --subject "$subject" \
        --output "$out/predictions/$subject.npz"
done
python scripts/analyses/ood_panel.py score --predictions "$out/predictions" \
    --output "$out/scores.json" --plot "$out/conditional.pdf"
python scripts/analyses/ood_panel.py compare "$out/scores.json"
