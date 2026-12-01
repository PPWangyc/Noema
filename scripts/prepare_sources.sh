#!/usr/bin/env bash
# Stage upstream inputs under data/ in the release checkout. Run on a transfer host.
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")/.."

usage() { echo "Usage: bash scripts/prepare_sources.sh {models|vif|laion|nsd}"; }
if [[ $# != 1 ]]; then usage >&2; exit 2; fi
case "$1" in
    -h|--help) usage; exit 0 ;;
    models)
        python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download("facebook/dinov3-vits16-pretrain-lvd1689m",
                  revision="114c1379950215c8b35dfcd4e90a5c251dde0d32",
                  allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors"])
snapshot_download("sentence-transformers/all-mpnet-base-v2",
                  revision="e8c3b32edf5434bc2275fc9bab85f82640a19130",
                  local_dir="data/huggingface/all-mpnet-base-v2-tokenizer",
                  allow_patterns=["config.json", "tokenizer*.json", "vocab.txt",
                                  "special_tokens_map.json", "model.safetensors"])
PY
        ;;
    vif|laion)
        mkdir -p data
        laion-fmri config --data-dir "$PWD/data"
        laion-fmri download-captions
        for subject in sub-01 sub-03 sub-05 sub-06 sub-07; do
            laion-fmri download --subject "$subject" --extension nii.gz tsv --n-jobs 8
            laion-fmri download --subject "$subject" --desc NoiseceilingAllrep --extension nii.gz
        done
        echo "After your LAION-fMRI stimulus access is approved, run laion-fmri download-stimuli."
        ;;
    nsd)
        # Cache enumeration uses all eight trial tables; only four participants
        # supply brain arrays/ROI volumes to the actual model.
        base=data/nsd/source
        store=https://natural-scenes-dataset.s3.amazonaws.com/nsddata
        mkdir -p "$base/coco"
        python - <<'PY'
from huggingface_hub import snapshot_download

subjects = ("subj01", "subj02", "subj05", "subj07")
snapshot_download("pscotti/mindeyev2", repo_type="dataset",
                  revision="26421f100e4c6012a35ecadb272a0ec1d999202d",
                  local_dir="data/nsd/source/mindeyev2",
                  allow_patterns=["wds/*/train/*.tar", "wds/*/new_test/0.tar",
                                  "brain_region_masks.hdf5", "coco_images_224_float16.hdf5",
                                  *(f"betas_all_{s}_fp32_renorm.hdf5" for s in subjects)])
PY
        scratch=$(mktemp -d "$base/.download.XXXXXXXX")
        trap 'rm -rf -- "$scratch"' EXIT
        # Complete each file before making the destination visible. A failed
        # download can be retried, and a concurrent download cannot clobber it.
        fetch() (
            local url=$1 dest=$2
            [[ -s "$dest" ]] && return 0
            mkdir -p -- "$(dirname -- "$dest")"
            local download
            download=$(mktemp -- "${dest}.download.XXXXXXXX")
            trap 'rm -f -- "$download"' EXIT
            curl -fsSL --retry 3 --output "$download" "$url"
            install_once "$download" "$dest"
        )
        install_once() { ln -- "$1" "$2" || [[ -s "$2" ]]; rm -f -- "$1"; }
        fetch "https://raw.githubusercontent.com/weihaox/BrainHub/4838666f1a04d0521c2184fa50b5b77e7e7ac5ee/data/caption/fmri_cococap.json" \
            data/references/fmri_cococap.json
        echo '5c08d57f054a42cbe5a6dfe758a6d4b16626d235db5a2472c8d29c8fdcd165d9  data/references/fmri_cococap.json' | sha256sum --check -
        for subject in subj01 subj02 subj05 subj07; do
            roi_dir=ppdata/$subject/func1pt8mm/roi
            ctab_dir=freesurfer/$subject/label
            for atlas in nsdgeneral prf-visualrois floc-faces floc-places floc-bodies floc-words Kastner2015; do
                fetch "$store/$roi_dir/$atlas.nii.gz" "$base/nsddata/$roi_dir/$atlas.nii.gz"
                if [[ "$atlas" != nsdgeneral ]]; then
                    fetch "$store/$ctab_dir/$atlas.mgz.ctab" "$base/nsddata/$ctab_dir/$atlas.mgz.ctab"
                fi
            done
        done
        fetch "$store/experiments/nsd/nsd_stim_info_merged.csv" "$base/coco/nsd_stim_info_merged.csv"
        if [[ ! -s "$base/coco/captions_train2017.json" || ! -s "$base/coco/captions_val2017.json" ]]; then
            curl -fsSL --retry 3 --output "$scratch/annotations.zip" \
                https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip
            for split in train2017 val2017; do
                name=captions_$split.json
                if [[ ! -s "$base/coco/$name" ]]; then
                    unzip -p "$scratch/annotations.zip" "annotations/$name" > "$scratch/$name"
                    install_once "$scratch/$name" "$base/coco/$name"
                fi
            done
        fi
        (cd "$base/coco" && sha256sum --check -) <<'SUMS'
4b62086319480e0739ef390d04084515defb9c213ff13605a036061e33314317  captions_train2017.json
afe3b30e403dd7f228e2373023abbd60042a6e10ec6874d3652df034d289ebb9  captions_val2017.json
e46fca15901196541b8921aa8c03ee9d662e7da085d852e13ebb01f89c7623c6  nsd_stim_info_merged.csv
SUMS
        ;;
    *) usage >&2; exit 2 ;;
esac
