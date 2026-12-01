"""Verify a local paper checkpoint or install a verified copy in this checkout."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MODEL_REPO = "PPWangyc/Noema"
MODEL_REVISION = "bb8dced0d33ce7f4c2a1163a72b97dcf143680e7"


def verify(path, record):
    if path.stat().st_size != record["source_bytes"]:
        raise ValueError(f"{path}: unexpected file size")
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != record["source_sha256"]:
        raise ValueError(f"{path}: SHA-256 differs from the paper checkpoint")
    return digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=["laion", "vif", "nsd"], help="vif is an alias for laion.")
    p.add_argument("--tables23", action="store_true",
                   help="Use the full Noema replicate shared by Tables 2 and 3.")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--download", action="store_true", help="Download the released weights from Hugging Face.")
    source.add_argument("--from-file", type=Path, help="Install an existing local copy.")
    args = p.parse_args()
    records = json.loads((ROOT / "checkpoints.json").read_text())
    record = records["nsd" if args.dataset == "nsd" else "laion-fmri"]
    if args.tables23:
        record = record["tables23"]
    dest = ROOT / record["path"]
    try:
        if not dest.exists() and (args.download or args.from_file):
            dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                if args.download:
                    from huggingface_hub import hf_hub_download

                    candidate = Path(hf_hub_download(
                        MODEL_REPO, record["path"], revision=MODEL_REVISION, local_dir=tmp,
                    ))
                else:
                    candidate = Path(tmp) / "weights.pt"
                    shutil.copyfile(args.from_file, candidate)
                digest = verify(candidate, record)
                try:
                    os.link(candidate, dest)
                except FileExistsError:
                    digest = verify(dest, record)
        else:
            if args.from_file:
                verify(args.from_file, record)
            if not dest.is_file():
                variant = " --tables23" if args.tables23 else ""
                p.exit(1, f"To install the checkpoint, run: python scripts/checkpoint.py {args.dataset}{variant} --download\n")
            digest = verify(dest, record)
        print(digest, record["path"])
    except (OSError, ValueError) as exc:
        p.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
