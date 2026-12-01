"""Train the joint model on one GPU from a paper configuration."""

import argparse
import os
from pathlib import Path

from fmri_enc.config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path,
                        help="Training config, e.g. configs/laion.yaml or configs/nsd.yaml")
    parser.add_argument("--output-dir", type=Path,
                        help="Fresh run directory (defaults to output.dir in the config)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("The paper recipe runs in a single process on one GPU.")
    if cfg.training.get("average_repeats", False) or cfg.data.val_frac != 0:
        parser.error("The release recipes train on individual trials and use the full TRAIN split.")
    from fmri_enc.training.fourm_trainer import train_and_evaluate_multi

    output = args.output_dir or Path(cfg.output.dir)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    cfg.output.dir = str(output)
    train_and_evaluate_multi(cfg)


if __name__ == "__main__":
    main()
