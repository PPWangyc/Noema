"""Config loading and project paths.

Run configuration lives in YAML files under ``configs/`` and is loaded
into an :class:`easydict.EasyDict` so it can be read attribute-style
(``cfg.training.lr``). Static dataset structure (the ROI groups) lives
in :mod:`fmri_enc.rois`, not here.
"""

from pathlib import Path

import easydict
import yaml

# Repo root: this file is src/fmri_enc/config.py -> parents[2].
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path):
    """Load a YAML config file into an :class:`easydict.EasyDict`."""
    with open(path, "r") as f:
        return easydict.EasyDict(yaml.safe_load(f))
