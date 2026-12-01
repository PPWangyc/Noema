"""Noema training and evaluation internals.

The native model and optimizer are shared by the LAION-fMRI and NSD
pipelines. Use the repository's fourm.py and test_fourm.py entry points
to train and evaluate from the paper configurations.
"""

from fmri_enc.config import load_config

__all__ = ["load_config"]
