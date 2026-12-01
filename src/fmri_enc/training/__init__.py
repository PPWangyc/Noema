"""Optimizer/scheduler, metrics, and the encoding training loop.

Kept import-free at the package level so importing one submodule (e.g.
:mod:`fmri_enc.training.metrics`, numpy-only) does not pull in the
heavy training stack (torch / accelerate) used by :mod:`.trainer`.
"""
