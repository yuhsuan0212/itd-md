"""Standalone polytope pipeline.

This package contains the extraction, training, evaluation metrics, and
plotting utilities for the polytope risk model.  It depends only on the
shared ``utils`` package (``utils.pooling``, ``utils.distributed``,
``utils.logging``, ``utils.torch_helpers``, ``utils.llada``).

Key properties:
- Polytope geometry / optimization defaults (32 facets, 4096-d encoder,
  long training schedule, TD + TI enabled).
- ``data.split_strategy = flat_pair`` (split the flattened (sample, rho)
  examples after extraction/corruption).
- Fixed ``mask_aware_mean`` feature pooling via ``utils.pooling``.
"""

__all__ = [
    "backbone",
    "data",
    "io_utils",
    "losses",
    "metrics",
    "model",
    "plots",
    "runtime",
]
