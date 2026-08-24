"""Standalone polytope pipeline.

This package contains extraction, training, evaluation, and plotting utilities
for polytope risk heads.

Configurations select time-dependent or time-independent heads, optional
feature projection, and token-state or pooled-feature caches. Feature pooling
uses the shared mask-aware mean implementation.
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
