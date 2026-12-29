"""Opt-in PyTorch estimates, adapted from computing-metering@3d2a904 (graph/sitecustomize.py).

The counters describe observed training inputs. They are unsuitable for billing.
"""

from functools import lru_cache


@lru_cache(maxsize=1)
def install():
    """Attach once per interpreter before the first training forward pass."""
    from .runtime import Meter

    return Meter()
