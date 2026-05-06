"""
pipeline/common.py
==================
Shared helpers: device detection, path constants, lazy model loading.

All paths are pathlib.Path so the same code runs on macOS / Linux / Windows.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #

ROOT       = Path(__file__).resolve().parent.parent
CACHE_DIR  = ROOT / "cache"
EXAMPLES   = ROOT / "examples"
SCRATCH    = ROOT / "cache" / "scratch"

CACHE_DIR.mkdir(parents=True, exist_ok=True)
SCRATCH.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Device detection (Mac MPS aware)
# --------------------------------------------------------------------------- #

@lru_cache(maxsize=1)
def auto_device() -> str:
    """Pick the best torch device. CUDA → MPS (Apple) → CPU."""
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def is_mac_mps() -> bool:
    return auto_device() == "mps"


# --------------------------------------------------------------------------- #
# Quality presets — let the UI toggle between fast and full pipelines
# --------------------------------------------------------------------------- #

FAST_PRESET = {
    "use_zero123": False,        # skip back-side multi-view fill
    "use_harmonize": False,      # use simple alpha composite
    "depth_model_size": "small",
    "splat_max_points": 60_000,  # downsample point count for fast preview
}

FULL_PRESET = {
    # use_zero123 disabled — Zero123++ is a 2 GB download, slow on Mac MPS
    # (~5 min on M2), and v1's back-side hallucination quality is mediocre
    # compared to TripoSR (Quality=Max).  If user wants real 360° geometry
    # they should pick Max; Full now gives "Fast + finer alpha + base depth"
    # without the heavy multi-view fill.
    "use_zero123": False,
    "use_harmonize": True,
    "depth_model_size": "base",
    "splat_max_points": 250_000,
}


def preset(name: str = "fast") -> dict:
    return FULL_PRESET if name == "full" else FAST_PRESET
