"""
pipeline/depth_adapter.py
=========================
Bridge from click_to_rotate to the canonical depth code in depth_pipeline/.

What it does
------------
Lets click_to_rotate reuse ``depth_pipeline/indoor/02_depth_anything_v2.py``
instead of carrying its own duplicate ``DepthEstimator`` wrapper.  When
the bridge fires, click_to_rotate's behaviour is identical to running
``depth_pipeline``'s research code directly.

Why importlib
-------------
``depth_pipeline`` filenames are digit-prefixed (``02_depth_anything_v2.py``)
to satisfy the 1-2-3-4 numbering convention.  Python's regular ``import``
syntax does not allow leading digits, so we have to load the module file
via ``importlib.util.spec_from_file_location``.

Search order
------------
The bridge tries to locate ``depth_pipeline/`` in this order:

    1. sibling of click_to_rotate/        (e.g. both on Desktop)
    2. parent of click_to_rotate/         (deeper nesting)
    3. ~/Desktop/depth_pipeline/
    4. ~/Documents/depth_pipeline/
    5. cwd and cwd.parent

If none of these exist, ``is_available()`` returns False and
``estimate_depth()`` returns None — callers should fall back to their
inline implementation.  The whole bridge is a pure optimisation:
nothing breaks if the user moves or deletes the depth folder.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
from functools import lru_cache
from pathlib import Path

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Locate depth_pipeline/
# --------------------------------------------------------------------------- #

def _candidate_locations() -> list[Path]:
    here = Path(__file__).resolve()
    return [
        here.parent.parent.parent / "depth_pipeline",          # ../../depth_pipeline
        here.parent.parent.parent.parent / "depth_pipeline",   # ../../../depth_pipeline
        Path.home() / "Desktop" / "depth_pipeline",
        Path.home() / "Documents" / "depth_pipeline",
        Path.cwd() / "depth_pipeline",
        Path.cwd().parent / "depth_pipeline",
    ]


@lru_cache(maxsize=1)
def find_depth_pipeline() -> Path | None:
    """Return the absolute path of depth_pipeline/, or None if not present."""
    for root in _candidate_locations():
        target = root / "indoor" / "02_depth_anything_v2.py"
        if target.exists():
            return root.resolve()
    return None


# --------------------------------------------------------------------------- #
# Load DepthEstimator via importlib
# --------------------------------------------------------------------------- #

@lru_cache(maxsize=1)
def _load_depth_module():
    root = find_depth_pipeline()
    if root is None:
        return None

    target = root / "indoor" / "02_depth_anything_v2.py"
    try:
        # depth_pipeline's modules do `from common import auto_device`,
        # which depends on depth_pipeline/ being on sys.path.  Pre-insert it.
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))

        spec = importlib.util.spec_from_file_location(
            "depth_pipeline_indoor_daev2", target
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)   # type: ignore[union-attr]
        logger.info("Bridged depth_pipeline → %s", target)
        return mod
    except Exception as e:    # noqa: BLE001
        logger.warning("Found depth_pipeline at %s but cannot load: %s",
                       target, e)
        return None


@lru_cache(maxsize=4)
def get_estimator(model_size: str = "small"):
    """Return a cached ``DepthEstimator`` instance from depth_pipeline.

    Returns ``None`` when depth_pipeline is unavailable; the caller should
    then use its inline implementation.
    """
    mod = _load_depth_module()
    if mod is None:
        return None
    try:
        return mod.DepthEstimator(model_size=model_size)
    except Exception as e:    # noqa: BLE001
        logger.warning("Bridge DepthEstimator(%s) construction failed: %s",
                       model_size, e)
        return None


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def is_available() -> bool:
    """True iff depth_pipeline is reachable AND its module loaded cleanly."""
    return _load_depth_module() is not None


def estimate_depth(image, model_size: str = "small"):
    """Run direct-resize depth via depth_pipeline; return None if unavailable.

    Parameters
    ----------
    image : (H, W, 3) uint8 RGB
    model_size : ``"small" | "base" | "large"``

    Returns
    -------
    ``np.ndarray (H, W) float32``  raw depth (NOT normalised to a fixed
    range — caller should apply its own scaling) — or ``None`` if the
    bridge is unavailable.
    """
    est = get_estimator(model_size)
    if est is None:
        return None
    try:
        return est.estimate(image)
    except Exception as e:    # noqa: BLE001
        logger.warning("Bridge estimator.estimate() raised: %s — caller should "
                       "fall back.", e)
        return None


def location() -> Path | None:
    """Where the bridge thinks depth_pipeline lives — useful for diagnostics."""
    return find_depth_pipeline()


def status() -> dict:
    """One-call diagnostic for the FastAPI ``/api/health`` endpoint."""
    loc = location()
    return {
        "depth_pipeline_found": loc is not None,
        "depth_pipeline_path": str(loc) if loc else None,
        "module_loaded": is_available(),
    }


# --------------------------------------------------------------------------- #
# Smoke test
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import json
    print(json.dumps(status(), indent=2))
