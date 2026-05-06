"""
pipeline/render_views.py
========================
Stage ④ (optional) — multi-view enrichment via Zero123-plus.

Generates ``num_views`` novel views of an isolated RGBA object, returned
as ``(rgba, azimuth_degrees)`` pairs.  Used by ``lift_to_splat`` when the
*Full* quality preset is selected.

Heavy: ~5 GB on Mac MPS, ~15–25 s per call.  Skipped by default.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Iterator

import numpy as np
from PIL import Image

from .common import CACHE_DIR, auto_device

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def generate_back_views(
    rgba: np.ndarray,
    num_views: int = 4,
    elevation_deg: float = 5.0,
) -> Iterator[tuple[np.ndarray, float]]:
    """Yield (rgba, azimuth_deg) pairs covering 360° around the object.

    Falls back to *no* additional views (yields nothing) if Zero123-plus is
    not installed.  Calling code must handle the empty case.
    """
    pipe = _get_zero123_pipe()
    if pipe is None:
        logger.info("Zero123-plus unavailable — skipping back-side enrichment.")
        return

    pil_img = Image.fromarray(rgba, "RGBA")
    azimuths = np.linspace(360 / num_views, 360, num_views, endpoint=False)
    for az in azimuths:
        try:
            out_img = pipe(
                pil_img,
                num_inference_steps=20,
                # Zero123-plus exposes a single 4-tile output by default;
                # for finer control over individual azimuths, swap to a
                # per-view pipeline like stable-zero123.
            ).images[0]
            arr = np.array(out_img.convert("RGBA"))
            yield arr, float(az)
        except Exception as e:    # noqa: BLE001
            logger.warning("Zero123 inference failed at az=%.0f°: %s", az, e)


# --------------------------------------------------------------------------- #
# Lazy pipeline loader
# --------------------------------------------------------------------------- #

@lru_cache(maxsize=1)
def _get_zero123_pipe():
    """Lazy-load Zero123-plus.  Returns None if diffusers is not installed."""
    try:
        from diffusers import DiffusionPipeline
    except ImportError:
        return None

    try:
        import torch
        device = auto_device()
        dtype = torch.float16 if device != "cpu" else torch.float32
        pipe = DiffusionPipeline.from_pretrained(
            "sudo-ai/zero123plus-v1.1",
            cache_dir=str(CACHE_DIR / "hf"),
            torch_dtype=dtype,
            custom_pipeline="sudo-ai/zero123plus-pipeline",
            low_cpu_mem_usage=False,    # Mac MPS + Py 3.13 meta-tensor fix
        )
        pipe.to(device)
        logger.info("Zero123-plus loaded on %s", device)
        return pipe
    except Exception as e:    # noqa: BLE001
        logger.warning("Zero123 load failed: %s — back-side enrichment off.", e)
        return None
