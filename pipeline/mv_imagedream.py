"""
pipeline/mv_imagedream.py
=========================
Multi-view image generation for the two-stage 3DGS pipeline.

Replaces the older Zero123-plus path (``render_views.py``) with
ImageDream / MVDream — diffusion models that generate **all 4 views
jointly with cross-view attention**, eliminating the Janus problem
that plagues per-view-independent generators.

Fallback chain (best → worst):

    ImageDream  (recommended; image+text conditioning, 4 views joint)
       │  unavailable?
       ↓
    MVDream     (text-only conditioning; 4 views joint)
       │  unavailable?
       ↓
    Zero123++   (per-view; existing render_views.py path)

The function returns a list of (rgba, azimuth_deg, elevation_deg, intrinsics)
tuples — uniform: ``len() == 4``, azimuths at [0, 90, 180, 270] (front,
right, back, left).  All views are 256×256 unless overridden.

Camera convention (OpenGL):  +Z toward camera, +Y up, +X right.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from .common import CACHE_DIR, auto_device

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Output container
# --------------------------------------------------------------------------- #

@dataclass
class MultiView:
    """One generated view with the metadata the optimiser needs."""
    rgba: np.ndarray              # (H, W, 4) uint8
    azimuth_deg: float            # 0 = front, 90 = right, 180 = back, 270 = left
    elevation_deg: float          # 0 = horizontal, +up
    fov_deg: float = 49.1         # ImageDream/MVDream camera FOV
    distance: float = 2.5         # camera distance in object-radius units


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def generate_multiviews(
    rgba: np.ndarray,
    num_views: int = 4,
    elevation_deg: float = 5.0,
    image_size: int = 256,
    text_prompt: str = "high quality, detailed, single object",
    seed: int = 0,
) -> list[MultiView]:
    """Generate ``num_views`` consistent novel views around the object.

    Parameters
    ----------
    rgba : (H, W, 4) uint8 — the isolated object on white/transparent bg
    num_views : int — currently 4 is the only fully-supported count
        (matches ImageDream's native output)
    elevation_deg : float — camera elevation relative to horizontal
    image_size : int — output side length per view
    text_prompt : str — coarse class hint, helps disambiguate symmetric inputs
    seed : int — RNG seed for reproducibility

    Returns
    -------
    list[MultiView] of length ``num_views``.
    """
    pipe = _get_imagedream_pipe()
    if pipe is not None:
        try:
            return _imagedream_generate(pipe, rgba, num_views, elevation_deg,
                                         image_size, text_prompt, seed)
        except Exception as e:    # noqa: BLE001
            logger.warning("ImageDream failed (%s) — trying MVDream.", e)

    pipe = _get_mvdream_pipe()
    if pipe is not None:
        try:
            return _mvdream_generate(pipe, rgba, num_views, elevation_deg,
                                      image_size, text_prompt, seed)
        except Exception as e:    # noqa: BLE001
            logger.warning("MVDream failed (%s) — trying Zero123++.", e)

    # Final fallback — Zero123++ (per-view, weaker)
    return _zero123_fallback(rgba, num_views, elevation_deg, image_size)


# --------------------------------------------------------------------------- #
# ImageDream
# --------------------------------------------------------------------------- #

@lru_cache(maxsize=1)
def _get_imagedream_pipe():
    try:
        import torch
        from diffusers import DiffusionPipeline
    except ImportError:
        return None

    device = auto_device()
    dtype = torch.float16 if device == "cuda" else torch.float32

    candidates = [
        # ByteDance's official MVDream/ImageDream weights mirrored on HF
        ("ashawkey/imagedream-ipmv-diffusers", None),
        ("ashawkey/mvdream-sd2.1-diffusers", "imagedream"),
    ]
    for repo, custom in candidates:
        try:
            kwargs = dict(
                torch_dtype=dtype,
                cache_dir=str(CACHE_DIR / "hf"),
                trust_remote_code=True,
                low_cpu_mem_usage=False,    # Mac MPS + Py 3.13 meta-tensor fix
            )
            if custom:
                kwargs["custom_pipeline"] = custom
            pipe = DiffusionPipeline.from_pretrained(repo, **kwargs)
            pipe.to(device)
            if device == "mps":
                pipe.enable_attention_slicing("max")
            logger.info("Loaded ImageDream: %s", repo)
            return pipe
        except Exception as e:    # noqa: BLE001
            logger.info("  ImageDream repo %s unavailable (%s)", repo, e)
    return None


def _imagedream_generate(
    pipe, rgba: np.ndarray, num_views: int, elevation_deg: float,
    image_size: int, text_prompt: str, seed: int,
) -> list[MultiView]:
    import torch
    pil = Image.fromarray(rgba, "RGBA").convert("RGB").resize((image_size, image_size))
    generator = torch.Generator(device="cpu").manual_seed(seed)

    out = pipe(
        prompt=text_prompt,
        image=pil,
        num_inference_steps=30,
        guidance_scale=5.0,
        elevation=elevation_deg,
        num_frames=num_views,
        generator=generator,
    )
    images = out.images if hasattr(out, "images") else out

    azimuths = np.linspace(0, 360, num_views, endpoint=False)
    return [
        MultiView(
            rgba=_to_rgba(images[i], image_size),
            azimuth_deg=float(azimuths[i]),
            elevation_deg=elevation_deg,
        )
        for i in range(num_views)
    ]


# --------------------------------------------------------------------------- #
# MVDream
# --------------------------------------------------------------------------- #

@lru_cache(maxsize=1)
def _get_mvdream_pipe():
    try:
        import torch
        from diffusers import DiffusionPipeline
    except ImportError:
        return None

    device = auto_device()
    dtype = torch.float16 if device == "cuda" else torch.float32

    try:
        pipe = DiffusionPipeline.from_pretrained(
            "ashawkey/mvdream-sd2.1-diffusers",
            torch_dtype=dtype,
            cache_dir=str(CACHE_DIR / "hf"),
            trust_remote_code=True,
            low_cpu_mem_usage=False,    # Mac MPS + Py 3.13 meta-tensor fix
        )
        pipe.to(device)
        if device == "mps":
            pipe.enable_attention_slicing("max")
        logger.info("Loaded MVDream (text-only).")
        return pipe
    except Exception as e:    # noqa: BLE001
        logger.info("MVDream unavailable: %s", e)
        return None


def _mvdream_generate(
    pipe, rgba: np.ndarray, num_views: int, elevation_deg: float,
    image_size: int, text_prompt: str, seed: int,
) -> list[MultiView]:
    import torch
    generator = torch.Generator(device="cpu").manual_seed(seed)
    out = pipe(
        prompt=text_prompt,
        num_inference_steps=30,
        guidance_scale=7.5,
        elevation=elevation_deg,
        num_frames=num_views,
        generator=generator,
    )
    images = out.images if hasattr(out, "images") else out
    azimuths = np.linspace(0, 360, num_views, endpoint=False)
    return [
        MultiView(rgba=_to_rgba(images[i], image_size),
                  azimuth_deg=float(azimuths[i]),
                  elevation_deg=elevation_deg)
        for i in range(num_views)
    ]


# --------------------------------------------------------------------------- #
# Zero123++ — per-view fallback
# --------------------------------------------------------------------------- #

def _zero123_fallback(
    rgba: np.ndarray, num_views: int, elevation_deg: float, image_size: int,
) -> list[MultiView]:
    """Last-resort path through the existing per-view Zero123++ generator."""
    try:
        from .render_views import generate_back_views
    except ImportError:
        logger.warning("Zero123 fallback also unavailable — returning input view only.")
        return [MultiView(rgba=_to_rgba_arr(rgba, image_size), azimuth_deg=0.0,
                          elevation_deg=elevation_deg)]

    views = [MultiView(rgba=_to_rgba_arr(rgba, image_size), azimuth_deg=0.0,
                       elevation_deg=elevation_deg)]
    for arr, az_deg in generate_back_views(rgba, num_views=num_views - 1):
        views.append(MultiView(
            rgba=_to_rgba_arr(arr, image_size),
            azimuth_deg=float(az_deg),
            elevation_deg=elevation_deg,
        ))
    return views[:num_views]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _to_rgba(img, image_size: int) -> np.ndarray:
    """Convert a PIL/array view to a uniform (S, S, 4) uint8."""
    if isinstance(img, np.ndarray):
        return _to_rgba_arr(img, image_size)
    if hasattr(img, "convert"):
        pil = img.convert("RGBA").resize((image_size, image_size))
        return np.array(pil)
    raise TypeError(f"Cannot convert {type(img)} to rgba array")


def _to_rgba_arr(arr: np.ndarray, image_size: int) -> np.ndarray:
    if arr.shape[-1] == 3:
        rgba = np.empty((*arr.shape[:2], 4), dtype=np.uint8)
        rgba[..., :3] = arr.astype(np.uint8)
        rgba[..., 3] = 255
    else:
        rgba = arr.astype(np.uint8)
    pil = Image.fromarray(rgba, "RGBA").resize((image_size, image_size))
    return np.array(pil)


# --------------------------------------------------------------------------- #
# Smoke test
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import sys
    rgba = np.array(Image.open(sys.argv[1]).convert("RGBA"))
    views = generate_multiviews(rgba, num_views=4)
    for v in views:
        print(f"  az={v.azimuth_deg:5.1f}°  el={v.elevation_deg:4.1f}°  "
              f"shape={v.rgba.shape}")
    if views:
        Image.fromarray(np.concatenate([v.rgba for v in views], axis=1)).save(
            "_mv_smoke.png")
        print("Saved _mv_smoke.png")
