"""
pipeline/normal_estimation.py
=============================
Per-view surface normal estimation for use as a geometric prior in
multi-view 3DGS optimisation.

Strategy
--------
1. Try Marigold-Normals (prs-eth/marigold-normals-v0-1) via HF diffusers
   -- the strongest open-source single-image normal estimator as of 2024.
2. Fall back to a gradient-based estimate from depth (Sobel on Depth Anything V2)
   -- not as accurate but uses zero extra disk space and gives reasonable
   surface normals at object boundaries.

Returned normals are in the standard convention:
  * shape (H, W, 3), float32 in [-1, 1]
  * world-space normalised to unit length
  * +X right, +Y up, +Z toward camera (OpenGL)
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from .common import CACHE_DIR, auto_device

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def estimate_normals(
    image: np.ndarray,
    depth: np.ndarray | None = None,
) -> np.ndarray:
    """Estimate per-pixel surface normals.

    Parameters
    ----------
    image : (H, W, 3) uint8 RGB.
    depth : optional (H, W) float32 depth map; used for the fallback path.

    Returns
    -------
    (H, W, 3) float32 in [-1, 1], unit-length per pixel.
    """
    pipe = _get_marigold_pipe()
    if pipe is not None:
        try:
            return _marigold_normals(pipe, image)
        except Exception as e:    # noqa: BLE001
            logger.warning("Marigold normals failed (%s) — falling back.", e)

    # Fallback: derive normals from depth gradient
    if depth is None:
        from .lift_to_splat import _estimate_depth   # avoid hard import cycle
        depth = _estimate_depth(image, model_size="small")
    return _normals_from_depth(depth)


def estimate_normals_batch(
    images: list[np.ndarray],
    depths: list[np.ndarray] | None = None,
) -> list[np.ndarray]:
    """Sequential batch — keeps GPU memory bounded on Mac MPS."""
    if depths is None:
        depths = [None] * len(images)
    return [estimate_normals(im, d) for im, d in zip(images, depths)]


# --------------------------------------------------------------------------- #
# Marigold-Normals (preferred path)
# --------------------------------------------------------------------------- #

@lru_cache(maxsize=1)
def _get_marigold_pipe():
    try:
        import torch
        from diffusers import MarigoldNormalsPipeline
    except ImportError:
        logger.info("Marigold-Normals unavailable (no diffusers/torch).")
        return None

    device = auto_device()
    dtype = torch.float16 if device == "cuda" else torch.float32

    candidates = [
        "prs-eth/marigold-normals-v1-1",
        "prs-eth/marigold-normals-v0-1",
    ]
    for repo in candidates:
        try:
            pipe = MarigoldNormalsPipeline.from_pretrained(
                repo,
                torch_dtype=dtype,
                cache_dir=str(CACHE_DIR / "hf"),
                low_cpu_mem_usage=False,    # Mac MPS + Py 3.13 meta-tensor fix
            )
            pipe.to(device)
            if device == "mps":
                pipe.enable_attention_slicing("max")
            logger.info("Loaded Marigold-Normals: %s", repo)
            return pipe
        except Exception as e:    # noqa: BLE001
            logger.info("  marigold repo %s unavailable (%s)", repo, e)
    return None


def _marigold_normals(pipe, image: np.ndarray) -> np.ndarray:
    pil = Image.fromarray(image).convert("RGB")
    out = pipe(pil, num_inference_steps=4, ensemble_size=1)
    # diffusers Marigold returns either a PIL Image or a numpy array depending
    # on version; normalise to (H, W, 3) float32 in [-1, 1]
    arr = out.prediction
    if hasattr(arr, "cpu"):
        arr = arr.cpu().numpy()
    arr = np.asarray(arr).squeeze()
    if arr.ndim == 4:
        arr = arr[0]
    if arr.shape[-1] != 3 and arr.shape[0] == 3:
        arr = arr.transpose(1, 2, 0)
    if arr.dtype == np.uint8:
        arr = arr.astype(np.float32) / 127.5 - 1.0
    elif arr.max() > 1.5:    # values in [0, 255]
        arr = arr.astype(np.float32) / 127.5 - 1.0
    arr = arr.astype(np.float32)
    return _normalise(arr)


# --------------------------------------------------------------------------- #
# Fallback: gradient-based normals from depth
# --------------------------------------------------------------------------- #

def _normals_from_depth(depth: np.ndarray, fov_deg: float = 50.0) -> np.ndarray:
    """Sobel-based normal map from a depth image.

    Less accurate than Marigold but unconditional — works as long as we
    have a depth estimate.
    """
    import cv2
    H, W = depth.shape
    f = 0.5 * W / np.tan(np.deg2rad(fov_deg) / 2.0)

    # back-project to 3D positions
    cx, cy = (W - 1) / 2.0, (H - 1) / 2.0
    xs = (np.arange(W, dtype=np.float32) - cx) / f
    ys = (np.arange(H, dtype=np.float32) - cy) / f
    xx, yy = np.meshgrid(xs, ys)
    z = depth.astype(np.float32)
    P = np.stack([xx * z, -yy * z, -z], axis=-1)   # OpenGL convention

    # finite-difference tangents
    dpx = np.zeros_like(P)
    dpy = np.zeros_like(P)
    dpx[:, 1:-1] = P[:, 2:] - P[:, :-2]
    dpy[1:-1, :] = P[2:, :] - P[:-2, :]
    n = np.cross(dpx, dpy)
    return _normalise(n)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _normalise(n: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    return (n / (norm + eps)).astype(np.float32)


def normals_to_rgb(normals: np.ndarray) -> np.ndarray:
    """Visualise (H, W, 3) [-1, 1] as 8-bit RGB."""
    return ((normals * 0.5 + 0.5) * 255.0).clip(0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Smoke test
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import sys
    img = np.array(Image.open(sys.argv[1]).convert("RGB"))
    n = estimate_normals(img)
    Image.fromarray(normals_to_rgb(n)).save("_normals_smoke.png")
    print(f"Saved _normals_smoke.png  shape={n.shape}  range=[{n.min():.2f},{n.max():.2f}]")
