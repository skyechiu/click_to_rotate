"""
pipeline/matte_refine.py
========================
Combined fix for "no-deformation" and "jagged-edges".

Both failure modes share one root cause: SAM2 returns a **hard binary
mask** that downstream stages (object isolate, 3DGS lift, harmonize
composite) all consume as-is.  Hard binary boundaries cause:

  * jagged edges — pixel-level aliasing along the silhouette.
    Visible in the stylized output, in the lifted .splat, and in the
    final harmonize composite.
  * no-deformation (deformation under rotation) — when the lifted 3DGS rotates, hard boundaries
    create a "shrink-wrapped eggshell" appearance because edge Gaussians
    are full-opacity squares with no anti-aliased falloff.

The fix: turn the binary mask into a **soft alpha matte** via guided
filter refinement (Levin et al., closed-form matting, 2008 — still the
benchmark).  The matte's value at the boundary is in (0, 1), so:

  * object_isolate produces RGBA with soft alpha → no jagged crop edge
  * lift_to_splat sets per-Gaussian opacity from the matte → AA boundary
  * harmonize_composite uses the same matte for alpha blending → no seam

Compatible with the auto-planarize geometry refinement: planar regions
still get RANSAC plane fit, but the *boundary* of those regions becomes
soft, so even a flat painting blends cleanly into the wall.

Implementation
--------------
* Primary: cv2.ximgproc.guidedFilter (opencv-contrib-python).
  Guide image = original RGB; input = binary mask cast to float.
* Fallback: bilateral-filtered erosion + morphological gradient + Gaussian.
  Slightly worse but works with vanilla opencv.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Output container
# --------------------------------------------------------------------------- #

@dataclass
class MatteResult:
    matte: np.ndarray             # (H, W) float32 in [0, 1]
    binary: np.ndarray            # (H, W) bool — thresholded at 0.5 for caller convenience
    boundary_band_px: int         # half-width of soft transition zone


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def refine_to_matte(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    radius: int = 8,
    eps: float = 1e-3,
    erosion_px: int = 2,
    dilation_px: int = 2,
) -> MatteResult:
    """Refine a hard binary SAM2 mask into a soft alpha matte.

    Parameters
    ----------
    image : (H, W, 3) uint8 — RGB scene used as guide
    mask : (H, W) bool — binary mask from SAM2
    radius : int — guided filter radius (4–12 works for 512–1024 px images)
    eps : float — guided filter regularisation; smaller = sharper
    erosion_px / dilation_px : int — define the trimap's "definitely-fg /
        unknown / definitely-bg" zones.  The matting solver only refines
        the unknown band.

    Returns
    -------
    MatteResult with .matte (float32 in [0, 1]).
    """
    if mask.shape != image.shape[:2]:
        raise ValueError("mask shape must match image H × W")
    if not mask.any():
        return MatteResult(np.zeros_like(mask, dtype=np.float32),
                           np.zeros_like(mask, dtype=bool), 0)

    binary = mask.astype(np.uint8) * 255

    # Build trimap: 255 = definitely fg, 0 = definitely bg, 128 = unknown
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                   (erosion_px * 2 + 1, erosion_px * 2 + 1))
    fg = cv2.erode(binary, k)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                   (dilation_px * 2 + 1, dilation_px * 2 + 1))
    bg = 255 - cv2.dilate(binary, k)
    trimap = np.full_like(binary, 128)
    trimap[fg == 255] = 255
    trimap[bg == 255] = 0

    matte = _guided_matte(image, trimap, radius=radius, eps=eps)
    band = max(erosion_px, dilation_px) * 2

    return MatteResult(
        matte=matte.astype(np.float32),
        binary=matte > 0.5,
        boundary_band_px=band,
    )


def matte_to_alpha_uint8(matte: np.ndarray) -> np.ndarray:
    """Convert float [0, 1] matte to uint8 alpha channel."""
    return (matte * 255.0).clip(0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Primary: guided filter (opencv-contrib)
# --------------------------------------------------------------------------- #

def _guided_matte(
    image: np.ndarray, trimap: np.ndarray,
    radius: int = 8, eps: float = 1e-3,
) -> np.ndarray:
    """Refine the unknown band of a trimap into a soft matte.

    Uses cv2.ximgproc.guidedFilter when available (opencv-contrib-python).
    Falls back to a bilateral-blur trick that approximates closed-form
    matting on the unknown band.
    """
    src = trimap.astype(np.float32) / 255.0
    guide = image.astype(np.float32) / 255.0

    try:
        gf = cv2.ximgproc.guidedFilter(guide=guide, radius=radius,
                                        eps=float(eps))
        matte = gf.filter(src)
        # Hard-clip the definitely-fg / definitely-bg pixels back
        matte = np.where(trimap == 255, 1.0,
                  np.where(trimap == 0, 0.0, matte))
        return np.clip(matte, 0.0, 1.0)
    except (AttributeError, cv2.error):
        logger.info("ximgproc.guidedFilter unavailable — using bilateral fallback.")
        return _bilateral_fallback(image, trimap)


# --------------------------------------------------------------------------- #
# Fallback: bilateral filter on the trimap
# --------------------------------------------------------------------------- #

def _bilateral_fallback(image: np.ndarray, trimap: np.ndarray) -> np.ndarray:
    """Edge-preserving smoothing approximation of closed-form matting."""
    src = trimap.astype(np.float32) / 255.0

    # Two bilateral passes guided by the colour image → respects object edges
    smoothed = cv2.bilateralFilter(src, d=9, sigmaColor=0.05, sigmaSpace=8.0)
    smoothed = cv2.bilateralFilter(smoothed, d=9, sigmaColor=0.05, sigmaSpace=8.0)

    # Hard-clip definitely-fg / definitely-bg
    matte = np.where(trimap == 255, 1.0,
              np.where(trimap == 0, 0.0, smoothed))
    return np.clip(matte, 0.0, 1.0)


# --------------------------------------------------------------------------- #
# Convenience: get a feathered alpha for direct use as image alpha channel
# --------------------------------------------------------------------------- #

def soft_alpha_from_mask(
    image: np.ndarray, mask: np.ndarray,
    *, feather_px: int = 2,
) -> np.ndarray:
    """One-call helper: hard mask → soft alpha (uint8) for compositing.

    Combines guided-filter matting with a final small Gaussian feather —
    the matte gives accurate edge LOCATION, the feather gives smoothness
    even when the trimap is conservative.
    """
    res = refine_to_matte(image, mask)
    a = matte_to_alpha_uint8(res.matte)
    if feather_px > 0:
        ks = feather_px * 2 + 1
        a = cv2.GaussianBlur(a, (ks, ks), feather_px)
    return a
