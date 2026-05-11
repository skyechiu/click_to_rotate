"""
pipeline/object_isolate.py
==========================
Stage ② — turn (image, mask) into an isolated, centred crop.

Output is what the lift-to-3D step expects:
  * RGBA image (alpha = mask, feathered)
  * Square aspect ratio (object centred + padded with white)
  * Standard size (default 512×512) so depth/multi-view models work consistently

Pre-resize AI super-resolution
------------------------------
When the user clicks a SMALL object (e.g. a 28×28-pixel lampshade in a
1024-px scene), naive bicubic upscaling 28→512 is an ~18× ratio that
destroys high-frequency detail.  TripoSR / InstantMesh then see a
blurred input and produce gray rectangular blobs (the "8-view debug
renders look like nothing" failure mode).

Adobe LRM avoids this entirely by training on ~1M objects so its
implicit prior covers low-resolution silhouettes; we don't have that
luxury at our compute budget.  Explicit pixel-space SR is the
equivalent: use Real-ESRGAN-style super-resolution to bridge from
(crop_w, crop_h) up to ~(crop_w*4, crop_h*4) before the bicubic step.
The bicubic step then only has to do ~4-5× instead of 18×.

Trade-off: SR hallucinates plausible high-frequency detail rather than
recovering true detail.  For a 3D-lift use case that's the right answer
— TripoSR conditions on PERCEIVED detail, not on ground truth.
"""

from __future__ import annotations

import logging

import numpy as np
from PIL import Image

from .common import SCRATCH

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def isolate_object(
    image: np.ndarray,
    mask: np.ndarray,
    out_size: int = 512,
    pad_frac: float = 0.10,
    feather_px: int = 3,
    bg: tuple[int, int, int] = (255, 255, 255),
    ai_upscale: bool = True,
    ai_upscale_threshold: float = 3.0,
    sr_prompt: str = "",
    sr_use_diffusion: bool = False,
) -> tuple[np.ndarray, dict]:
    """Crop ``image`` to the bbox of ``mask``, centre it, return RGBA.

    Parameters
    ----------
    image : ``H × W × 3`` uint8 RGB
    mask  : ``H × W`` bool — same dimensions as image
    out_size : int — output side length (square)
    pad_frac : float — extra margin around bbox, as fraction of bbox max-side
    feather_px : int — Gaussian-blur radius applied to the alpha channel
    bg : RGB triple — background colour outside the mask
    ai_upscale : bool — when True (default) and the upscale ratio
        out_size/crop_side exceeds ai_upscale_threshold, run an AI
        super-resolution pass on the cropped RGB *before* the final
        bicubic resize.  Bridges the resolution gap for tiny mask
        selections (28×28 → 512×512 = 18× bicubic produces unusable
        blur; with SR ×4 first it's 28→112 SR + 112→512 bicubic = ~4.5×
        bicubic which preserves edges).
    ai_upscale_threshold : float — only run SR when out_size / crop_side
        exceeds this.  Default 3.0 means crops smaller than 1/3 of the
        target trigger SR (≤ 170 px for a 512 target).

    Returns
    -------
    rgba : ``out_size × out_size × 4`` uint8 (alpha = soft mask)
    meta : {"bbox", "scale", "translate", "ai_sr_applied", "sr_factor"}
        so the rotated render can be pasted back, and callers can know
        whether SR fired and at what factor.
    """
    import cv2

    if mask.shape != image.shape[:2]:
        raise ValueError("mask must have the same H × W as image")

    # ── 1. Tight bbox + pad ────────────────────────────────────────────────
    ys, xs = np.where(mask)
    if xs.size == 0:
        raise ValueError("Empty mask — cannot isolate object.")
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    bw, bh = x1 - x0, y1 - y0
    side = max(bw, bh)
    pad = int(side * pad_frac)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    half = side // 2 + pad
    H, W = image.shape[:2]
    cx = int(np.clip(cx, half, W - half - 1))
    cy = int(np.clip(cy, half, H - half - 1))
    sx0, sy0 = cx - half, cy - half
    sx1, sy1 = cx + half, cy + half

    # ── 2. Crop image and mask ─────────────────────────────────────────────
    crop_rgb  = image[sy0:sy1, sx0:sx1]
    crop_mask = mask[sy0:sy1, sx0:sx1]
    crop_h, crop_w = crop_rgb.shape[:2]
    crop_side = min(crop_h, crop_w)   # smaller side governs upscale ratio

    # ── 2a. (Optional) AI super-resolution to bridge the resolution gap ───
    # When the crop is tiny vs out_size, bicubic resize destroys detail.
    # Run a Real-ESRGAN-style SR pass on the cropped RGB first; the mask
    # only needs nearest-neighbour rescale (binary, no SR benefit).
    sr_applied = False
    sr_factor = 1
    if ai_upscale and crop_side > 0:
        upscale_ratio = out_size / float(crop_side)
        if upscale_ratio > ai_upscale_threshold:
            # Pick SR factor that gets us closest to out_size without
            # overshooting too much (cap at 4× — beyond that, ESRGAN
            # quality degrades sharply).
            sr_factor = 4 if upscale_ratio > 6.0 else 2
            try:
                from .upscale import upscale_image
                logger.info(
                    "[isolate] tiny crop %d×%d → out %d (ratio %.1fx) → "
                    "AI SR ×%d before bicubic",
                    crop_w, crop_h, out_size, upscale_ratio, sr_factor,
                )
                # Pick SR backend:
                #  - sr_use_diffusion=True: SD x4 latent upscaler with
                #    sr_prompt as text condition.  Hallucinates plausible
                #    high-frequency texture (fabric weave, light scatter,
                #    edge stitching, etc.) — exactly what TripoSR needs to
                #    disambiguate "tapered cone" from "flat trapezoid".
                #    ~8-12s on Mac MPS for x4, but the semantic gain is
                #    huge for small / featureless / stylised crops.
                #  - sr_use_diffusion=False: Lanczos+unsharp.  ~150ms,
                #    sharpens edges but does not invent texture.
                # Default off (saves time when the crop already has real
                # photo detail).  Server should pass True when the lift
                # caption suggests a small textured object.
                sr_diff = sr_use_diffusion and sr_factor == 4
                sr_prompt_use = sr_prompt or "high quality, sharp, detailed"
                # Front-load the label as a prompt anchor for the diffusion
                # SR.  SD x4 latent reads this and hallucinates matching
                # semantic detail (fabric texture for "lampshade", wood
                # grain for "wooden chair", etc.).
                if sr_prompt:
                    sr_prompt_use = (f"{sr_prompt}, sharp focus, detailed "
                                      f"texture, photographic, real photo, "
                                      f"high quality")
                crop_rgb_sr, sr_info = upscale_image(
                    crop_rgb,
                    factor=sr_factor,
                    prompt=sr_prompt_use,
                    use_diffusion=sr_diff,
                )
                # Sync mask resolution via NEAREST (preserves binary edges)
                crop_mask_sr = cv2.resize(
                    crop_mask.astype(np.uint8),
                    (crop_rgb_sr.shape[1], crop_rgb_sr.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)
                crop_rgb = crop_rgb_sr
                crop_mask = crop_mask_sr
                sr_applied = True
                logger.info(
                    "[isolate] SR done: %s (%.0f ms) → new crop %d×%d",
                    sr_info.get("method", "?"),
                    sr_info.get("elapsed_s", 0) * 1000,
                    crop_rgb.shape[1], crop_rgb.shape[0],
                )
            except Exception as e:    # noqa: BLE001
                logger.warning(
                    "[isolate] AI SR failed (%s) — falling back to bicubic.", e,
                )

    # ── 2b. Final resize to out_size (bicubic for RGB, nearest for mask) ──
    crop_rgb_resized  = cv2.resize(crop_rgb,
                                   (out_size, out_size),
                                   interpolation=cv2.INTER_AREA)
    crop_mask_resized = cv2.resize(crop_mask.astype(np.uint8),
                                   (out_size, out_size),
                                   interpolation=cv2.INTER_NEAREST).astype(bool)

    # ── 3. Composite onto solid background, with refined matting alpha ─────
    # Use guided-filter matting (closed-form-matting-equivalent) on the
    # cropped mask so the alpha follows real object edges instead of
    # SAM2's pixel-aliased silhouette.  This is the single biggest win
    # for both "jagged edges" and "no-deformation" (rotation eggshell):
    # the alpha falloff anchors per-Gaussian opacity in lift_to_splat.
    try:
        from .matte_refine import soft_alpha_from_mask
        alpha = soft_alpha_from_mask(
            crop_rgb_resized, crop_mask_resized, feather_px=feather_px,
        ).astype(np.float32)
    except Exception as e:    # noqa: BLE001
        # Fallback to plain Gaussian feather if matting library unavailable
        alpha = (crop_mask_resized.astype(np.float32) * 255.0)
        if feather_px > 0:
            ksize = feather_px * 2 + 1
            alpha = cv2.GaussianBlur(alpha, (ksize, ksize), feather_px)

    composite = np.empty((out_size, out_size, 4), dtype=np.uint8)
    composite[..., 0:3] = np.where(
        crop_mask_resized[..., None],
        crop_rgb_resized,
        np.array(bg, dtype=np.uint8),
    )
    composite[..., 3] = alpha.clip(0, 255).astype(np.uint8)

    meta = {
        "bbox": (sx0, sy0, sx1, sy1),
        "scale": out_size / float(2 * half),
        "image_size": (W, H),
        "ai_sr_applied": sr_applied,
        "sr_factor": sr_factor,
    }
    return composite, meta


# --------------------------------------------------------------------------- #
# Convenience: save isolated object to scratch dir
# --------------------------------------------------------------------------- #

def save_object(rgba: np.ndarray, name: str = "object") -> str:
    """Save a debug copy of the isolated RGBA to ``cache/scratch/``."""
    p = SCRATCH / f"{name}.png"
    Image.fromarray(rgba, "RGBA").save(p)
    return str(p)


# --------------------------------------------------------------------------- #
# Smoke test
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import sys
    img = np.array(Image.open(sys.argv[1]).convert("RGB"))
    mask = np.array(Image.open(sys.argv[2]).convert("L")) > 127
    rgba, meta = isolate_object(img, mask)
    p = save_object(rgba)
    print("saved to", p)
    print("meta:", meta)
