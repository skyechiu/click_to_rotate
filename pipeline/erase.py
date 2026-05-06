"""
pipeline/erase.py
=================
Stage ⑥(b) — object removal with auto-fill.

Same paradigm as 醒图 / iPhone Clean Up / Photoshop Generative Remove:
user clicks an object → SAM2 mask → SD-Inpaint fills the hole with what
should "plausibly be behind the object".

Reuses the SD inpainting pipeline already loaded by ``style_harmonize.py``,
so no extra model download.

Two refinement options:
  * ``feather_px`` — softens the mask edge so the inpaint blends smoothly
  * ``dilate_px``  — grows the mask outward, helps remove the object's
                     own shadow / contact contour from the surface beneath
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from .common import auto_device

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def erase_object(
    scene_rgb: np.ndarray,
    mask: np.ndarray,
    *,
    dilate_px: int = 8,
    feather_px: int = 4,
    inference_steps: int = 25,
    guidance_scale: float = 7.0,
    seed: int = 42,
) -> tuple[np.ndarray, dict]:
    """Remove the masked object from the scene and fill the hole.

    Parameters
    ----------
    scene_rgb : (H, W, 3) uint8 — original (potentially stylized) scene
    mask : (H, W) bool — True where the object is
    dilate_px : int — grow the mask before inpainting (catches shadows)
    feather_px : int — soften the mask edge for blending
    inference_steps : int — SD denoising steps
    guidance_scale : float
    seed : int

    Returns
    -------
    out_rgb : (H, W, 3) uint8 — scene with the object replaced by inpainted bg
    info : dict — {"fallback": bool, "method": "sd"|"telea", "elapsed_s": float}
    """
    import time
    t0 = time.perf_counter()

    if mask.shape != scene_rgb.shape[:2]:
        raise ValueError("mask must match scene H × W")

    # ── 1. Prepare the working mask (dilate + feather) ─────────────────────
    work_mask = mask.astype(np.uint8) * 255
    if dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (dilate_px * 2 + 1, dilate_px * 2 + 1))
        work_mask = cv2.dilate(work_mask, k)

    # ── 2. Try LaMa first (NeurIPS 2022 — purpose-built for object removal) ─
    # LaMa is the right tool for "make it disappear": Fourier convolutions
    # let it inpaint large masks coherently, and it's been the default for
    # iPhone Clean Up / Adobe Generative Remove / IOPaint for this reason.
    # SD inpaint is for "fill with X", which is a different task — it tends
    # to hallucinate object fragments back into the masked region.
    try:
        out = _lama_erase(scene_rgb, work_mask, feather_px=feather_px)
        return out, {"fallback": False, "method": "lama",
                     "elapsed_s": time.perf_counter() - t0}
    except Exception as e:    # noqa: BLE001
        logger.warning("LaMa erase failed (%s) — trying SD inpaint next.", e)

    # ── 3. Second-best: SD inpainting with empty prompt ───────────────────
    pipe = _get_inpaint_pipe()
    if pipe is not None:
        try:
            out = _sd_inpaint_erase(
                pipe, scene_rgb, work_mask,
                inference_steps=inference_steps,
                guidance_scale=guidance_scale,
                seed=seed,
                feather_px=feather_px,
            )
            return out, {"fallback": False, "method": "sd",
                         "elapsed_s": time.perf_counter() - t0}
        except RuntimeError as e:
            logger.warning("SD-inpaint erase failed (%s) — falling back to TELEA.", e)

    # ── 4. Last resort: classic OpenCV inpaint (TELEA, just blur) ─────────
    out = cv2.inpaint(scene_rgb, work_mask, 7, cv2.INPAINT_TELEA)
    return out, {"fallback": True, "method": "telea",
                 "elapsed_s": time.perf_counter() - t0}


# --------------------------------------------------------------------------- #
# LaMa lazy loader + inference
# --------------------------------------------------------------------------- #

_CACHED_LAMA = {"model": None}


def _get_lama():
    """Lazy-load LaMa.  Returns the SimpleLama instance or None on failure.

    Cache only on success — first-call download (~200 MB) sometimes hangs
    on flaky networks; we want a retry on the next call to recover.
    """
    if _CACHED_LAMA["model"] is not None:
        return _CACHED_LAMA["model"]
    try:
        from simple_lama_inpainting import SimpleLama
    except ImportError as e:
        logger.warning("simple-lama-inpainting not installed (%s) — install with: "
                        "pip install --no-deps simple-lama-inpainting", e)
        return None
    try:
        logger.info("Loading LaMa Big-Lama (first run downloads ~200 MB)…")
        m = SimpleLama()
        _CACHED_LAMA["model"] = m
        logger.info("LaMa loaded ✓")
        return m
    except Exception as e:    # noqa: BLE001
        logger.warning("LaMa load failed: %s", e)
        return None


def _lama_erase(scene_rgb: np.ndarray, mask_u8: np.ndarray,
                *, feather_px: int) -> np.ndarray:
    """Run LaMa on the full scene + mask.  No crop needed — LaMa is
    resolution-robust and works directly on full-frame input.

    Returns RGB uint8 of the scene with the masked region inpainted.
    """
    lama = _get_lama()
    if lama is None:
        raise RuntimeError("LaMa unavailable")

    # LaMa expects a binary mask (white = inpaint, black = keep).  We
    # already feathered for SD path; for LaMa, use the hard mask plus a
    # small dilation already baked in from the caller.  Feather happens
    # at composite time below for the seam blend.
    mask_pil = Image.fromarray(mask_u8, mode="L")
    img_pil = Image.fromarray(scene_rgb, mode="RGB")
    out_pil = lama(img_pil, mask_pil)
    out_np = np.array(out_pil.convert("RGB"))

    # Optional feather: blend LaMa output back into the original via a
    # soft mask.  This hides any micro-seam at the mask edge in regions
    # LaMa decided to leave very close to original.
    if feather_px > 0:
        ks = feather_px * 2 + 1
        soft = cv2.GaussianBlur(mask_u8, (ks, ks), feather_px).astype(np.float32) / 255.0
        soft = soft[..., None]
        out_np = (soft * out_np + (1.0 - soft) * scene_rgb).clip(0, 255).astype(np.uint8)

    return out_np


# --------------------------------------------------------------------------- #
# Internals
# --------------------------------------------------------------------------- #

def _get_inpaint_pipe():
    """Re-use whatever pipe style_harmonize already loaded."""
    try:
        from .style_harmonize import _get_inpaint_pipe as _shared_pipe
    except ImportError:
        return None
    return _shared_pipe()


def _sd_inpaint_erase(
    pipe, scene_rgb: np.ndarray, mask_u8: np.ndarray,
    *,
    inference_steps: int, guidance_scale: float, seed: int, feather_px: int,
) -> np.ndarray:
    """Run SD inpaint on a focused crop, paste back, soft-blend the seam."""
    import torch
    from .style_harmonize import _expand_for_inpaint, _pad_to_square, _unpad_from_square

    H, W = scene_rgb.shape[:2]

    # Feather the mask for a smoother inpaint -> scene transition
    if feather_px > 0:
        ks = feather_px * 2 + 1
        mask_blur = cv2.GaussianBlur(mask_u8, (ks, ks), feather_px)
    else:
        mask_blur = mask_u8

    # Crop tight around the mask + padding so SD only re-renders what matters
    crop_box = _expand_for_inpaint(mask_u8, (H, W), padding=64)
    cx0, cy0, cx1, cy1 = crop_box
    if cx1 - cx0 < 32 or cy1 - cy0 < 32:
        crop_box = (0, 0, W, H)
        cx0, cy0, cx1, cy1 = crop_box
    scene_crop = scene_rgb[cy0:cy1, cx0:cx1]
    mask_crop = mask_blur[cy0:cy1, cx0:cx1]

    work_size = 512
    scene_pad, pad_meta = _pad_to_square(scene_crop, work_size)
    mask_pad, _ = _pad_to_square(mask_crop, work_size, fill=0)

    generator = torch.Generator(device="cpu").manual_seed(seed)
    prompt = (
        "clean continuous background, seamless surface, no object, "
        "matching lighting and texture"
    )
    negative = "object, artifact, seam, ghost, doubled edge, blur"

    result = pipe(
        prompt=prompt,
        negative_prompt=negative,
        image=Image.fromarray(scene_pad).convert("RGB"),
        mask_image=Image.fromarray(mask_pad, "L"),
        num_inference_steps=inference_steps,
        strength=1.0,
        guidance_scale=guidance_scale,
        generator=generator,
    ).images[0]

    out_pad = np.array(result.convert("RGB"))
    out_crop = _unpad_from_square(out_pad, pad_meta)

    final = scene_rgb.copy()
    sd_full = final.copy()
    sd_full[cy0:cy1, cx0:cx1] = out_crop
    m = (mask_blur.astype(np.float32) / 255.0)[..., None]
    blended = sd_full.astype(np.float32) * m + final.astype(np.float32) * (1 - m)
    return np.clip(blended, 0, 255).astype(np.uint8)
