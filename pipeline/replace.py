"""
pipeline/replace.py
===================
Prompt-driven object replacement — Adobe Generative Fill / DALL-E inpainting
equivalent.

User clicks an object → mask → types a target prompt ("blanket", "vase",
"cushion in cyberpunk style") → SD Inpaint generates that thing in place
of the original object, **respecting the surrounding scene's lighting and
palette** via the inpaint pipeline's natural conditioning.

Differences vs ``erase.py``
---------------------------
* erase: prompt = "clean background"            → fills with what's behind
* replace: prompt = USER input                   → fills with what user wants

Internally identical: same SD inpaint pipeline (re-used from
``style_harmonize.py``), same crop-and-composite logic.  This means once
the inpaint pipe is loaded for any v2 / erase / replace operation, all
three are warm.

Iterative editing
-----------------
The server promotes the result to be the new working scene, so the user
can chain edits: replace cushion → blanket → vase → cushion again.  Each
edit is conditioned on the *current* scene (which already has the
previous edits baked in), so style stays coherent.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def replace_object(
    scene_rgb: np.ndarray,
    mask: np.ndarray,
    prompt: str,
    *,
    negative_prompt: str = "",
    style_hint: str = "",
    dilate_px: int = 6,
    feather_px: int = 4,
    inference_steps: int = 30,
    guidance_scale: float = 8.0,
    strength: float = 0.99,
    seed: int = 42,
) -> tuple[np.ndarray, dict]:
    """Replace the masked object with a SD-inpainted version of ``prompt``.

    Parameters
    ----------
    scene_rgb : (H, W, 3) uint8 — current working scene
    mask : (H, W) bool — region to replace
    prompt : str — what the user wants instead, e.g. "a folded grey blanket"
    negative_prompt : str — optional things to avoid
    style_hint : str — optional appended style tokens
        (e.g. "cyberpunk, neon" — appended to the prompt to keep new
        object stylistically aligned)
    dilate_px : int — grow the mask outward (helps catch the object's shadow)
    feather_px : int — soften the mask edge for blending
    strength : float — high (0.95-1.0) for full replacement; lower keeps
        more of the original (good for variations rather than swaps)

    Returns
    -------
    out_rgb : (H, W, 3) uint8 — scene with object replaced
    info : dict
    """
    import time
    t0 = time.perf_counter()

    if mask.shape != scene_rgb.shape[:2]:
        raise ValueError("mask must match scene H × W")

    # Compose the final prompt with optional style hint
    full_prompt = prompt.strip()
    if style_hint.strip():
        full_prompt = f"{full_prompt}, {style_hint.strip()}"
    if not negative_prompt:
        negative_prompt = "low quality, blurry, distorted, deformed, extra limbs"

    # Prep mask: dilate to capture shadows, feather edges for clean blend
    work_mask = mask.astype(np.uint8) * 255
    if dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (dilate_px * 2 + 1, dilate_px * 2 + 1))
        work_mask = cv2.dilate(work_mask, k)

    # ── Stage 1: LaMa removes the original object → clean canvas ──────
    # PowerPaint / BrushNet "remove-then-replace" pattern. Direct SD
    # inpaint often leaks original pixels (the user sees their pillow
    # stubbornly remaining behind the prompt). Pre-erasing with LaMa
    # gives SD a sofa-only background so the prompt is the only signal
    # telling it what to draw.
    scene_clean = scene_rgb
    lama_used = False
    try:
        from .erase import _lama_erase, _get_lama
        if _get_lama() is not None:
            scene_clean = _lama_erase(scene_rgb, work_mask, feather_px=0)
            lama_used = True
            logger.info("Replace stage 1: LaMa removed original → clean canvas.")
    except Exception as e:    # noqa: BLE001
        logger.warning("LaMa pre-erase skipped (%s) — SD will see original "
                        "pixels in mask (may bleed through).", e)

    # ── Stage 2: SD inpaint paints the prompted content ───────────────
    pipe = _get_inpaint_pipe()
    if pipe is not None:
        try:
            out = _sd_inpaint_replace(
                pipe, scene_clean, work_mask,
                prompt=full_prompt,
                negative_prompt=negative_prompt,
                inference_steps=inference_steps,
                guidance_scale=guidance_scale,
                strength=strength,
                seed=seed,
                feather_px=feather_px,
            )
            return out, {
                "fallback": False,
                "method": "lama+sd" if lama_used else "sd",
                "prompt_used": full_prompt,
                "elapsed_s": time.perf_counter() - t0,
            }
        except Exception as e:    # noqa: BLE001 — was RuntimeError, too narrow:
                                  # MPS sometimes raises plain Exception subtypes
                                  # and we were silently dropping them.
            import traceback
            logger.warning("SD-inpaint replace failed (%s — type=%s) — fallback.\n%s",
                            e, type(e).__name__, traceback.format_exc())

    # ── Fallback: if LaMa worked, return the cleaned scene at least.
    # Better than blur: the original object is gone, just no prompted
    # content was added.  User can re-try with a different prompt.
    if lama_used:
        logger.warning("Replace fallback: SD unavailable → returning LaMa-cleaned "
                       "scene without prompt content.")
        return scene_clean, {
            "fallback": True, "method": "lama_only",
            "prompt_used": full_prompt,
            "elapsed_s": time.perf_counter() - t0,
        }
    logger.warning("Replace fallback: both LaMa and SD failed → TELEA blur.")
    out = cv2.inpaint(scene_rgb, work_mask, 7, cv2.INPAINT_TELEA)
    return out, {
        "fallback": True, "method": "telea",
        "prompt_used": full_prompt,
        "elapsed_s": time.perf_counter() - t0,
    }


# --------------------------------------------------------------------------- #
# Internals
# --------------------------------------------------------------------------- #

def _get_inpaint_pipe():
    """Re-use the pipe loaded by style_harmonize / erase."""
    try:
        from .style_harmonize import _get_inpaint_pipe as _shared_pipe
    except ImportError:
        return None
    return _shared_pipe()


def _sd_inpaint_replace(
    pipe, scene_rgb: np.ndarray, mask_u8: np.ndarray,
    *, prompt: str, negative_prompt: str,
    inference_steps: int, guidance_scale: float,
    strength: float, seed: int, feather_px: int,
) -> np.ndarray:
    """Run SD inpaint on a focused crop, paste back, soft-blend the seam."""
    import torch
    from .style_harmonize import _expand_for_inpaint, _pad_to_square, _unpad_from_square

    H, W = scene_rgb.shape[:2]

    # Feather mask for smoother transition
    if feather_px > 0:
        ks = feather_px * 2 + 1
        mask_blur = cv2.GaussianBlur(mask_u8, (ks, ks), feather_px)
    else:
        mask_blur = mask_u8

    # Crop tight around the mask + padding
    crop_box = _expand_for_inpaint(mask_u8, (H, W), padding=80)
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

    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        image=Image.fromarray(scene_pad).convert("RGB"),
        mask_image=Image.fromarray(mask_pad, "L"),
        num_inference_steps=inference_steps,
        strength=strength,
        guidance_scale=guidance_scale,
        generator=generator,
    ).images[0]

    out_pad = np.array(result.convert("RGB"))
    out_crop = _unpad_from_square(out_pad, pad_meta)

    # Soft-blend back: SD output INSIDE feathered mask, original OUTSIDE
    final = scene_rgb.copy()
    sd_full = final.copy()
    sd_full[cy0:cy1, cx0:cx1] = out_crop
    m = (mask_blur.astype(np.float32) / 255.0)[..., None]
    blended = sd_full.astype(np.float32) * m + final.astype(np.float32) * (1 - m)
    return np.clip(blended, 0, 255).astype(np.uint8)
