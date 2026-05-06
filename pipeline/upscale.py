"""
pipeline/upscale.py
===================
Post-stylize 4× upscaler — turns a 512px stylize output into ~2k crisp.

Strategy
--------
1. Try SD x4 Latent Upscaler (stabilityai/sd-x4-latent-upscaler).
   Pros: diffusion-aware, hallucinates plausible high-frequency detail.
   Cons: ~3 GB extra weights, ~10 s on Mac M2.
2. Fall back to Real-ESRGAN-style classical SR via OpenCV's INTER_LANCZOS4
   resize + unsharp mask (no extra weights, ~50 ms).

This is the same coarse-to-fine pattern Magnific / Krea / DemoFusion use:
generate at low res for speed and global structure, then upscale to
recover crisp boundaries.
"""

from __future__ import annotations

import logging
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

from .common import CACHE_DIR, auto_device

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def upscale_image(
    rgb: np.ndarray,
    factor: int = 4,
    prompt: str = "high quality, sharp, detailed",
    use_diffusion: bool = True,
) -> tuple[np.ndarray, dict]:
    """Upscale an RGB image by ``factor``.

    Parameters
    ----------
    rgb : (H, W, 3) uint8
    factor : int — 2 or 4.  4 uses the latent upscaler, 2 uses Lanczos.
    prompt : str — text guidance for the diffusion upscaler
    use_diffusion : bool — force diffusion path (else Lanczos)

    Returns
    -------
    out : (H*factor, W*factor, 3) uint8
    info : dict
    """
    import time
    t0 = time.perf_counter()

    if use_diffusion and factor == 4:
        pipe = _get_x4_upscaler()
        if pipe is not None:
            try:
                out = _diffusion_upscale_x4(pipe, rgb, prompt)
                return out, {"method": "sd_x4_latent",
                             "factor": 4, "fallback": False,
                             "elapsed_s": time.perf_counter() - t0}
            except RuntimeError as e:
                logger.warning("SD x4 upscaler failed (%s) — falling back to Lanczos.", e)

    # Classical: Lanczos + unsharp mask
    out = _lanczos_upscale(rgb, factor)
    return out, {"method": "lanczos+unsharp",
                 "factor": factor, "fallback": True,
                 "elapsed_s": time.perf_counter() - t0}


# --------------------------------------------------------------------------- #
# SD x4 latent upscaler
# --------------------------------------------------------------------------- #

@lru_cache(maxsize=1)
def _get_x4_upscaler():
    try:
        import torch
        from diffusers import StableDiffusionLatentUpscalePipeline
    except ImportError:
        return None

    device = auto_device()
    dtype = torch.float16 if device == "cuda" else torch.float32

    try:
        pipe = StableDiffusionLatentUpscalePipeline.from_pretrained(
            "stabilityai/sd-x2-latent-upscaler",
            torch_dtype=dtype,
            cache_dir=str(CACHE_DIR / "hf"),
            low_cpu_mem_usage=False,    # Mac MPS + Py 3.13 meta-tensor fix
        )
        pipe.to(device)
        if device == "mps":
            pipe.enable_attention_slicing("max")
        logger.info("SD latent upscaler loaded on %s", device)
        return pipe
    except Exception as e:    # noqa: BLE001
        logger.warning("Latent upscaler load failed: %s", e)
        return None


def _diffusion_upscale_x4(pipe, rgb: np.ndarray, prompt: str) -> np.ndarray:
    """Two passes of x2 latent upscale → effective x4."""
    pil = Image.fromarray(rgb).convert("RGB")
    # Pass 1: native size → x2
    out1 = pipe(prompt=prompt, image=pil, num_inference_steps=20,
                guidance_scale=0).images[0]
    # Pass 2: x2 → x4
    out2 = pipe(prompt=prompt, image=out1, num_inference_steps=20,
                guidance_scale=0).images[0]
    return np.array(out2.convert("RGB"))


# --------------------------------------------------------------------------- #
# Classical fallback
# --------------------------------------------------------------------------- #

def _lanczos_upscale(rgb: np.ndarray, factor: int) -> np.ndarray:
    """Lanczos resize + unsharp mask — no model dependency."""
    H, W = rgb.shape[:2]
    new_w, new_h = W * factor, H * factor
    big = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

    # Unsharp mask: amplify high-frequency detail
    blurred = cv2.GaussianBlur(big, (0, 0), sigmaX=1.5)
    sharpened = cv2.addWeighted(big, 1.5, blurred, -0.5, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)
