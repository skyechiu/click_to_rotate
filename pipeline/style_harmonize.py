"""
pipeline/style_harmonize.py
===========================
Stage ⑤ — composite the rotated object back into the stylized scene.

Two paths:

* **v1 — alpha-feather composite** (always available, <50 ms, no model).
  Preserves the original scene exactly; the rotated object is alpha-blended
  with a soft mask.  The seam between object and scene can show a hard cut
  in lighting / shadow.

* **v2 — diffusion-based style-aware harmonization** (this file's headline).
  Stable-Diffusion inpainting on a *seam band* around the object silhouette,
  conditioned on the scene's stylistic features via IP-Adapter.  The
  object interior (the rotated render) and the far background are kept
  pixel-exact; only the band that needs lighting / shadow / colour
  reconciliation is regenerated.

Algorithm (v2 — the four steps that match the paper outline):

    1. Rough alpha composite                   →  base_image
    2. Build seam mask                         =  dilated(silhouette) − eroded(silhouette)
    3. SD-1.5 inpaint conditioned on:
         · prompt        : "seamless lighting, integrated shadow"
         · ip_adapter    : style_reference  (the cyberpunk / ghibli scene itself)
         · image         : base_image
         · mask          : seam mask (feathered)
    4. Final blend: SD output ONLY inside the mask, original outside.
       Guarantees the object interior + far background are bit-exact.

Mac MPS notes
-------------
* fp32 by default on MPS — fp16 on MPS still has corner-case precision bugs
  in attention layers that show up as black tiles.  CUDA path uses fp16.
* `enable_attention_slicing()` + `enable_vae_tiling()` keep peak memory
  under ~6 GB for SD-1.5 inpaint at 512×512.
* The model and IP-Adapter weights download lazily on first call into
  ``cache/hf/``.  ~5 GB total.

Failure modes that fall back to v1 automatically:
* ``diffusers`` not installed  →  ImportError
* IP-Adapter weights not available  →  AttributeError on .load_ip_adapter
* MPS OOM  →  RuntimeError
* Any other diffusion-pipeline exception
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .common import CACHE_DIR, auto_device

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def harmonize_composite(
    scene_rgb: np.ndarray,
    rotated_rgba: np.ndarray,
    paste_bbox: tuple[int, int, int, int],
    use_diffusion: bool = False,
    style_reference: np.ndarray | None = None,
) -> np.ndarray:
    """Place ``rotated_rgba`` into ``scene_rgb`` at ``paste_bbox``.

    Parameters
    ----------
    scene_rgb : ``H × W × 3`` uint8 — the original stylized scene
    rotated_rgba : ``h × w × 4`` uint8 — the rendered, rotated object (with alpha)
    paste_bbox : (x0, y0, x1, y1) — where in the scene to place it
    use_diffusion : if True, run v2 (SD + IP-Adapter); else v1 alpha-feather
    style_reference : optional ``H × W × 3`` uint8 — IP-Adapter style anchor
        (default: the scene itself; this is what makes the band stylistically
        coherent with cyberpunk / ghibli / etc.)
    """
    if use_diffusion:
        try:
            return _diffusion_harmonize(
                scene_rgb, rotated_rgba, paste_bbox,
                style_reference if style_reference is not None else scene_rgb,
            )
        except Exception as e:    # noqa: BLE001
            logger.warning("v2 diffusion harmonize failed (%s) — falling back to v1.", e)

    return _alpha_composite(scene_rgb, rotated_rgba, paste_bbox)


# --------------------------------------------------------------------------- #
# v1 — alpha-feather composite (always works)
# --------------------------------------------------------------------------- #

def _alpha_composite(
    scene_rgb: np.ndarray,
    rotated_rgba: np.ndarray,
    paste_bbox: tuple[int, int, int, int],
    feather_px: int = 4,
) -> np.ndarray:
    x0, y0, x1, y1 = paste_bbox
    target_h, target_w = y1 - y0, x1 - x0
    if target_h <= 0 or target_w <= 0:
        return scene_rgb.copy()

    rotated_rs = cv2.resize(rotated_rgba, (target_w, target_h),
                            interpolation=cv2.INTER_LANCZOS4)
    rgb = rotated_rs[..., :3].astype(np.float32)
    alpha = rotated_rs[..., 3].astype(np.float32) / 255.0
    if feather_px > 0:
        ksize = feather_px * 2 + 1
        alpha = cv2.GaussianBlur(alpha, (ksize, ksize), feather_px)

    H, W = scene_rgb.shape[:2]
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x1, W), min(y1, H)
    rx0, ry0 = sx0 - x0, sy0 - y0
    rx1, ry1 = rx0 + (sx1 - sx0), ry0 + (sy1 - sy0)

    out = scene_rgb.astype(np.float32).copy()
    a = alpha[ry0:ry1, rx0:rx1, None]
    out[sy0:sy1, sx0:sx1] = (
        a * rgb[ry0:ry1, rx0:rx1] + (1.0 - a) * out[sy0:sy1, sx0:sx1]
    )
    return np.clip(out, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# v2 — diffusion harmonize (SD inpaint + IP-Adapter on the seam band)
# --------------------------------------------------------------------------- #

def _diffusion_harmonize(
    scene_rgb: np.ndarray,
    rotated_rgba: np.ndarray,
    paste_bbox: tuple[int, int, int, int],
    style_reference: np.ndarray,
    *,
    seam_dilate_px: int = 18,
    seam_erode_px: int = 4,
    feather_px: int = 5,
    inference_steps: int = 25,
    strength: float = 0.55,
    guidance_scale: float = 6.0,
    ip_adapter_scale: float = 0.7,
    work_size: int = 512,
    seed: int = 42,
) -> np.ndarray:
    """Style-aware harmonization via SD inpainting + IP-Adapter.

    The object interior and the far background are preserved bit-exactly;
    only the seam band is regenerated to reconcile lighting, shadow, and
    palette with the surrounding stylized scene.
    """
    import torch

    # ── Step 1 — rough alpha composite (gives the inpainter a structural prior)
    rough = _alpha_composite(scene_rgb, rotated_rgba, paste_bbox, feather_px=2)

    # ── Step 2 — build the seam-band mask
    seam_mask = _build_seam_mask(
        scene_shape=scene_rgb.shape[:2],
        rotated_rgba=rotated_rgba,
        paste_bbox=paste_bbox,
        dilate_px=seam_dilate_px,
        erode_px=seam_erode_px,
        feather_px=feather_px,
    )
    if int(seam_mask.sum()) < 100:    # nothing to harmonize
        logger.info("Seam mask empty → skipping diffusion, using v1.")
        return rough

    # ── Step 3 — work on a focused crop (saves time, keeps detail)
    crop_box = _expand_for_inpaint(seam_mask, scene_rgb.shape[:2], padding=64)
    cx0, cy0, cx1, cy1 = crop_box
    rough_crop = rough[cy0:cy1, cx0:cx1]
    mask_crop = seam_mask[cy0:cy1, cx0:cx1]

    # Resize to model's native res (square, padded)
    rough_pad, pad_meta = _pad_to_square(rough_crop, work_size)
    mask_pad, _ = _pad_to_square(mask_crop, work_size, fill=0)

    # ── Step 4 — load pipeline + run
    pipe = _get_inpaint_pipe()
    if pipe is None:
        logger.info("Inpaint pipeline unavailable → v1 fallback.")
        return rough

    # IP-Adapter: feed the FULL stylized scene (or user-provided ref) as style
    style_pil = Image.fromarray(style_reference).convert("RGB")
    pipe.set_ip_adapter_scale(ip_adapter_scale)

    generator = torch.Generator(device="cpu").manual_seed(seed)
    prompt = (
        "seamless integrated object, consistent lighting and shadow, "
        "matching color palette, harmonized scene"
    )
    negative = (
        "visible seam, hard edge, halo, mismatched lighting, color shift, "
        "duplicate, artifact, blur"
    )

    try:
        result = pipe(
            prompt=prompt,
            negative_prompt=negative,
            image=Image.fromarray(rough_pad).convert("RGB"),
            mask_image=Image.fromarray(mask_pad, "L"),
            ip_adapter_image=style_pil,
            num_inference_steps=inference_steps,
            strength=strength,
            guidance_scale=guidance_scale,
            generator=generator,
        ).images[0]
    except RuntimeError as e:
        logger.warning("Inpaint runtime error (%s) — v1 fallback.", e)
        return rough

    # Bring back to the original crop size, then to scene coordinates
    out_pad = np.array(result.convert("RGB"))
    out_crop = _unpad_from_square(out_pad, pad_meta)

    # ── Step 5 — composite: SD output INSIDE seam_mask, rough OUTSIDE
    final = rough.copy()
    sd_full = final.copy()
    sd_full[cy0:cy1, cx0:cx1] = out_crop
    m = (seam_mask.astype(np.float32) / 255.0)[..., None]
    blended = sd_full.astype(np.float32) * m + final.astype(np.float32) * (1.0 - m)
    return np.clip(blended, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Lazy pipeline loader
# --------------------------------------------------------------------------- #

@lru_cache(maxsize=1)
def _get_inpaint_pipe():
    """Lazy-load Stable Diffusion 1.5 inpaint with IP-Adapter style guidance.

    Returns ``None`` if any required dependency is missing — caller falls
    back to the alpha-composite path automatically.
    """
    try:
        import torch
        from diffusers import StableDiffusionInpaintPipeline, DPMSolverMultistepScheduler
    except ImportError as e:
        logger.info("diffusers not installed (%s) — v2 disabled.", e)
        return None

    device = auto_device()
    dtype = torch.float16 if device == "cuda" else torch.float32   # MPS = fp32

    candidates = [
        # Community-hosted mirrors of the original Runway inpaint checkpoint.
        "stable-diffusion-v1-5/stable-diffusion-inpainting",
        "runwayml/stable-diffusion-inpainting",
        "Lykon/dreamshaper-8-inpainting",
    ]
    pipe = None
    for repo in candidates:
        try:
            pipe = StableDiffusionInpaintPipeline.from_pretrained(
                repo,
                torch_dtype=dtype,
                safety_checker=None,
                requires_safety_checker=False,
                cache_dir=str(CACHE_DIR / "hf"),
                low_cpu_mem_usage=False,    # Mac MPS + Py 3.13 meta-tensor fix
            )
            logger.info("Loaded SD inpaint: %s", repo)
            break
        except Exception as e:    # noqa: BLE001
            logger.info("  inpaint repo %s unavailable (%s)", repo, e)
    if pipe is None:
        logger.warning("No SD inpaint checkpoint available — v2 disabled.")
        return None

    # Faster scheduler — DPM-Solver++ converges in ~20 steps
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

    # IP-Adapter — this is the key to style-aware harmonization.
    # It conditions denoising on a reference image's CLIP features, so
    # the inpainted band picks up the scene's cyberpunk / ghibli colour
    # and lighting palette without any text prompt engineering.
    try:
        pipe.load_ip_adapter(
            "h94/IP-Adapter",
            subfolder="models",
            weight_name="ip-adapter_sd15.safetensors",
        )
        logger.info("IP-Adapter loaded (h94/IP-Adapter · sd15).")
    except Exception as e:    # noqa: BLE001
        logger.warning("IP-Adapter unavailable (%s) — running inpaint without "
                       "style guidance.", e)
        # Pipeline still usable; .set_ip_adapter_scale will be a no-op.

    pipe.to(device)

    # Memory + speed tuning for Mac
    if device == "mps":
        pipe.enable_attention_slicing("max")
        try:
            pipe.enable_vae_tiling()
        except Exception:    # noqa: BLE001
            pass

    return pipe


# --------------------------------------------------------------------------- #
# Helpers — seam-band mask + square-pad/unpad for native model resolution
# --------------------------------------------------------------------------- #

def _build_seam_mask(
    scene_shape: tuple[int, int],
    rotated_rgba: np.ndarray,
    paste_bbox: tuple[int, int, int, int],
    *,
    dilate_px: int,
    erode_px: int,
    feather_px: int,
) -> np.ndarray:
    """Return ``H × W`` uint8 mask (0 / 255) of the seam band.

    Geometry: ``dilate(silhouette) − erode(silhouette)``, then feathered.
    The band sits *across* the object boundary, so the inpainter sees
    a strip of object pixels on the inside and a strip of scene pixels
    on the outside.  This is what tells SD what to harmonize between.
    """
    H, W = scene_shape
    x0, y0, x1, y1 = paste_bbox
    target_h, target_w = max(0, y1 - y0), max(0, x1 - x0)
    if target_h == 0 or target_w == 0:
        return np.zeros((H, W), dtype=np.uint8)

    # Place the rotated alpha into the scene canvas
    rgba_rs = cv2.resize(rotated_rgba, (target_w, target_h),
                         interpolation=cv2.INTER_LANCZOS4)
    silhouette = np.zeros((H, W), dtype=np.uint8)
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x1, W), min(y1, H)
    rx0, ry0 = sx0 - x0, sy0 - y0
    rx1, ry1 = rx0 + (sx1 - sx0), ry0 + (sy1 - sy0)
    silhouette[sy0:sy1, sx0:sx1] = (rgba_rs[ry0:ry1, rx0:rx1, 3] > 32).astype(np.uint8) * 255

    # Close small holes in the silhouette before doing morphology on it
    silhouette = cv2.morphologyEx(
        silhouette, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )

    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                      (dilate_px * 2 + 1, dilate_px * 2 + 1))
    k_ero = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                      (max(erode_px, 1) * 2 + 1, max(erode_px, 1) * 2 + 1))
    dilated = cv2.dilate(silhouette, k_dil)
    eroded = cv2.erode(silhouette, k_ero)
    band = cv2.subtract(dilated, eroded)

    if feather_px > 0:
        ks = feather_px * 2 + 1
        band = cv2.GaussianBlur(band, (ks, ks), feather_px)

    return band


def _expand_for_inpaint(
    seam_mask: np.ndarray,
    scene_hw: tuple[int, int],
    padding: int = 64,
) -> tuple[int, int, int, int]:
    """Tight bbox of the seam band, inflated by ``padding`` px (clamped to image)."""
    H, W = scene_hw
    ys, xs = np.where(seam_mask > 0)
    if xs.size == 0:
        return (0, 0, W, H)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0 = max(0, x0 - padding); y0 = max(0, y0 - padding)
    x1 = min(W, x1 + padding); y1 = min(H, y1 + padding)
    # SD wants multiples of 8
    x1 -= (x1 - x0) % 8
    y1 -= (y1 - y0) % 8
    return (x0, y0, x1, y1)


def _pad_to_square(arr: np.ndarray, size: int, fill: int = 255) -> tuple[np.ndarray, dict]:
    """Resize ``arr`` to fit in a ``size × size`` square, centred, with ``fill`` borders."""
    h, w = arr.shape[:2]
    k = size / max(h, w)
    new_w, new_h = int(round(w * k)), int(round(h * k))
    interp = cv2.INTER_AREA if k < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(arr, (new_w, new_h), interpolation=interp)

    if arr.ndim == 2:
        out = np.full((size, size), fill, dtype=arr.dtype)
    else:
        out = np.full((size, size, arr.shape[2]), fill, dtype=arr.dtype)
    ox = (size - new_w) // 2
    oy = (size - new_h) // 2
    out[oy:oy + new_h, ox:ox + new_w] = resized
    return out, {"size": size, "ox": ox, "oy": oy, "rw": new_w, "rh": new_h,
                 "orig_h": h, "orig_w": w}


def _unpad_from_square(arr: np.ndarray, meta: dict) -> np.ndarray:
    """Inverse of :func:`_pad_to_square`."""
    ox, oy = meta["ox"], meta["oy"]
    rw, rh = meta["rw"], meta["rh"]
    cropped = arr[oy:oy + rh, ox:ox + rw]
    return cv2.resize(cropped, (meta["orig_w"], meta["orig_h"]),
                      interpolation=cv2.INTER_LINEAR)


# --------------------------------------------------------------------------- #
# Save helper (used by the FastAPI server)
# --------------------------------------------------------------------------- #

def save_png(rgb: np.ndarray, path: Path | str) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(p)
    return str(p)


# --------------------------------------------------------------------------- #
# Smoke test — `python -m pipeline.style_harmonize scene.png object.png 100 100 400 400`
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 7:
        print("usage: style_harmonize.py <scene> <rotated_rgba> x0 y0 x1 y1")
        sys.exit(1)

    scene = np.array(Image.open(sys.argv[1]).convert("RGB"))
    rotated = np.array(Image.open(sys.argv[2]).convert("RGBA"))
    bbox = tuple(int(v) for v in sys.argv[3:7])

    out = harmonize_composite(scene, rotated, bbox, use_diffusion=True)
    save_png(out, "_v2_smoke.png")
    print("saved _v2_smoke.png")
