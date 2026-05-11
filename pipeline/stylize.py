"""
pipeline/stylize.py
===================
Stage ② / ③ — depth-conditioned style transfer.

Takes a photo + a style preset, returns a stylized version of the photo
that respects the original geometry (via ControlNet-Depth conditioning).
This is the "pick a style" step in the wizard.

Pipeline:
    photo                     →  Depth Anything V2 (via depth_adapter)
                                  ↓
                              depth map (the geometric anchor)
                                  ↓
    [SD-1.5 + ControlNet-Depth] (prompt + neg_prompt from styles.json)
                                  ↓
    stylized photo  (same geometry, different appearance)

Mac MPS notes
-------------
* SD 1.5 + ControlNet ~5 GB VRAM in fp32, ~2.5 GB in fp16.  fp32 on MPS
  for safety (fp16 attention has corner-case bugs).
* enable_attention_slicing + enable_vae_tiling for 8 GB Macs.
* ~30-45 s per style on M2.

Falls back gracefully if diffusers is not installed (returns the input
photo plus a warning, so the wizard still progresses).
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from .common import CACHE_DIR, ROOT, auto_device

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Compel — long-prompt + weighted prompt encoder
# --------------------------------------------------------------------------- #
# SD-1.5's CLIP text encoder hard-truncates at 77 tokens, AND diffusers
# treats parens like ((cyan blue)) as literal characters (not weights).
# Compel solves both:
#   - Chunks long prompts into 77-token windows, encodes each, concatenates
#     the resulting embeddings → arbitrary prompt length.
#   - Parses (())/[[]]/+/-/AND syntax as actual cross-attention weights
#     (multiplicative on the conditioning tensor).
#
# We import lazily and gracefully fall back to raw string prompts if
# compel isn't installed — the pipeline still runs, just with the old
# 77-token cap.

try:
    from compel import Compel, ReturnedEmbeddingsType
    _COMPEL_AVAILABLE = True
except ImportError:
    Compel = None  # type: ignore
    ReturnedEmbeddingsType = None  # type: ignore
    _COMPEL_AVAILABLE = False
    logger.info("compel not installed — falling back to 77-token raw prompts. "
                "Install with: pip install compel")

# Cache: one Compel wrapper per pipe instance (keyed by id(pipe) since
# the pipe itself is lru_cached, so id is stable per (mode, use_canny)).
_COMPEL_CACHE: dict[int, "Compel"] = {}


def _get_compel(pipe) -> "Compel | None":
    """Return a cached Compel wrapper for this pipe's tokenizer/text_encoder.

    Returns None if compel isn't installed or the pipe is missing the
    expected attributes — caller falls back to raw prompt strings.
    """
    if not _COMPEL_AVAILABLE:
        return None
    if not hasattr(pipe, "tokenizer") or not hasattr(pipe, "text_encoder"):
        return None
    key = id(pipe)
    cached = _COMPEL_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        compel = Compel(
            tokenizer=pipe.tokenizer,
            text_encoder=pipe.text_encoder,
            # Critical: don't silently truncate at 77. Chunk + concat instead.
            truncate_long_prompts=False,
            # SD-1.5 uses last_hidden_states (default for CLIP-L only models).
            # SDXL would need PENULTIMATE_HIDDEN_STATES_NON_NORMALIZED.
        )
        _COMPEL_CACHE[key] = compel
        logger.info("Compel wrapper initialised for pipe id=%d", key)
        return compel
    except Exception as e:    # noqa: BLE001
        logger.warning("Compel init failed (%s) — falling back to raw prompts.", e)
        return None


def _encode_prompts_compel(
    pipe, prompt: str, negative_prompt: str
) -> tuple | None:
    """Encode (prompt, negative_prompt) via compel into padded embeddings.

    Returns (prompt_embeds, negative_prompt_embeds) on success, or None
    if compel is unavailable / encoding fails (caller falls back).
    """
    compel = _get_compel(pipe)
    if compel is None:
        return None
    try:
        pos_embeds = compel(prompt)
        neg_embeds = compel(negative_prompt) if negative_prompt else compel("")
        # Pad to same token length so cross-attention shapes match.
        [pos_embeds, neg_embeds] = compel.pad_conditioning_tensors_to_same_length(
            [pos_embeds, neg_embeds]
        )
        logger.info("Compel encoded: pos=%s neg=%s",
                    tuple(pos_embeds.shape), tuple(neg_embeds.shape))
        return pos_embeds, neg_embeds
    except Exception as e:    # noqa: BLE001
        logger.warning("Compel encoding crashed (%s) — falling back to raw prompts.", e)
        return None


# --------------------------------------------------------------------------- #
# Caption sanitiser — strips material/colour/lighting adjectives
# --------------------------------------------------------------------------- #
# The scene caption (BLIP auto-caption, possibly edited by the user, possibly
# Claude-vision enhanced) is concatenated BEFORE the style prompt:
#
#     final_prompt = "{caption}, {style_prompt}"
#
# CLIP weighs early tokens slightly more, and ControlNet locks the wall /
# floor / furniture geometry from depth.  When the caption contains material
# words like "wooden coffee table", "paneled walls", "leather sofa" — or
# colour words like "beige walls", "white sofa" — these adjectives bleed
# into cross-attention at the locked geometric positions and OVERRIDE the
# style prompt's intended materials.
#
#   Caption  : "a living room with paneled walls and a wooden coffee table,
#               a fabric sofa, ... natural lighting from large windows"
#   Style    : "ISS-style space station interior, anodized aluminium and
#               brushed titanium panels with rivet detail, cool LED lighting"
#   Result   : warm beige paneled walls, wooden table — caption wins.
#
# Empirically observed on Space Station, Steampunk Workshop, The Shining
# (paper §5.6 / §5.8 cinematic case study).
#
# Fix: before concatenation, strip the caption down to its scene-anchoring
# core — room type, object types, spatial relations — and let the style
# prompt have full freedom over materials, colours, and lighting tone.

# Material-bearing adjectives (wood / leather / marble / brass / etc.)
_MATERIAL_ADJ_RE = re.compile(
    r"\b(?:"
    r"wood(?:en)?|panell?ed|"
    r"oak|pine|cherry|mahogany|teak|walnut|birch|bamboo|"
    r"leather|fabric|velvet|linen|silk|cotton|wool|woven|"
    r"upholstered|tufted|"
    r"marble|granite|travertine|stone|tiled?|ceramic|porcelain|terrazzo|"
    r"carpeted|carpet|rug|"
    r"metallic|brass|copper|bronze|iron|steel|aluminium|aluminum|chrome|"
    r"plastic|resin|acrylic|"
    r"glass|crystal|mirrored|"
    r"floral|striped|patterned|checkered|herringbone"
    r")\s+",
    re.IGNORECASE,
)

# Colour adjectives (only when modifying a following noun).
_COLOR_ADJ_RE = re.compile(
    r"\b(?:"
    r"white|black|beige|cream|ivory|tan|"
    r"grey|gray|silver|"
    r"brown|chocolate|chestnut|caramel|"
    r"navy|blue|cyan|teal|turquoise|"
    r"red|crimson|burgundy|maroon|scarlet|"
    r"green|olive|mint|sage|emerald|"
    r"yellow|gold|golden|amber|mustard|ochre|"
    r"orange|coral|peach|terracotta|"
    r"purple|violet|lavender|plum|"
    r"pink|rose|salmon"
    r")\s+(?=[a-z])",
    re.IGNORECASE,
)

# Lighting-tone descriptors that conflict with cinematic styles' own lighting.
_LIGHT_TONE_RE = re.compile(
    r"\b(?:natural|warm|cool|soft|harsh|bright|dim|dark|ambient|moody)\s+"
    r"(?=light(?:ing)?\b)",
    re.IGNORECASE,
)

# Cleanup passes — remove orphaned connectors left after stripping.
_DOUBLE_COMMA_RE = re.compile(r",\s*(?:,\s*)+")
_DOUBLE_SPACE_RE = re.compile(r"\s{2,}")
_TRAILING_CONN_RE = re.compile(
    r"\s+(?:and|with|on|in|of|from|under|behind|above|below)\s*(?=,|$)",
    re.IGNORECASE,
)


def _sanitise_caption(caption: str) -> str:
    """Strip material / colour / lighting-tone adjectives from a caption.

    Leaves scene type, object names, spatial relations, and counts intact
    so the prompt still anchors *what* the scene is, just not *how it
    looks* — the style prompt owns appearance.
    """
    if not caption:
        return ""
    s = caption
    # Run lighting/material/colour passes to convergence — single pass
    # misses stacked adjectives like "warm natural lighting" because the
    # first match strips "natural " leaving "warm lighting" but the regex
    # has already advanced past "warm".
    for _ in range(4):
        prev = s
        s = _LIGHT_TONE_RE.sub("", s)
        s = _MATERIAL_ADJ_RE.sub("", s)
        s = _COLOR_ADJ_RE.sub("", s)
        if s == prev:
            break
    s = _TRAILING_CONN_RE.sub("", s)
    s = _DOUBLE_COMMA_RE.sub(", ", s)
    s = _DOUBLE_SPACE_RE.sub(" ", s)
    return s.strip(" ,.")


# --------------------------------------------------------------------------- #
# Style presets (loaded from JSON)
# --------------------------------------------------------------------------- #

PRESETS_PATH = ROOT / "presets" / "styles.json"


@lru_cache(maxsize=1)
def _load_presets() -> dict:
    if not PRESETS_PATH.exists():
        logger.warning("styles.json not found at %s", PRESETS_PATH)
        return {"styles": [], "guidance_scale": 7.5, "num_inference_steps": 25,
                "controlnet_default_scale": 1.4}
    return json.loads(PRESETS_PATH.read_text(encoding="utf-8"))


def list_styles() -> list[dict]:
    """Return the list of available style presets — for the UI gallery.

    Filters out any non-style entries (e.g. ``{"_section": "..."}`` markers
    we use inside styles.json to visually group categories — those have no
    `id` field and would crash the frontend gallery if returned).
    """
    return [s for s in _load_presets().get("styles", [])
            if isinstance(s, dict) and "id" in s]


def get_style(style_id: str) -> dict | None:
    for s in list_styles():
        if s["id"] == style_id:
            return s
    return None


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def stylize_image(
    photo_rgb: np.ndarray,
    style_id: str,
    seed: int = 42,
    out_size: int | None = None,
    *,
    mode: str = "img2img",            # ★ img2img preserves object identity
                                       #   (sofa stays sofa, computer stays computer)
                                       #   while depth-CN preserves spatial layout.
                                       #   txt2img + depth-only loses object semantics
                                       #   entirely → model fills depth shape with
                                       #   prompt-driven hallucinations.
    structure_strength: float = 0.55, # img2img denoising strength (0=no change,
                                       #   1=ignore original).  Default 0.55 keeps
                                       #   recognisable scene while letting style
                                       #   come through clearly.
    use_canny: bool = False,          # off by default — depth alone is enough
                                       #   when img2img init is providing identity.
    upscale_factor: int = 1,
    # Bumped 512 → 768.  SD-1.5 was trained at 512, but generates cleanly
    # up to ~768 for indoor scenes (further than that the model loses
    # composition coherence).  768 gives ~2.25× more pixel detail than
    # 512 with no quality loss; the user's "stylized output too blurry"
    # complaint maps directly to 512px being below modern monitor density.
    base_size: int = 768,
    progress_cb=None,
    cached_depth: np.ndarray | None = None,
    scene_hint: str = "",
) -> tuple[np.ndarray, dict]:
    """Apply a style preset, conditioned on the photo's depth + edges.

    Defaults reflect the boundary-preserving setup:
      * img2img mode (original image as init) — keeps geometry pixel-faithful
      * Canny ControlNet on top of Depth ControlNet — locks edges in place
      * 512px base, upscale x1 (caller decides whether to bump to 2/4)

    Parameters
    ----------
    photo_rgb : (H, W, 3) uint8
    style_id : str
    seed : int
    out_size : int | None — final cap on max side after upscaling
    mode : "txt2img" or "img2img"
    structure_strength : float in [0, 1] — img2img "transformation extent".
        0.0 = no change at all, 1.0 = ignore original (≈ txt2img)
    use_canny : bool — enable Canny ControlNet (multi-CN)
    upscale_factor : 1, 2, 4 — post-process upscaler
    base_size : int — generation resolution before upscale

    Returns
    -------
    stylized_rgb, info
    """
    import time
    t0 = time.perf_counter()

    style = get_style(style_id)
    if style is None:
        raise ValueError(f"Unknown style_id: {style_id}")

    if progress_cb: progress_cb("loading_depth", 0, 0)

    # 1. Estimate depth (or reuse one already computed for this image)
    depth = _depth_for_stylize(photo_rgb, cached_depth=cached_depth)

    if progress_cb: progress_cb("loading_pipeline", 0, 0)

    # 2. Pick generation pipeline based on mode + multi-CN preference
    pipe = _get_pipe(mode=mode, use_canny=use_canny)
    if pipe is None:
        logger.warning("Stylize fallback: returning input unmodified.")
        return photo_rgb, {
            "style": style, "mode": mode, "use_canny": use_canny,
            "upscale": 1, "fallback": True,
            "elapsed_s": time.perf_counter() - t0,
        }

    cfg = _load_presets()
    H, W = photo_rgb.shape[:2]

    # Generate at base_size, preserving aspect ratio
    if base_size:
        scale = base_size / max(H, W)
        gen_w = int(round(W * scale / 8) * 8)
        gen_h = int(round(H * scale / 8) * 8)
    else:
        gen_w = (W // 8) * 8
        gen_h = (H // 8) * 8

    photo_pil = Image.fromarray(photo_rgb).resize((gen_w, gen_h),
                                                    Image.LANCZOS)
    depth_pil = _depth_to_controlnet_input(depth, (gen_w, gen_h))
    cn_images = [depth_pil]
    cn_scales = [style.get("controlnet_scale",
                            cfg.get("controlnet_default_scale", 1.4))]
    if use_canny:
        canny_pil = _canny_controlnet_input(photo_rgb, (gen_w, gen_h))
        cn_images.append(canny_pil)
        # 0.70 sweet spot: holds specific-object silhouettes (wine bottles,
        # picture frames, lamps) without being so tight that all styles
        # converge.  Combine with strength≈0.78 (Bold preset) for max
        # differentiation while still preserving recognisable objects.
        cn_scales.append(0.70)


    import torch
    generator = torch.Generator(device="cpu").manual_seed(seed)

    n_steps = cfg.get("num_inference_steps", 10)

    # ------------------------------------------------------------------
    # Map the "Restyle intensity" slider to *actual* diffusion knobs.
    # ------------------------------------------------------------------
    # img2img mode (default): `structure_strength` is fed directly to
    # the pipeline as the denoising strength.  The original photo is the
    # init image, so:
    #   strength=0.50 (Subtle)   → 50% denoise → light style overlay,
    #                                full content fidelity
    #   strength=0.70 (Balanced) → 70% denoise → strong restyle,
    #                                content recognisable
    #   strength=0.82 (Bold)     → 82% denoise → near-complete restyle,
    #                                some content drift acceptable
    # We also lower CN scale slightly so styles can breathe without
    # hugging depth so tightly that all 3 chips converge.
    #
    # txt2img mode (advanced): no `strength` parameter; we synthesise
    # an intensity feel via combined (CN scale, CFG) tuning instead.
    base_cfg = float(cfg.get("guidance_scale", 7.5))
    if mode == "img2img":
        # Use full CN scale from styles.json — in img2img mode each style's
        # character comes from the *strength* parameter (denoise %), not
        # from weakening depth.  Trimming CN scale here was making depth
        # too lax and small-room layouts started drifting (microwave moves,
        # sink disappears, walls re-shaped).  Keep depth strict; rely on
        # strength to give Subtle/Balanced/Bold their differentiation.
        cn_scales = [round(float(s), 3) for s in cn_scales]
        cfg_call = base_cfg
        logger.info("img2img: strength=%.2f cfg=%.2f cn_scales=%s",
                    structure_strength, cfg_call, cn_scales)
    else:    # txt2img
        s_clamped = max(0.50, min(0.95, float(structure_strength)))
        cn_mult  = 1.35 + (s_clamped - 0.50) / 0.35 * (0.65 - 1.35)
        cfg_call = 6.0  + (s_clamped - 0.50) / 0.35 * (9.5  - 6.0)
        cn_scales = [round(float(s) * cn_mult, 3) for s in cn_scales]
        logger.info("txt2img intensity mapping: strength=%.2f → "
                    "cn_mult=%.2f cfg=%.2f cn_scales=%s",
                    s_clamped, cn_mult, cfg_call, cn_scales)

    # Universal anti-distortion negative — appended to every style's own
    # negative_prompt.  Stops the "melted wood grain swirl" failure mode
    # at high strength when img2img loses the original surface texture.
    universal_neg = ("distorted geometry, deformed, melted surfaces, warped, "
                     "swirly texture, oversaturated, blown-out highlights, "
                     "chromatic aberration, abstract, painterly, low quality")
    style_neg = (style.get("negative_prompt", "") + ", " + universal_neg).strip(", ")

    # NOTE: We deliberately do NOT pass a per-step callback to the
    # ControlNet img2img pipeline.  The newer `callback_on_step_end`
    # signature is incompatible with the timestep bookkeeping that
    # img2img+strength uses, causing IndexError 19/19 on the first
    # invocation in some diffusers versions.  Phase-level progress
    # (handled by progress_cb here, before/after the pipe call) is
    # plenty for the UI.

    # Anchor the prompt to the actual scene if a caption is provided.
    # Without this, "Cyberpunk neon" renders as a generic neon corridor
    # regardless of whether the input is a kitchen, bathroom, or office.
    # With "a kitchen counter with sink and cabinets, Cyberpunk neon",
    # the model knows to render a *cyberpunk kitchen*.
    final_prompt = style["prompt"]
    scene_hint_raw = (scene_hint or "").strip().rstrip(".,").lower()
    # Sanitise: strip material/colour/lighting adjectives that bleed into
    # cross-attention and override the style prompt (see module-level
    # docstring on _sanitise_caption).  Caption keeps its scene-anchoring
    # role (room type, objects, spatial layout) but loses its appearance
    # claims so the style prompt has full freedom over materials.
    scene_hint_clean = _sanitise_caption(scene_hint_raw)
    if scene_hint_clean:
        final_prompt = f"{scene_hint_clean}, {final_prompt}"
        if scene_hint_clean != scene_hint_raw:
            logger.info("Caption sanitised: %r → %r",
                        scene_hint_raw, scene_hint_clean)
        else:
            logger.info("Prompt anchored with scene caption: %r",
                        scene_hint_clean)

    # Caption-length adaptive strength boost (img2img only).
    # ─────────────────────────────────────────────────────
    # A long, specific caption produces a dense CLIP embedding that
    # pulls the model strongly toward the described scene at every
    # cross-attention step.  In practice this means the user can push
    # `structure_strength` higher without losing the scene identity:
    #
    #     short caption  ("a sofa")             → 0.70 already too wild
    #     long caption   ("a teal upholstered                 → 0.85 still keeps
    #                     loveseat with two pillows...")        scene faithful
    #
    # We approximate this by giving long captions a small strength
    # boost (up to +0.06) so each style's recommended_strength gets
    # an automatic bump when the user (or BLIP) wrote rich detail.
    # Caps at 0.85 — past that, even strong prompts can't anchor.
    if mode == "img2img" and scene_hint_clean:
        n_tokens = len(scene_hint_clean.split())
        # n_tokens >= 18 → +0.06 boost; n_tokens <= 6 → 0; linear in between
        boost = max(0.0, min(1.0, (n_tokens - 6) / 12.0)) * 0.06
        if boost > 0.005:
            new_strength = min(0.95, structure_strength + boost)
            logger.info("Caption-length boost: %d tokens → +%.3f → "
                        "strength %.2f → %.2f",
                        n_tokens, boost, structure_strength, new_strength)
            structure_strength = new_strength

    # ── Encode prompts via Compel (handles >77 tokens + (()) weights) ──
    # If compel is installed and encoding succeeds, pass prompt_embeds /
    # negative_prompt_embeds (the long-form path).  Otherwise fall back to
    # raw string prompts which the diffusers pipeline will silently
    # truncate at 77 tokens — same as before.
    encoded = _encode_prompts_compel(pipe, final_prompt, style_neg)
    if encoded is not None:
        pos_embeds, neg_embeds = encoded
        common_kwargs = dict(
            prompt_embeds=pos_embeds,
            negative_prompt_embeds=neg_embeds,
            num_inference_steps=n_steps,
            guidance_scale=cfg_call,
            controlnet_conditioning_scale=cn_scales,
            generator=generator,
        )
    else:
        common_kwargs = dict(
            prompt=final_prompt,
            negative_prompt=style_neg,
            num_inference_steps=n_steps,
            guidance_scale=cfg_call,
            controlnet_conditioning_scale=cn_scales,
            generator=generator,
        )

    if progress_cb: progress_cb("denoising", 0, n_steps)

    # Free MPS / CUDA memory before the call so we have headroom.
    _free_gpu_memory()

    # Belt and braces against the MPS "view size not compatible with stride"
    # bug: re-encode the PIL into a fresh RGB copy so any upstream
    # non-contiguous tensor view is dropped before the VAE encoder sees it.
    try:
        photo_pil = Image.fromarray(
            np.asarray(photo_pil.convert("RGB"), order="C")).copy()
    except Exception:    # noqa: BLE001
        pass

    def _run_pipe(p, ctrl_imgs, ctrl_scales):
        kw = dict(common_kwargs)
        # Diffusers single-ControlNet pipelines require a scalar float for
        # `controlnet_conditioning_scale`; multi-CN pipelines require a list.
        # Unwrap to match the actual pipeline shape.
        if isinstance(ctrl_imgs, list) and len(ctrl_imgs) == 1:
            ctrl_imgs = ctrl_imgs[0]
        if isinstance(ctrl_scales, list):
            if len(ctrl_scales) == 1:
                ctrl_scales = float(ctrl_scales[0])
            else:
                ctrl_scales = [float(s) for s in ctrl_scales]
        else:
            ctrl_scales = float(ctrl_scales)
        kw["controlnet_conditioning_scale"] = ctrl_scales
        if mode == "img2img":
            return p(
                image=photo_pil,
                control_image=ctrl_imgs,
                strength=structure_strength,
                **kw,
            ).images[0]
        return p(image=ctrl_imgs, **kw).images[0]

    result = None
    err_first = None
    try:
        result = _run_pipe(pipe, cn_images, cn_scales)
    except Exception as e:
        import traceback
        err_first = f"{type(e).__name__}: {str(e)[:200]}"
        logger.warning("Primary pipe crashed (use_canny=%s):\n%s",
                       use_canny, traceback.format_exc())
        _free_gpu_memory()

        # Auto-retry: if multi-CN failed, try depth-only.  This is the
        # most common Mac-MPS-breaking case — multi-ControlNet img2img
        # has been flaky across diffusers versions.
        if use_canny and len(cn_images) > 1:
            try:
                fallback_pipe = _get_pipe(mode=mode, use_canny=False)
                if fallback_pipe is not None:
                    logger.info("Retry with depth-only ControlNet…")
                    result = _run_pipe(fallback_pipe, cn_images[0], cn_scales[0])
                    logger.info("Depth-only retry succeeded.")
            except Exception as e2:
                logger.warning("Depth-only retry also failed:\n%s",
                               traceback.format_exc())

    if result is None:
        return photo_rgb, {
            "style": style, "mode": mode, "use_canny": use_canny,
            "upscale": 1, "fallback": True,
            "fallback_reason": err_first or "unknown error",
            "elapsed_s": time.perf_counter() - t0,
        }
    _free_gpu_memory()

    out = np.array(result.convert("RGB"))
    if progress_cb: progress_cb("denoising_done", n_steps, n_steps)

    # 3. Optional upscale
    if upscale_factor > 1:
        if progress_cb: progress_cb("upscaling", 0, 0)
        try:
            from .upscale import upscale_image
            out, _ = upscale_image(out, factor=upscale_factor,
                                   prompt=style["prompt"],
                                   use_diffusion=True)
        except Exception as e:    # noqa: BLE001
            logger.warning("Upscale failed (%s) — keeping base size.", e)

    if out_size is not None and max(out.shape[:2]) > out_size:
        scale = out_size / max(out.shape[:2])
        new_w = int(out.shape[1] * scale); new_h = int(out.shape[0] * scale)
        out = np.array(Image.fromarray(out).resize((new_w, new_h),
                                                     Image.LANCZOS))

    if progress_cb: progress_cb("done", n_steps, n_steps)

    return out, {
        "style": style, "mode": mode, "use_canny": use_canny,
        "upscale": upscale_factor, "fallback": False,
        "elapsed_s": time.perf_counter() - t0,
        "gen_size": [gen_w, gen_h],
        "out_size": list(out.shape[:2][::-1]),
        "steps_total": n_steps,
    }


# --------------------------------------------------------------------------- #
# Lazy pipeline loader
# --------------------------------------------------------------------------- #

def _free_gpu_memory():
    """Release MPS / CUDA caches so the next SD call has headroom."""
    try:
        import torch, gc
        gc.collect()
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            try:
                torch.mps.empty_cache()
            except Exception:    # noqa: BLE001
                pass
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


@lru_cache(maxsize=4)
def _get_pipe(mode: str = "img2img", use_canny: bool = True):
    """Lazy-load the right SD-1.5 pipeline variant for the requested mode.

    Returns None if diffusers/weights are unavailable.

    The cached key (mode, use_canny) means switching mode at runtime only
    triggers one extra load; afterward both pipelines stay warm.
    """
    try:
        import torch
        from diffusers import (
            StableDiffusionControlNetPipeline,
            StableDiffusionControlNetImg2ImgPipeline,
            ControlNetModel,
            DPMSolverMultistepScheduler,
        )
        try:
            from diffusers import UniPCMultistepScheduler
        except ImportError:
            UniPCMultistepScheduler = None
    except ImportError as e:
        logger.info("diffusers not installed (%s) — stylize disabled.", e)
        return None

    device = auto_device()
    dtype = torch.float16 if device == "cuda" else torch.float32

    # Load ControlNet(s).
    # low_cpu_mem_usage=False sidesteps the "Cannot copy out of meta tensor"
    # error that hits Python 3.13 + diffusers on Mac MPS.
    controlnets = []
    try:
        cn_depth = ControlNetModel.from_pretrained(
            "lllyasviel/control_v11f1p_sd15_depth",
            torch_dtype=dtype,
            cache_dir=str(CACHE_DIR / "hf"),
            low_cpu_mem_usage=False,
        )
        controlnets.append(cn_depth)
    except Exception as e:    # noqa: BLE001
        logger.warning("ControlNet-Depth load failed: %s", e)
        return None

    if use_canny:
        try:
            cn_canny = ControlNetModel.from_pretrained(
                "lllyasviel/control_v11p_sd15_canny",
                torch_dtype=dtype,
                cache_dir=str(CACHE_DIR / "hf"),
                low_cpu_mem_usage=False,
            )
            controlnets.append(cn_canny)
        except Exception as e:    # noqa: BLE001
            logger.warning("ControlNet-Canny load failed (%s) — using depth only.", e)
            controlnets = [controlnets[0]]

    # Priority order: realism-focused fine-tunes first (Realistic Vision is
    # what user's old spatial_synthesis pipeline used and produced best
    # quality on indoor scenes), then community SD 1.5 mirrors as fallback.
    base_candidates = [
        "SG161222/Realistic_Vision_V5.1_noVAE",
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "runwayml/stable-diffusion-v1-5",
        "Lykon/dreamshaper-8",
    ]
    PipeCls = (StableDiffusionControlNetImg2ImgPipeline
               if mode == "img2img" else StableDiffusionControlNetPipeline)
    cn_arg = controlnets if len(controlnets) > 1 else controlnets[0]

    pipe = None
    for repo in base_candidates:
        try:
            pipe = PipeCls.from_pretrained(
                repo,
                controlnet=cn_arg,
                torch_dtype=dtype,
                safety_checker=None,
                requires_safety_checker=False,
                cache_dir=str(CACHE_DIR / "hf"),
                low_cpu_mem_usage=False,    # Mac MPS + Py 3.13 meta-tensor fix
            )
            logger.info("Loaded SD-1.5 (%s, %d ControlNets): %s",
                         mode, len(controlnets), repo)
            break
        except Exception as e:    # noqa: BLE001
            logger.info("  base SD repo %s unavailable (%s)", repo, e)
    if pipe is None:
        return None

    # Scheduler choice: prefer UniPC, fall back to DPM-Solver++.
    #
    # WHY UniPC:
    # DPM-Solver++ Multistep has a known off-by-one bug in img2img mode when
    # `strength` ≥ ~0.75.  Concretely, the scheduler builds an N-element
    # sigma array but then tries to read `sigmas[N]` in the last solver
    # step → `IndexError: index 19 is out of bounds for dimension 0
    # with size 19` (with N=19 because num_inference_steps=18 + 1 final).
    # UniPC (Zhao et al. 2023, NeurIPS) is the modern successor — same
    # quality, faster convergence, and zero sigma-array edge cases.  This
    # is also what HuggingFace recommends as default for SD-1.5 today.
    #
    # We keep DPM-Solver++ as a fallback in case the user's diffusers is
    # old enough to not have UniPC (pre-0.18 or so).  Either scheduler
    # produces near-identical visual quality at our 18-step config.
    scheduler_set = False
    if UniPCMultistepScheduler is not None:
        try:
            pipe.scheduler = UniPCMultistepScheduler.from_config(
                pipe.scheduler.config
            )
            scheduler_set = True
            logger.info("Scheduler: UniPCMultistepScheduler (img2img-stable)")
        except Exception as e:    # noqa: BLE001
            logger.warning("UniPC init failed (%s) — falling back to DPM-Solver++.", e)
    if not scheduler_set:
        try:
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                pipe.scheduler.config,
                algorithm_type="dpmsolver++",
            )
            logger.info("Scheduler: DPMSolverMultistepScheduler (dpmsolver++)")
        except Exception as e:    # noqa: BLE001
            logger.warning("DPM-Solver++ init failed (%s) — using model default.", e)
    pipe.to(device)
    if device == "mps":
        pipe.enable_attention_slicing("max")
        # MPS + newer diffusers raise a non-contiguous tensor RuntimeError
        # inside the tiled VAE encoder (see VAE _tiled_encode →
        # encoder.conv_in → F.conv2d "view size is not compatible with
        # input tensor's size and stride").  Disabling VAE tiling forces
        # the encoder onto a single contiguous tensor and the error goes
        # away.  Memory cost is acceptable at 768 px on a 16 GiB Mac.
        try:
            pipe.vae.disable_tiling()
        except Exception:    # noqa: BLE001
            pass
        try:
            pipe.vae.disable_slicing()
        except Exception:    # noqa: BLE001
            pass
    return pipe


# Backwards-compat alias for existing callers
def _get_controlnet_pipe():
    return _get_pipe(mode="txt2img", use_canny=False)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _depth_for_stylize(rgb: np.ndarray,
                        cached_depth: np.ndarray | None = None) -> np.ndarray:
    """Get a high-quality depth map for ControlNet conditioning.

    If `cached_depth` is supplied (e.g. from the /api/depth step's session
    cache) it is used directly — depth is the same regardless of which
    style is being rendered, so we should never recompute it 3 times when
    the user picks 3 styles.

    Otherwise we cascade through Depth Anything V2 sizes:
        large → base → small → gradient-fallback
    Large gives noticeably better small-object discrimination on cluttered
    indoor scenes (the original reason for upgrading); base/small are
    fallbacks if Large can't load (low memory, no internet).
    """
    if cached_depth is not None:
        return cached_depth.astype(np.float32)
    from .lift_to_splat import estimate_depth_best_effort
    depth, size_used = estimate_depth_best_effort(
        rgb, preferred_sizes=("large", "base", "small")
    )
    logger.info("stylize depth: model=%s shape=%s range=[%.3f, %.3f]",
                size_used, depth.shape, depth.min(), depth.max())
    return depth


def _depth_to_controlnet_input(depth: np.ndarray, size: tuple[int, int]) -> Image.Image:
    """Normalise depth to [0, 1], invert (closer = brighter), 3-channel uint8 PIL."""
    d = depth.astype(np.float32)
    d_min, d_max = float(d.min()), float(d.max())
    if d_max - d_min < 1e-6:
        d_norm = np.full_like(d, 0.5)
    else:
        d_norm = (d - d_min) / (d_max - d_min)
    # ControlNet-Depth expects "near = bright" convention
    d_norm = 1.0 - d_norm
    d_uint8 = (d_norm * 255).astype(np.uint8)
    pil = Image.fromarray(np.stack([d_uint8] * 3, axis=-1)).resize(size)
    return pil


def _canny_controlnet_input(rgb: np.ndarray, size: tuple[int, int]) -> Image.Image:
    """Canny edges of the photo as ControlNet input — locks object boundaries."""
    import cv2
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blurred, 80, 200)    # auto thresholds work well for indoor
    pil = Image.fromarray(np.stack([edges] * 3, axis=-1)).resize(size)
    return pil
