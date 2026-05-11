"""
server.py
=========
FastAPI backend for click_to_rotate.

Endpoints
---------
GET   /                      → static/index.html
GET   /static/*              → static assets
GET   /api/health            → device + which models loaded
POST  /api/upload            → upload a stylized scene image
POST  /api/click             → SAM2 click → mask + bbox
POST  /api/lift              → mask → 3D Gaussian Splat (.splat) file
GET   /splat/{image_id}.splat → serve the generated splat for the viewer
POST  /api/harmonize         → composite a rotated render back into the scene

Run:  python server.py
Then: open http://127.0.0.1:8000
"""

from __future__ import annotations

# MPS fallback MUST be set before any module that transitively imports
# torch.  We set it as the very first non-future statement so it lands
# before numpy/fastapi/pipeline imports — any of which may pull torch.
# Without this, SD-inpaint ops like .view() on non-contiguous tensors
# raise on MPS and /api/erase silently falls back to OpenCV TELEA (which
# just blurs the masked region — the "mosaic where a sofa should be").
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
# Disable upper-bound checks on MPS memory which sometimes block
# diffusers from allocating its largest intermediate tensors on M1/M2.
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")

import base64
import io
import logging
import secrets
from pathlib import Path
from typing import Any

import numpy as np

# Register HEIC/HEIF decoder so iPhone photos upload directly without
# the user having to manually convert them to JPEG first.  pillow-heif
# is optional — if it's not installed, HEIC uploads will fail with a
# clear error message and we fall back to PIL's built-in formats only.
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass    # HEIC uploads will fail with PIL's default error
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

# HEIC / HEIF support — iPhone's default capture format.  PIL doesn't
# decode HEIC out of the box; pillow-heif registers an opener so
# Image.open() handles .heic/.heif transparently.  Wrapped in try/except
# so the server still starts if the package isn't installed (we just
# can't accept HEIC uploads in that case).  Install via:
#     pip install pillow-heif --break-system-packages
try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
    _HEIF_OK = True
except Exception as _heif_err:    # noqa: BLE001
    _HEIF_OK = False
    _HEIF_IMPORT_ERR = repr(_heif_err)

from pipeline.common import CACHE_DIR, ROOT, SCRATCH, auto_device
from pipeline.click_segment import click_to_candidates, auto_detect_objects
from pipeline.object_isolate import isolate_object
from pipeline.lift_to_splat import lift_to_splat
from pipeline.lift_to_splat_v2 import lift_to_splat_v2
from pipeline.style_harmonize import harmonize_composite
from pipeline.granularity import interpolate_levels
from pipeline import stylize as stylize_mod
from pipeline.erase import erase_object
from pipeline.replace import replace_object
from pipeline.classify import classify_clicked_object
from pipeline import caption as caption_mod

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
log = logging.getLogger("server")

# ──────────────────────────────────────────────────────────────────────────
# Memory hygiene utilities
# ──────────────────────────────────────────────────────────────────────────
# The full ML stack (Depth Anything V2 + BLIP-Large + SD-1.5 + ControlNet
# + Realistic Vision + SAM 2 + TripoSR + Compel + LaMa) parks ~10 GB of
# resident memory after a single full pass through the pipeline.  On a
# 16 GB Mac that's enough — combined with Chrome, Cursor, Claude Desktop,
# Cloudflared, and an SSH tunnel — to push the system into swap and
# trigger the spinning beach-ball lockup we hit twice in a row.
#
# Three-pronged fix:
#   1. LIGHTWEIGHT=1 env var → skip heavy import side-effects so the
#      front-end / paper / CSS work can run without paying the model tax.
#      Endpoints that need the skipped models return a clear 503.
#   2. _release_caches() called after every heavy endpoint (lift /
#      stylize / erase / replace) → torch.mps.empty_cache() + gc.collect()
#      reclaims MPS metal-side buffers that PyTorch otherwise hoards.
#   3. POST /api/release_models → on-demand "drop everything" reset that
#      the front-end (or curl, or just typing it in the address bar) can
#      hit when the user wants the Mac back.
LIGHTWEIGHT = os.environ.get("LIGHTWEIGHT", "0") == "1"
if LIGHTWEIGHT:
    log.warning(
        "LIGHTWEIGHT=1 — heavy ML endpoints (lift / stylize / erase / "
        "replace / classify / caption / depth) will return 503.  "
        "Front-end, hero examples, and static assets work normally.  "
        "Unset LIGHTWEIGHT and restart for full ML stack.")


def _release_caches() -> None:
    """Drop any cached intermediate tensors and force Python GC.

    Called at the end of heavy endpoints so the Mac's resident set
    doesn't grow monotonically across multiple lifts in one session.
    Safe to call regardless of which backend (CPU / MPS / CUDA) is in
    use — each branch silently no-ops when the backend isn't present.
    """
    import gc
    gc.collect()
    try:
        import torch
        if hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:    # noqa: BLE001 — best-effort
        pass


def _release_all_models() -> dict[str, Any]:
    """Drop every cached model singleton across the pipeline modules.

    Each pipeline module caches its loaded model in a module-level global
    (e.g. ``stylize._pipe``, ``caption._BLIP``, ``click_segment._SAM``).
    We poke at those globals by name so re-import isn't required — the
    next call to the corresponding endpoint will re-load on demand.

    Returns a dict of {module: was_loaded} so the front-end can show
    which models actually got released.
    """
    import gc
    released: dict[str, bool] = {}
    # (module, attribute_name) pairs.  Add new ones here as pipeline
    # modules grow.  Missing attrs are ignored — graceful degradation.
    targets = [
        ("pipeline.stylize",        ["_pipe", "_PIPE", "PIPE", "_compel"]),
        ("pipeline.caption",        ["_BLIP", "_blip", "BLIP", "_processor"]),
        ("pipeline.click_segment",  ["_SAM", "_sam", "SAM", "_predictor"]),
        ("pipeline.lift_to_splat",  ["_TSR", "_tsr", "TSR_MODEL", "_model"]),
        ("pipeline.classify",       ["_CLIP", "_clip", "CLIP_MODEL"]),
        ("pipeline.erase",          ["_LAMA", "_lama", "LAMA"]),
        ("pipeline.replace",        ["_PIPE", "_pipe", "PIPE"]),
    ]
    import sys
    for mod_name, attrs in targets:
        m = sys.modules.get(mod_name)
        if m is None:
            continue
        for a in attrs:
            if hasattr(m, a) and getattr(m, a) is not None:
                setattr(m, a, None)
                released[f"{mod_name}.{a}"] = True
    gc.collect()
    _release_caches()
    return released

# In-memory image registry (keep things simple — no DB for the demo).
# Each entry: {"rgb": np.ndarray, "name": str, "splat_path": Path | None}
SESSIONS: dict[str, dict[str, Any]] = {}

# Undo stack cap — beyond this we drop the oldest snapshot to bound memory.
# A 1313x2000 RGB takes ~7.5 MB; 8 snapshots ≈ 60 MB per session, acceptable.
MAX_HISTORY = 8


def _push_history(sess: dict) -> None:
    """Push the current ``rgb`` snapshot onto the undo stack BEFORE a
    destructive op (erase / replace / use_stylized).  Capped at
    ``MAX_HISTORY``; older entries are dropped FIFO."""
    if "history" not in sess:
        sess["history"] = []
    sess["history"].append(sess["rgb"].copy())
    if len(sess["history"]) > MAX_HISTORY:
        sess["history"] = sess["history"][-MAX_HISTORY:]
    log.info("history push: stack depth = %d", len(sess["history"]))


# --------------------------------------------------------------------------- #
# Mood category — colour-grade post-processing LUTs                            #
# --------------------------------------------------------------------------- #
# Why these exist: Mood styles (Candlelit / Moonlit / Rainy / Foggy / Snowy /
# Blue Hour) at strength 0.55 + CN 1.3 reliably PRESERVE FURNITURE but only
# weakly transform GLOBAL LIGHTING.  On an already-uniformly-lit input the
# six Mood candidates render near-identically.  This is documented in paper
# §5.8 as a known limitation of img2img relighting.  IC-Light (lllyasviel,
# NeurIPS 2024) is the proper fix and is listed as future work.
#
# As a pragmatic deterministic fallback we apply a per-mood colour-grade
# matrix after stylize_image() returns.  The grade does not pretend to be
# physically correct relighting — it is honest colour grading, parallel to
# how a film colourist applies a LUT in DaVinci Resolve.  The paper records
# this as a "post-processing fallback" rather than a prompt-engineering win.
#
# Each LUT receives the SD-generated RGB (uint8 H×W×3) and returns a new
# RGB of the same shape.  Operations live in float32 [0,1] for headroom
# and clip back to uint8 at the end.

def _apply_mood_lut(rgb: np.ndarray, lut_name: str,
                    depth: np.ndarray | None = None) -> np.ndarray:
    """Apply a deterministic mood colour grade to an RGB image.

    The interesting LUTs (blue_hour, candlelit, moonlit) make use of the
    optional ``depth`` argument when provided.  Depth-aware grading splits
    the image into FAR regions (windows / through-window views — the
    "exterior" in a blue-hour shot) and NEAR regions (interior surfaces),
    so that the cobalt-blue twilight tint goes only on the windows and
    the warm tungsten cast only on the interior — which is what real
    blue-hour photography looks like.  This lifts the LUTs from naive
    luminance-based split-tones (which "just colour the furniture") to
    scene-aware grades that respect the room's geometry.

    Parameters
    ----------
    rgb : (H, W, 3) uint8 array — the SD output, RGB channel order.
    lut_name : str — one of ``moonlit | candlelit | rainy | foggy | snowy
        | blue_hour``.  Unknown values pass through unchanged.
    depth : (H', W') float32 array — optional disparity map (higher =
        near, lower = far, the DA-V2 convention).  If supplied, the LUTs
        that benefit from spatial reasoning (blue_hour, moonlit,
        candlelit) use it to mask their effect.  Resampled to image size
        as needed.

    Returns
    -------
    (H, W, 3) uint8 RGB array.
    """
    img = rgb.astype(np.float32) / 255.0
    h, w = img.shape[:2]

    def _vignette(strength: float = 0.6) -> np.ndarray:
        Y = np.arange(h, dtype=np.float32)[:, None]
        X = np.arange(w, dtype=np.float32)[None, :]
        cy, cx = h / 2.0, w / 2.0
        max_d = float(np.sqrt(cx ** 2 + cy ** 2))
        dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2) / max_d
        return np.clip(1.0 - dist * strength, 0.20, 1.0)

    def _luma(x: np.ndarray) -> np.ndarray:
        return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]

    def _normalised_depth_far_mask(threshold_pct: float = 25.0) -> np.ndarray | None:
        """Return a (H, W, 1) float32 mask in [0, 1] where 1 = far (likely
        through-window / exterior) and 0 = near (interior).

        Uses a *percentile-based* threshold: only the bottom-N% of disparity
        values count as "far", smoothly faded to 0 above the threshold.
        This is more robust than full-range normalisation because rooms
        without actual windows have a small depth range — naive 0-1
        normalisation would falsely treat the back wall as "far" and apply
        exterior-tint (cobalt blue) to it, mixing with warm wood to produce
        the purple cast the user identified.

        ``threshold_pct = 25`` means: pixels in the farthest 25% of the
        scene get the full far-mask weight; pixels nearer than that fade
        to zero.  Returns None if depth invalid or not provided.
        """
        if depth is None:
            return None
        d = np.asarray(depth, dtype=np.float32)
        if d.shape[:2] != (h, w):
            from PIL import Image as PILImage
            d = np.array(
                PILImage.fromarray(d).resize((w, h), PILImage.BILINEAR),
                dtype=np.float32)
        if float(d.max()) - float(d.min()) < 1e-6:
            return None
        # DA-V2 disparity: high = near, low = far.
        # Threshold: pixels at the bottom-N% disparity (= farthest) → full mask.
        p_threshold = np.percentile(d, threshold_pct)
        d_min = float(d.min())
        far = np.clip((p_threshold - d) / (p_threshold - d_min + 1e-6), 0, 1)
        far = np.clip(far ** 1.5, 0, 1)                 # sharper transition
        return far[..., None]

    if lut_name == "candlelit":
        # Heavy global darken + warm orange shift + radial vignette to
        # simulate a single candle source illuminating the centre.
        img = img * 0.55
        img[..., 0] = np.clip(img[..., 0] * 1.32 + 0.04, 0, 1)
        img[..., 1] = np.clip(img[..., 1] * 1.10, 0, 1)
        img[..., 2] = np.clip(img[..., 2] * 0.62, 0, 1)
        img *= _vignette(0.65)[..., None]
        # Optional depth-aware boost: darken FAR regions further (the
        # candle wouldn't reach a far window).
        far_mask = _normalised_depth_far_mask()
        if far_mask is not None:
            img *= (1.0 - far_mask * 0.55)              # far = darker

    elif lut_name == "moonlit":
        # Darken + cool blue + slight desaturation.  Depth-aware: through
        # windows we paint a saturated cobalt-silver "moonlight" — and
        # leave the interior at a dimmer cooled-down silver.
        img = img * 0.50
        img[..., 0] = np.clip(img[..., 0] * 0.72, 0, 1)
        img[..., 1] = np.clip(img[..., 1] * 0.84, 0, 1)
        img[..., 2] = np.clip(img[..., 2] * 1.42 + 0.05, 0, 1)
        gray = _luma(img)[..., None]
        img = gray * 0.30 + img * 0.70
        far_mask = _normalised_depth_far_mask()
        if far_mask is not None:
            # Brighten + saturate the far regions (window with moonlight)
            moon = np.array([0.40, 0.55, 0.85], dtype=np.float32)
            img = img + far_mask * (moon[None, None, :] - img) * 0.50
            img = np.clip(img, 0, 1)

    elif lut_name == "rainy":
        # Cool blue-grey overcast, modest desaturation, slight darkening.
        # Previous version over-desaturated and lifted blacks too aggressively,
        # producing a bleached/washed-out look instead of "rainy".
        gray = _luma(img)[..., None]
        img = gray * 0.30 + img * 0.70                  # only 30% desat
        img[..., 0] = np.clip(img[..., 0] * 0.95, 0, 1)  # slight R-
        img[..., 2] = np.clip(img[..., 2] * 1.08, 0, 1)  # slight B+
        img = np.clip(img * 0.92, 0, 1)                  # 8% global darken

    elif lut_name == "foggy":
        # COOL grey haze (not warm — that produced peach-Instagram-filter
        # output) + gamma lift for hazy diffused look.  Real fog desaturates
        # AND lifts blacks AND adds a slight cool cast.
        fog = np.array([0.80, 0.82, 0.86], dtype=np.float32)  # cool grey
        img = img * 0.65 + fog[None, None, :] * 0.35
        img = np.clip(img ** 0.78, 0, 1)                  # gamma lift = haze

    elif lut_name == "snowy":
        # Cool blue-white + boosted highlights via gamma.
        img[..., 0] = np.clip(img[..., 0] * 0.88, 0, 1)
        img[..., 1] = np.clip(img[..., 1] * 0.95, 0, 1)
        img[..., 2] = np.clip(img[..., 2] * 1.20 + 0.04, 0, 1)
        img = np.clip(img ** 0.85, 0, 1)

    elif lut_name == "blue_hour":
        # Scene-aware split tone using DEPTH (percentile-thresholded):
        #   far (likely through-window) → cobalt blue, MULTIPLICATIVE
        #     (preserves underlying structure, doesn't blend to flat blue)
        #   near (interior) → warm tungsten, also multiplicative
        # The previous version blended toward FLAT cobalt at 75%, which
        # mixed with warm wood pixels to produce the purple cast the user
        # complained about.  Multiplicative tinting keeps the wall texture
        # visible while shifting hue, the way real photo grading works.
        far_mask = _normalised_depth_far_mask(threshold_pct=20.0)
        if far_mask is not None:
            # Far pixels — multiplicative blue cast: kill red+green, boost
            # blue.  This pushes wood-coloured far pixels toward blue
            # instead of toward purple.
            blue_mult = np.array([0.30, 0.50, 1.45], dtype=np.float32)
            img = img * (1.0 + far_mask * (blue_mult[None, None, :] - 1.0))
            # Add small cobalt offset to actually-near-black pixels in the
            # far region (so window glass area becomes solid blue not black)
            cobalt_add = np.array([0.02, 0.06, 0.25], dtype=np.float32)
            img = img + far_mask * cobalt_add[None, None, :] * 0.6
            # Near pixels — warm tungsten multiplicative cast
            near_mask = 1.0 - far_mask
            warm_mult = np.array([1.25, 1.05, 0.65], dtype=np.float32)
            img = img * (1.0 + near_mask * (warm_mult[None, None, :] - 1.0) * 0.50)
            # Slight global darkening for dusk feel
            img = img * 0.92
        else:
            # Fallback: luminance-based split-tone (old behaviour).
            L = _luma(img)[..., None]
            shadow = np.clip(1.0 - L, 0, 1) ** 1.5
            highlight = L ** 1.5
            cobalt = np.array([-0.20, -0.10, 0.20], dtype=np.float32)
            warm = np.array([0.18, 0.06, -0.20], dtype=np.float32)
            img = img + shadow * cobalt[None, None, :] * 0.6
            img = img + highlight * warm[None, None, :] * 0.4
        img = np.clip(img, 0, 1)

    else:
        # Unknown LUT name — return unchanged.
        return rgb

    return (img * 255.0).clip(0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# FastAPI app
# --------------------------------------------------------------------------- #

app = FastAPI(title="click_to_rotate", version="0.1")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(ROOT / "static")), name="static")


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #

class ClickReq(BaseModel):
    image_id: str
    x: int
    y: int
    n_granularity_levels: int = 11    # GraCo-inspired slider resolution


class LiftReq(BaseModel):
    image_id: str
    mask_b64: str       # PNG, base64-encoded
    quality: str = "fast"   # "fast" | "full" | "medium" | "high" | "max"
    flat: bool = False      # treat as a flat panel (painting, poster, screen)
    auto_route: bool = True # CLIP-classify the clicked object → auto-pick
                             # flat (painting/wall) vs 3D (pillow/sofa) routing.
                             # Set False to honour the user's explicit `flat`.
    # User-supplied category override.  When set, skip CLIP and look up
    # ROUTING_TABLE[manual_category] directly.  Useful when CLIP is wrong
    # (e.g. classifies a lampshade as "notebook" with 2% confidence).
    # Must be a key from classify.CATEGORY_PROMPTS or None.
    manual_category: str | None = None
    # User-typed free-form object name (e.g. "lamp shade", "chair backrest", "embroidered pillow pattern").  When provided, this string is used as the human-
    # readable label in logs / UI / harmonize prompts AND passed to the
    # 3D-lift backend (InstantMesh / TripoSR) as an additional text hint.
    # Independent from manual_category — category drives the routing
    # (flat vs 3D / quality / ETA), label drives semantic identity.
    manual_label: str | None = None


class HarmonizeReq(BaseModel):
    image_id: str
    rendered_b64: str       # PNG with alpha, base64
    paste_bbox: list[int]   # [x0, y0, x1, y1] in scene coords
    use_diffusion: bool = False


class DepthReq(BaseModel):
    image_id: str


class StylizeReq(BaseModel):
    image_id: str
    style_id: str
    seed: int = 42
    mode: str = "img2img"             # "txt2img" or "img2img"
    structure_strength: float = 0.72  # img2img: lower = closer to original
    use_canny: bool = True            # ControlNet-Canny for tight boundaries
    upscale_factor: int = 1           # 1, 2, or 4
    base_size: int = 512              # generation resolution before upscale


class EraseReq(BaseModel):
    image_id: str
    mask_b64: str
    dilate_px: int = 8
    feather_px: int = 4


class ReplaceReq(BaseModel):
    image_id: str
    mask_b64: str
    prompt: str                          # what to put there ("blanket", "vase")
    negative_prompt: str = ""            # optional avoid list
    style_hint: str = ""                 # appended e.g. "cyberpunk, neon"
    dilate_px: int = 6
    feather_px: int = 4
    guidance_scale: float = 8.0
    strength: float = 0.99
    seed: int = 42


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #

@app.get("/", response_class=HTMLResponse)
def index():
    return (ROOT / "static" / "index.html").read_text(encoding="utf-8")


@app.get("/api/health")
def health():
    from pipeline import depth_adapter
    # In LIGHTWEIGHT mode we skip the BLIP probe — loading the captioner
    # pipeline just to check health defeats the entire purpose of the flag
    # (it would pull ~990 MB of BLIP weights into RAM even in dev mode).
    blip_status: dict[str, Any] = {"available": False, "model": None, "error": None}
    if LIGHTWEIGHT:
        blip_status["error"] = "skipped — LIGHTWEIGHT=1"
    else:
        # Probe BLIP: try to acquire the captioner pipeline.  If it loads,
        # report the model id; if it fails, report the failure reason so we
        # can diagnose without digging through logs.
        try:
            pipe = caption_mod._get_caption_pipe()
            if pipe is not None:
                blip_status["available"] = True
                try:
                    blip_status["model"] = getattr(pipe.model, "name_or_path",
                                                    str(type(pipe.model)))
                except Exception:    # noqa: BLE001
                    pass
            else:
                blip_status["error"] = "captioner pipeline returned None — see server log"
        except Exception as e:    # noqa: BLE001
            blip_status["error"] = f"{type(e).__name__}: {e}"

    # Resident memory snapshot (best-effort, psutil-free) so we can spot
    # the runaway-RAM situation that crashed the user's Mac twice.
    rss_mb: float | None = None
    try:
        import resource
        ru = resource.getrusage(resource.RUSAGE_SELF)
        # On macOS ru_maxrss is bytes; on Linux it's KB. Detect by magnitude.
        rss = ru.ru_maxrss
        rss_mb = rss / (1024 * 1024) if rss > 1_000_000 else rss / 1024
    except Exception:    # noqa: BLE001
        pass

    return {
        "device": auto_device(),
        "lightweight": LIGHTWEIGHT,
        "rss_mb": round(rss_mb, 1) if rss_mb is not None else None,
        "scratch_dir": str(SCRATCH),
        "cache_dir": str(CACHE_DIR),
        "n_sessions": len(SESSIONS),
        "depth_bridge": depth_adapter.status() if not LIGHTWEIGHT else "skipped",
        "blip_caption": blip_status,
    }


@app.post("/api/release_models")
def release_models():
    """Drop every cached ML model + free MPS / CUDA memory immediately.

    For users developing on a memory-constrained Mac: hit this endpoint
    when the Mac feels sluggish to reclaim ~10 GB of resident model
    weights without restarting the server.  Each subsequent endpoint
    call re-loads its own model on demand.

    Front-end exposes this as the "Free ML memory" button in the dev
    panel; you can also trigger it from the terminal:
        curl -X POST http://localhost:8000/api/release_models
    """
    released = _release_all_models()
    return {
        "ok": True,
        "released": released,
        "count": len(released),
        "note": "Models will re-load on next use of their endpoint.",
    }


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    raw = await file.read()
    # Diagnostic: log content_type + size + first 8 bytes (magic) BEFORE
    # we try to decode.  When upload fails this trace is the difference
    # between "I can guess what they sent" and "I have to ask the user".
    head_hex = raw[:8].hex() if raw else ""
    log.info("upload received: filename=%r content_type=%s size=%d bytes head=%s",
             file.filename, file.content_type, len(raw), head_hex)

    if not raw:
        raise HTTPException(400, "Empty file (no bytes received).")

    try:
        with Image.open(io.BytesIO(raw)) as im:
            # ── EXIF orientation fix ─────────────────────────────────────
            # iPhone (and any phone) cameras store images in their native
            # SENSOR orientation — almost always landscape — and use EXIF
            # tag 0x0112 (Orientation) to tell viewers "rotate this 90°
            # CW for display."  Browsers honour this when SHOWING the
            # file, but raw pixel arrays do not — so without an explicit
            # transpose, our pipeline (depth, segment, stylize, lift) all
            # see a sideways photo and produce sideways outputs.
            #
            # ImageOps.exif_transpose returns a NEW image with the
            # rotation baked into pixel data and the EXIF tag stripped.
            # Idempotent (no-op for already-correctly-oriented images),
            # cheap (single rotation), works for all 8 EXIF orientations.
            from PIL import ImageOps
            im = ImageOps.exif_transpose(im)
            # Some HEICs and CMYK JPEGs need an explicit RGB conversion
            # via the "RGB" mode; .convert handles both.
            img = np.array(im.convert("RGB"))
    except UnidentifiedImageError as e:
        # The most common cause on this app is HEIC without pillow-heif.
        # Detect HEIC by magic ("ftyp" at bytes 4..8) and produce a hint
        # so the front-end can show something actionable.
        is_heic_magic = len(raw) >= 12 and raw[4:8] == b"ftyp"
        if is_heic_magic and not _HEIF_OK:
            msg = ("This looks like an HEIC/HEIF file (iPhone default). "
                   "HEIC support is not installed on the server. "
                   "Either export the photo as JPEG/PNG, or install pillow-heif: "
                   "pip install pillow-heif --break-system-packages, then restart.")
        else:
            msg = (f"Could not identify image format. "
                   f"content_type={file.content_type}, head_bytes={head_hex}. "
                   f"Try a standard JPEG or PNG.")
        log.warning("upload decode failed (UnidentifiedImageError): %s", msg)
        raise HTTPException(400, msg)
    except Exception as e:    # noqa: BLE001
        # Anything else: surface the exception class name so the front-end
        # / DevTools shows the actual reason rather than a vague 400.
        log.exception("upload decode failed")
        raise HTTPException(400, f"Cannot decode image ({type(e).__name__}): {e}")
    image_id = secrets.token_hex(8)
    SESSIONS[image_id] = {
        "rgb": img,
        # rgb_original NEVER changes after upload — single source of
        # photorealistic ground truth.  Used by 3D lift (single-image-to-3D
        # models like TripoSR are trained on photoreal data; feeding them
        # stylized images puts them out of distribution and degrades quality).
        # `rgb` may get overwritten by use_stylized / replace / erase as the
        # user iterates; rgb_original stays untouched as the lift's RGB source.
        "rgb_original": img.copy(),
        "name": file.filename or "scene.png",
        "splat_path": None,
        # Undo stack — every destructive op (erase/replace/use_stylized)
        # pushes the prior `rgb` here BEFORE overwriting.  /api/undo pops.
        # Capped at MAX_HISTORY entries to bound memory.
        "history": [],
    }
    log.info("uploaded %s (%dx%d) → %s", file.filename, img.shape[1], img.shape[0], image_id)
    return {"image_id": image_id, "w": int(img.shape[1]), "h": int(img.shape[0])}


def _encode_mask_b64(mask: np.ndarray) -> str:
    pil = Image.fromarray((mask.astype(np.uint8) * 255), "L")
    buf = io.BytesIO()
    pil.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _require_full_stack(endpoint: str) -> None:
    """Raise 503 if the server is running in LIGHTWEIGHT mode.

    Centralised so we don't repeat the message string per-endpoint and
    so the front-end gets a uniform error shape it can match on.
    """
    if LIGHTWEIGHT:
        raise HTTPException(503,
            f"Server in LIGHTWEIGHT mode — {endpoint} disabled.  "
            f"Restart without LIGHTWEIGHT=1 to enable ML endpoints.")


@app.post("/api/click")
def click(req: ClickReq):
    """Click → SAM2 candidates → SDF-interpolated granularity levels.

    Caches both the candidate list and the 11 SDF-interpolated levels in
    the session so the granularity slider, classify, lift, erase, and
    replace endpoints can all read the *currently-selected* mask cheaply.
    """
    _require_full_stack("click / SAM 2 segmentation")
    sess = _need_session(req.image_id)
    img = sess["rgb"]
    if not (0 <= req.x < img.shape[1] and 0 <= req.y < img.shape[0]):
        raise HTTPException(400, "click out of image bounds")

    candidates = click_to_candidates(img, req.x, req.y)
    cand_masks = [c.mask for c in candidates]

    # SDF-interpolate to N continuous granularity levels (GraCo-inspired)
    n_levels = getattr(req, "n_granularity_levels", 11)
    levels = interpolate_levels(cand_masks, n_levels=n_levels)

    levels_payload = [{
        "g": lvl.g,
        "mask_b64": _encode_mask_b64(lvl.mask),
        "bbox": list(lvl.bbox),
        "n_pixels": int(lvl.mask.sum()),
        "coverage": lvl.coverage,
    } for lvl in levels]

    # default_idx — which of the 11 SDF-interpolated granularity levels we
    # surface as the initial selection.  Changed from 0 (part-level, e.g.
    # a single cushion when user clicks a sofa) to 5 (object-level mid-range,
    # e.g. the whole sofa).  Quick patch toward the "click any part of an
    # object → get the whole object" UX goal.  See paper §5.60 for the
    # full CLIP-guided auto-selection plan that supersedes this heuristic.
    # If the SDF-interpolated stack has fewer than 11 levels (some inputs
    # produce 8-9 due to mask collapse at extreme thresholds), pick the
    # mid-point so we still default to "object" rather than "part".
    default_idx = min(5, max(0, len(levels) // 2))
    sess["mask_candidates"] = candidates
    sess["last_levels"] = levels
    sess["last_mask"] = levels[default_idx].mask
    sess["last_bbox"] = levels[default_idx].bbox

    return {
        "candidates": [
            {"mask_b64": _encode_mask_b64(c.mask), "bbox": list(c.bbox),
             "n_pixels": int(c.mask.sum()), "coverage": float(c.coverage),
             "score": float(c.score)}
            for c in candidates
        ],
        "levels": levels_payload,
        "default_idx": default_idx,
        # Back-compat
        "mask_b64": levels_payload[default_idx]["mask_b64"],
        "bbox": levels_payload[default_idx]["bbox"],
        "n_pixels": levels_payload[default_idx]["n_pixels"],
    }


class GranSelectReq(BaseModel):
    image_id: str
    level_idx: int = 0


class ClickExtendReq(BaseModel):
    image_id: str
    x: int
    y: int
    op: str = "add"     # "add" (shift) | "sub" (cmd/ctrl)


@app.post("/api/click_extend")
def click_extend(req: ClickExtendReq):
    """Extend the cached mask: shift-click ORs in a new object,
    cmd-click ANDs out (subtracts) part of an existing selection."""
    _require_full_stack("click_extend / SAM 2")
    sess = _need_session(req.image_id)
    img = sess["rgb"]
    if not (0 <= req.x < img.shape[1] and 0 <= req.y < img.shape[0]):
        raise HTTPException(400, "click out of image bounds")

    candidates = click_to_candidates(img, req.x, req.y)
    new_mask = candidates[0].mask if candidates else None
    if new_mask is None:
        raise HTTPException(400, "no mask returned")

    existing = sess.get("last_mask")
    if existing is None:
        result = new_mask
    elif req.op == "add":
        result = existing | new_mask
    elif req.op == "sub":
        result = existing & (~new_mask)
    else:
        result = new_mask

    # Re-compute bbox + cache
    if result.any():
        ys, xs = np.where(result)
        bbox = (int(xs.min()), int(ys.min()),
                int(xs.max()) + 1, int(ys.max()) + 1)
    else:
        bbox = (0, 0, 0, 0)
    sess["last_mask"] = result
    sess["last_bbox"] = bbox
    # Invalidate granularity cache since mask is now compound
    sess["last_levels"] = None

    pil = Image.fromarray((result.astype(np.uint8) * 255), "L")
    buf = io.BytesIO()
    pil.save(buf, format="PNG", optimize=True)
    return {
        "mask_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
        "bbox": list(bbox),
        "n_pixels": int(result.sum()),
        "op": req.op,
    }


# ──────────────────────────────────────────────────────────────────────────
# Auto-detect — gallery-style multi-object selection (paper §5.62)
# ──────────────────────────────────────────────────────────────────────────
class AutoDetectReq(BaseModel):
    image_id: str
    max_objects: int = 12


@app.post("/api/auto_detect")
def auto_detect(req: AutoDetectReq):
    """Run SAM 2 AutomaticMaskGenerator on the whole image, return up to
    ``max_objects`` curated, CLIP-labelled object candidates.

    Used by the front-end's "Auto-detected objects" gallery in Step 6.
    Each entry can be picked → its mask becomes the working selection
    → user proceeds to Lift just like a click-segment did.

    Cost: one full SAM 2 auto-mask pass per image (≈8-12 s on Mac MPS).
    Result is cached on the session under ``sess["auto_objects"]`` so
    re-opening the gallery is instant.
    """
    _require_full_stack("auto_detect / SAM 2 AutomaticMaskGenerator")
    sess = _need_session(req.image_id)
    img = sess["rgb"]

    # Cache hit? Skip the (slow) re-detection.
    cached = sess.get("auto_objects")
    if cached:
        log.info("auto_detect: cache hit for image %s — returning %d objects.",
                 req.image_id, len(cached))
        return {"objects": cached, "from_cache": True}

    objs = auto_detect_objects(img, max_objects=req.max_objects)
    if not objs:
        log.warning("auto_detect: returned 0 objects (SAM 2 unavailable or "
                    "filter dropped everything).")
        return {"objects": [], "from_cache": False,
                "warning": "SAM 2 auto-mask returned no usable objects. "
                           "Falling back to manual click selection."}

    # Serialise: convert numpy masks to base64 PNG, drop bulky bool arrays.
    payload = []
    for o in objs:
        payload.append({
            "mask_b64": _encode_mask_b64(o["mask"]),
            "bbox": list(o["bbox"]),
            "area_px": o["area_px"],
            "area_frac": round(o["area_frac"], 4),
            "stability_score": round(o["stability_score"], 3),
            "predicted_iou": round(o["predicted_iou"], 3),
            "label": o.get("label", "object"),
            "confidence": round(o.get("confidence", 0.0), 3),
            "category": o.get("category", "_unknown"),
        })

    sess["auto_objects"] = payload
    log.info("auto_detect: %d objects detected, top labels: %s",
             len(payload),
             ", ".join(f"{p['label']}({p['confidence']:.2f})"
                       for p in payload[:5]))
    _release_caches()
    return {"objects": payload, "from_cache": False}


class UseAutoMaskReq(BaseModel):
    image_id: str
    object_idx: int


@app.post("/api/use_auto_mask")
def use_auto_mask(req: UseAutoMaskReq):
    """Promote one auto-detected object's mask to ``sess["last_mask"]`` so
    downstream endpoints (classify, lift, erase, replace) see it as the
    current selection, exactly as if the user had click-segmented it.

    The /api/classify, /api/lift, /api/erase, /api/replace endpoints all
    read `sess["last_mask"]` to know what the user wants to operate on.
    Auto-detect tiles bypass the SAM click flow, so without this endpoint
    classify returns 400 ("click first; no cached mask"). This endpoint
    is the one-line bridge.
    """
    sess = _need_session(req.image_id)
    objs = sess.get("auto_objects") or []
    if not (0 <= req.object_idx < len(objs)):
        raise HTTPException(400, f"object_idx {req.object_idx} out of range "
                                  f"(0..{len(objs)-1})")
    obj = objs[req.object_idx]
    # Decode the cached mask_b64 back to a bool array.
    mask_bytes = base64.b64decode(obj["mask_b64"])
    mask = np.array(Image.open(io.BytesIO(mask_bytes)).convert("L")) > 127
    sess["last_mask"] = mask
    sess["last_bbox"] = tuple(obj["bbox"])
    log.info("use_auto_mask: promoted object %d (label=%r conf=%.2f area=%.1f%%) "
             "to working mask.",
             req.object_idx, obj["label"], obj["confidence"],
             obj["area_frac"] * 100)
    return {
        "ok": True,
        "label": obj["label"],
        "confidence": obj["confidence"],
        "category": obj["category"],
        "area_frac": obj["area_frac"],
    }


@app.post("/api/granularity_select")
def granularity_select(req: GranSelectReq):
    sess = _need_session(req.image_id)
    levels = sess.get("last_levels")
    if not levels:
        raise HTTPException(400, "click first; no cached granularity levels")
    idx = max(0, min(req.level_idx, len(levels) - 1))
    sess["last_mask"] = levels[idx].mask
    sess["last_bbox"] = levels[idx].bbox
    return {"ok": True, "selected_idx": idx, "g": levels[idx].g}


class ClassifyReq(BaseModel):
    image_id: str


@app.post("/api/classify")
def classify(req: ClassifyReq):
    """Zero-shot classify the currently-selected mask → routing recommendation.

    Routes the user to the best lift_to_splat config: flat plane for paintings/
    floors, multi-view for furniture, Zero123 for small objects, etc.
    """
    _require_full_stack("classify / CLIP zero-shot")
    sess = _need_session(req.image_id)
    img = sess["rgb"]
    mask = sess.get("last_mask")
    if mask is None:
        raise HTTPException(400, "click first; no cached mask")
    result = classify_clicked_object(img, mask)

    # Also expose the full category list + their routing notes so the
    # front-end can offer a manual-override dropdown for low-confidence
    # CLIP predictions ("classified your lampshade as a notebook at 2%
    # confidence — pick the right category here").
    from pipeline.classify import ROUTING_TABLE
    available = []
    for cat, routing in ROUTING_TABLE.items():
        if cat == "_unknown":
            continue
        available.append({
            "category": cat,
            "flat": bool(routing.get("flat", False)),
            "quality": routing.get("quality", "fast"),
            "note": routing.get("note", ""),
        })

    return {
        "category": result.category,
        "label": result.label,
        "confidence": result.confidence,
        "routing": result.routing,
        "available_categories": available,
    }


@app.post("/api/lift")
def lift(req: LiftReq):
    """Lift the masked object to a 3D splat.

    Routing:
      max     → TripoSR (modern transformer-based image-to-3D, full mesh)
      medium / high / Full   → v2 ImageDream multi-view (older, slower)
      fast / Full   → v1 single-view back-projection (3 s)

    Critical architecture note:
    -------------------------
    The 3D model ALWAYS sees `rgb_original` (the photorealistic upload),
    NEVER the stylized version.  Single-image-to-3D models (TripoSR,
    Zero123, ImageDream, etc.) are trained on Objaverse photoreal data;
    feeding them stylized images (Cyberpunk Neon, Studio Ghibli, Manga Ink)
    pushes them out-of-distribution and the geometry collapses to garbage.
    Mask coordinates are pixel-aligned between original and stylized
    (stylize preserves geometry exactly via depth ControlNet), so we can
    safely substitute the RGB source.

    LIGHTWEIGHT mode: refuse the lift up-front so we don't load TripoSR
    weights (~700 MB) into a memory-constrained dev session.
    """
    if LIGHTWEIGHT:
        raise HTTPException(503,
            "Server in LIGHTWEIGHT mode — lift disabled.  "
            "Restart without LIGHTWEIGHT=1 to enable 3D lift.")
    sess = _need_session(req.image_id)
    # Use the working image (could be stylized) only for shape / size checks
    img_for_shape = sess["rgb"]
    # Use the ORIGINAL upload for actual 3D color sampling — see docstring
    img_for_3d = sess.get("rgb_original", img_for_shape)

    # Decode mask
    mask_bytes = base64.b64decode(req.mask_b64)
    mask = np.array(Image.open(io.BytesIO(mask_bytes)).convert("L")) > 127
    if mask.shape != img_for_shape.shape[:2]:
        raise HTTPException(400, "mask shape mismatch")

    # Mask was computed against the *working* RGB (which may be a
    # stylize-resized copy at e.g. 512×384), but the 3D lift needs the
    # original-resolution image (e.g. 800×600).  Aspect ratio is
    # preserved by stylize, so a nearest-neighbour resize maps the mask
    # cleanly back to original resolution without losing boundary pixels.
    if img_for_3d.shape[:2] != mask.shape:
        from PIL import Image as PILImage
        mask_uint8 = (mask.astype(np.uint8) * 255)
        mask_resized = PILImage.fromarray(mask_uint8, mode="L").resize(
            (img_for_3d.shape[1], img_for_3d.shape[0]),
            resample=PILImage.NEAREST,
        )
        mask = np.array(mask_resized) > 127
        log.info("Resized mask from %s to %s for original-resolution lift.",
                 mask_uint8.shape, mask.shape)

    # Resolve manual_label early — needed both for SR prompt (below) and
    # later for the lift caption (further down).
    manual_label_clean_early = (req.manual_label or "").strip()

    # Isolate uses the ORIGINAL RGB so the 3D model sees photoreal pixels.
    # ---------------------------------------------------------------------
    # SR path selection:
    #   * When manual_label is provided, use diffusion-based SR with the
    #     label as text prompt.  SD x4 latent hallucinates plausible
    #     texture matching the semantic identity (fabric weave for
    #     "lampshade", brushed wood for "table", etc.), which gives
    #     TripoSR multi-view diffusion gradient information to work with.
    #   * Without manual_label, fall back to classical Lanczos+unsharp
    #     (cheaper, edge-sharpening only — no semantic gain).
    rgba, meta = isolate_object(
        img_for_3d, mask, out_size=512,
        sr_prompt=manual_label_clean_early,
        sr_use_diffusion=bool(manual_label_clean_early),
    )
    if meta.get("ai_sr_applied"):
        log.info(
            "Lift SR: factor=%d, diffusion=%s, prompt=%r",
            meta.get("sr_factor", 0),
            bool(manual_label_clean_early),
            manual_label_clean_early[:60],
        )

    # Color hand-off: sample the *stylized* image at the same masked
    # region and graft its colours onto the rgba we just built from the
    # original.  This way:
    #   • Geometry comes from the photoreal original (3D model stays in
    #     its training distribution → clean shape)
    #   • Colours match what the user sees in the stylized scene
    #     (cyberpunk-purple pillow renders as cyberpunk-purple in 3D,
    #     not its underlying real-world beige).
    # `isolate_object` always returns the same out_size (512×512), so
    # both rgbas are pixel-aligned regardless of the input resolutions.
    if not np.array_equal(img_for_3d, img_for_shape):
        try:
            mask_at_styl = np.array(
                Image.open(io.BytesIO(mask_bytes)).convert("L")) > 127
            rgba_styl, _ = isolate_object(img_for_shape, mask_at_styl, out_size=512)
            # Overwrite RGB but keep alpha from the original-derived rgba
            # (the matte-refined alpha is computed against the original's
            # crisper photoreal edges).
            rgba[..., :3] = rgba_styl[..., :3]
            log.info("Color hand-off: 3D shape from original, colours from stylized.")
        except Exception as e:    # noqa: BLE001
            log.warning("Stylized colour hand-off failed (%s) — using original colours.", e)

    # Optional auto-routing via classify (paintings → flat panel; small
    # objects → TripoSR; furniture → TripoSR; walls/floor → flat).
    #
    # Three-way precedence:
    #   1. req.flat=True            → user explicitly forced flat.  Honour it.
    #   2. req.manual_category set  → user picked a category from the
    #                                  override dropdown (CLIP got it wrong).
    #                                  Look up routing directly, no CLIP.
    #   3. req.auto_route=True      → run CLIP; apply only if confident.
    #
    # Confidence gate (case 3): CLIP zero-shot is noisy.  We only override
    # the user's `flat` choice when CLIP is reasonably confident (>= 0.30).
    # At lower confidence we keep the user's setting — better to lift in
    # 3D and have the user toggle Flat panel manually than to silently
    # collapse a pillow to a plane because CLIP guessed "monitor" at 2%.
    AUTO_ROUTE_CONF = 0.30
    auto_flat = req.flat
    if req.manual_category and not req.flat:
        try:
            from pipeline.classify import ROUTING_TABLE
            mc = req.manual_category
            if mc not in ROUTING_TABLE:
                log.warning("manual_category=%r unknown — falling back to user setting.", mc)
            else:
                routing = ROUTING_TABLE[mc]
                if routing.get("flat"):
                    auto_flat = True
                log.info("Manual-route: user picked '%s' → routing=%s "
                         "(skipping CLIP)", mc, routing)
        except Exception as e:    # noqa: BLE001
            log.warning("manual_category lookup failed (%s) — using user setting.", e)
    elif req.auto_route and not req.flat:
        try:
            from pipeline.classify import classify_clicked_object
            cl = classify_clicked_object(img_for_3d, mask)
            if cl.routing == "flat" and cl.confidence >= AUTO_ROUTE_CONF:
                auto_flat = True
                log.info("Auto-route: %s (%s, conf=%.2f) → flat panel",
                         cl.label, cl.category, cl.confidence)
            else:
                log.info("Auto-route: %s (%s, conf=%.2f) → 3D lift "
                         "(routing=%s, threshold=%.2f)",
                         cl.label, cl.category, cl.confidence,
                         cl.routing, AUTO_ROUTE_CONF)
        except Exception as e:    # noqa: BLE001
            log.warning("classify_clicked_object failed (%s) — using user setting.", e)

    splat_path = SCRATCH / f"{req.image_id}.splat"

    # Resolve the caption that gets passed to the 3D-lift backend.
    # Precedence:
    #   1. req.manual_label  → user typed a specific object name in the UI
    #                           (e.g. "lamp shade", "chair backrest"). This is more
    #                           informative than the whole-scene caption for
    #                           a single-object lift, so it wins.
    #   2. sess["caption"]   → BLIP / Claude scene caption fallback.
    manual_label_clean = (req.manual_label or "").strip()
    lift_caption = manual_label_clean or sess.get("caption", "")
    if manual_label_clean:
        log.info("Lift caption override: manual_label=%r (was %r)",
                 manual_label_clean, sess.get("caption", "")[:60])

    # Quality-based routing.  Wrap the whole dispatch in a try block so
    # *any* failure surfaces a real error message back to the frontend
    # instead of the generic "Lift failed" toast.
    import traceback
    try:
        if req.quality == "best-quality" and not auto_flat:
            # InstantMesh — Zero123++ multi-view diffusion + transformer
            # reconstruction.  Mac M2 cannot run this locally (nvdiffrast,
            # texture_baker etc. are CUDA-only), so we POST to a remote
            # GPU server (typically a school Linux box reached via SSH
            # tunnel — see remote/instantmesh_server.py and the README).
            #
            # Set INSTANTMESH_REMOTE_URL=http://localhost:8001 and run
            #   ssh -L 8001:localhost:8001 user@school
            # before clicking Best Quality.
            try:
                from pipeline import instantmesh_remote_lift
                info = instantmesh_remote_lift.lift_with_instantmesh_remote(
                    rgba, out_path=splat_path,
                    caption=lift_caption,
                )
                log.info("Lifted via remote InstantMesh: %d points, mesh=%s",
                         info["n_points"], info.get("mesh_path"))
            except Exception as e:    # noqa: BLE001
                log.warning("Remote InstantMesh failed (%s); falling back to "
                             "local TripoSR.\n%s", e, traceback.format_exc())
                from pipeline import triposr_lift
                info = triposr_lift.lift_with_triposr(
                    rgba, out_path=splat_path,
                    caption=lift_caption,
                )
        elif req.quality == "max" and not auto_flat:
            # TripoSR — fast triplane NeRF, real 360° geometry but
            # blind back-side hallucination.
            try:
                from pipeline import triposr_lift
                info = triposr_lift.lift_with_triposr(
                    rgba, out_path=splat_path,
                    caption=lift_caption,
                )
                log.info("Lifted via TripoSR: %d points, mesh=%s",
                         info["n_points"], info.get("mesh_path"))
            except Exception as e:    # noqa: BLE001
                log.warning("TripoSR failed (%s); falling back to v2 multi-view.\n%s",
                            e, traceback.format_exc())
                info = lift_to_splat_v2(rgba, out_path=splat_path,
                                         quality="high", style_reference=img_for_3d)
        elif req.quality in ("medium", "high") and not auto_flat:
            # v2 multi-view + priors — slower but doesn't deform
            info = lift_to_splat_v2(
                rgba, out_path=splat_path,
                quality=req.quality, style_reference=img_for_3d,
            )
        else:
            # Fast / Full single-view back-projection.
            # auto_flat=True forces flat-panel mode (paintings, posters, walls).
            info = lift_to_splat(rgba, out_path=splat_path,
                                  quality=req.quality, flat=auto_flat)
    except Exception as e:    # noqa: BLE001
        log.error("Lift dispatch crashed (auto_flat=%s, quality=%s):\n%s",
                  auto_flat, req.quality, traceback.format_exc())
        raise HTTPException(
            500,
            f"Lift failed in {'flat-panel' if auto_flat else req.quality} mode: "
            f"{type(e).__name__}: {str(e)[:200]}",
        )

    sess["splat_path"] = Path(info["path"])
    sess["isolate_meta"] = meta
    sess["last_mesh_path"] = info.get("mesh_path")    # for download / commit

    # Multi-view debug renders (only present for TripoSR path).  Build
    # full URLs so the front-end can drop them straight into <img src>.
    view_urls: list[str] = []
    view_stem = info.get("view_stem")
    for fname in info.get("view_filenames", []) or []:
        if view_stem and fname:
            view_urls.append(f"/views/{view_stem}/{fname}")

    response_payload = {
        "splat_url": f"/splat/{req.image_id}.splat",
        "n_points": info["n_points"],
        "bbox": list(info["bbox"]),
        "paste_bbox": list(meta["bbox"]),   # in scene coordinates
        "preset": info.get("preset", req.quality),
        "components": info.get("components", {}),
        "method": info.get("method", "v1"),
        "auto_flat": auto_flat,
        "view_urls": view_urls,
    }
    # Hand back MPS / CUDA buffers PyTorch was holding for the lift step.
    # On a Mac with 16 GB this is the difference between 8 GB resident
    # (steady) and 12+ GB resident (climbing toward swap → freeze).
    _release_caches()
    return response_payload


@app.get("/api/styles")
def styles():
    """List all style presets — used by the wizard's style gallery.

    Returns the styles plus the category metadata block from styles.json so
    the frontend can render a categorised gallery (Interior / Cinematic /
    Hand-drawn) with bilingual section headers and blurbs.
    """
    presets = stylize_mod._load_presets()
    return {
        "styles": stylize_mod.list_styles(),
        "categories": presets.get("categories", {}),
    }


@app.post("/api/depth")
def depth(req: DepthReq):
    """Compute a depth map for the uploaded photo and return it as a PNG."""
    _require_full_stack("depth / Depth Anything V2")
    sess = _need_session(req.image_id)
    img = sess["rgb"]

    # Use the cascaded best-effort estimator (large → base → small → grad).
    # Large gives much better small-object discrimination on cluttered indoor
    # scenes (e.g. bathroom: tub edge vs tile wall vs shower curtain folds).
    from pipeline.lift_to_splat import estimate_depth_best_effort
    d, size_used = estimate_depth_best_effort(
        img, preferred_sizes=("large", "base", "small")
    )
    d = d.astype(np.float32)

    d_std = float(d.std())
    d_rng = (float(d.min()), float(d.max()))
    log.info("Depth(%s): shape=%s range=[%.3f, %.3f] std=%.3f",
             size_used, d.shape, d_rng[0], d_rng[1], d_std)
    likely_fallback = size_used == "fallback"
    if likely_fallback:
        log.warning("All Depth Anything V2 sizes failed; gradient fallback active. "
                    "Install transformers and verify network/HF cache.")

    # ── Two depth maps with different jobs ────────────────────────────────
    # We need ONE depth that's nice and smooth for ControlNet (so flat tile
    # walls don't get reinterpreted as bumpy 3D geometry by SD), and ANOTHER
    # depth with maximum micro-detail for the on-screen visualisation
    # (so the user can see cabinet handles, jar grooves, range hood vents).
    # Same raw d, different post-processing.
    d_raw = d.copy()                             # high-frequency original

    try:
        import cv2
        # Smoothed copy for ControlNet — bilateral with RGB-luminance guide
        # would be ideal (joint bilateral) but plain bilateral is already
        # plenty for monocular disparity.  Two passes flatten walls without
        # collapsing strong edges (cabinet outlines, hood silhouette).
        d_for_smooth = d.astype(np.float32)
        d_smooth = cv2.bilateralFilter(d_for_smooth, d=9,
                                        sigmaColor=0.04, sigmaSpace=12)
        d_smooth = cv2.bilateralFilter(d_smooth, d=9,
                                        sigmaColor=0.04, sigmaSpace=12)
    except Exception as e:    # noqa: BLE001 — opencv missing or weird input
        log.debug("Bilateral smoothing skipped (%s) — using raw depth.", e)
        d_smooth = d_raw.copy()

    # ── Visualisation: unsharp-masked + turbo colormap ────────────────────
    # The RAW depth has all the micro-detail (handles, jar grooves, hood
    # vents) but they're tiny disparity wobbles dwarfed by the room's
    # global depth range.  Standard percentile-normalisation crushes them.
    # Unsharp mask amplifies the high-frequency residual (raw - smooth) so
    # those details pop without changing the global structure.
    detail = d_raw.astype(np.float32) - d_smooth.astype(np.float32)
    d_for_vis = d_smooth.astype(np.float32) + 1.3 * detail   # α=1.3 — crisp edges

    # Percentile clip 2-98 — wide enough that windows/extreme outliers
    # don't compress the room into one colour band, narrow enough that the
    # 1-pixel salt-and-pepper noise from DA-V2 doesn't swing the range.
    # NO CLAHE — local histogram equalisation creates visible 8×8 tile
    # boundaries on flat surfaces (walls, ceilings) which read as cheap
    # AI-filter banding.  Smooth global mapping looks far cleaner.
    p_lo, p_hi = np.percentile(d_for_vis, (2, 98))
    rng = max(p_hi - p_lo, 1e-6)
    d_norm = np.clip((d_for_vis - p_lo) / rng, 0.0, 1.0)

    # Stronger gamma (0.7 — was 0.85) lifts the deep-far end out of pure
    # black so window regions still show structure instead of becoming a
    # featureless silhouette.  Combined with α=1.3 unsharp above, real
    # depth boundaries (cabinet edges, hood vents, jar rims) stay crisp.
    d_norm = np.power(d_norm, 0.7)

    # Magma colormap — same family as inferno but with a slightly cooler
    # deep-end (charcoal → plum → red → orange → cream).  Reads as more
    # "design system" / less "research figure" than turbo, plays better
    # with the monochrome-ink UI.  Single-hue ramp (no green/cyan jumps),
    # so flat surfaces look continuous instead of striped.
    #
    # Range floor: magma[0.0] is pure black, which makes the farthest
    # region of the scene (back walls, bookshelves, through-window views)
    # look like a cutout / missing data rather than "far".  We remap into
    # [0.15, 1.0] so the deep-far end stops at a soft plum instead — keeps
    # the structure of those regions readable while still reading as far.
    CMAP_FLOOR = 0.15
    d_cmap = CMAP_FLOOR + d_norm * (1.0 - CMAP_FLOOR)
    try:
        import matplotlib.cm as _cm
        rgba = _cm.get_cmap("magma")(d_cmap)         # H, W, 4 in [0,1]
        d_vis = (rgba[..., :3] * 255.0).astype(np.uint8)   # drop alpha
        d_vis_mode = "RGB"
    except Exception as e:    # noqa: BLE001
        log.debug("matplotlib unavailable (%s) — falling back to grayscale.", e)
        d_vis = (255.0 * d_norm).astype(np.uint8)
        d_vis_mode = "L"

    # ControlNet receives the SMOOTHED depth (not raw).  Empirically:
    #   • Raw DA-V2 disparity bleeds high-frequency RGB texture (tile
    #     patterns, fabric weave, wood grain) into the depth channel.
    #     SD reads those wobbles as real 3D geometry → walls go bumpy,
    #     cabinets get warped, output drifts away from the original room.
    #   • Smoothed depth is what was working "this morning" — keeps the
    #     gross room layout (depth ranges) without polluting it with
    #     surface texture noise.
    # The unsharp-masked d_for_vis is purely cosmetic for the on-screen
    # PNG; it never reaches ControlNet.
    sess["depth"] = d_smooth                     # smoothed disparity → ControlNet
    sess["depth_model_size"] = size_used   # so /api/stylize can read it

    # Also auto-caption the scene if not already done.  This anchors the
    # diffusion prompt to the actual scene type ("a kitchen ...", "a
    # bathroom ...") so cyberpunk-kitchen renders as a kitchen, not a
    # corridor.  User can edit this caption later via /api/caption.
    # Skip in LIGHTWEIGHT mode — BLIP-Large is ~990 MB.
    if not sess.get("caption") and not LIGHTWEIGHT:
        try:
            sess["caption"] = caption_mod.caption_image(img)
        except Exception as e:    # noqa: BLE001
            log.warning("Caption generation failed: %s — continuing without.", e)
            sess["caption"] = ""

    buf = io.BytesIO()
    Image.fromarray(d_vis, d_vis_mode).save(buf, format="PNG")
    vis_png_bytes = buf.getvalue()
    # Stash the colour-vis PNG so /api/depth_download?fmt=color can serve
    # it directly without re-rendering the colormap.
    sess["depth_vis_png"] = vis_png_bytes

    return {
        "depth_b64": base64.b64encode(vis_png_bytes).decode("ascii"),
        "model_size": size_used,
        "caption": sess.get("caption", ""),
        "warning": ("Depth model fallback fired — see server log."
                    if likely_fallback else None),
    }


# --- Depth download (VFX-grade 16-bit grayscale PNG + colour vis) ----------
# Why 16-bit grayscale: VFX compositing apps (Nuke, AE, Blender, Houdini,
# Resolve Fusion) consume Z-depth as a single-channel image where each
# pixel's value encodes distance.  An 8-bit colour-mapped PNG is unusable
# for that — the colours mean nothing to a Z-defocus / atmospheric / merge
# node.  16-bit grayscale gives 65,536 depth bands instead of 256, which
# matters when the rest of the pipeline does maths on the values.
#
# Convention: bright = NEAR, dark = FAR (matches DA-V2's native disparity
# output and most depth-pass workflows).  If the user's compositor expects
# the inverse, every VFX app has a one-click "invert" node.

@app.get("/api/depth_download/{image_id}")
def depth_download(image_id: str, fmt: str = "gray16"):
    """Download the depth map for the current session.

    Parameters
    ----------
    image_id : str
        Session ID (returned by /api/upload).
    fmt : str — one of:
        * ``gray16`` — 16-bit single-channel PNG, VFX-grade.  Brighter =
          closer.  Compatible with Nuke ``Read``, After Effects EXtractoR,
          Blender Compositor depth input, DaVinci Resolve Fusion.
        * ``gray8``  — 8-bit single-channel PNG.  Smaller file, lower
          dynamic range.  Use only for thumbnails.
        * ``color``  — the magma-colourmapped visualisation PNG (the same
          image shown in the wizard).  For presentation slides only — NOT
          a usable depth pass.

    Returns a streaming PNG download with a filename hint.
    """
    sess = _need_session(image_id)
    d = sess.get("depth")
    if d is None:
        raise HTTPException(404, "no depth in this session yet — run Step 2 first.")

    # ── Colour visualisation: just serve the stashed bytes ─────────────────
    if fmt == "color":
        png_bytes = sess.get("depth_vis_png")
        if png_bytes is None:
            raise HTTPException(404, "no cached visualisation — re-run Step 2.")
        filename = f"depth_{image_id[:8]}_visualisation.png"
        return Response(
            content=png_bytes, media_type="image/png",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    # ── Grayscale bit-depth conversions ────────────────────────────────────
    d_arr = np.asarray(d, dtype=np.float32)
    d_min = float(d_arr.min())
    d_max = float(d_arr.max())
    rng = max(d_max - d_min, 1e-6)
    d_norm = np.clip((d_arr - d_min) / rng, 0.0, 1.0)

    buf = io.BytesIO()
    if fmt == "gray16":
        depth16 = (d_norm * 65535.0).astype(np.uint16)
        # PIL needs mode='I;16' for 16-bit single-channel PNG.
        Image.fromarray(depth16, mode="I;16").save(buf, format="PNG")
        filename = f"depth_{image_id[:8]}_disparity_16bit.png"
    elif fmt == "gray8":
        depth8 = (d_norm * 255.0).astype(np.uint8)
        Image.fromarray(depth8, mode="L").save(buf, format="PNG")
        filename = f"depth_{image_id[:8]}_disparity_8bit.png"
    else:
        raise HTTPException(400, f"unknown fmt={fmt!r} — use gray16 / gray8 / color.")

    return Response(
        content=buf.getvalue(), media_type="image/png",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


class CaptionUpdateReq(BaseModel):
    image_id: str
    caption: str


@app.post("/api/caption")
def update_caption(req: CaptionUpdateReq):
    """Override the auto-generated scene caption — used to fix BLIP misreads."""
    sess = _need_session(req.image_id)
    sess["caption"] = req.caption.strip()
    log.info("Caption updated by user: %r", sess["caption"])
    return {"caption": sess["caption"]}


# --- Claude vision caption enhancement -------------------------------------
# BLIP-large gives ~12-token captions like "there is a kitchen with green
# cabinets and a black counter".  That's too sparse to anchor a strong
# style transfer in Step 4 — the diffusion model loses scene context and
# drifts into a generic neon corridor when asked for "cyberpunk".
#
# This endpoint sends the uploaded image to Claude Sonnet vision and
# asks for a structure/layout/material description that DELIBERATELY
# omits specific colours (so the style prompt can fully repaint the
# palette without competing with caption tokens in cross-attention).
#
# Key is read from ANTHROPIC_API_KEY env var — never commit it.

class EnhanceCaptionReq(BaseModel):
    image_id: str


CLAUDE_CAPTION_PROMPT = (
    "You are writing a scene description that will be used as the PROMPT "
    "ANCHOR for a Stable Diffusion 1.5 + ControlNet img2img style-transfer "
    "pipeline. A separate style prompt will repaint the colours and materials. "
    "Your job is to anchor the SCENE TYPE and STRUCTURAL ELEMENTS so the "
    "model doesn't drift away from the original room.\n\n"

    "═══ DOMAIN-SPECIFIC PROMPT-ENGINEERING TRAPS TO AVOID ═══\n\n"

    "These rules are NOT generic — they exist because SD-1.5's training set "
    "interprets certain words in counter-intuitive ways that destroy "
    "structure during high-strength img2img:\n\n"

    "TRAP 1 — Coverings hide structural openings.  Words that describe "
    "windows / doors / archways as COVERED or CLOSED make SD render them "
    "as solid wall.  Examples that BREAK structure preservation:\n"
    "    × 'fabric roman shades'        × 'closed blinds'\n"
    "    × 'curtains drawn'             × 'covered windows'\n"
    "    × 'shuttered windows'          × 'sheer drapes covering window'\n"
    "Instead, describe what's STRUCTURALLY THERE in an OPEN, VISIBLE form:\n"
    "    ✓ 'tall windows with daylight streaming in'\n"
    "    ✓ 'large windows visible behind the bed, sheer curtains pulled back'\n"
    "    ✓ 'open doorway leading to hallway'\n"
    "    ✓ 'glass walls with view of garden'\n"
    "Even if the photo shows shades drawn or curtains closed, describe the "
    "windows as VISIBLE — the goal is to preserve the architectural opening "
    "in the output, not to perfectly transcribe the photo.\n\n"

    "TRAP 2 — Specific colour words eat your style prompt's cross-attention. "
    "Never say:\n"
    "    × Direct colours: beige, cream, sage, navy, blood-red, forest-green, "
    "cyan, magenta, white, black, grey, brown, tan, ochre, etc.\n"
    "    × Tonal modifiers: dark, light, bright, dim, deep, pale, rich, "
    "muted, vibrant, saturated, washed-out, faded, shadowy.\n"
    "    × Specific colour-named metals: brass, gold, silver, chrome, "
    "copper, bronze, pewter, nickel.  These are NOT material categories — "
    "they imply specific yellow/gold/grey hues and conflict with style "
    "prompts that want different metallic tones.\n"
    "    × Wood species names that imply colour: walnut, oak, pine, "
    "mahogany, teak, ebony, cherry, birch, maple.  These all carry "
    "expected colour palettes.\n"
    "    × Compound traps: 'dark wood', 'dark walnut', 'blonde wood', "
    "'white oak', 'rich mahogany' — combining a material category with "
    "a tonal modifier reintroduces the colour problem.\n\n"
    "Material category words ARE OK because they're texture-coded, not "
    "colour-coded:\n"
    "    ✓ wooden (NOT 'dark wood'), polished, matte, fabric, woven, "
    "tile, brick, glass, metal (NOT 'brass'), ceramic, leather, stone, "
    "concrete, plastered, upholstered, lacquered, brushed.\n"
    "Test: would the word still apply if the room were every imaginable "
    "colour?  If yes, the word is safe.  ('Wooden' applies whether the "
    "wood is white-painted, dark-stained, or natural; 'walnut' does not.)\n\n"

    "TRAP 3 — Long enumerations of small props dilute structure tokens. "
    "Don't list 8 small items.  Pick 3-5 anchoring objects and stop.\n\n"

    "TRAP 4 — Subjective adjectives waste your 75-token budget.\n"
    "    × 'cozy', 'fresh', 'stylish', 'inviting', 'well-organised'\n"
    "Skip them.  SD doesn't render 'cozy' visually — it just burns tokens.\n\n"

    "TRAP 5 — Word ORDER matters.  SD-1.5 weights earlier tokens more "
    "heavily.  Put critical structural openings (windows, doors) EARLY in "
    "the sentence, not at the end.\n\n"

    "═══ OUTPUT FORMAT ═══\n\n"
    "Write ONE plain sentence, ~50-65 tokens, in this skeleton:\n"
    "  'a [room type] with [opening features early — windows, doorways], "
    "[main furniture in spatial layout — left/right/centre/behind], "
    "[material category tags], [a few decorative anchor objects], natural "
    "lighting'\n\n"
    "Hard rules:\n"
    "1. Start directly with 'a' — no 'This image shows', no 'The photo "
    "depicts', no quotes, no markdown.\n"
    "2. Zero specific colour words.\n"
    "3. Window / door coverings described as OPEN / VISIBLE, never "
    "CLOSED / COVERED — even if the photo shows them closed.\n"
    "4. 3-5 anchor objects, no more.\n"
    "5. Output is plain text, single sentence, ends with a period."
)


@app.post("/api/enhance_caption")
def enhance_caption(req: EnhanceCaptionReq):
    """Replace BLIP's terse caption with a richer Claude-vision caption.

    Reads the image from the active session, sends it to Claude Sonnet
    vision, stores the returned caption back in sess["caption"] (so it
    automatically flows into the next /api/stylize call), and returns it
    to the frontend so the ⟨#scene-caption⟩ input updates in place.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(
            500,
            "ANTHROPIC_API_KEY is not set. Export it before launching server.py "
            "(e.g. `export ANTHROPIC_API_KEY=sk-ant-...` in the same shell).",
        )

    sess = _need_session(req.image_id)
    img: np.ndarray = sess["rgb"]    # H, W, 3 uint8

    # Encode at modest resolution — Claude vision charges per pixel and we
    # don't need 4K to identify objects + layout.  Long edge 1024 is plenty.
    pil = Image.fromarray(img)
    long_edge = 1024
    w, h = pil.size
    if max(w, h) > long_edge:
        s = long_edge / max(w, h)
        pil = pil.resize((int(w * s), int(h * s)), Image.LANCZOS)
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=88)
    img_b64 = base64.standard_b64encode(buf.getvalue()).decode("ascii")

    # Direct REST call — keeps the dependency surface small (no anthropic
    # SDK install needed).  Sonnet is the right tradeoff: stronger than
    # Haiku at scene parsing, far cheaper than Opus, ~2-3s round-trip.
    import requests as _rq    # local import — only needed here

    body = {
        "model": "claude-sonnet-4-5",
        "max_tokens": 256,
        "messages": [{
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": img_b64,
                    },
                },
                {"type": "text", "text": CLAUDE_CAPTION_PROMPT},
            ],
        }],
    }
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }

    try:
        r = _rq.post(
            "https://api.anthropic.com/v1/messages",
            headers=headers, json=body, timeout=30,
        )
    except Exception as e:    # network / DNS / timeout
        log.error("Claude vision request failed: %s", e)
        raise HTTPException(502, f"Anthropic request failed: {e}")

    if r.status_code != 200:
        log.error("Claude vision returned %s: %s", r.status_code, r.text[:500])
        # Don't leak the API key back to the frontend even if the API
        # echoes it in the error body.
        raise HTTPException(
            r.status_code,
            f"Anthropic API error ({r.status_code}). See server log.",
        )

    try:
        data = r.json()
        # Messages API returns content as a list of blocks; we only sent
        # one text-producing instruction so block[0].text is the caption.
        text_blocks = [b for b in data.get("content", []) if b.get("type") == "text"]
        caption = (text_blocks[0]["text"] if text_blocks else "").strip()
    except Exception as e:
        log.error("Claude vision response parse failed: %s | body=%s",
                  e, r.text[:500])
        raise HTTPException(502, "Could not parse Claude response.")

    # Defensive: strip surrounding quotes if Claude wraps the caption.
    if caption and caption[0] in '"\'' and caption[-1] in '"\'':
        caption = caption[1:-1].strip()

    if not caption:
        raise HTTPException(502, "Claude returned an empty caption.")

    sess["caption"] = caption
    log.info("Caption enhanced by Claude vision: %r", caption)
    return {"caption": caption, "source": "claude-sonnet-vision"}


# --- Real-time stylize progress tracking ---
STYLIZE_PROGRESS: dict[str, dict] = {}


@app.get("/api/stylize_progress/{image_id}")
def stylize_progress(image_id: str):
    """Poll-friendly progress for the current stylize call (diffusers callback)."""
    return STYLIZE_PROGRESS.get(image_id, {"step": 0, "total": 0, "phase": "idle"})


@app.post("/api/stylize")
def stylize(req: StylizeReq):
    """Depth + Canny multi-ControlNet stylize, with optional 2x/4x upscale.

    Defaults to img2img mode (original image as init) → tight pixel-level
    structure preservation, no rough edges, no geometric drift.

    LIGHTWEIGHT mode: refuse — SD-1.5 + Realistic Vision + ControlNet
    weighs ~6-8 GB and is the single biggest memory offender.
    """
    if LIGHTWEIGHT:
        raise HTTPException(503,
            "Server in LIGHTWEIGHT mode — stylize disabled.  "
            "Restart without LIGHTWEIGHT=1 to enable style transfer.")
    sess = _need_session(req.image_id)
    img = sess["rgb"]

    # Reset progress + register live callback
    STYLIZE_PROGRESS[req.image_id] = {"step": 0, "total": 0,
                                       "phase": "starting"}
    def _cb(phase: str, step: int, total: int):
        STYLIZE_PROGRESS[req.image_id] = {
            "step": int(step), "total": int(total), "phase": phase,
        }

    try:
        out, info = stylize_mod.stylize_image(
            img, req.style_id,
            seed=req.seed,
            mode=req.mode,
            structure_strength=req.structure_strength,
            use_canny=req.use_canny,
            upscale_factor=req.upscale_factor,
            base_size=req.base_size,
            progress_cb=_cb,
            # Pass the depth map already computed in Step 2 so we don't
            # rerun the (now-large) depth model 3 times when the user
            # picks 3 styles.  Same scene → same depth, always.
            cached_depth=sess.get("depth"),
            # Pass the scene caption (auto-generated by BLIP, possibly
            # edited by the user) so the prompt is anchored to actual
            # scene content — kitchen stays kitchen, bathroom stays
            # bathroom, even at high restyle intensity.
            scene_hint=sess.get("caption", ""),
        )
    except Exception as e:
        # Log full traceback to the server terminal AND return a useful
        # message to the frontend so the user sees what broke.
        import traceback
        log.error("Stylize crashed for image_id=%s style=%s:\n%s",
                  req.image_id, req.style_id, traceback.format_exc())
        STYLIZE_PROGRESS[req.image_id] = {"step": 0, "total": 0,
                                           "phase": "error"}
        raise HTTPException(500, f"{type(e).__name__}: {str(e)[:300]}")
    STYLIZE_PROGRESS[req.image_id] = {"step": info.get("steps_total", 18),
                                       "total": info.get("steps_total", 18),
                                       "phase": "done"}

    # ── Monochrome post-processing ──────────────────────────────────────
    # Some illustration presets (Pencil Sketch, Ink Wash, Manga Ink) are
    # by definition monochrome / black-and-white media.  SD-1.5 + img2img
    # at strength 0.85 can leak residual chroma from the colourful input
    # photo through the 15% preserved noise; even with weighted negative
    # prompts the output sometimes retains visible colour casts.  When
    # the style preset declares ``"monochrome": true``, we deterministi-
    # cally desaturate the final image (RGB → Y → RGB) so the output is
    # guaranteed to be black-and-white regardless of what the diffusion
    # model produced internally.  A subtle warm-cream tint matching the
    # typical sketch-paper colour is added back so pencil/ink results
    # don't look like a flat pure-grey photograph.  This is a documented
    # post-processing fallback — the paper's §5.7 records this honestly
    # rather than pretending prompt engineering alone solved the issue.
    style_preset = stylize_mod.get_style(req.style_id) or {}
    if style_preset.get("monochrome"):
        try:
            import cv2
            # 1. Strict desaturation: collapse all chroma.
            out_gray = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)        # (H, W)
            # 2. Optional warm-paper tint — gives the output a subtle
            #    cream undertone matching real sketch paper.  Skip this
            #    for Manga Ink which wants pure B&W with no tint.
            if req.style_id == "manga_ink":
                tint = (1.00, 1.00, 1.00)   # neutral grey, no tint
            else:
                tint = (1.00, 0.98, 0.94)   # subtle cream / warm paper
            out_rgb = np.stack([
                np.clip(out_gray * tint[0], 0, 255),
                np.clip(out_gray * tint[1], 0, 255),
                np.clip(out_gray * tint[2], 0, 255),
            ], axis=-1).astype(np.uint8)
            out = out_rgb
            log.info("Monochrome post-processing applied to style %s",
                     req.style_id)
        except Exception as e:    # noqa: BLE001
            log.warning("Monochrome post-processing failed (%s) — "
                        "returning raw stylize output.", e)

    # ── Mood colour-grade post-processing ───────────────────────────────
    # Mood styles (Candlelit / Moonlit / Rainy / Foggy / Snowy / BlueHour)
    # at strength 0.55 + CN 1.3 cannot reliably override the global lighting
    # of an already-uniformly-lit input photo: the resulting outputs tend
    # to look near-identical, with only ±5% tonal differences.  When the
    # style preset declares a ``mood_lut`` value, we apply a deterministic
    # colour-grade pass after diffusion to guarantee dramatic visual
    # differentiation.  This is a documented post-processing fallback
    # (paper §5.8), parallel to the v4.5 monochrome desaturation: it uses
    # cv2 / numpy channel arithmetic to produce mood-specific tonality
    # rather than asking SD to do it during denoising.
    mood_lut = style_preset.get("mood_lut")
    if mood_lut:
        try:
            # Pass session depth so depth-aware LUTs (blue_hour, moonlit,
            # candlelit) can split exterior vs interior properly instead
            # of relying on luminance heuristics.
            out = _apply_mood_lut(out, mood_lut, depth=sess.get("depth"))
            log.info("Mood LUT '%s' applied to style %s%s",
                     mood_lut, req.style_id,
                     " (depth-aware)" if sess.get("depth") is not None else "")
        except Exception as e:    # noqa: BLE001
            log.warning("Mood LUT post-processing failed (%s) — "
                        "returning raw stylize output.", e)

    sess["stylized"] = out
    sess["active_style"] = req.style_id
    buf = io.BytesIO()
    Image.fromarray(out).save(buf, format="PNG")
    response_payload = {
        "stylized_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
        "fallback": info["fallback"],
        "fallback_reason": info.get("fallback_reason"),
        "elapsed_s": info["elapsed_s"],
        "style": info["style"]["name"],
        "mode": info["mode"],
        "use_canny": info["use_canny"],
        "upscale": info["upscale"],
        "out_size": info.get("out_size"),
    }
    # SD-1.5 + ControlNet are the single biggest MPS-buffer hoarders in
    # the pipeline.  Drop their intermediate caches so the next stylize
    # call doesn't push us over the swap threshold.
    _release_caches()
    return response_payload


class UseStylizedReq(BaseModel):
    image_id: str
    stylized_b64: str | None = None      # caller's chosen version (multi-style)


@app.post("/api/use_stylized")
def use_stylized(req: UseStylizedReq):
    """Promote a stylized image to be the working scene for click+rotate.

    Accepts an explicit ``stylized_b64`` (used by the multi-style picker
    in Step 5).  Falls back to the last-rendered ``sess['stylized']``
    when no PNG is supplied.
    """
    sess = _need_session(req.image_id)
    if req.stylized_b64:
        try:
            arr = np.array(Image.open(io.BytesIO(
                base64.b64decode(req.stylized_b64))).convert("RGB"))
        except Exception as e:
            raise HTTPException(400, f"bad stylized_b64: {e}")
        sess["stylized"] = arr
        _push_history(sess)
        sess["rgb"] = arr
    else:
        if "stylized" not in sess:
            raise HTTPException(400, "no stylized image — call /api/stylize first")
        _push_history(sess)
        sess["rgb"] = sess["stylized"]
    return {"ok": True, "w": int(sess["rgb"].shape[1]), "h": int(sess["rgb"].shape[0])}


@app.post("/api/replace")
def replace(req: ReplaceReq):
    """Prompt-driven object replacement — Adobe Generative Fill equivalent.

    Mask the clicked object, regenerate that region from a user prompt,
    promote the result as the new working scene so the user can chain
    edits (replace → replace → ...).
    """
    if LIGHTWEIGHT:
        raise HTTPException(503,
            "Server in LIGHTWEIGHT mode — replace disabled.")
    sess = _need_session(req.image_id)
    img = sess["rgb"]
    mask_bytes = base64.b64decode(req.mask_b64)
    mask = np.array(Image.open(io.BytesIO(mask_bytes)).convert("L")) > 127
    if mask.shape != img.shape[:2]:
        raise HTTPException(400, "mask shape mismatch")

    # Use the active style preset's name as default style hint, if any
    style_hint = req.style_hint
    if not style_hint and sess.get("active_style"):
        from pipeline.stylize import get_style
        s = get_style(sess["active_style"])
        if s is not None:
            style_hint = s.get("prompt", "")

    out, info = replace_object(
        img, mask,
        prompt=req.prompt,
        negative_prompt=req.negative_prompt,
        style_hint=style_hint,
        dilate_px=req.dilate_px,
        feather_px=req.feather_px,
        guidance_scale=req.guidance_scale,
        strength=req.strength,
        seed=req.seed,
    )
    _push_history(sess)
    sess["rgb"] = out                 # promote → next click sees new scene

    buf = io.BytesIO()
    Image.fromarray(out).save(buf, format="PNG")
    return {
        "replaced_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
        "method": info["method"],
        "fallback": info["fallback"],
        "prompt_used": info["prompt_used"],
        "elapsed_s": info["elapsed_s"],
    }


@app.post("/api/erase")
def erase(req: EraseReq):
    """Object removal + auto-fill (SD inpaint, fallback to TELEA)."""
    if LIGHTWEIGHT:
        raise HTTPException(503,
            "Server in LIGHTWEIGHT mode — erase disabled.")
    sess = _need_session(req.image_id)
    img = sess["rgb"]
    mask_bytes = base64.b64decode(req.mask_b64)
    mask = np.array(Image.open(io.BytesIO(mask_bytes)).convert("L")) > 127
    if mask.shape != img.shape[:2]:
        raise HTTPException(400, "mask shape mismatch")

    out, info = erase_object(img, mask,
                              dilate_px=req.dilate_px,
                              feather_px=req.feather_px)
    # Promote: erased image becomes the new working scene
    _push_history(sess)
    sess["rgb"] = out

    buf = io.BytesIO()
    Image.fromarray(out).save(buf, format="PNG")
    return {
        "erased_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
        "method": info["method"],
        "fallback": info["fallback"],
        "elapsed_s": info["elapsed_s"],
    }


# --------------------------------------------------------------------------- #
# Undo / reset — pops the previous rgb off the history stack
# --------------------------------------------------------------------------- #

class UndoReq(BaseModel):
    image_id: str


@app.post("/api/undo")
def undo(req: UndoReq):
    """Pop the last destructive op (erase / replace / use_stylized) and
    restore the previous working ``rgb``.  Returns the restored image
    so the front-end can refresh its canvas without an extra round trip.

    Stack depth (history length) is returned too, so the UI can disable
    the Undo button when there's nothing left to pop.
    """
    sess = _need_session(req.image_id)
    history = sess.get("history", [])
    if not history:
        raise HTTPException(400, "Nothing to undo — history is empty.")
    sess["rgb"] = history.pop()
    log.info("undo: stack depth = %d", len(history))

    buf = io.BytesIO()
    Image.fromarray(sess["rgb"]).save(buf, format="PNG")
    return {
        "rgb_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
        "remaining_undos": len(history),
        "w": int(sess["rgb"].shape[1]),
        "h": int(sess["rgb"].shape[0]),
    }


@app.get("/api/history_depth/{image_id}")
def history_depth(image_id: str):
    """Quick query for the front-end to know if Undo should be enabled."""
    sess = _need_session(image_id)
    return {"depth": len(sess.get("history", []))}


@app.get("/splat/{name}")
def get_splat(name: str):
    p = SCRATCH / name
    if not p.exists():
        raise HTTPException(404, "splat not found")
    return FileResponse(p, media_type="application/octet-stream")


@app.get("/views/{stem}/{name}")
def get_triposr_view(stem: str, name: str):
    """Serve one of the multi-view debug PNGs rendered after a TripoSR lift.

    Folder layout: SCRATCH/{stem}_views/view_NN.png — written by
    triposr_lift.lift_with_triposr.  Used by the front-end to grid
    multi-angle previews under the splat viewer so the user can confirm
    "did TripoSR actually understand this object as 3D" without rotating
    the splat manually.
    """
    # Restrict name to plain filenames; reject anything with separators
    # so a crafted request can't escape the views dir.
    if "/" in name or "\\" in name or ".." in name or "/" in stem or "\\" in stem:
        raise HTTPException(400, "invalid path component")
    p = SCRATCH / f"{stem}_views" / name
    if not p.exists():
        raise HTTPException(404, "view not found")
    return FileResponse(p, media_type="image/png")


@app.post("/api/harmonize")
def harmonize(req: HarmonizeReq):
    sess = _need_session(req.image_id)
    scene = sess["rgb"]
    rendered = np.array(
        Image.open(io.BytesIO(base64.b64decode(req.rendered_b64))).convert("RGBA")
    )
    if len(req.paste_bbox) != 4:
        raise HTTPException(400, "paste_bbox must be [x0,y0,x1,y1]")
    out = harmonize_composite(
        scene, rendered, tuple(req.paste_bbox),  # type: ignore[arg-type]
        use_diffusion=req.use_diffusion,
    )
    buf = io.BytesIO()
    Image.fromarray(out).save(buf, format="PNG")
    return JSONResponse({
        "composite_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
    })


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #

def _need_session(image_id: str) -> dict[str, Any]:
    sess = SESSIONS.get(image_id)
    if sess is None:
        raise HTTPException(404, "image_id not found — upload again")
    return sess


# --------------------------------------------------------------------------- #
# Entrypoint
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import uvicorn
    log.info("Device: %s", auto_device())
    log.info("Open http://127.0.0.1:8000")
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=False)
