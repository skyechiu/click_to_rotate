"""
pipeline/classify.py
====================
CLIP zero-shot classification of the clicked object → routing decision.

Why this exists
---------------
"How to lift to 3D" depends on **what** you clicked:
  * Painting / poster / TV screen   → collapse to a single plane (flat=True)
  * Floor / wall / ceiling          → also flat
  * Chair / table / piano           → multi-view 3DGS (medium quality)
  * Cup / lamp / bottle             → Zero123 back-fill is enough (full)
  * Person / face / dog             → real avatar tools (PIFu, GaussianAvatars)
  * Plant                           → no reliable single-image method

A single algorithm can't do all of these well.  We classify the masked
region, then route to the appropriate lift_to_splat config.

Method
------
CLIP ViT-B/32 zero-shot.  Build a fixed taxonomy of category prompts
("a painting", "a chair", ...), match the cropped foreground against
all of them, return the highest-scoring category.  No training needed.

Mac MPS friendly.  ~150 MB model, ~80 ms per click on M2.

Falls back to a coarse heuristic (mask shape + size) if CLIP is missing.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image

from .common import CACHE_DIR, auto_device

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Taxonomy + routing table
# --------------------------------------------------------------------------- #

CATEGORY_PROMPTS: dict[str, list[str]] = {
    "flat_surface":  ["a painting on a wall", "a poster", "a framed picture",
                      "a TV screen", "a computer monitor", "a mirror",
                      "a sign", "a bulletin board"],
    "wall_floor":    ["a wall", "a floor", "a ceiling", "a tiled surface",
                      "a wood plank floor"],
    "furniture":     ["a chair", "a table", "a bed", "a sofa", "a cabinet",
                      "a shelf", "a desk", "a piano", "a wardrobe", "a bench",
                      "a dresser", "a bookshelf", "a stool"],
    "small_object":  ["a cup", "a bottle", "a lamp", "a vase", "a book",
                      "a clock", "a candle", "a phone", "a remote control",
                      "a notebook", "a small statue"],
    "appliance":     ["a TV", "a refrigerator", "a microwave", "an oven",
                      "a washing machine", "a stove"],
    "person":        ["a person", "a face", "a human body", "a portrait"],
    "animal":        ["a dog", "a cat", "an animal"],
    "plant":         ["a potted plant", "a tree", "a flower", "leaves"],
    "textile":       ["a pillow", "a blanket", "a curtain", "a rug",
                      "a cushion", "a bedspread"],
}

# Flatten for CLIP scoring
_FLAT_PROMPTS: list[tuple[str, str]] = [
    (cat, prompt)
    for cat, prompts in CATEGORY_PROMPTS.items()
    for prompt in prompts
]


@dataclass
class ClassifyResult:
    category: str           # one of CATEGORY_PROMPTS keys
    label: str              # specific prompt that scored highest, e.g. "a chair"
    confidence: float       # softmax score in [0, 1]
    routing: dict           # see ROUTING_TABLE


ROUTING_TABLE: dict[str, dict] = {
    "flat_surface":  {"flat": True,  "quality": "fast",
                      "note": "Flat panel — collapsed to a single plane."},
    "wall_floor":    {"flat": True,  "quality": "fast",
                      "note": "Large planar surface — RANSAC plane fit."},
    "furniture":     {"flat": False, "quality": "medium",
                      "note": "Furniture — multi-view 3DGS (≈3 min)."},
    "appliance":     {"flat": False, "quality": "medium",
                      "note": "Appliance — multi-view (≈3 min)."},
    "small_object":  {"flat": False, "quality": "full",
                      "note": "Small object — Zero123 back-fill (≈60 s)."},
    "textile":       {"flat": False, "quality": "full",
                      "note": "Soft object — Zero123 back-fill works well."},
    "person":        {"flat": False, "quality": "fast",
                      "warning": "Humans are hard from single image. "
                                 "Consider PIFu / GaussianAvatars for high quality.",
                      "note": "Person — fast preview only."},
    "animal":        {"flat": False, "quality": "full",
                      "note": "Animal — Zero123 will hallucinate a back side."},
    "plant":         {"flat": False, "quality": "fast",
                      "warning": "Plants are notoriously hard for any "
                                 "single-image 3D method.",
                      "note": "Plant — fast preview only."},
    "_unknown":      {"flat": False, "quality": "fast",
                      "note": "Generic object — fast preview."},
}


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def classify_clicked_object(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    pad_frac: float = 0.10,
    bg: tuple[int, int, int] = (255, 255, 255),
) -> ClassifyResult:
    """Crop the masked region, run CLIP zero-shot, return routing decision.

    Parameters
    ----------
    image : (H, W, 3) uint8 RGB scene
    mask : (H, W) bool — what the user selected
    pad_frac : padding around the bbox before CLIP
    bg : background colour outside the mask
    """
    crop = _isolate_for_clip(image, mask, pad_frac, bg)
    if crop is None:
        return ClassifyResult("_unknown", "(empty mask)", 0.0,
                              ROUTING_TABLE["_unknown"])

    model_pack = _get_clip()
    if model_pack is None:
        # Heuristic fallback: large + low-aspect → likely flat surface
        return _heuristic_classify(image, mask)

    return _clip_classify(model_pack, crop)


# --------------------------------------------------------------------------- #
# CLIP path
# --------------------------------------------------------------------------- #

@lru_cache(maxsize=1)
def _get_clip():
    """Lazy-load CLIP via transformers.  Returns None if unavailable."""
    try:
        import torch
        from transformers import CLIPModel, CLIPProcessor
    except ImportError:
        return None

    device = auto_device()
    try:
        model = CLIPModel.from_pretrained(
            "openai/clip-vit-base-patch32",
            cache_dir=str(CACHE_DIR / "hf"),
        ).to(device).eval()
        processor = CLIPProcessor.from_pretrained(
            "openai/clip-vit-base-patch32",
            cache_dir=str(CACHE_DIR / "hf"),
        )
    except Exception as e:    # noqa: BLE001
        logger.warning("CLIP load failed: %s", e)
        return None

    # Pre-encode all category prompts ONCE.
    # Defensive: some transformers versions return a tensor directly,
    # others wrap it in BaseModelOutputWithPooling.  Unwrap if needed.
    prompts = [p for _, p in _FLAT_PROMPTS]
    with torch.no_grad():
        text_inputs = processor(text=prompts, return_tensors="pt",
                                 padding=True).to(device)
        text_features = model.get_text_features(**text_inputs)
        if hasattr(text_features, "pooler_output"):
            text_features = text_features.pooler_output
        elif hasattr(text_features, "last_hidden_state"):
            text_features = text_features.last_hidden_state[:, 0, :]
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    logger.info("CLIP ViT-B/32 loaded; %d prompts pre-encoded.", len(prompts))
    return {"model": model, "processor": processor,
            "text_features": text_features, "device": device}


def _clip_classify(pack: dict, crop_pil: Image.Image) -> ClassifyResult:
    import torch
    model = pack["model"]; processor = pack["processor"]
    text_feats = pack["text_features"]; device = pack["device"]

    with torch.no_grad():
        img_inputs = processor(images=crop_pil, return_tensors="pt").to(device)
        img_features = model.get_image_features(**img_inputs)
        if hasattr(img_features, "pooler_output"):
            img_features = img_features.pooler_output
        elif hasattr(img_features, "last_hidden_state"):
            img_features = img_features.last_hidden_state[:, 0, :]
        img_features = img_features / img_features.norm(dim=-1, keepdim=True)
        sims = (img_features @ text_feats.T).squeeze(0)   # (n_prompts,)
        probs = sims.softmax(dim=0).cpu().numpy()

    best = int(probs.argmax())
    cat, label = _FLAT_PROMPTS[best]
    return ClassifyResult(
        category=cat,
        label=label,
        confidence=float(probs[best]),
        routing=ROUTING_TABLE.get(cat, ROUTING_TABLE["_unknown"]),
    )


# --------------------------------------------------------------------------- #
# Heuristic fallback
# --------------------------------------------------------------------------- #

def _heuristic_classify(image: np.ndarray, mask: np.ndarray) -> ClassifyResult:
    """Coarse classifier from mask shape only — used when CLIP isn't installed."""
    H, W = image.shape[:2]
    coverage = float(mask.sum()) / float(H * W)
    if not mask.any():
        return ClassifyResult("_unknown", "empty", 0.0, ROUTING_TABLE["_unknown"])

    ys, xs = np.where(mask)
    bw = xs.max() - xs.min() + 1
    bh = ys.max() - ys.min() + 1
    aspect = bw / max(bh, 1)

    # Very large coverage with rectangular shape → likely flat surface
    if coverage > 0.20 and 0.7 < aspect < 1.6:
        return ClassifyResult("wall_floor", "(heuristic: large rectangle)",
                              0.5, ROUTING_TABLE["wall_floor"])
    if coverage > 0.05 and 1.4 < aspect:
        # Wide-and-short blob — could be a table or a strip of flooring
        return ClassifyResult("furniture", "(heuristic: wide blob)",
                              0.4, ROUTING_TABLE["furniture"])
    return ClassifyResult("_unknown", "(heuristic fallback)",
                          0.3, ROUTING_TABLE["_unknown"])


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _isolate_for_clip(
    image: np.ndarray, mask: np.ndarray, pad_frac: float, bg,
) -> Image.Image | None:
    """Crop to bbox + pad, replace masked-out background with ``bg``."""
    if not mask.any():
        return None
    ys, xs = np.where(mask)
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    side = max(x1 - x0, y1 - y0)
    pad = int(side * pad_frac)
    H, W = image.shape[:2]
    x0 = max(0, x0 - pad); y0 = max(0, y0 - pad)
    x1 = min(W, x1 + pad); y1 = min(H, y1 + pad)
    crop = image[y0:y1, x0:x1].copy()
    sub_mask = mask[y0:y1, x0:x1]
    crop[~sub_mask] = bg
    return Image.fromarray(crop)
