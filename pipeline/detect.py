"""
pipeline/detect.py
==================
Object detection for "click-free" mask selection in Step 6.

Why
---
The user shouldn't have to point-click an arbitrary pixel and hope SAM2
guesses what they meant.  We run Florence-2 (Microsoft, 2024) once per
session to enumerate every object in the scene with a bbox + label.  The
frontend then shows them as clickable cards:

    [Sofa]   [Pillow]   [Lamp]   [Wall art]   …or click manually

Click "Sofa" → backend uses the bbox as a SAM2 prompt → tight mask of
just the sofa.  Hierarchy aware: smaller objects whose bbox is inside
the sofa's get subtracted (so picking "Sofa" with pillows on it gives
you the *empty* sofa).

Why Florence-2
--------------
* Microsoft 2024 release, 0.7 GB (base) — fits Mac MPS easily
* Single model does detection + region-caption + dense caption + OCR
* MIT license
* Robust on indoor furniture / household objects (Objaverse + COCO + ADE20K
  in pre-training)

Graceful degradation
--------------------
If Florence-2 isn't installed or fails to load, /api/detect returns an
empty list and the UI falls back to the legacy "click anywhere" flow.
The auto-detect feature is purely additive — never blocks anything.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .common import CACHE_DIR, auto_device

logger = logging.getLogger(__name__)


@dataclass
class DetectedObject:
    label: str                # human-readable: "sofa", "pillow", etc.
    bbox: tuple[int, int, int, int]   # (x1, y1, x2, y2) in image pixels
    score: float = 1.0        # confidence (Florence-2 doesn't give one;
                               #  we synthesise from bbox area / position)


# --------------------------------------------------------------------------- #
# Lazy loader  (manual cache that only caches success — same pattern as BLIP)
# --------------------------------------------------------------------------- #

_CACHED = {"processor": None, "model": None, "device": None}


def _get_florence():
    """Lazy-load Florence-2.  Returns (processor, model, device) tuple."""
    if _CACHED["model"] is not None:
        return _CACHED["processor"], _CACHED["model"], _CACHED["device"]

    try:
        import torch
        from transformers import AutoProcessor, AutoModelForCausalLM
    except ImportError as e:
        logger.warning("transformers / torch missing (%s) — detect disabled.", e)
        return None, None, None

    candidates = [
        "microsoft/Florence-2-base",   # ~470 MB
        "microsoft/Florence-2-large",  # ~1.5 GB, better quality
    ]
    device = auto_device()
    cache_dir = str(CACHE_DIR / "hf")
    for repo in candidates:
        try:
            logger.info("Loading Florence-2 %s on %s … "
                        "(first run downloads weights)", repo, device)
            processor = AutoProcessor.from_pretrained(
                repo, cache_dir=cache_dir, trust_remote_code=True,
            )
            # Florence-2 uses a custom modeling code, hence trust_remote_code.
            model = AutoModelForCausalLM.from_pretrained(
                repo, cache_dir=cache_dir, trust_remote_code=True,
            ).to(device).eval()
            _CACHED.update(processor=processor, model=model, device=device)
            logger.info("Florence-2 loaded: %s on %s ✓", repo, device)
            return processor, model, device
        except Exception as e:    # noqa: BLE001
            logger.warning("Florence-2 %s load failed (%s) — trying next.", repo, e)
            continue
    logger.error("All Florence-2 sizes failed — auto-detect disabled.")
    return None, None, None


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def detect_objects(rgb: np.ndarray) -> list[DetectedObject]:
    """Run object detection on an RGB image; return a list of DetectedObject.

    Empty list = detector unavailable, OR scene has no recognisable objects.
    Caller (server.py) treats both as "no auto-detect", and the frontend
    falls back to the legacy click flow.
    """
    processor, model, device = _get_florence()
    if processor is None or model is None:
        return []

    from PIL import Image as PILImage
    try:
        import torch
        pil = PILImage.fromarray(rgb)
        inputs = processor(text="<OD>", images=pil, return_tensors="pt").to(device)
        with torch.no_grad():
            out_ids = model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=1024,
                num_beams=3,
                do_sample=False,
            )
        text = processor.batch_decode(out_ids, skip_special_tokens=False)[0]
        parsed = processor.post_process_generation(
            text, task="<OD>", image_size=(pil.width, pil.height),
        )
        # parsed["<OD>"] = {"bboxes": [[x1,y1,x2,y2], ...], "labels": [...]}
        results = parsed.get("<OD>", {})
        bboxes = results.get("bboxes", [])
        labels = results.get("labels", [])
    except Exception as e:    # noqa: BLE001
        logger.warning("Florence-2 detection failed (%s) — returning empty list.", e)
        return []

    H, W = rgb.shape[:2]
    objects: list[DetectedObject] = []
    for bbox, label in zip(bboxes, labels):
        x1, y1, x2, y2 = (int(round(v)) for v in bbox)
        x1 = max(0, min(W - 1, x1))
        y1 = max(0, min(H - 1, y1))
        x2 = max(0, min(W,     x2))
        y2 = max(0, min(H,     y2))
        if x2 - x1 < 8 or y2 - y1 < 8:
            continue   # filter degenerate boxes
        # Synthesise a "score" from box area (larger objects = more
        # confident clicks for the user); UI uses this only for sorting.
        area_frac = (x2 - x1) * (y2 - y1) / (W * H)
        objects.append(DetectedObject(
            label=label.strip().lower(),
            bbox=(x1, y1, x2, y2),
            score=float(area_frac),
        ))

    # Sort largest-first — gives the user the headline objects up top
    objects.sort(key=lambda o: -o.score)
    logger.info("Detected %d objects: %s", len(objects),
                 ", ".join(f"{o.label}({o.score*100:.1f}%)" for o in objects[:8]))
    return objects


def find_children(parent: DetectedObject,
                  others: list[DetectedObject],
                  iou_thresh: float = 0.5) -> list[DetectedObject]:
    """Find smaller objects whose bbox is mostly inside `parent`'s bbox.

    Used for hierarchy-aware masking: when the user picks "Sofa", we
    subtract all children (pillows, blankets, throws sitting on the
    sofa) so the resulting mask is the *empty* sofa.

    A child o is considered "on/inside" parent p if:
        intersection_area(o, p) / area(o) >= iou_thresh
    AND area(o) < 0.7 * area(p)  (so child is meaningfully smaller).
    """
    px1, py1, px2, py2 = parent.bbox
    p_area = max(1, (px2 - px1) * (py2 - py1))
    children = []
    for o in others:
        if o is parent:
            continue
        ox1, oy1, ox2, oy2 = o.bbox
        o_area = max(1, (ox2 - ox1) * (oy2 - oy1))
        # Intersection
        ix1, iy1 = max(px1, ox1), max(py1, oy1)
        ix2, iy2 = min(px2, ox2), min(py2, oy2)
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        i_area = (ix2 - ix1) * (iy2 - iy1)
        contained = i_area / o_area
        if contained >= iou_thresh and o_area < 0.7 * p_area:
            children.append(o)
    return children
