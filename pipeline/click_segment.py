"""
pipeline/click_segment.py
=========================
Stage ① — Click-prompt segmentation with SAM2.

This is the *one* feature that turns the whole product around (cf. Adobe
Project Turn Style → Rotate Object).  The user clicks on an object in
the canvas; SAM2 returns up to 3 hierarchical masks at part / object /
scene granularity.  We expose ALL THREE so the user can cycle through
them — picking the right granularity from a single click is a vision
problem we shouldn't try to auto-solve.

The implementation has a graceful fallback: if SAM2 is not installed,
we use a colour-flood (cv2 floodFill) approximation so the UI is still
testable.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from .common import CACHE_DIR, auto_device

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Output container — one SAM2 candidate
# --------------------------------------------------------------------------- #

@dataclass
class MaskCandidate:
    mask: np.ndarray                       # H × W bool
    score: float                           # SAM2's predicted IoU
    coverage: float                        # mask area / image area
    bbox: tuple[int, int, int, int]


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def click_to_candidates(
    image: np.ndarray, x: int, y: int,
) -> list[MaskCandidate]:
    """Return up to 3 candidate masks for one click, **smallest first**.

    SAM2's ``multimask_output=True`` returns three masks at part / object
    / scene scale.  We sort by coverage ascending so cycling [next] always
    grows the selection.  Coverage > 0.6 is treated as "scene-level" and
    pushed to the end (most clicks want object-level, not the entire scene
    minus a small detail).
    """
    predictor = _get_sam_predictor()
    if predictor is not None:
        masks, scores = _sam_predict_all(predictor, image, x, y)
    else:
        logger.warning("SAM2 not installed — using cv2 floodFill fallback (single mask).")
        masks = [_flood_fallback(image, x, y)]
        scores = [0.5]

    H, W = image.shape[:2]
    total = float(H * W)
    cands = []
    for m, s in zip(masks, scores):
        cov = float(m.sum()) / total
        if cov < 1e-4:    # empty / near-empty masks
            continue
        cands.append(MaskCandidate(
            mask=m.astype(bool), score=float(s), coverage=cov,
            bbox=_bbox_from_mask(m),
        ))

    if not cands:
        # Ensure at least one (degenerate) candidate so the UI doesn't break
        empty = np.zeros((H, W), dtype=bool); empty[y, x] = True
        cands = [MaskCandidate(mask=empty, score=0.0, coverage=1.0/total,
                                bbox=(x, y, x+1, y+1))]

    # Sort: coverage ascending, but push "scene-level" (>60%) to the end
    def _key(c: MaskCandidate):
        return (c.coverage > 0.6, c.coverage)
    cands.sort(key=_key)
    return cands


def click_to_mask(image: np.ndarray, x: int, y: int) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Backwards-compatible single-mask wrapper — returns the smallest reasonable
    candidate (the new default)."""
    cands = click_to_candidates(image, x, y)
    return cands[0].mask, cands[0].bbox


# --------------------------------------------------------------------------- #
# Auto-detect — multi-object selection surface (paper §5.62)
# --------------------------------------------------------------------------- #
#
# Instead of click-to-segment (user must hunt-and-aim), run SAM 2's
# AutomaticMaskGenerator over the whole image and return a curated list
# of well-isolated objects with CLIP-derived semantic labels.  The
# front-end renders these as a thumbnail gallery; user picks one and
# proceeds to lift.  See paper §5.62 for the design rationale.

def auto_detect_objects(
    image: np.ndarray,
    *,
    max_objects: int = 12,
    min_area_frac: float = 0.005,    # smaller than 0.5% = noise / sub-part
    max_area_frac: float = 0.40,     # larger than 40% = "everything"
    points_per_side: int = 32,
    pred_iou_thresh: float = 0.86,
    stability_score_thresh: float = 0.92,
    min_mask_region_area: int = 1000,
) -> list[dict]:
    """Run SAM 2 auto-mask on the full image, label each, return top-K.

    Returns
    -------
    list of dicts (one per detected object), sorted by stability_score
    descending and capped at max_objects::

        {
            "mask": np.bool_ (H, W),
            "bbox": (x0, y0, x1, y1),
            "area_px": int,
            "area_frac": float,
            "stability_score": float,
            "predicted_iou": float,
            "label": str,                 # CLIP-predicted semantic label
            "confidence": float,          # CLIP softmax confidence
            "category": str,              # ROUTING_TABLE category
        }

    Returns ``[]`` if SAM 2 is unavailable.
    """
    try:
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    except ImportError:
        logger.warning("sam2.automatic_mask_generator not available — "
                       "auto_detect returning empty list.")
        return []

    predictor = _get_sam_predictor()
    if predictor is None:
        logger.warning("SAM 2 predictor not loaded — auto_detect returning empty.")
        return []

    H, W = image.shape[:2]
    total_area = float(H * W)

    # AutomaticMaskGenerator wants a model, not a predictor.  The predictor
    # exposes `.model` as the underlying SAM2 module on recent sam2 versions.
    model = getattr(predictor, "model", None)
    if model is None:
        # Some sam2 builds attach the model as `_model` instead.  Try both.
        model = getattr(predictor, "_model", None)
    if model is None:
        logger.warning("Cannot find SAM2 underlying model on predictor — "
                       "auto_detect aborted.")
        return []

    logger.info("auto_detect: starting SAM2 AutomaticMaskGenerator "
                "(grid=%d×%d → %d candidates, IoU≥%.2f, stability≥%.2f) "
                "on %dx%d image…",
                points_per_side, points_per_side,
                points_per_side * points_per_side,
                pred_iou_thresh, stability_score_thresh, W, H)

    generator = SAM2AutomaticMaskGenerator(
        model=model,
        points_per_side=points_per_side,
        pred_iou_thresh=pred_iou_thresh,
        stability_score_thresh=stability_score_thresh,
        min_mask_region_area=min_mask_region_area,
        output_mode="binary_mask",
    )
    raw_masks = generator.generate(image)
    logger.info("auto_detect: SAM2 returned %d raw mask candidates.",
                len(raw_masks))

    # ── Filter by area + stability + dedupe ────────────────────────────
    filtered = []
    for m in raw_masks:
        area = int(m["area"])
        frac = area / total_area
        if frac < min_area_frac or frac > max_area_frac:
            continue
        filtered.append({
            "mask": np.asarray(m["segmentation"], dtype=bool),
            "area_px": area,
            "area_frac": frac,
            "stability_score": float(m["stability_score"]),
            "predicted_iou": float(m["predicted_iou"]),
            # SAM 2's bbox is XYWH; convert to XYXY for our convention.
            "bbox": _xywh_to_xyxy(m["bbox"]),
        })
    filtered.sort(key=lambda x: x["stability_score"], reverse=True)
    logger.info("auto_detect: %d masks after area/stability filter.",
                len(filtered))

    # ── NMS / dedupe — drop masks with high IoU against an earlier kept one ──
    kept: list[dict] = []
    iou_threshold = 0.70
    for cand in filtered:
        if any(_mask_iou(cand["mask"], k["mask"]) > iou_threshold for k in kept):
            continue
        kept.append(cand)
        if len(kept) >= max_objects:
            break

    logger.info("auto_detect: %d masks after NMS dedupe (IoU≤%.2f) → top %d kept.",
                len(kept), iou_threshold, len(kept))

    # ── CLIP-label each kept mask ──────────────────────────────────────
    # ClassifyResult fields: .category, .label, .confidence, .routing
    # (NOT .score — that was a previous-iteration field name).
    try:
        from .classify import classify_clicked_object
        for cand in kept:
            res = classify_clicked_object(image, cand["mask"])
            cand["label"] = res.label
            cand["confidence"] = float(res.confidence)
            cand["category"] = res.category
    except Exception as e:    # noqa: BLE001
        logger.warning("auto_detect: CLIP labelling failed (%s) — "
                       "returning masks without labels.", e)
        for cand in kept:
            cand.setdefault("label", "object")
            cand.setdefault("confidence", 0.0)
            cand.setdefault("category", "_unknown")

    return kept


def _xywh_to_xyxy(b) -> tuple[int, int, int, int]:
    x, y, w, h = b
    return (int(x), int(y), int(x + w), int(y + h))


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection-over-union of two boolean masks of the same shape."""
    inter = int(np.logical_and(a, b).sum())
    if inter == 0:
        return 0.0
    union = int(np.logical_or(a, b).sum())
    return inter / max(union, 1)


# --------------------------------------------------------------------------- #
# SAM2 path
# --------------------------------------------------------------------------- #

@lru_cache(maxsize=1)
def _get_sam_predictor():
    """Lazy-load SAM2.  Returns None if package is not available."""
    try:
        from sam2.sam2_image_predictor import SAM2ImagePredictor
    except ImportError:
        return None

    # Priority cascade — try Large first (~750 MB, tightest boundaries on
    # small soft objects like pillows / vases / lampshades), fall back
    # through smaller sizes if download or memory is a problem.  The bigger
    # weights make a real difference on cluttered indoor scenes — the
    # small variant is what was producing the loose pillow masks the user
    # complained about.
    for repo in (
        "facebook/sam2-hiera-large",   # ~750 MB, sharpest masks
        "facebook/sam2-hiera-small",   # ~180 MB
        "facebook/sam2-hiera-tiny",    # ~80 MB, last resort
    ):
        try:
            predictor = SAM2ImagePredictor.from_pretrained(
                repo,
                cache_dir=str(CACHE_DIR / "sam2"),
                device=auto_device(),
            )
            logger.info("SAM2 loaded: %s on %s ✓", repo, auto_device())
            return predictor
        except Exception as e:    # noqa: BLE001
            logger.warning("SAM2 %s unavailable (%s) — trying smaller size.", repo, e)
            continue
    logger.warning("All SAM2 sizes failed — using cv2 floodFill fallback.")
    return None


def _sam_predict_all(predictor, image: np.ndarray, x: int, y: int):
    """Return all 3 SAM2 candidate masks + their predicted IoU scores.

    Each candidate is post-refined with cv2.grabCut to snap the boundary
    to actual image edges using GMM colour modelling.  This is critical
    on low-contrast objects (a blue pillow on a blue sofa, a beige lamp
    against a beige wall) where SAM2 alone gives a wobbly boundary.
    """
    predictor.set_image(image)
    masks, scores, _ = predictor.predict(
        point_coords=np.array([[x, y]], dtype=np.float32),
        point_labels=np.array([1], dtype=np.int32),    # 1 = positive
        multimask_output=True,
    )
    refined = []
    for m in masks.astype(bool):
        try:
            refined.append(_grabcut_refine(image, m))
        except Exception as e:    # noqa: BLE001
            logger.debug("grabCut refine skipped (%s) — using raw SAM2 mask.", e)
            refined.append(m)
    return refined, list(scores)


def _grabcut_refine(image: np.ndarray, mask: np.ndarray, iters: int = 3) -> np.ndarray:
    """Snap a coarse mask to image edges using cv2.grabCut.

    Parameters
    ----------
    image : (H, W, 3) uint8 RGB
    mask  : (H, W) bool — SAM2's predicted mask
    iters : int — grabCut iterations.  3 is enough for cosmetic refinement;
        5+ starts hallucinating.

    Method
    ------
    Build a 4-state grabCut input:
        BGD (definite background) — far outside the SAM mask
        PR_BGD (probable background) — narrow band outside the SAM edge
        PR_FGD (probable foreground) — narrow band inside the SAM edge
        FGD (definite foreground) — interior of the SAM mask

    grabCut then fits a Gaussian Mixture Model to FGD and BGD pixels and
    iteratively re-classifies the PR bands.  Result: the mask edge moves
    to wherever the colour distribution actually changes — which is
    usually exactly where the human eye sees the object boundary.
    """
    import cv2

    H, W = mask.shape
    if not mask.any():
        return mask

    # Build trimap.  Erode for definite-FGD, dilate for definite-BGD;
    # the band in between gets PR_FGD / PR_BGD.
    m_uint8 = (mask.astype(np.uint8) * 255)
    band_px = max(4, int(0.01 * max(H, W)))   # ~1% of image size
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (band_px, band_px))
    inner = cv2.erode(m_uint8, kernel, iterations=1) > 0      # definite FGD
    outer = cv2.dilate(m_uint8, kernel, iterations=2) > 0     # PR_FGD boundary
    far_outer = cv2.dilate(m_uint8, kernel, iterations=4) > 0 # PR_BGD boundary

    gc_mask = np.full((H, W), cv2.GC_BGD, dtype=np.uint8)
    gc_mask[far_outer & ~outer] = cv2.GC_PR_BGD
    gc_mask[outer & ~mask] = cv2.GC_PR_BGD
    gc_mask[mask & ~inner] = cv2.GC_PR_FGD
    gc_mask[inner] = cv2.GC_FGD

    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)

    # cv2.grabCut expects BGR.
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cv2.grabCut(bgr, gc_mask, None, bgd_model, fgd_model,
                iters, cv2.GC_INIT_WITH_MASK)
    refined = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD),
                       True, False)

    # Sanity: if grabCut wiped out the mask (rare, happens when the colour
    # distribution is too uniform), fall back to the original SAM mask.
    if refined.sum() < 0.3 * mask.sum():
        return mask
    return refined


# --------------------------------------------------------------------------- #
# Fallback path — colour flood-fill
# --------------------------------------------------------------------------- #

def _flood_fallback(image: np.ndarray, x: int, y: int) -> np.ndarray:
    """Approximate mask via OpenCV floodFill in HSV space.

    Used when SAM2 is not installed.  Fine for prototyping the UI but
    quality is far below SAM2 — install SAM2 for production.
    """
    import cv2
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    H, W = image.shape[:2]
    flood_mask = np.zeros((H + 2, W + 2), dtype=np.uint8)
    cv2.floodFill(
        hsv.copy(),
        flood_mask,
        seedPoint=(int(x), int(y)),
        newVal=0,
        loDiff=(8, 30, 30),
        upDiff=(8, 30, 30),
        flags=4 | (255 << 8),
    )
    return flood_mask[1:-1, 1:-1].astype(bool)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int]:
    if not mask.any():
        return (0, 0, 0, 0)
    ys, xs = np.where(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


# --------------------------------------------------------------------------- #
# Smoke test
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 4:
        print("usage: click_segment.py <image> <x> <y>")
        sys.exit(1)
    img = np.array(Image.open(sys.argv[1]).convert("RGB"))
    x, y = int(sys.argv[2]), int(sys.argv[3])
    mask, bbox = click_to_mask(img, x, y)
    print(f"mask: {mask.shape}, hits = {int(mask.sum())} px")
    print(f"bbox: {bbox}")
