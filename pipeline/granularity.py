"""
pipeline/granularity.py
=======================
Training-free Continuous Granularity Slider — Phase 4 paper contribution.

Bridges SAM2's discrete 3-level hierarchical output (part / object / scene)
with GraCo-style continuous granularity control, **without any training**.

Algorithm
---------
For SAM2 candidates ``M_0 ⊂ M_1 ⊂ M_2`` (sorted by coverage):

    1. Compute signed distance transform of each:
           SDF_i(x, y) = +d   if (x, y) ∈ M_i
                       = -d   otherwise

    2. Place each anchor at a fixed granularity:
           anchor_g = [0.0, 0.5, 1.0]    (one per candidate)

    3. For a query g ∈ [0, 1]:
           a, b = neighbouring anchors bracketing g
           t = (g - a) / (b - a)
           SDF_g = (1 - t) * SDF_a + t * SDF_b

    4. Threshold:
           M_g = { (x, y) : SDF_g(x, y) ≥ 0 }

Why SDF (not direct mask) interpolation
--------------------------------------
* Direct mask blending of binary masks produces non-binary "half-transparent"
  borders that are not valid masks — you must threshold, but the threshold
  position is arbitrary.
* SDF interpolation gives **isodistance evolution**: every intermediate
  level is a clean binary mask whose boundary moves smoothly from M_a's
  boundary to M_b's boundary. Each step IS a real, reasonable selection.

This is the key technical insight — a contribution worth publishing.

Why this is novel vs GraCo (CVPR 2024)
--------------------------------------
GraCo trains an "Any-Granularity Mask Generator" (AGG) on synthesised
pseudo-labels at part/object/scene scale, then trains a decoder head
conditioned on a continuous granularity input.  Cost: extra training data,
extra training time, model-specific.

Our SDF interpolation:
  * No training, no extra data.
  * Works on any SAM-family checkpoint that returns hierarchical candidates.
  * Computed in O(N log N) per mask via scipy.ndimage.distance_transform_edt.
  * Empirically smooth at any number of levels.

Trade-off: GraCo's neural prediction can interpolate semantically (e.g. a
chair's leg → arm → seat → whole chair); SDF interpolation is purely
geometric — it morphs through the *shapes* SAM2 already knows, without
inventing new ones.  For most click-to-pick UX this is sufficient.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Output container
# --------------------------------------------------------------------------- #

@dataclass
class GranularityLevel:
    """One pre-computed mask along the continuous granularity axis."""
    g: float                       # granularity value in [0, 1]
    mask: np.ndarray               # H × W bool
    coverage: float                # fraction of image area
    bbox: tuple[int, int, int, int]


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def interpolate_levels(
    candidate_masks: list[np.ndarray],
    n_levels: int = 11,
) -> list[GranularityLevel]:
    """Pre-compute ``n_levels`` masks evenly spaced over g ∈ [0, 1].

    Parameters
    ----------
    candidate_masks : list[np.ndarray]
        2 or 3 SAM2 candidate masks, sorted **smallest first**.  The
        outputs of ``click_segment.click_to_candidates``.
    n_levels : int
        Number of slider steps (default 11 → g = 0.0, 0.1, …, 1.0).

    Returns
    -------
    list[GranularityLevel] of length ``n_levels``.
    """
    if not candidate_masks:
        raise ValueError("Need at least one candidate mask")

    # Single candidate → all levels are the same mask
    if len(candidate_masks) == 1:
        return [_to_level(g, candidate_masks[0])
                for g in np.linspace(0.0, 1.0, n_levels)]

    sdfs = [_signed_distance(m) for m in candidate_masks]

    # Place anchors evenly across [0, 1]
    anchors = np.linspace(0.0, 1.0, len(candidate_masks))
    grid = np.linspace(0.0, 1.0, n_levels)

    levels: list[GranularityLevel] = []
    for g in grid:
        # Find the bracketing anchors
        idx = int(np.searchsorted(anchors, g, side="right")) - 1
        idx = max(0, min(idx, len(anchors) - 2))
        a, b = anchors[idx], anchors[idx + 1]
        t = 0.0 if b - a < 1e-9 else (g - a) / (b - a)

        sdf_g = (1.0 - t) * sdfs[idx] + t * sdfs[idx + 1]
        mask = sdf_g >= 0.0
        levels.append(_to_level(float(g), mask))

    return levels


def interpolate_at(
    candidate_masks: list[np.ndarray],
    g: float,
) -> np.ndarray:
    """Compute the morphed mask at a single granularity ``g`` ∈ [0, 1]."""
    g = float(np.clip(g, 0.0, 1.0))
    if not candidate_masks:
        raise ValueError("Need at least one candidate mask")
    if len(candidate_masks) == 1:
        return candidate_masks[0].astype(bool)

    sdfs = [_signed_distance(m) for m in candidate_masks]
    anchors = np.linspace(0.0, 1.0, len(candidate_masks))
    idx = int(np.searchsorted(anchors, g, side="right")) - 1
    idx = max(0, min(idx, len(anchors) - 2))
    a, b = anchors[idx], anchors[idx + 1]
    t = 0.0 if b - a < 1e-9 else (g - a) / (b - a)

    sdf_g = (1.0 - t) * sdfs[idx] + t * sdfs[idx + 1]
    return sdf_g >= 0.0


# --------------------------------------------------------------------------- #
# Internals
# --------------------------------------------------------------------------- #

def _signed_distance(mask: np.ndarray) -> np.ndarray:
    """SDF: positive inside, negative outside, in pixel units.

    Uses scipy's exact Euclidean distance transform.  Falls back to a
    cheap OpenCV-based approximation if scipy is unavailable.
    """
    m = mask.astype(bool)
    if not m.any():
        return np.full(m.shape, -float(max(m.shape)), dtype=np.float32)
    if m.all():
        return np.full(m.shape, float(max(m.shape)), dtype=np.float32)

    try:
        from scipy.ndimage import distance_transform_edt
        d_in = distance_transform_edt(m)
        d_out = distance_transform_edt(~m)
        sdf = d_in.astype(np.float32) - d_out.astype(np.float32)
        return sdf
    except ImportError:
        import cv2
        m_u8 = (m * 255).astype(np.uint8)
        d_in = cv2.distanceTransform(m_u8, cv2.DIST_L2, 5)
        d_out = cv2.distanceTransform(255 - m_u8, cv2.DIST_L2, 5)
        return (d_in - d_out).astype(np.float32)


def _bbox_of(mask: np.ndarray) -> tuple[int, int, int, int]:
    if not mask.any():
        return (0, 0, 0, 0)
    ys, xs = np.where(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _to_level(g: float, mask: np.ndarray) -> GranularityLevel:
    return GranularityLevel(
        g=float(g),
        mask=mask.astype(bool),
        coverage=float(mask.sum()) / float(mask.size),
        bbox=_bbox_of(mask),
    )
