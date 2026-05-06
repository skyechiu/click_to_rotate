"""
pipeline/geometry_refine.py
===========================
Geometric refinement to stop single-image-depth distortion.

The problem
-----------
Single-image monocular depth (Depth Anything V2 etc.) treats every pixel
independently.  For large *planar* regions (floor, wall, table top, painting,
TV screen) it produces a slightly bumpy/curved surface — when you lift this
to 3DGS and rotate, the surface stretches like a warped sheet of paper.

The fix
-------
Detect "this masked region is planar" automatically, then **replace the
per-pixel depth in that region with a single fitted plane**.  Anchor:
RANSAC against the mask's back-projected point cloud.

Inspired by Total3DUnderstanding (CVPR 2020) and SceneCAD's planar
primitives — both of which fit explicit planes for floors / walls /
ceilings before reconstructing free-form furniture.

What still NEEDS multi-view (no plane fix possible)
---------------------------------------------------
* Pianos, chairs, vases, complex furniture — these have real 3D shape
  beyond what one camera sees.  They benefit from ``medium / high / max``
  quality presets which run ImageDream + multi-view 3DGS optimisation.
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
class PlanarityReport:
    is_planar: bool
    rms_residual_m: float       # RMS distance of inliers to fitted plane (metres)
    inlier_ratio: float         # fraction of mask pixels within the plane
    plane: np.ndarray | None    # (a, b, c, d) such that a*x + b*y + c*z + d = 0


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def auto_planarize_depth(
    depth: np.ndarray,
    mask: np.ndarray,
    *,
    fov_deg: float = 50.0,
    rms_threshold: float = 0.04,
    inlier_ratio_threshold: float = 0.78,
    coverage_threshold: float = 0.04,
    max_iterations: int = 200,
) -> tuple[np.ndarray, PlanarityReport]:
    """If ``mask`` covers a (mostly) planar surface, replace the depth values
    inside it with the depth of a fitted plane.

    Parameters
    ----------
    depth : (H, W) float32 — current depth map (in arbitrary scale)
    mask : (H, W) bool — region of interest
    fov_deg : float — assumed camera FOV for back-projection
    rms_threshold : float — max RMS residual (in fraction of scene scale)
                            for a fit to count as "planar"
    inlier_ratio_threshold : float — min fraction of mask pixels that must
                            lie within ``rms_threshold`` of the fitted plane
    coverage_threshold : float — only auto-planarize if the mask covers at
                            least this fraction of the image (small masks
                            are usually meaningful 3D objects, not surfaces)
    max_iterations : int — RANSAC trials

    Returns
    -------
    refined_depth, report
        ``refined_depth`` equals ``depth`` outside the mask; inside the mask
        it is either the original depth (if not planar) or the plane-fitted
        depth (if planar).
    """
    H, W = depth.shape
    n_mask = int(mask.sum())
    coverage = n_mask / float(H * W)

    if coverage < coverage_threshold:
        logger.debug("Skip planarize: coverage %.3f < %.3f", coverage, coverage_threshold)
        return depth, PlanarityReport(False, np.inf, 0.0, None)

    pts, indices = _backproject_mask(depth, mask, fov_deg)
    if pts.shape[0] < 50:
        return depth, PlanarityReport(False, np.inf, 0.0, None)

    plane, inlier_mask, rms = _ransac_plane(pts, max_iterations=max_iterations,
                                             rms_threshold=rms_threshold)
    inlier_ratio = float(inlier_mask.mean())
    scene_scale = float(np.linalg.norm(pts.std(axis=0)) + 1e-6)
    rms_norm = rms / scene_scale

    is_planar = (rms_norm < rms_threshold) and (inlier_ratio > inlier_ratio_threshold)
    if not is_planar:
        return depth, PlanarityReport(False, rms_norm, inlier_ratio, plane)

    # Replace depth inside the mask with plane-evaluated depth
    refined = depth.copy()
    a, b, c, d = plane
    if abs(c) < 1e-6:
        # Plane parallel to camera ray — degenerate, skip
        return depth, PlanarityReport(False, rms_norm, inlier_ratio, plane)

    f = 0.5 * W / np.tan(np.deg2rad(fov_deg) / 2.0)
    cx, cy = (W - 1) / 2.0, (H - 1) / 2.0
    ys, xs = np.where(mask)
    # For pixel (x, y) the ray is (X, Y, Z) = z * ((x-cx)/f, -(y-cy)/f, -1)
    # Plug into plane: a*X + b*Y + c*Z + d = 0
    rx = (xs - cx) / f
    ry = -(ys - cy) / f
    rz = -np.ones_like(rx)
    denom = a * rx + b * ry + c * rz
    safe = np.abs(denom) > 1e-6
    z = np.zeros_like(rx)
    z[safe] = -d / denom[safe]
    # Convert back to depth convention used by Depth Anything (positive)
    refined[ys[safe], xs[safe]] = np.abs(z[safe])

    logger.info("Planarized region: coverage=%.2f%% rms=%.3f inliers=%.1f%%",
                coverage * 100, rms_norm, inlier_ratio * 100)
    return refined, PlanarityReport(True, rms_norm, inlier_ratio, plane)


# --------------------------------------------------------------------------- #
# Internals
# --------------------------------------------------------------------------- #

def _backproject_mask(
    depth: np.ndarray, mask: np.ndarray, fov_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Back-project mask pixels to 3D using a simple pinhole model."""
    H, W = depth.shape
    f = 0.5 * W / np.tan(np.deg2rad(fov_deg) / 2.0)
    cx, cy = (W - 1) / 2.0, (H - 1) / 2.0
    ys, xs = np.where(mask & (depth > 1e-6))
    z = depth[ys, xs]
    x = (xs - cx) * z / f
    y = -(ys - cy) * z / f
    pts = np.stack([x, y, -z], axis=1).astype(np.float32)
    return pts, np.stack([ys, xs], axis=1)


def _ransac_plane(
    points: np.ndarray,
    max_iterations: int = 200,
    rms_threshold: float = 0.04,
    sample_size: int = 3,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit a plane ax+by+cz+d=0 to ``points`` via RANSAC.

    Returns
    -------
    plane : np.ndarray (4,) — (a, b, c, d) with unit normal
    inliers : np.ndarray (N,) bool
    rms : float — RMS distance of inliers to the plane
    """
    N = points.shape[0]
    if N < sample_size:
        return np.zeros(4), np.zeros(N, dtype=bool), float("inf")

    scene_scale = float(np.linalg.norm(points.std(axis=0)) + 1e-6)
    inlier_dist = rms_threshold * scene_scale

    rng = np.random.default_rng(0)
    best_inliers = np.zeros(N, dtype=bool)
    best_plane = np.zeros(4)
    best_count = 0

    for _ in range(max_iterations):
        idx = rng.choice(N, size=sample_size, replace=False)
        sample = points[idx]
        v1 = sample[1] - sample[0]
        v2 = sample[2] - sample[0]
        n = np.cross(v1, v2)
        norm = float(np.linalg.norm(n))
        if norm < 1e-8:
            continue
        n = n / norm
        d = -float(np.dot(n, sample[0]))
        plane = np.array([n[0], n[1], n[2], d], dtype=np.float32)
        residuals = np.abs(points @ n + d)
        inliers = residuals < inlier_dist
        count = int(inliers.sum())
        if count > best_count:
            best_count = count
            best_inliers = inliers
            best_plane = plane

    if best_count < sample_size:
        return best_plane, best_inliers, float("inf")

    # Refit using least-squares on the inlier set
    inlier_pts = points[best_inliers]
    centroid = inlier_pts.mean(axis=0)
    centred = inlier_pts - centroid
    _, _, vh = np.linalg.svd(centred, full_matrices=False)
    normal = vh[-1]
    if normal[2] > 0:    # consistent sign
        normal = -normal
    d = -float(np.dot(normal, centroid))
    refined_plane = np.array([normal[0], normal[1], normal[2], d], dtype=np.float32)

    residuals = np.abs(points @ normal + d)
    refined_inliers = residuals < inlier_dist
    rms = float(np.sqrt((residuals[refined_inliers] ** 2).mean())) if refined_inliers.any() else float("inf")
    return refined_plane, refined_inliers, rms
