"""
pipeline/lift_to_splat.py
=========================
Stage ③ — turn an isolated RGBA object into a 3D Gaussian Splat file.

Mac-friendly path:
   isolated RGBA                  (from object_isolate.py)
        │
        ▼
   Depth Anything V2 (small)      runs on MPS in ~0.5 s
        │
        ▼
   back-project to point cloud    pinhole at virtual focal length
        │
        ▼
   per-point Gaussians            isotropic small scale; SH degree 0
        │
        ▼
   write .splat                   INRIA layout: 32 bytes per point

The optional Zero123-plus enrichment step (in ``render_views.py``) generates
4 novel views of the object, runs depth on each, and merges the resulting
point clouds before splat conversion.  Skipped on the *fast* preset.
"""

from __future__ import annotations

import logging
import struct
from pathlib import Path

import numpy as np

from .common import CACHE_DIR, SCRATCH, auto_device, preset

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def lift_to_splat(
    rgba: np.ndarray,
    out_path: Path | str | None = None,
    quality: str = "fast",
    flat: bool = False,
) -> dict:
    """Turn an RGBA object into a .splat file.

    Parameters
    ----------
    rgba : ``H × W × 4`` uint8
    out_path : Path | None — where to write the .splat (default = ``cache/scratch/object.splat``)
    quality : ``"fast" | "full"`` — toggles Zero123 multi-view enrichment
    flat : bool — if True, treat the object as a planar surface (paintings,
        posters, TV screens, photos on a wall).  Replaces the depth map
        with its median over the mask, so the resulting splat lies on a
        single plane.  Single-image monocular depth otherwise lifts the
        painted *content* as if it were real 3D geometry — the classic
        "warped carpet" failure mode for flat objects.

    Returns
    -------
    info : ``{"path": str, "n_points": int, "bbox": (xmin..zmax)}``
    """
    cfg = preset(quality)
    out_path = Path(out_path) if out_path else SCRATCH / "object.splat"

    # ── Front-side depth ──────────────────────────────────────────────────
    rgb = rgba[..., :3]
    alpha = rgba[..., 3]
    front_depth = _estimate_depth(rgb, model_size=cfg["depth_model_size"])

    # Flat-object override: collapse to a single plane (uses the median of
    # depth values within the mask, which is robust to outliers).
    if flat:
        valid = alpha > 32
        if valid.any():
            target = float(np.median(front_depth[valid]))
            front_depth = np.full_like(front_depth, target)
            logger.info("Flat mode: collapsed depth to plane at z=%.3f", target)
    else:
        # Auto-detect large planar regions (floors, walls, table tops) and
        # replace their bumpy single-image depth with a RANSAC-fitted plane.
        # Small / clearly 3D objects fall through unchanged.
        try:
            from .geometry_refine import auto_planarize_depth
            mask_bool = alpha > 32
            front_depth, report = auto_planarize_depth(front_depth, mask_bool)
            if report.is_planar:
                logger.info("Auto-planarized: rms=%.3f, inliers=%.1f%%",
                            report.rms_residual_m, report.inlier_ratio * 100)
        except Exception as e:    # noqa: BLE001
            logger.debug("auto_planarize_depth skipped (%s)", e)

    # Use the matting-refined alpha so per-Gaussian opacity carries the
    # anti-aliased silhouette into the .splat (fixes jagged edges / eggshell).
    front_pts, front_cols, front_op = _backproject_with_alpha(
        rgb, front_depth, alpha
    )

    pts_list  = [front_pts]
    cols_list = [front_cols]
    op_list   = [front_op]

    # ── Optional back-side fill via Zero123-plus ──────────────────────────
    if cfg["use_zero123"]:
        try:
            from .render_views import generate_back_views
            for view_rgba, az_deg in generate_back_views(rgba):
                view_rgb = view_rgba[..., :3]
                view_alpha = view_rgba[..., 3]
                view_depth = _estimate_depth(view_rgb, model_size=cfg["depth_model_size"])
                pts, cols, op = _backproject_with_alpha(view_rgb, view_depth, view_alpha)
                pts = _rotate_around_y(pts, np.deg2rad(az_deg))
                pts_list.append(pts)
                cols_list.append(cols)
                op_list.append(op)
            logger.info("Added %d back-side views via Zero123-plus.", len(pts_list) - 1)
        except Exception as e:    # noqa: BLE001
            logger.warning("Zero123 enrichment failed: %s — continuing with front only.", e)

    points = np.concatenate(pts_list, axis=0)
    colors = np.concatenate(cols_list, axis=0)
    opacity = np.concatenate(op_list, axis=0)

    # ── Downsample to keep browser FPS healthy ────────────────────────────
    if points.shape[0] > cfg["splat_max_points"]:
        keep = np.random.choice(points.shape[0], cfg["splat_max_points"], replace=False)
        points = points[keep]
        colors = colors[keep]
        opacity = opacity[keep]

    write_splat(out_path, points, colors, opacity=opacity)
    bbox = (
        float(points[:, 0].min()), float(points[:, 0].max()),
        float(points[:, 1].min()), float(points[:, 1].max()),
        float(points[:, 2].min()), float(points[:, 2].max()),
    )
    return {
        "path": str(out_path),
        "n_points": int(points.shape[0]),
        "bbox": bbox,
    }


# --------------------------------------------------------------------------- #
# Depth (Depth Anything V2 small)
# --------------------------------------------------------------------------- #

_DEPTH_PIPE: dict = {}


def _estimate_depth(rgb: np.ndarray, model_size: str = "small") -> np.ndarray:
    # ── 1. Prefer depth_pipeline's canonical DepthEstimator if reachable ────
    # See pipeline/depth_adapter.py — this avoids duplicating the wrapper.
    try:
        from . import depth_adapter
        bridged = depth_adapter.estimate_depth(rgb, model_size)
        if bridged is not None:
            if bridged.shape != rgb.shape[:2]:
                from PIL import Image as PILImage
                bridged = np.array(
                    PILImage.fromarray(bridged).resize(
                        (rgb.shape[1], rgb.shape[0]), PILImage.BILINEAR
                    ),
                    dtype=np.float32,
                )
            return _normalize_depth_range(bridged)
    except Exception as e:    # noqa: BLE001
        logger.debug("depth_adapter bridge unavailable (%s) — using inline.", e)

    # ── 2. Inline fallback — local HF transformers pipeline ────────────────
    pipe = _get_depth_pipe(model_size)
    if pipe is None:
        # Last-resort fallback: gradient → fake depth so UI still works
        logger.warning("Depth model unavailable — using gradient fallback.")
        gx = np.gradient(rgb.mean(axis=2).astype(np.float32))[1]
        return (gx - gx.min()) / max(gx.max() - gx.min(), 1e-6) * 0.5 + 0.25

    from PIL import Image as PILImage
    out = pipe(PILImage.fromarray(rgb))
    depth = np.array(out["depth"], dtype=np.float32)
    if depth.shape != rgb.shape[:2]:
        depth = np.array(
            PILImage.fromarray(depth).resize(
                (rgb.shape[1], rgb.shape[0]), PILImage.BILINEAR
            ),
            dtype=np.float32,
        )
    return _normalize_depth_range(depth)


def estimate_depth_best_effort(
    rgb: np.ndarray,
    preferred_sizes: tuple[str, ...] = ("large", "base", "small"),
) -> tuple[np.ndarray, str]:
    """Try a cascade of Depth Anything V2 sizes, returning the first that works.

    Use this for *quality-sensitive*, *one-shot* paths (stylize input, depth
    visualisation step).  Do NOT use for per-click hot paths (lift_to_splat,
    normal estimation) — those should stay on `_estimate_depth(model_size="small")`
    to keep clicks responsive.

    Returns
    -------
    (depth, size_used)  — depth is normalised to [0.3, 1.3]; size_used is
    the actual model size that produced this output ("large" / "base" /
    "small" / "fallback").
    """
    for size in preferred_sizes:
        try:
            d = _estimate_depth(rgb, model_size=size)
            # Detect the gradient last-resort fallback: range will be very
            # narrow and we shouldn't claim it as a real DAv2 result.
            if (d.max() - d.min()) < 0.3:
                logger.warning("Depth(%s) returned narrow range — likely "
                                "gradient fallback; trying smaller size.", size)
                continue
            logger.info("Depth Anything V2 (%s) succeeded.", size)
            return d, size
        except Exception as e:    # noqa: BLE001
            logger.warning("Depth Anything V2 (%s) failed (%s) — trying next.", size, e)
            continue

    # Everything failed — return the gradient fallback explicitly
    logger.error("All depth model sizes failed; returning gradient fallback.")
    gx = np.gradient(rgb.mean(axis=2).astype(np.float32))[1]
    fake = (gx - gx.min()) / max(gx.max() - gx.min(), 1e-6) * 0.5 + 0.25
    return fake.astype(np.float32), "fallback"


def _normalize_depth_range(depth: np.ndarray) -> np.ndarray:
    """Clip to [0.3, 1.3] so the splat lives at a reasonable scale.

    Shared by both the bridged and inline paths so depth values from
    either source feed the back-projector at the same scale.
    """
    d_min, d_max = float(depth.min()), float(depth.max())
    if d_max - d_min < 1e-6:
        return np.full_like(depth, 0.8)
    return 0.3 + (depth - d_min) / (d_max - d_min) * 1.0


def _get_depth_pipe(size: str):
    if size in _DEPTH_PIPE:
        return _DEPTH_PIPE[size]
    try:
        from transformers import pipeline as hf_pipeline
        model_id = {
            "small": "depth-anything/depth-anything-v2-small-hf",
            "base":  "depth-anything/depth-anything-v2-base-hf",
            "large": "depth-anything/depth-anything-v2-large-hf",
        }[size]
        pipe = hf_pipeline(
            task="depth-estimation",
            model=model_id,
            device=auto_device(),
            model_kwargs={"cache_dir": str(CACHE_DIR / "hf")},
        )
        _DEPTH_PIPE[size] = pipe
        logger.info("Depth Anything V2 (%s) loaded on %s", size, auto_device())
        return pipe
    except Exception as e:    # noqa: BLE001
        logger.warning("Depth pipeline init failed: %s", e)
        _DEPTH_PIPE[size] = None
        return None


# --------------------------------------------------------------------------- #
# Geometry: pinhole back-projection
# --------------------------------------------------------------------------- #

def _backproject(
    rgb: np.ndarray,
    depth: np.ndarray,
    alpha: np.ndarray,
    fov_deg: float = 50.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert (rgb, depth, alpha) to (Nx3 points, Nx3 colours).

    Note: the per-point alpha (used as Gaussian opacity in the splat
    file) is propagated by the caller via ``write_splat`` — see the
    matte-aware version called by ``lift_to_splat``.
    """
    H, W = depth.shape
    keep = alpha > 32  # ignore mostly-transparent pixels
    if not keep.any():
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)

    f = 0.5 * W / np.tan(np.deg2rad(fov_deg) / 2.0)
    cx, cy = (W - 1) / 2.0, (H - 1) / 2.0
    ys, xs = np.where(keep)
    z = depth[ys, xs]
    x = (xs - cx) * z / f
    y = (ys - cy) * z / f
    pts = np.stack([x, -y, -z], axis=1).astype(np.float32)   # GL convention
    cols = rgb[ys, xs].astype(np.uint8)

    # Centre the cloud at origin so it rotates nicely in the viewer
    pts -= pts.mean(axis=0, keepdims=True)
    return pts, cols


def _backproject_with_alpha(
    rgb: np.ndarray, depth: np.ndarray, alpha: np.ndarray,
    fov_deg: float = 50.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Same as ``_backproject`` but also returns the per-point alpha
    (uint8) — used to set Gaussian opacity proportional to the matting
    confidence so the .splat boundary is anti-aliased."""
    H, W = depth.shape
    keep = alpha > 32
    if not keep.any():
        return (np.zeros((0, 3), dtype=np.float32),
                np.zeros((0, 3), dtype=np.uint8),
                np.zeros((0,), dtype=np.uint8))
    f = 0.5 * W / np.tan(np.deg2rad(fov_deg) / 2.0)
    cx, cy = (W - 1) / 2.0, (H - 1) / 2.0
    ys, xs = np.where(keep)
    z = depth[ys, xs]
    x = (xs - cx) * z / f
    y = (ys - cy) * z / f
    pts = np.stack([x, -y, -z], axis=1).astype(np.float32)
    cols = rgb[ys, xs].astype(np.uint8)
    op = alpha[ys, xs].astype(np.uint8)
    pts -= pts.mean(axis=0, keepdims=True)
    return pts, cols, op


def _rotate_around_y(points: np.ndarray, theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, 0, s],
                  [0, 1, 0],
                  [-s, 0, c]], dtype=np.float32)
    return points @ R.T


# --------------------------------------------------------------------------- #
# .splat writer (INRIA layout — 32 bytes / point)
# --------------------------------------------------------------------------- #

def write_splat(path: Path | str, points: np.ndarray, colors: np.ndarray,
                opacity: np.ndarray | None = None,
                base_scale: float = 0.012) -> None:
    """Write a minimal valid .splat file.

    Each splat = 32 bytes:
      pos      : 3 × float32  (12 B)
      scale    : 3 × float32  (12 B)  isotropic, ``base_scale`` × bbox extent
      color    : 4 × uint8    ( 4 B)  RGBA  (alpha = per-point opacity)
      rotation : 4 ×  uint8   ( 4 B)  quaternion in (x, y, z, w) order

    ``opacity`` (uint8 per point, optional) — when supplied, sets the
    .splat alpha channel from the matting matte so silhouette pixels
    render as semi-transparent Gaussians.  This is the per-Gaussian
    anti-alias that fixes "jagged edges" in the 3D viewer.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if points.shape[0] == 0:
        path.write_bytes(b"")
        return

    extent = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
    s = max(base_scale * extent / 1.5, 1e-4)

    if opacity is None:
        opacity = np.full(points.shape[0], 255, dtype=np.uint8)

    with open(path, "wb") as f:
        for i in range(points.shape[0]):
            x, y, z = points[i]
            r, g, b = colors[i]
            op = int(opacity[i])
            # position
            f.write(struct.pack("<fff", float(x), float(y), float(z)))
            # scale (isotropic)
            f.write(struct.pack("<fff", s, s, s))
            # colour rgba — alpha = matte opacity
            f.write(struct.pack("<BBBB", int(r), int(g), int(b), op))
            # identity quaternion (x, y, z, w) ≈ (128, 128, 128, 255)
            f.write(struct.pack("<BBBB", 128, 128, 128, 255))


# --------------------------------------------------------------------------- #
# Smoke test
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import sys
    from PIL import Image
    rgba = np.array(Image.open(sys.argv[1]).convert("RGBA"))
    out = lift_to_splat(rgba, quality="fast")
    print(out)
