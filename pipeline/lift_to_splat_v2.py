"""
pipeline/lift_to_splat_v2.py
============================
Two-stage image → 3D Gaussian Splat orchestrator.

Composes the six new modules into a single function.  This is the
"high quality, doesn't deform when rotated" path:

    isolated RGBA
        │
        ▼
    [① mv_imagedream]      4 consistent views (replaces Zero123)
        │
        ▼
    [② normal_estimation]  per-view normal map
        │
        ▼
    [③ dust3r_prior]       cross-view dense pointmap, shared frame
        │
        ▼
    [④ gs_optimizer]       multi-view + normal + pointmap + 4 reg terms
        │
        ▼
    [⑤ sds_refine]         optional SD-critic post-process (off by default)
        │
        ▼
    .splat                 INRIA layout, 32 B/Gaussian, real anisotropic

Quality presets
---------------
``"fast"``   single-view depth-backproject (legacy lift_to_splat.py path)
``"medium"`` multi-view + reg, no SDS, ~1500 steps
``"high"``   medium + SDS refinement, ~+200 steps
``"max"``    high + DUSt3R prior + Marigold normals (heavy)

Output is a dict with ``"path"``, ``"n_points"``, ``"bbox"``, ``"steps_used"``,
plus ``"components"`` listing which optional priors actually fired.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .common import SCRATCH

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Quality presets
# --------------------------------------------------------------------------- #

@dataclass
class V2Config:
    use_imagedream: bool = True
    use_normals: bool = True
    use_dust3r: bool = True
    use_sds: bool = False
    n_optim_steps: int = 1500
    image_size: int = 256
    n_views: int = 4
    elevation_deg: float = 5.0


PRESETS: dict[str, V2Config] = {
    "fast":   V2Config(use_imagedream=False, use_normals=False, use_dust3r=False,
                       use_sds=False, n_optim_steps=0),
    "medium": V2Config(use_imagedream=True,  use_normals=False, use_dust3r=False,
                       use_sds=False, n_optim_steps=1500),
    "high":   V2Config(use_imagedream=True,  use_normals=True,  use_dust3r=False,
                       use_sds=True,  n_optim_steps=1500),
    "max":    V2Config(use_imagedream=True,  use_normals=True,  use_dust3r=True,
                       use_sds=True,  n_optim_steps=2000),
}


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def lift_to_splat_v2(
    rgba: np.ndarray,
    out_path: Path | str | None = None,
    quality: str = "high",
    style_reference: np.ndarray | None = None,
) -> dict:
    """Two-stage lift with multi-view priors.

    See module docstring for what each preset turns on.
    """
    cfg = PRESETS.get(quality, PRESETS["high"])
    out_path = Path(out_path) if out_path else SCRATCH / "object_v2.splat"
    components: dict[str, str] = {}

    # ── ① Multi-view generation ────────────────────────────────────────────
    if cfg.use_imagedream:
        from .mv_imagedream import generate_multiviews
        logger.info("[v2] generating %d multi-views (ImageDream)…", cfg.n_views)
        views = generate_multiviews(
            rgba, num_views=cfg.n_views,
            elevation_deg=cfg.elevation_deg,
            image_size=cfg.image_size,
        )
        components["multiview"] = f"{len(views)} views"
    else:
        # Fall back to the legacy single-view depth path
        logger.info("[v2] preset 'fast' → using legacy depth-backproject path.")
        from .lift_to_splat import lift_to_splat
        return lift_to_splat(rgba, out_path=out_path, quality="fast")

    # ── ② Normal estimation ────────────────────────────────────────────────
    normals = None
    if cfg.use_normals:
        from .normal_estimation import estimate_normals_batch
        logger.info("[v2] estimating per-view normals (Marigold)…")
        rgbs = [_view_rgb(v) for v in views]
        normals = estimate_normals_batch(rgbs)
        components["normals"] = f"{len(normals)} maps"

    # ── ③ DUSt3R cross-view pointmap prior ─────────────────────────────────
    pointmap_prior = None
    if cfg.use_dust3r:
        from .dust3r_prior import compute_pointmap_prior, initial_points_from_prior
        logger.info("[v2] running DUSt3R pointmap prior…")
        pointmap_prior = compute_pointmap_prior(views)
        if pointmap_prior is not None:
            components["dust3r"] = "ok"

    # ── seed initial points ────────────────────────────────────────────────
    if pointmap_prior is not None:
        from .dust3r_prior import initial_points_from_prior
        init_pts, _ = initial_points_from_prior(pointmap_prior, max_points=30_000)
        # Colour seeds by sampling the first view
        init_cols = _colours_from_first_view(views[0])
        if init_cols.shape[0] != init_pts.shape[0]:
            init_cols = np.tile(np.array([200, 200, 200], dtype=np.uint8),
                                 (init_pts.shape[0], 1))
        components["init_points"] = f"dust3r:{init_pts.shape[0]}"
    else:
        # Bootstrap from front view depth-backproject
        from .lift_to_splat import _estimate_depth, _backproject
        rgb0 = _view_rgb(views[0])
        d0 = _estimate_depth(rgb0, model_size="small")
        a0 = views[0].rgba[..., 3]
        init_pts, init_cols = _backproject(rgb0, d0, a0)
        components["init_points"] = f"depth:{init_pts.shape[0]}"
        if init_pts.shape[0] > 30_000:
            keep = np.random.choice(init_pts.shape[0], 30_000, replace=False)
            init_pts = init_pts[keep]
            init_cols = init_cols[keep]

    # ── ④ Multi-view 3DGS optimisation ─────────────────────────────────────
    from .gs_optimizer import GSOptimConfig, optimise_gs, gs_to_splat
    opt_cfg = GSOptimConfig(n_steps=cfg.n_optim_steps,
                             image_size=cfg.image_size)
    logger.info("[v2] optimising 3DGS for %d steps…", opt_cfg.n_steps)
    gs = optimise_gs(
        init_points=init_pts,
        init_colors=init_cols,
        views=views,
        normals=normals,
        pointmap_prior=pointmap_prior,
        cfg=opt_cfg,
    )
    components["optim"] = f"{opt_cfg.n_steps} steps · {len(gs)} gaussians"

    # ── ⑤ SDS refinement (optional) ────────────────────────────────────────
    if cfg.use_sds:
        try:
            from .sds_refine import SDSConfig, sds_refine
            logger.info("[v2] SDS refinement…")
            gs = sds_refine(gs, style_reference=style_reference,
                             cfg=SDSConfig(n_steps=200))
            components["sds"] = "200 steps"
        except Exception as e:    # noqa: BLE001
            logger.warning("[v2] SDS refinement skipped: %s", e)

    # ── Write .splat ───────────────────────────────────────────────────────
    gs_to_splat(gs, out_path)
    bbox = _bbox_of_gs(gs)
    return {
        "path": str(out_path),
        "n_points": int(len(gs)),
        "bbox": bbox,
        "components": components,
        "preset": quality,
    }


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _view_rgb(v) -> np.ndarray:
    """RGBA → RGB on white background, suitable for normal/depth models."""
    rgba = v.rgba
    if rgba.shape[-1] == 3:
        return rgba
    a = rgba[..., 3:4].astype(np.float32) / 255.0
    rgb = rgba[..., :3].astype(np.float32)
    bg = np.full_like(rgb, 255)
    return (a * rgb + (1 - a) * bg).astype(np.uint8)


def _colours_from_first_view(v) -> np.ndarray:
    """Sample colours uniformly from the front view's foreground."""
    rgba = v.rgba
    keep = rgba[..., 3] > 32
    if not keep.any():
        return np.zeros((0, 3), dtype=np.uint8)
    return rgba[keep][..., :3].astype(np.uint8)


def _bbox_of_gs(gs) -> tuple:
    import torch
    with torch.no_grad():
        p = gs.positions.detach().cpu().numpy()
    return (
        float(p[:, 0].min()), float(p[:, 0].max()),
        float(p[:, 1].min()), float(p[:, 1].max()),
        float(p[:, 2].min()), float(p[:, 2].max()),
    )
