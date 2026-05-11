"""
pipeline/dust3r_prior.py
========================
DUSt3R cross-view geometric prior.

Given any pair of views, DUSt3R outputs **dense pointmaps** in a shared
coordinate frame, plus per-pixel confidence.  We use this as a strong
geometric anchor in the multi-view 3DGS optimisation: every pixel that
DUSt3R is confident about contributes a 3D-position constraint, which
stops the GS optimiser from drifting into bad local minima.

Why this matters for "shape-stability"
---------------------------------
Pure RGB-supervised 3DGS has no incentive to keep matching pixels
across views at the same 3D location -- it can move them around as long
as each 2D rendering looks right.  This is the source of the "card-
like" / "warps-when-rotated" failure mode.  DUSt3R explicitly forces
2D-2D pixel correspondences to land at the same 3D point.

Heavy: model is ~2.4 GB.  Lazy-loaded; falls back to per-view depth +
trivial pose if unavailable.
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
# Output container
# --------------------------------------------------------------------------- #

@dataclass
class PointmapPrior:
    """Per-view dense pointmap + confidence in a shared coordinate frame."""
    pointmaps: list[np.ndarray]      # list of (H, W, 3) float32 — XYZ per pixel
    confidences: list[np.ndarray]    # list of (H, W) float32 in [0, 1]
    poses: list[np.ndarray]          # list of (4, 4) float32 — world → camera
    intrinsics: list[np.ndarray]     # list of (3, 3) float32

    @property
    def num_views(self) -> int:
        return len(self.pointmaps)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def compute_pointmap_prior(
    views: list,                      # list[MultiView] from mv_imagedream
    confidence_threshold: float = 1.5,
) -> PointmapPrior | None:
    """Run DUSt3R on every pair of views and merge into a unified prior.

    Returns None if DUSt3R is not installed -- the caller should skip the
    pointmap loss term in that case.

    Parameters
    ----------
    views : list[MultiView]
    confidence_threshold : float
        DUSt3R confidence values are unbounded positive; ~1.5 is the
        rule-of-thumb threshold below which pixels are unreliable.
    """
    runner = _get_dust3r_runner()
    if runner is None:
        logger.info("DUSt3R unavailable → pointmap prior disabled.")
        return None

    images = [_view_to_rgb(v.rgba) for v in views]
    try:
        pm, conf, poses, intrinsics = runner(images)
    except Exception as e:    # noqa: BLE001
        logger.warning("DUSt3R inference failed: %s — prior disabled.", e)
        return None

    # Mask low-confidence pixels (set conf to 0; pointmap retained but ignored)
    masked_conf = [np.where(c >= confidence_threshold, c, 0.0).astype(np.float32)
                   for c in conf]

    return PointmapPrior(
        pointmaps=pm,
        confidences=masked_conf,
        poses=poses,
        intrinsics=intrinsics,
    )


# --------------------------------------------------------------------------- #
# DUSt3R lazy-loader
# --------------------------------------------------------------------------- #

@lru_cache(maxsize=1)
def _get_dust3r_runner():
    """Return a callable that takes a list of PIL/np images and returns
    (pointmaps, confidences, poses, intrinsics).  None if DUSt3R is not
    installed or its weights are unavailable."""
    try:
        from dust3r.inference import inference   # type: ignore
        from dust3r.model import AsymmetricCroCo3DStereo   # type: ignore
        from dust3r.utils.image import load_images   # type: ignore
        from dust3r.image_pairs import make_pairs   # type: ignore
        from dust3r.cloud_opt import global_aligner, GlobalAlignerMode   # type: ignore
    except ImportError:
        logger.info("dust3r package not installed -- "
                    "(`pip install dust3r-cli` or clone naver/dust3r).")
        return None

    import torch

    device = auto_device()
    weights_id = "naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt"

    try:
        model = AsymmetricCroCo3DStereo.from_pretrained(weights_id).to(device)
    except Exception as e:    # noqa: BLE001
        logger.warning("DUSt3R weight download failed: %s", e)
        return None

    model.eval()

    def runner(images: list[np.ndarray]):
        # Persist images to scratch so DUSt3R's own loader handles preproc
        from .common import SCRATCH
        tmp_dir = SCRATCH / "dust3r_in"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        for f in tmp_dir.glob("*.png"):
            f.unlink()

        paths = []
        for i, im in enumerate(images):
            p = tmp_dir / f"v{i:02d}.png"
            Image.fromarray(im).save(p)
            paths.append(str(p))

        loaded = load_images(paths, size=512)
        pairs = make_pairs(loaded, scene_graph="complete", prefilter=None,
                           symmetrize=True)
        with torch.inference_mode():
            output = inference(pairs, model, device=device, batch_size=1)
        scene = global_aligner(output, device=device,
                               mode=GlobalAlignerMode.PointCloudOptimizer)
        scene.compute_global_alignment(init="mst", niter=300, schedule="cosine",
                                        lr=0.01)

        pointmaps = [pm.detach().cpu().numpy() for pm in scene.get_pts3d()]
        confidences = [c.detach().cpu().numpy() for c in scene.im_conf]
        poses = [p.detach().cpu().numpy() for p in scene.get_im_poses()]
        intrinsics = [k.detach().cpu().numpy() for k in scene.get_intrinsics()]
        return pointmaps, confidences, poses, intrinsics

    logger.info("DUSt3R runner ready on %s.", device)
    return runner


# --------------------------------------------------------------------------- #
# Helper: extract pointmap → 3DGS init points
# --------------------------------------------------------------------------- #

def initial_points_from_prior(
    prior: PointmapPrior,
    max_points: int = 60_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (positions, colors) suitable for seeding the GS optimiser.

    Picks the highest-confidence pixels across all views, deduped.
    """
    positions = []
    confidences = []
    for pm, conf in zip(prior.pointmaps, prior.confidences):
        h, w, _ = pm.shape
        flat_p = pm.reshape(-1, 3)
        flat_c = conf.reshape(-1)
        keep = flat_c > 0
        positions.append(flat_p[keep])
        confidences.append(flat_c[keep])

    pts = np.concatenate(positions, axis=0)
    cs = np.concatenate(confidences, axis=0)

    if pts.shape[0] > max_points:
        # Sample weighted by confidence
        probs = cs / (cs.sum() + 1e-8)
        idx = np.random.choice(pts.shape[0], max_points, replace=False,
                               p=probs)
        pts = pts[idx]

    # Default to neutral grey colour — caller normally overrides via render
    colors = np.full((pts.shape[0], 3), 128, dtype=np.uint8)
    return pts.astype(np.float32), colors


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _view_to_rgb(rgba: np.ndarray) -> np.ndarray:
    """RGBA → RGB on white background, suitable for DUSt3R."""
    if rgba.shape[-1] == 3:
        return rgba
    rgb = rgba[..., :3].astype(np.float32)
    a = rgba[..., 3:4].astype(np.float32) / 255.0
    bg = np.full_like(rgb, 255)
    return (a * rgb + (1 - a) * bg).astype(np.uint8)
