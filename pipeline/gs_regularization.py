"""
pipeline/gs_regularization.py
=============================
Cheap stability boosters that get added to any 3D Gaussian Splat
optimization loop.  Each term is one or two lines of torch but the
combined effect is the difference between "spray of points" and
"clean surface that holds up under rotation".

Four terms (all designed to be easy to weight independently):

  1. opacity   -- push every Gaussian to either fully opaque or fully off
                  (no soft halos that make geometry look smudged)
  2. scale_max -- punish Gaussians whose any axis exceeds max_scale
                  (no degenerate "needles" or "pancakes" stretched across the scene)
  3. isotropy  -- pull aspect ratio toward a target band
                  (allow surface-aligned anisotropy but not extreme)
  4. compact   -- pull each Gaussian toward its nearest neighbour cluster
                  (kills floaters drifting in empty space)

Usage
-----

    from pipeline.gs_regularization import RegConfig, total_reg_loss

    cfg = RegConfig()           # sensible defaults
    reg = total_reg_loss(
        positions = gs.positions,
        scales    = gs.scales,
        opacities = gs.opacities,
        cfg = cfg,
    )
    loss = render_loss + reg

The defaults are tuned for object-level scenes (1m-ish bbox).
For room-level scenes scale ``max_scale`` and ``compact_k_neighbors``
proportionally.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #

@dataclass
class RegConfig:
    # Opacity sharpness term — pushes opacities toward {0, 1}
    lambda_opacity: float = 0.01

    # Scale-cap term — punish any axis exceeding max_scale (in scene units)
    lambda_scale_max: float = 0.05
    max_scale: float = 0.10

    # Isotropy band — keep scale_max / scale_min within target ratio
    lambda_isotropy: float = 0.005
    target_aniso_ratio: float = 4.0   # a:b:c can vary up to 4x

    # Compactness — pull every Gaussian toward its k-nearest neighbours
    lambda_compact: float = 0.002
    compact_k_neighbors: int = 6
    compact_subsample: int = 4096      # cap KNN cost on large clouds


# --------------------------------------------------------------------------- #
# Individual terms (each returns a scalar torch tensor)
# --------------------------------------------------------------------------- #

def opacity_sharpness_loss(opacities: torch.Tensor) -> torch.Tensor:
    """Bimodal pressure: penalise opacity values that sit in the middle.

    ``loss = mean( o * (1 - o) )`` — minimised when each opacity is 0 or 1.
    """
    o = opacities.squeeze().clamp(0.0, 1.0)
    return (o * (1.0 - o)).mean()


def scale_cap_loss(scales: torch.Tensor, max_scale: float) -> torch.Tensor:
    """Hinge penalty on any axis exceeding ``max_scale``."""
    excess = F.relu(scales - max_scale)
    return (excess ** 2).mean()


def isotropy_band_loss(scales: torch.Tensor, target_ratio: float) -> torch.Tensor:
    """Penalise extreme anisotropy: ``max(scale) / min(scale) > target_ratio``.

    Surface-aligned Gaussians naturally have aspect ratio ~3-4 (long along
    surface, narrow across).  Anything beyond that is usually a degenerate
    "needle" that disappears at oblique viewing angles.
    """
    s_max, _ = scales.max(dim=-1)
    s_min, _ = scales.min(dim=-1)
    ratio = s_max / (s_min + 1e-8)
    return F.relu(ratio - target_ratio).mean()


def compactness_loss(
    positions: torch.Tensor,
    k: int = 6,
    subsample: int = 4096,
) -> torch.Tensor:
    """Pull each Gaussian toward its k nearest neighbours' centroid.

    This is the floater killer: Gaussians drifting alone in space have no
    near neighbours, so the centroid pull pushes them back toward the bulk
    of the cloud.

    For large clouds we randomly subsample to keep KNN cost bounded.
    """
    N = positions.shape[0]
    if N < k + 1:
        return positions.new_zeros(())

    if N > subsample:
        idx = torch.randperm(N, device=positions.device)[:subsample]
        sub = positions[idx]
    else:
        sub = positions

    # Pairwise squared distances within sub
    diff = sub.unsqueeze(0) - sub.unsqueeze(1)        # (M, M, 3)
    d2 = (diff ** 2).sum(dim=-1)                      # (M, M)
    d2.fill_diagonal_(float("inf"))

    # k smallest distances per point
    nn_d2, nn_idx = d2.topk(k, largest=False, dim=1)  # (M, k)
    nn_pts = sub[nn_idx]                              # (M, k, 3)
    centroid = nn_pts.mean(dim=1)                     # (M, 3)
    diff_to_centroid = (sub - centroid)
    return (diff_to_centroid ** 2).sum(dim=-1).mean()


# --------------------------------------------------------------------------- #
# Aggregator
# --------------------------------------------------------------------------- #

def total_reg_loss(
    positions: torch.Tensor,
    scales: torch.Tensor,
    opacities: torch.Tensor,
    cfg: RegConfig | None = None,
) -> torch.Tensor:
    """Weighted sum of the four regularisation terms.

    Parameters
    ----------
    positions : (N, 3) torch.float
    scales    : (N, 3) torch.float — log-space NOT supported here; pass the
                actual sigmas (i.e. ``exp(log_scale)`` if your model stores
                logs)
    opacities : (N,) or (N, 1) torch.float in [0, 1]
    cfg : RegConfig | None — defaults if None

    Returns
    -------
    torch.float scalar — sum of weighted terms.
    """
    cfg = cfg or RegConfig()

    L_op = opacity_sharpness_loss(opacities)
    L_sc = scale_cap_loss(scales, cfg.max_scale)
    L_is = isotropy_band_loss(scales, cfg.target_aniso_ratio)
    L_co = compactness_loss(positions,
                            k=cfg.compact_k_neighbors,
                            subsample=cfg.compact_subsample)

    return (
        cfg.lambda_opacity   * L_op
        + cfg.lambda_scale_max * L_sc
        + cfg.lambda_isotropy  * L_is
        + cfg.lambda_compact   * L_co
    )


def reg_breakdown(
    positions: torch.Tensor,
    scales: torch.Tensor,
    opacities: torch.Tensor,
    cfg: RegConfig | None = None,
) -> dict[str, float]:
    """Return each term's value separately — useful for tensorboard logging."""
    cfg = cfg or RegConfig()
    with torch.no_grad():
        return {
            "opacity":  float(opacity_sharpness_loss(opacities)),
            "scale_max": float(scale_cap_loss(scales, cfg.max_scale)),
            "isotropy": float(isotropy_band_loss(scales, cfg.target_aniso_ratio)),
            "compact":  float(compactness_loss(
                positions, k=cfg.compact_k_neighbors, subsample=cfg.compact_subsample
            )),
        }
