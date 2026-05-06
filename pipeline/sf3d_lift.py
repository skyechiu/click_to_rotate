"""
pipeline/sf3d_lift.py
=====================
Single-image-to-3D via SF3D (Stability AI's "Stable Fast 3D", Aug 2024).

Why SF3D over TripoSR
---------------------
SF3D is the architectural successor to TripoSR.  Same triplane backbone,
but trained with explicit:

  * silhouette / boundary loss (kills the "halo / gray panel" we kept
    fighting in TripoSR)
  * UV unwrap + texture bake head (proper textured GLB output, not just
    vertex colors that come out as mid-gray)
  * better training-data preprocessing (cleaner edge supervision)

Empirically: same ~3-5 s inference, much cleaner output for our use
case (cushions, lamps, indoor objects against a non-trivial background).

Mac MPS notes
-------------
SF3D's reference repo assumes CUDA for two specific dependencies:
  * ``texture_baker`` (CUDA kernel) — used to bake mesh textures
  * ``slangtorch`` (CUDA shader compiler) — used by texture_baker

On Mac these will be missing.  We catch the import errors and call
``model.run_image(..., bake_resolution=0, remesh="none")`` which skips
the texture baking step and returns a vertex-coloured mesh instead.
That's good enough for our splat viewer; users who want true UV
textures should run on Linux/CUDA.

Public API mirrors triposr_lift.lift_with_triposr exactly so the
caller in server.py can swap them at routing time without other
changes.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from .common import auto_device

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Lazy loader
# --------------------------------------------------------------------------- #

_CACHED = {"model": None, "device": None}


def _get_sf3d():
    """Lazy-load SF3D.  Returns (model, device) or (None, None) on failure.

    Searches the same candidate paths as TripoSR plus the explicit
    ``stable-fast-3d`` clone target.  Caches successful loads only.
    """
    if _CACHED["model"] is not None:
        return _CACHED["model"], _CACHED["device"]

    try:
        import torch
    except ImportError as e:
        logger.warning("torch not installed (%s) — SF3D disabled.", e)
        return None, None

    # SF3D repo locations.  Default install path is ~/Desktop/stable-fast-3d.
    candidate_dirs = [
        Path.home() / "Desktop" / "stable-fast-3d",
        Path.home() / "Documents" / "stable-fast-3d",
        Path(__file__).resolve().parent.parent.parent / "stable-fast-3d",
        Path.cwd() / "stable-fast-3d",
        Path.cwd().parent / "stable-fast-3d",
    ]
    found_at = None
    for cand in candidate_dirs:
        if (cand / "sf3d" / "system.py").exists():
            found_at = cand
            if str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
            break

    if found_at is None:
        logger.warning(
            "SF3D not found.  Looked in: %s\n"
            "To enable: clone the SF3D repo:\n"
            "  cd ~/Desktop\n"
            "  git clone https://github.com/Stability-AI/stable-fast-3d.git\n"
            "  cd stable-fast-3d && pip install -r requirements.txt",
            ", ".join(str(c) for c in candidate_dirs),
        )
        return None, None

    try:
        from sf3d.system import SF3D
        logger.info("SF3D found at %s", found_at)
    except Exception as e:    # noqa: BLE001
        logger.warning(
            "Found SF3D repo at %s but import failed (%s). "
            "Make sure you ran `pip install -r requirements.txt` inside "
            "that folder.  On Mac, texture_baker / slangtorch will fail to "
            "install — those are CUDA-only and we skip texture baking, "
            "so this is OK as long as the OTHER deps (omegaconf, einops, "
            "trimesh, etc.) imported.",
            found_at, e,
        )
        return None, None

    device = auto_device()
    try:
        logger.info("Loading SF3D on %s … (first run downloads ~1.5 GB)", device)
        model = SF3D.from_pretrained(
            "stabilityai/stable-fast-3d",
            config_name="config.yaml",
            weight_name="model.safetensors",
        )
        model.eval()
        model.to(device)
        _CACHED.update(model=model, device=device)
        logger.info("SF3D loaded on %s ✓", device)
        return model, device
    except Exception as e:    # noqa: BLE001
        logger.warning("SF3D load failed: %s", e)
        return None, None


# --------------------------------------------------------------------------- #
# Public API — drop-in replacement for triposr_lift.lift_with_triposr
# --------------------------------------------------------------------------- #

def lift_with_sf3d(
    rgba: np.ndarray,
    out_path: Path,
    caption: str = "",
    *,
    n_splat_points: int = 60_000,
    bake_resolution: int = 0,    # 0 = skip baking (Mac-friendly)
) -> dict:
    """Lift an RGBA crop to a 3D Gaussian splat + textured mesh via SF3D.

    Parameters mirror ``triposr_lift.lift_with_triposr`` so the caller
    can swap them transparently.

    bake_resolution : int
        If > 0, run SF3D's UV-bake to produce a textured GLB at the
        given resolution (e.g. 1024).  On Mac this requires CUDA-only
        ``texture_baker`` + ``slangtorch``; if those are missing,
        baking will fail and we fall back to vertex colors.  Pass 0 to
        skip baking up-front (default — safest cross-platform).
    """
    import time, torch
    t0 = time.perf_counter()

    model, device = _get_sf3d()
    if model is None:
        raise RuntimeError("SF3D unavailable — see server log.")

    # SF3D wants a PIL image with an alpha channel (transparent
    # background).  Our `rgba` already has one, so just convert.
    pil_in = Image.fromarray(rgba, "RGBA")
    if caption:
        logger.info("SF3D input: %dx%d, caption=%r",
                     pil_in.size[0], pil_in.size[1], caption)

    # Run SF3D.  ``run_image`` handles its own preprocessing (rembg-like
    # foreground extraction + centering).
    try:
        with torch.no_grad():
            mesh, info_dict = model.run_image(
                pil_in,
                bake_resolution=bake_resolution,
                remesh="none",          # keep raw mesh; remesh="triangle" is
                                          # nicer but adds a CUDA dep on Mac
            )
    except (ImportError, RuntimeError, AttributeError) as e:
        # Likely cause on Mac: texture_baker or slangtorch missing.
        # Retry with bake_resolution=0 explicitly.
        logger.warning("SF3D run_image failed (%s: %s) — retrying with "
                        "bake_resolution=0 (no texture baking).",
                        type(e).__name__, e)
        with torch.no_grad():
            mesh, info_dict = model.run_image(
                pil_in,
                bake_resolution=0,
                remesh="none",
            )

    # ── Mesh export ───────────────────────────────────────────────────
    mesh_path = out_path.with_suffix(".glb" if bake_resolution > 0 else ".obj")
    try:
        mesh.export(str(mesh_path))
        logger.info("SF3D mesh: %d verts, %d faces → %s",
                    len(mesh.vertices), len(mesh.faces), mesh_path)
    except Exception as e:    # noqa: BLE001
        logger.warning("Mesh export failed (%s) — splat will lack a sibling.", e)
        mesh_path = None

    # ── Per-vertex color extraction ──────────────────────────────────
    # SF3D meshes typically come back with either:
    #   (a) TextureVisuals — a UV-mapped texture image (GLB output);
    #       sample texture at vertex UVs to get per-vertex RGB
    #   (b) ColorVisuals — direct vertex colors (vertex bake mode)
    # We try (a) first since it's higher quality, fall back to (b).
    cols_per_vert = _extract_per_vertex_colors(mesh)
    logger.info("SF3D vertex colors: shape=%s mean_rgb=%s",
                cols_per_vert.shape,
                cols_per_vert.mean(axis=0).astype(int).tolist())

    # ── Sample surface points → write splat ──────────────────────────
    verts = np.asarray(mesh.vertices, dtype=np.float32)

    # Filter NaN / Inf
    finite = np.isfinite(verts).all(axis=1)
    verts = verts[finite]
    cols_per_vert = cols_per_vert[finite]

    if len(verts) > n_splat_points:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(verts), n_splat_points, replace=False)
        pts = verts[idx]
        cols = cols_per_vert[idx]
    else:
        pts = verts
        cols = cols_per_vert

    # Centre + normalise to roughly the unit cube for a predictable
    # camera distance in the splat viewer.
    if len(pts):
        median = np.median(pts, axis=0).astype(np.float32)
        pts = (pts - median).astype(np.float32)
        max_extent = float(np.abs(pts).max()) or 1.0
        pts = (pts / max_extent).astype(np.float32)

    # Re-use TripoSR's splat writer — same INRIA layout.
    from .triposr_lift import _write_splat_inria
    _write_splat_inria(pts, cols.astype(np.uint8), out_path)

    bbox = (
        float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 2].min()),
        float(pts[:, 0].max()), float(pts[:, 1].max()), float(pts[:, 2].max()),
    )
    logger.info("SF3D lift done in %.1fs (n_pts=%d)",
                 time.perf_counter() - t0, len(pts))

    return {
        "path": str(out_path),
        "mesh_path": str(mesh_path) if mesh_path else None,
        "n_points": len(pts),
        "bbox": bbox,
        "preset": "best",
        "method": "sf3d",
        # Empty for SF3D — we don't render multi-view debug here.  If
        # you want them, model has a render() helper similar to TripoSR's
        # but it uses a different camera convention; punt for now.
        "view_filenames": [],
        "view_stem": out_path.stem,
    }


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _extract_per_vertex_colors(mesh) -> np.ndarray:
    """Get per-vertex RGB (uint8, shape (N,3)) from an SF3D mesh.

    SF3D's mesh visual is typically TextureVisuals (a UV-mapped image).
    We sample the texture at each vertex's UV coordinate.  Falls back
    to ColorVisuals.vertex_colors if no texture, then to a uniform
    mid-gray as a last resort.
    """
    n = len(mesh.vertices)

    # Path A: TextureVisuals — sample texture at UVs.
    try:
        from trimesh.visual.texture import TextureVisuals
        if isinstance(mesh.visual, TextureVisuals):
            uvs = np.asarray(mesh.visual.uv, dtype=np.float32)
            tex = None
            mat = getattr(mesh.visual, "material", None)
            for attr in ("baseColorTexture", "image"):
                cand = getattr(mat, attr, None) if mat is not None else None
                if cand is not None:
                    tex = np.array(cand)
                    break
            if tex is not None and uvs.shape == (n, 2):
                if tex.ndim == 2:
                    tex = np.stack([tex] * 3, axis=-1)
                if tex.shape[-1] == 4:
                    tex = tex[..., :3]
                H, W = tex.shape[:2]
                u_pix = np.clip((uvs[:, 0] * (W - 1)).astype(int), 0, W - 1)
                # GLB uvs are y-up, image-y is y-down → flip.
                v_pix = np.clip(((1.0 - uvs[:, 1]) * (H - 1)).astype(int), 0, H - 1)
                return tex[v_pix, u_pix].astype(np.uint8)
    except Exception as e:    # noqa: BLE001
        logger.warning("TextureVisuals sampling failed (%s: %s).",
                        type(e).__name__, e)

    # Path B: ColorVisuals — direct vertex colors.
    try:
        vc = getattr(mesh.visual, "vertex_colors", None)
        if vc is not None:
            vc = np.asarray(vc, dtype=np.uint8)
            if vc.ndim == 2 and vc.shape[0] == n and vc.shape[1] >= 3:
                return vc[:, :3]
    except Exception as e:    # noqa: BLE001
        logger.warning("ColorVisuals.vertex_colors failed (%s: %s).",
                        type(e).__name__, e)

    # Path C: uniform mid-gray fallback.
    logger.warning("Could not extract per-vertex colors from SF3D mesh — "
                    "using uniform gray.  Mesh visual type: %s",
                    type(mesh.visual).__name__)
    return np.full((n, 3), 200, dtype=np.uint8)
