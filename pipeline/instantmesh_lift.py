"""
pipeline/instantmesh_lift.py
============================
Single-image-to-3D via InstantMesh (TencentARC, 2024).

Why InstantMesh over TripoSR / SF3D
-----------------------------------
InstantMesh decouples the two hardest single-image-to-3D sub-problems
into two stages, each owned by a model trained for that exact problem:

  Stage 1 — Zero123++ multi-view diffusion
    A Stable Diffusion variant (HuggingFace ``sudo-ai/zero123plus-v1.2``)
    that takes one image and generates 6 cross-elevation, cross-azimuth
    views (3×2 grid, 320×320 each) of the same object, all consistent.

  Stage 2 — InstantMesh reconstruction
    A transformer-based LRM-style architecture that takes those 6 views
    + their camera poses and predicts triplanes / mesh.  Because the
    model has 6 real images of the object's appearance from different
    angles, the back side isn't blindly hallucinated — it's grounded
    in Zero123++'s diffusion-generated views.

Result: ~10× cleaner back-side colour and shape vs TripoSR's blind
extrapolation.  No more "gray panel hallucination".  Slower (~30-60 s
on M2 — Zero123++ inference dominates) but worth it.

Mac MPS notes
-------------
* Zero123++ goes through HuggingFace ``diffusers`` which has solid MPS
  support.  We force fp32 on MPS because fp16 has precision issues
  on some attention ops.
* InstantMesh's reconstruction model is a pure-PyTorch transformer
  with no CUDA-specific kernels — runs on MPS as-is.
* First run downloads ~5 GB of weights (Zero123++ ~3 GB +
  instant_mesh_large.ckpt ~2 GB).

Public API mirrors triposr_lift.lift_with_triposr exactly so the
caller in server.py can pick which to use via the ``quality`` option.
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
# Lazy loaders
# --------------------------------------------------------------------------- #

# Two cached models — we want both ready before the first lift.
_CACHED = {
    "pipeline": None,    # Zero123++ DiffusionPipeline
    "lrm": None,         # InstantMesh reconstruction model
    "device": None,
    "infer_cfg": None,   # OmegaConf snippet for inference params
}


def _add_instantmesh_to_path():
    """Locate the InstantMesh clone and add it to sys.path so 'src' imports work.

    Returns the resolved repo path on success, None otherwise.
    """
    candidates = [
        Path.home() / "Desktop" / "InstantMesh",
        Path.home() / "Documents" / "InstantMesh",
        Path(__file__).resolve().parent.parent.parent / "InstantMesh",
        Path.cwd() / "InstantMesh",
        Path.cwd().parent / "InstantMesh",
    ]
    for cand in candidates:
        if (cand / "src" / "utils" / "train_util.py").exists():
            if str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
            return cand
    logger.warning(
        "InstantMesh not found.  Looked in: %s\n"
        "To enable: clone the repo and install requirements:\n"
        "  cd ~/Desktop\n"
        "  git clone https://github.com/TencentARC/InstantMesh.git\n"
        "  cd InstantMesh && pip install -r requirements.txt",
        ", ".join(str(c) for c in candidates),
    )
    return None


def _get_instantmesh():
    """Lazy-load Zero123++ + InstantMesh.  Returns dict or None on failure.

    Heavy: ~5 GB total weights downloaded on first call.
    """
    if _CACHED["pipeline"] is not None and _CACHED["lrm"] is not None:
        return _CACHED

    repo_path = _add_instantmesh_to_path()
    if repo_path is None:
        return None

    try:
        import torch
        from omegaconf import OmegaConf
        from diffusers import DiffusionPipeline, EulerAncestralDiscreteScheduler
        from huggingface_hub import hf_hub_download
    except ImportError as e:
        logger.warning("Required deps missing for InstantMesh (%s) — "
                        "pip install diffusers transformers omegaconf pytorch-lightning",
                        e)
        return None

    # Imports from InstantMesh's `src` layout (now on sys.path).
    try:
        from src.utils.train_util import instantiate_from_config
    except Exception as e:    # noqa: BLE001
        logger.warning("InstantMesh src.utils.train_util import failed (%s). "
                        "Re-check pip install inside %s.", e, repo_path)
        return None

    device = auto_device()

    # ── Stage 1: Zero123++ pipeline ───────────────────────────────────
    try:
        # On MPS we use fp32: fp16 attention has known precision/NaN issues.
        dtype = torch.float32 if device == "mps" else torch.float16
        logger.info("Loading Zero123++ pipeline on %s (dtype=%s) … "
                     "(first run downloads ~3 GB)", device, dtype)
        pipeline = DiffusionPipeline.from_pretrained(
            "sudo-ai/zero123plus-v1.2",
            custom_pipeline="zero123plus",
            torch_dtype=dtype,
        )
        pipeline.scheduler = EulerAncestralDiscreteScheduler.from_config(
            pipeline.scheduler.config, timestep_spacing="trailing",
        )
        # Load InstantMesh's tuned UNet weights (replaces Zero123++'s
        # default UNet for slightly better cross-view consistency).
        unet_ckpt_path = hf_hub_download(
            repo_id="TencentARC/InstantMesh",
            filename="diffusion_pytorch_model.bin",
            repo_type="model",
        )
        unet_state_dict = torch.load(unet_ckpt_path, map_location="cpu",
                                       weights_only=True)
        pipeline.unet.load_state_dict(unet_state_dict, strict=True)
        pipeline = pipeline.to(device)
        logger.info("Zero123++ ready ✓")
    except Exception as e:    # noqa: BLE001
        logger.warning("Zero123++ load failed: %s", e)
        return None

    # ── Stage 2: InstantMesh reconstruction model ─────────────────────
    try:
        cfg_path = repo_path / "configs" / "instant-mesh-large.yaml"
        if not cfg_path.exists():
            cfg_path = repo_path / "configs" / "instant-mesh-base.yaml"
        cfg = OmegaConf.load(str(cfg_path))
        model_cfg = cfg.model_config
        infer_cfg = cfg.infer_config

        ckpt_filename = ("instant_mesh_large.ckpt"
                          if "large" in cfg_path.name else "instant_mesh_base.ckpt")
        logger.info("Loading InstantMesh reconstruction model (%s) on %s "
                     "(first run downloads ~2 GB)", ckpt_filename, device)
        ckpt_path = hf_hub_download(
            repo_id="TencentARC/InstantMesh",
            filename=ckpt_filename,
        )

        lrm = instantiate_from_config(model_cfg)
        state_dict = torch.load(ckpt_path, map_location="cpu",
                                  weights_only=True)["state_dict"]
        # InstantMesh saves weights with "lrm_generator." prefix; strip it.
        state_dict = {k[14:]: v for k, v in state_dict.items()
                       if k.startswith("lrm_generator.")}
        lrm.load_state_dict(state_dict, strict=True)
        lrm = lrm.to(device).eval()
        # Triplane decoder lives inside the lrm; .init_flexicubes() builds
        # the marching-cubes helper used in mesh extraction.
        if hasattr(lrm, "init_flexicubes_geometry"):
            lrm.init_flexicubes_geometry(device)
        logger.info("InstantMesh reconstruction model ready ✓")
    except Exception as e:    # noqa: BLE001
        logger.warning("InstantMesh reconstruction model load failed: %s", e)
        return None

    _CACHED.update(
        pipeline=pipeline,
        lrm=lrm,
        device=device,
        infer_cfg=infer_cfg,
    )
    return _CACHED


# --------------------------------------------------------------------------- #
# Public API — drop-in replacement for triposr_lift.lift_with_triposr
# --------------------------------------------------------------------------- #

def lift_with_instantmesh(
    rgba: np.ndarray,
    out_path: Path,
    caption: str = "",
    *,
    n_splat_points: int = 60_000,
    diffusion_steps: int = 50,
) -> dict:
    """Lift an RGBA crop to a 3D Gaussian splat + mesh via InstantMesh.

    Two-stage flow:
      1. Zero123++ generates 6 multi-view images of the object.
      2. InstantMesh reconstruction model fuses them into a triplane
         and extracts a mesh with vertex colors.

    Same return-dict shape as ``triposr_lift.lift_with_triposr`` so
    the server.py /api/lift endpoint can route to either.
    """
    import time, torch
    t0 = time.perf_counter()

    bundle = _get_instantmesh()
    if bundle is None:
        raise RuntimeError("InstantMesh unavailable — see server log.")

    pipeline = bundle["pipeline"]
    lrm = bundle["lrm"]
    device = bundle["device"]

    # ── Prepare input ──────────────────────────────────────────────────
    # Zero123++ accepts an RGBA PIL image with the foreground on a
    # transparent background.  Our `rgba` is exactly that.  We re-use
    # the rembg path from triposr_lift to clean the alpha — this gives
    # better silhouettes than raw SAM mask alone.
    pil_in = _prepare_input_for_zero123(rgba)
    if caption:
        logger.info("InstantMesh input: %dx%d, caption=%r",
                     pil_in.size[0], pil_in.size[1], caption)

    # ── Stage 1: Zero123++ multi-view diffusion ────────────────────────
    logger.info("Zero123++ multi-view generation (%d steps) …", diffusion_steps)
    with torch.no_grad():
        mv_grid = pipeline(
            pil_in,
            num_inference_steps=diffusion_steps,
        ).images[0]
    # mv_grid is a PIL image, 640×960, containing a 2×3 grid of 320×320
    # views.  Save it for debugging — same role as TripoSR's "multi-view
    # debug renders".
    views_dir = out_path.parent / f"{out_path.stem}_views"
    views_dir.mkdir(exist_ok=True)
    for old in views_dir.glob("view_*.png"):
        try:
            old.unlink()
        except OSError:
            pass

    mv_arr = np.array(mv_grid)                                 # (640, 960, 3)
    view_filenames: list[str] = []
    H_g, W_g = mv_arr.shape[:2]
    th, tw = H_g // 2, W_g // 3                                # tile 320×320
    # Save in scan order so the multi-view debug grid in the front-end
    # shows them in a sensible sequence.
    for row in range(2):
        for col in range(3):
            tile = mv_arr[row * th:(row + 1) * th, col * tw:(col + 1) * tw]
            i = row * 3 + col
            p = views_dir / f"view_{i:02d}.png"
            Image.fromarray(tile).save(p)
            view_filenames.append(p.name)
    logger.info("Saved %d Zero123++ debug views → %s",
                 len(view_filenames), views_dir)

    # ── Stage 2: Mesh reconstruction ───────────────────────────────────
    from einops import rearrange
    from torchvision.transforms.v2 import functional as TF

    # Convert grid → 6×3×320×320 tensor expected by InstantMesh.
    images = (torch.from_numpy(mv_arr).permute(2, 0, 1).float() / 255.0)
    images = rearrange(images, 'c (n h) (m w) -> (n m) c h w', n=2, m=3)
    images = TF.resize(images, 320, interpolation=TF.InterpolationMode.BICUBIC,
                        antialias=True)
    images = images.unsqueeze(0).to(device)                    # (1, 6, 3, 320, 320)

    # Zero123++ camera poses — fixed by InstantMesh's training setup.
    from src.utils.camera_util import get_zero123plus_input_cameras
    input_cameras = get_zero123plus_input_cameras(batch_size=1, radius=4.0).to(device)

    logger.info("InstantMesh reconstruction (forward_planes + extract_mesh) …")
    with torch.no_grad():
        planes = lrm.forward_planes(images, input_cameras)
        mesh_out = lrm.extract_mesh(
            planes,
            use_texture_map=False,    # cheaper + we sample per-vertex anyway
            **bundle["infer_cfg"],
        )

    # InstantMesh's extract_mesh returns (vertices, faces, vertex_colors)
    # OR a mesh object depending on version.  Handle both.
    if isinstance(mesh_out, tuple) and len(mesh_out) >= 3:
        vertices, faces, vertex_colors = mesh_out[:3]
        vertices = vertices.cpu().numpy().astype(np.float32)
        faces = faces.cpu().numpy().astype(np.int32)
        vertex_colors = vertex_colors.cpu().numpy()
        if vertex_colors.dtype != np.uint8:
            vertex_colors = (vertex_colors * 255.0).clip(0, 255).astype(np.uint8)
        if vertex_colors.shape[-1] == 4:
            vertex_colors = vertex_colors[..., :3]
    else:
        # Some versions return a trimesh.Trimesh directly.
        import trimesh
        if isinstance(mesh_out, trimesh.Trimesh):
            vertices = np.asarray(mesh_out.vertices, dtype=np.float32)
            faces = np.asarray(mesh_out.faces, dtype=np.int32)
            vc = getattr(mesh_out.visual, "vertex_colors", None)
            if vc is None:
                vertex_colors = np.full((len(vertices), 3), 200, dtype=np.uint8)
            else:
                vertex_colors = np.asarray(vc, dtype=np.uint8)[:, :3]
        else:
            raise RuntimeError(f"Unexpected extract_mesh output type: "
                                 f"{type(mesh_out)}")

    logger.info("InstantMesh mesh: %d verts, %d faces, vertex_colors mean=%s",
                 len(vertices), len(faces),
                 vertex_colors.mean(axis=0).astype(int).tolist())

    # ── Save mesh ──────────────────────────────────────────────────────
    mesh_path = out_path.with_suffix(".obj")
    try:
        import trimesh
        trim = trimesh.Trimesh(vertices=vertices, faces=faces,
                                vertex_colors=vertex_colors, process=False)
        trim.export(str(mesh_path), file_type="obj", include_color=True)
        logger.info("InstantMesh mesh → %s", mesh_path)
    except Exception as e:    # noqa: BLE001
        logger.warning("Mesh export failed (%s) — splat will lack a sibling.", e)
        mesh_path = None

    # ── Splat surface points ───────────────────────────────────────────
    # Filter NaN/Inf, subsample to n_splat_points.
    finite = np.isfinite(vertices).all(axis=1)
    pts = vertices[finite]
    cols = vertex_colors[finite]

    if len(pts) > n_splat_points:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(pts), n_splat_points, replace=False)
        pts = pts[idx]
        cols = cols[idx]

    # Centre + normalise to roughly the unit cube.
    if len(pts):
        median = np.median(pts, axis=0).astype(np.float32)
        pts = (pts - median).astype(np.float32)
        max_extent = float(np.abs(pts).max()) or 1.0
        pts = (pts / max_extent).astype(np.float32)

    # Re-use TripoSR's splat writer.
    from .triposr_lift import _write_splat_inria
    _write_splat_inria(pts, cols.astype(np.uint8), out_path)

    bbox = (
        float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 2].min()),
        float(pts[:, 0].max()), float(pts[:, 1].max()), float(pts[:, 2].max()),
    )
    logger.info("InstantMesh lift done in %.1fs (n_pts=%d)",
                 time.perf_counter() - t0, len(pts))

    return {
        "path": str(out_path),
        "mesh_path": str(mesh_path) if mesh_path else None,
        "n_points": len(pts),
        "bbox": bbox,
        "preset": "best-quality",
        "method": "instantmesh",
        "view_filenames": view_filenames,
        "view_stem": out_path.stem,
    }


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _prepare_input_for_zero123(rgba: np.ndarray) -> Image.Image:
    """Build a clean RGBA PIL image for Zero123++.

    Zero123++ expects:
      * RGBA with transparent background (foreground alpha > 0)
      * Object roughly centred, foreground covering most of the canvas

    We re-use TripoSR's rembg-based prep for the foreground extraction
    (cleaner than raw SAM mask), then return RGBA — Zero123++'s own
    ``run_image`` does the centring/resizing internally.
    """
    # If rembg is available, use it to re-extract a clean alpha (much
    # better edges than SAM + matte refine).  Fall back to the raw rgba
    # otherwise.
    from .triposr_lift import _get_rembg_session
    session = _get_rembg_session()
    if session is None:
        return Image.fromarray(rgba, "RGBA")

    from rembg import remove
    # Crop to SAM bbox first so rembg has tight context.
    alpha = rgba[..., 3]
    if (alpha > 32).any():
        ys, xs = np.where(alpha > 32)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        bw, bh = x1 - x0, y1 - y0
        pad = int(max(bw, bh) * 0.10)
        H, W = rgba.shape[:2]
        y0 = max(0, y0 - pad)
        y1 = min(H, y1 + pad)
        x0 = max(0, x0 - pad)
        x1 = min(W, x1 + pad)
        crop_rgb = Image.fromarray(rgba[y0:y1, x0:x1, :3])
        cleaned = remove(crop_rgb, session=session)
        if cleaned.mode != "RGBA":
            cleaned = cleaned.convert("RGBA")
        return cleaned

    return Image.fromarray(rgba, "RGBA")
