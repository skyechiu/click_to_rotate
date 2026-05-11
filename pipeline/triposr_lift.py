"""
pipeline/triposr_lift.py
========================
Modern single-image-to-3D via TripoSR (Stability AI / Tripo AI, 2024).

Overview
--------
TripoSR takes a single masked RGB image and predicts a triplane NeRF in
~30-60 s on an Apple M2.  We then:

  1. Sample dense surface points from the triplane → write a `.splat` file
     so the existing Three.js viewer keeps working unchanged.
  2. Marching-Cubes the density volume → mesh `.obj` with vertex colours
     for users who want a real polygonal asset.

Why TripoSR over single-view back-projection
--------------------------------------------
The legacy `lift_to_splat.py` only sees the front face of the object —
when the viewer rotates it, the back is empty and it looks like a paper
cut-out.  TripoSR was trained on Objaverse (millions of 3D-rendered
objects from every angle), so it can hallucinate plausible back/side
geometry for the vast majority of indoor objects.

Why NOT feed stylized images here
---------------------------------
The model is trained on photoreal Objaverse renders.  Stylized inputs
(Cyberpunk Neon, Studio Ghibli, Manga Ink) are out-of-distribution and
the geometry collapses.  The caller (`server.py` /api/lift) is
responsible for passing the *original* RGB, not the stylized version.
We log a warning if the input looks suspicious, but we don't gate.

Mac MPS notes
-------------
* TripoSR runs in fp32 on MPS to avoid "BFloat16 not implemented" errors.
* enable_attention_slicing-equivalent isn't needed; the triplane is small.
* First run downloads ~500 MB of weights from `stabilityai/TripoSR`.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from .common import CACHE_DIR, auto_device

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Lazy loader
# --------------------------------------------------------------------------- #

_CACHED = {"model": None, "device": None}


def _get_triposr():
    """Lazy-load TripoSR.  Returns (model, device) or (None, None) on failure.

    Caches only successful loads — failures don't poison the slot so a
    network blip during first download doesn't permanently disable
    TripoSR for the session.
    """
    if _CACHED["model"] is not None:
        return _CACHED["model"], _CACHED["device"]

    try:
        import torch
    except ImportError as e:
        logger.warning("torch not installed (%s) — TripoSR disabled.", e)
        return None, None

    # TripoSR ships as a research repo, not a pip package.  We search the
    # likely clone locations and prepend to sys.path so `from tsr.system
    # import TSR` works.  The user is expected to:
    #   git clone https://github.com/VAST-AI-Research/TripoSR.git ~/Desktop/TripoSR
    #   cd ~/Desktop/TripoSR && pip install -r requirements.txt
    import sys
    candidate_dirs = [
        Path.home() / "Desktop" / "TripoSR",
        Path.home() / "Documents" / "TripoSR",
        Path(__file__).resolve().parent.parent.parent / "TripoSR",
        Path.cwd() / "TripoSR",
        Path.cwd().parent / "TripoSR",
    ]
    found_at = None
    for cand in candidate_dirs:
        if (cand / "tsr" / "system.py").exists():
            found_at = cand
            if str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
            break

    if found_at is None:
        logger.warning(
            "TripoSR not found.  Looked in: %s\n"
            "To enable: clone the TripoSR repo somewhere and pip-install its requirements:\n"
            "  cd ~/Desktop\n"
            "  git clone https://github.com/VAST-AI-Research/TripoSR.git\n"
            "  cd TripoSR && pip install -r requirements.txt",
            ", ".join(str(c) for c in candidate_dirs),
        )
        return None, None

    try:
        from tsr.system import TSR
        logger.info("TripoSR found at %s", found_at)
    except Exception as e:    # noqa: BLE001
        logger.warning(
            "Found TripoSR repo at %s but import failed (%s). "
            "Make sure you ran `pip install -r requirements.txt` inside that folder.",
            found_at, e,
        )
        return None, None

    device = auto_device()
    # TripoSR's TSR.from_pretrained() doesn't accept `cache_dir` — it uses
    # huggingface_hub's default cache location (~/.cache/huggingface).
    # That's fine for our purposes; we don't need to share weights with
    # the project's local cache dir.
    try:
        logger.info("Loading TripoSR on %s … (first run downloads ~500 MB)", device)
        model = TSR.from_pretrained(
            "stabilityai/TripoSR",
            config_name="config.yaml",
            weight_name="model.ckpt",
        )
        # TripoSR accepts a chunk_size hyperparam to trade speed vs memory
        if hasattr(model, "renderer"):
            try:
                model.renderer.set_chunk_size(8192)
            except Exception:    # noqa: BLE001
                pass
        model.to(device)
        _CACHED.update(model=model, device=device)
        logger.info("TripoSR loaded on %s ✓", device)
        return model, device
    except Exception as e:    # noqa: BLE001
        logger.warning("TripoSR load failed: %s", e)
        return None, None


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def lift_with_triposr(
    rgba: np.ndarray,
    out_path: Path,
    caption: str = "",
    *,
    n_splat_points: int = 60_000,
    mc_resolution: int = 128,
) -> dict:
    """Lift an RGBA crop to a 3D Gaussian splat + mesh via TripoSR.

    Parameters
    ----------
    rgba : (H, W, 4) uint8
        Object isolated on a transparent background.  TripoSR works best
        with the object centred and padded in a square frame.
    out_path : Path
        Destination for the `.splat` file (binary INRIA format compatible
        with the existing Three.js viewer).
    caption : str
        Optional BLIP caption — not currently used by TripoSR (it's
        purely image-driven) but logged for diagnostics.
    n_splat_points : int
        Target number of points for the Gaussian splat.  60K matches the
        legacy v1 path so the viewer's stats text stays consistent.
    mc_resolution : int
        Marching-Cubes grid resolution.  128 → ~1-3 s on M2, gives clean
        meshes for medium-sized indoor objects.  256 doubles time,
        marginal quality gain.

    Returns
    -------
    dict with keys:  path, mesh_path, n_points, bbox, preset, method
    """
    import time, torch
    t0 = time.perf_counter()

    model, device = _get_triposr()
    if model is None:
        raise RuntimeError("TripoSR unavailable — see server log.")

    # Prepare input: TripoSR expects a single PIL image with the
    # foreground centred on a black background (matching its training
    # distribution and official run.py preprocessing).
    #
    # Two paths:
    #   1) rembg (preferred) — TripoSR's official approach.  Crop the
    #      RGB region around the SAM bbox, run rembg's U2Net to get a
    #      clean foreground alpha, then zero-pad + convert to RGB
    #      exactly like TripoSR's resize_foreground does.
    #   2) Manual composite (fallback) — uses our SAM/matte-refined
    #      alpha + erosion + black background.  Less clean than rembg
    #      but works without the extra dependency.
    pil_in = None
    try:
        pil_in = _prepare_for_triposr_rembg(rgba, target_size=512)
        if pil_in is not None:
            logger.info("Using rembg-based TripoSR input preprocessing.")
    except Exception as e:    # noqa: BLE001
        logger.warning("rembg preprocessing failed (%s: %s) — using manual fallback.",
                        type(e).__name__, e)

    if pil_in is None:
        pil_in = _prepare_for_triposr(rgba, target_size=512)
        logger.info("Using manual (SAM+erode) TripoSR input preprocessing.")
    if caption:
        logger.info("TripoSR input: %dx%d, caption=%r", pil_in.size[0], pil_in.size[1], caption)

    # Diagnostic: log mean RGB of the masked region in the original rgba
    # going IN to TripoSR.  If this comes out as ~(255,255,255) the alpha
    # mask was empty and TripoSR is being fed a blank white image — which
    # is the most common reason for "wrong shape, generic gray blob".
    try:
        a = rgba[..., 3] > 32
        if a.any():
            mean_rgb = rgba[..., :3][a].mean(axis=0).astype(int).tolist()
            logger.info("TripoSR input mean masked RGB: %s, mask coverage: %.1f%% (%d px)",
                        mean_rgb, 100.0 * a.mean(), int(a.sum()))
        else:
            logger.warning("TripoSR input mask is EMPTY — "
                           "TripoSR will receive a blank white image. "
                           "Check the upstream mask handoff in /api/lift.")
    except Exception:    # noqa: BLE001
        pass

    # Forward pass — produces scene_codes (latent triplane).
    with torch.no_grad():
        scene_codes = model([pil_in], device=device)

    # ── Multi-view debug renders ──────────────────────────────────────
    # Render the triplane directly from N spherical viewpoints.  This is
    # the model's *native* output (no marching cubes, no point sampling,
    # no viewer-side projection), so it tells us in one glance whether
    # TripoSR itself produced a sensible 3D representation, or whether
    # the "gray amorphous blob" we see in the splat viewer is post-
    # processing damage vs the model itself producing nothing usable.
    #
    # Saved under SCRATCH/{image_id}_views/view_NN.png and surfaced via
    # the /api/lift response so the front-end can grid them.
    view_filenames: list[str] = []
    try:
        views_dir = out_path.parent / f"{out_path.stem}_views"
        views_dir.mkdir(exist_ok=True)
        # Wipe any stale views from a previous lift on the same image_id.
        for old in views_dir.glob("view_*.png"):
            try:
                old.unlink()
            except OSError:
                pass
        n_debug_views = 8
        with torch.no_grad():
            images = model.render(
                scene_codes,
                n_views=n_debug_views,
                elevation_deg=15.0,
                camera_distance=1.9,
                height=256, width=256,
                return_type="pil",
            )
        # images is List[batch][n_views] — we have batch size 1.
        for i, im in enumerate(images[0]):
            p = views_dir / f"view_{i:02d}.png"
            im.save(p)
            view_filenames.append(p.name)
        logger.info("Saved %d TripoSR debug views → %s", len(view_filenames), views_dir)
    except Exception as e:    # noqa: BLE001
        logger.warning("Multi-view debug render failed (%s: %s) — splat-only mode.",
                       type(e).__name__, e)

    # ── Mesh extraction (Marching Cubes on density) ───────────────────
    # We bypass TripoSR's built-in extract_mesh because it depends on
    # the `torchmcubes` package, whose CPU fallback on Mac (no CUDA) is
    # broken — it returns marching-cubes vertices all clustered at one
    # voxel corner, producing a degenerate 0.015-wide mesh in the
    # [-0.878, -0.862] range across all axes.  Symptom in the logs:
    #     TripoSR raw mesh per-axis range: x=[-0.8777, -0.8628]
    #                                       y=[-0.8778, -0.8622]
    #                                       z=[-0.8726, -0.8662]
    # The triplane / scene_codes themselves are fine (proven by
    # model.render() producing correct multi-view images), so we
    # re-implement extract_mesh using scikit-image's marching_cubes
    # which is rock solid on macOS / CPU.
    mesh_path = out_path.with_suffix(".obj")
    mesh = None
    try:
        # threshold=50 (was 25 originally, then 35) cuts low-confidence
        # "ghost" regions — those are the flat gray panels TripoSR
        # hallucinates behind objects when it has no information about
        # the back side.  Higher threshold keeps only the high-confidence
        # object core.  If your splat looks too sparse / hollow, drop
        # this back to 35 or 30.
        mesh = _extract_mesh_skimage(
            model, scene_codes[0],
            resolution=mc_resolution, threshold=50.0, device=device,
        )
        # Keep only the largest connected component.  Even after
        # raising the threshold, TripoSR sometimes leaves a small
        # flat panel floating behind the object.  Splitting by
        # connectivity and discarding everything except the biggest
        # piece kills disconnected ghost geometry.
        if mesh is not None and len(mesh.faces) > 0:
            mesh = _keep_largest_component(mesh)
        if mesh is not None:
            # Save as .obj.  Vertex colors are intentionally NOT requested
            # here — query_triplane(...)["color"] at single iso-surface
            # points returns near-mid-gray (sigmoid of zero logits) for
            # this NeRF; we colour the splat from the multi-view renders
            # later via _sample_vertex_colors_from_views().
            mesh.export(str(mesh_path), file_type="obj")
            logger.info("Mesh (skimage MC): %d verts, %d faces → %s",
                        len(mesh.vertices), len(mesh.faces), mesh_path)
    except Exception as e:    # noqa: BLE001
        logger.warning("skimage mesh extraction failed (%s: %s) — "
                        "falling back to TripoSR's extract_mesh (likely degenerate on Mac).",
                        type(e).__name__, e)

    # If skimage path failed for any reason, fall back to TripoSR's own
    # extract_mesh so we at least get *something* (even if colors are
    # bad) instead of an empty splat.
    if mesh is None:
        try:
            meshes = model.extract_mesh(scene_codes, has_vertex_color=True,
                                         resolution=mc_resolution)
            mesh = meshes[0]
            mesh.export(str(mesh_path), file_type="obj", include_color=True)
            logger.info("Mesh (TripoSR fallback): %d verts, %d faces → %s",
                        len(mesh.vertices), len(mesh.faces), mesh_path)
        except Exception as e:    # noqa: BLE001
            logger.warning("Mesh extraction failed entirely (%s) — "
                            "splat will lack a .obj sibling.", e)
            mesh = None
            mesh_path = None

    # ── Sample surface points → write .splat file ─────────────────────
    if mesh is not None:
        # Diagnostic: log raw vertex range so we can see if the mesh
        # itself has corrupt coordinates BEFORE sampling.  We log BOTH
        # the global scalar min/max AND per-axis ranges — the global
        # version misled us once already (a single-axis tight cluster
        # can mask a healthy 3D spread on the other two axes if read
        # carelessly).
        v_raw = np.array(mesh.vertices, dtype=np.float32)
        if len(v_raw):
            logger.info("TripoSR raw mesh vertex range: min=%.4g max=%.4g "
                        "abs_max=%.4g shape=%s",
                        float(v_raw.min()), float(v_raw.max()),
                        float(np.abs(v_raw).max()), v_raw.shape)
            logger.info(
                "TripoSR raw mesh per-axis range: "
                "x=[%.4g, %.4g] y=[%.4g, %.4g] z=[%.4g, %.4g]",
                float(v_raw[:, 0].min()), float(v_raw[:, 0].max()),
                float(v_raw[:, 1].min()), float(v_raw[:, 1].max()),
                float(v_raw[:, 2].min()), float(v_raw[:, 2].max()),
            )
        else:
            logger.info("TripoSR raw mesh vertex range: shape=%s (empty)", v_raw.shape)

        # Bypass trimesh.sample (which can misbehave on degenerate meshes
        # or skimage-marching-cubes outputs in voxel space).  Use mesh
        # vertices directly + random subsampling.  This gives us slightly
        # less uniform coverage than face-area-weighted sampling, but is
        # far more robust to coordinate-system bugs.
        verts_raw = v_raw.copy()
        verts_finite = np.isfinite(verts_raw).all(axis=1)
        # Hard sanity check: TripoSR meshes are unit-scale, anything with
        # |coord| > 100 is corrupt regardless of explanation.
        verts_inrange = (np.abs(verts_raw) < 100.0).all(axis=1)
        verts_keep = verts_finite & verts_inrange
        n_dropped = int((~verts_keep).sum())
        if n_dropped:
            logger.warning("Dropped %d corrupt vertices (NaN/Inf or |x|>100). "
                            "Likely a marching-cubes coord-system mismatch.",
                            n_dropped)
        verts = verts_raw[verts_keep]

        # If the mesh has 0 valid vertices, fail gracefully — better to
        # raise than write garbage that breaks the viewer.
        if len(verts) < 100:
            raise RuntimeError(
                f"TripoSR produced an unusable mesh (only {len(verts)} valid "
                f"vertices out of {len(verts_raw)}). "
                f"Check the marching_cubes patch in TripoSR/tsr/models/isosurface.py — "
                f"it must normalise voxel coords to [-1, 1]."
            )

        # Use mesh vertices DIRECTLY — no jitter padding.  Earlier code
        # padded a 17K-vertex mesh up to 60K with random copies plus
        # 0.005 Gaussian jitter; the visual result was "real cluster
        # surrounded by halo of fog".  The fog *is* the jitter — there's
        # no signal in it, just noise that obscures the real shape.
        # Subsample only if we have MORE than n_splat_points; otherwise
        # the splat file is just smaller, which is fine.
        if len(verts) > n_splat_points:
            idx = np.random.RandomState(42).choice(
                len(verts), n_splat_points, replace=False)
            pts = verts[idx]
        else:
            pts = verts
            idx = np.arange(len(pts))

        # ── Vertex color extraction ──────────────────────────────
        # TripoSR has a known limitation: `extract_mesh(..., has_vertex_color=True)`
        # internally calls `renderer.query_triplane(positions)["color"]` at
        # iso-surface vertex positions, but the NeRF MLP wasn't trained to
        # output meaningful surface colors at single points — it was trained
        # for the volumetric rendering equation (density-weighted
        # accumulation through space).  Single-point queries return
        # near-sigmoid-zero logits → ~mid-gray.
        #
        # Evidence: (1) we observe mean_rgb≈[129, 129, 129] on extracted
        # vertex_colors regardless of the actual object's color; (2) the
        # model's own `render()` produces correct colors via ray marching;
        # (3) TripoSR's official run.py passes `not args.bake_texture` for
        # has_vertex_color, i.e. EVERY user that wants colors disables
        # vertex_colors and goes through bake_texture.
        #
        # Our fix: project each mesh vertex onto the multi-view rendered
        # images (which DO have correct volumetric colors), sample from
        # the view whose camera best sees the vertex.  This is the same
        # idea as photogrammetric texturing.
        #
        # We still try the legacy paths first as a fallback in case a
        # newer TripoSR build or different config produces usable
        # vertex_colors — we just don't trust them by default anymore.
        cols = None
        visual_type = type(mesh.visual).__name__
        logger.info("mesh.visual type: %s, n_verts=%d", visual_type, len(verts_raw))

        # ── Path 0 (preferred) — project verts onto multi-view renders ──
        try:
            if view_filenames:
                # Re-load the views we just saved.  (We could keep them in
                # memory, but the disk hit is ~1ms × 8 PNGs and keeps the
                # render block self-contained.)
                view_images = []
                for fn in view_filenames:
                    p = views_dir / fn
                    if p.exists():
                        view_images.append(np.array(Image.open(p).convert("RGB")))
                if view_images:
                    radius = float(getattr(model.renderer.cfg, "radius", 0.87))
                    sampled, ghost_mask = _sample_vertex_colors_from_views(
                        verts_raw,
                        view_images,
                        radius=radius,
                        elevation_deg=15.0,    # must match the render() call above
                        return_ghost_mask=True,
                    )
                    # Apply ghost-vertex filter to BOTH verts_keep and the
                    # color array.  Ghost = vertex projects to white in
                    # every multi-view → no view of TripoSR's render
                    # actually shows a surface there → it's a marching-
                    # cubes "phantom" picked up from low-density extruded
                    # geometry.  Dropping them removes the white "wing"
                    # panels you see sticking out of the cushion.
                    not_ghost = ~ghost_mask
                    verts_keep = verts_keep & not_ghost
                    n_dropped_ghost = int(ghost_mask[
                        np.isfinite(verts_raw).all(axis=1)
                        & (np.abs(verts_raw) < 100.0).all(axis=1)
                    ].sum())
                    if n_dropped_ghost:
                        logger.info("path0 dropped %d ghost vertices "
                                    "(white in all views) — re-deriving "
                                    "verts/idx after filter.", n_dropped_ghost)
                        # Re-derive verts and the random-subsample idx now
                        # that verts_keep has changed.
                        verts = verts_raw[verts_keep]
                        if len(verts) > n_splat_points:
                            idx = np.random.RandomState(42).choice(
                                len(verts), n_splat_points, replace=False)
                            pts = verts[idx]
                        else:
                            pts = verts
                            idx = np.arange(len(pts))

                    cols_raw = sampled[verts_keep]
                    cols = cols_raw[idx]
                    logger.info(
                        "path0 multi-view projection: shape=%s mean_rgb=%s "
                        "(radius=%.2f, %d views)",
                        cols.shape,
                        cols.mean(axis=0).astype(int).tolist(),
                        radius, len(view_images),
                    )
        except Exception as e:    # noqa: BLE001
            logger.warning("path0 (multi-view projection) raised %s: %s",
                            type(e).__name__, e)

        # Path 1 — mesh.visual.vertex_colors (ColorVisuals).  Only run
        # if path0 didn't already produce something — we don't want the
        # known-broken single-point query to overwrite a successful
        # multi-view projection.
        if cols is None:
            try:
                vc_attr = getattr(mesh.visual, "vertex_colors", None)
                if vc_attr is not None:
                    vc = np.asarray(vc_attr, dtype=np.uint8)
                    logger.info("path1 mesh.visual.vertex_colors: shape=%s mean_rgb=%s",
                                vc.shape,
                                vc[:, :3].mean(axis=0).astype(int).tolist() if vc.size else "empty")
                    if vc.ndim == 2 and vc.shape[1] >= 3 and vc.shape[0] == len(verts_raw):
                        cols_raw = vc[:, :3][verts_keep]
                        cols = cols_raw[idx]
            except Exception as e:    # noqa: BLE001
                logger.warning("path1 (mesh.visual.vertex_colors) raised %s: %s",
                                type(e).__name__, e)

        # Path 2 — sometimes trimesh returns a length-mismatched
        # ColorVisuals because face_colors got promoted.  Try
        # mesh.visual.to_color() and re-read.
        if cols is None:
            try:
                if hasattr(mesh.visual, "to_color"):
                    cv = mesh.visual.to_color()
                    vc2 = getattr(cv, "vertex_colors", None)
                    if vc2 is not None:
                        vc2 = np.asarray(vc2, dtype=np.uint8)
                        logger.info("path2 to_color().vertex_colors: shape=%s", vc2.shape)
                        if vc2.ndim == 2 and vc2.shape[1] >= 3 and vc2.shape[0] == len(verts_raw):
                            cols_raw = vc2[:, :3][verts_keep]
                            cols = cols_raw[idx]
            except Exception as e:    # noqa: BLE001
                logger.warning("path2 (to_color) raised %s: %s",
                                type(e).__name__, e)

        # Path 3 — older TripoSR builds attached colors directly as
        # mesh.colors (numpy on the Trimesh subclass).  Try it.
        if cols is None:
            try:
                vc3 = getattr(mesh, "colors", None)
                if vc3 is not None:
                    vc3 = np.asarray(vc3, dtype=np.uint8)
                    logger.info("path3 mesh.colors: shape=%s", vc3.shape)
                    if vc3.ndim == 2 and vc3.shape[1] >= 3 and vc3.shape[0] == len(verts_raw):
                        cols_raw = vc3[:, :3][verts_keep]
                        cols = cols_raw[idx]
            except Exception as e:    # noqa: BLE001
                logger.warning("path3 (mesh.colors) raised %s: %s",
                                type(e).__name__, e)

        # Final fallback — gray, but at least we now know WHY.
        if cols is None:
            logger.warning("All vertex-color paths failed (visual=%s) — "
                            "splat will be uniform gray.  Check that "
                            "extract_mesh was called with has_vertex_color=True "
                            "and that this TripoSR build supports it.",
                            visual_type)
            cols = np.full((len(pts), 3), 200, dtype=np.uint8)
        else:
            logger.info("vertex colors loaded ✓ — final cols shape=%s mean_rgb=%s",
                        cols.shape, cols.mean(axis=0).astype(int).tolist())

        # ── Filter NaN / Inf / extreme outliers ────────────────────
        # Marching cubes on TripoSR's triplane occasionally emits
        # degenerate vertices.  These come in two flavours:
        #
        #   (a) Hard NaN / Inf — caught by np.isfinite
        #   (b) "Astronomical-but-finite" values like 1e+38 — these
        #       pass np.isfinite but blow up bbox / camera math
        #       (Three.js: "Computed radius is NaN")
        #
        # We catch (b) with a robust statistical filter: anything more
        # than 5× the 99th-percentile distance from the centroid is
        # treated as an outlier and removed.  The healthy portion of
        # a TripoSR mesh sits inside a unit cube, so legit points
        # cluster near distance < 2 from any reasonable centroid.
        pts_arr = pts.astype(np.float32)
        cols_arr = cols.astype(np.uint8)

        # (a) NaN/Inf
        finite = np.isfinite(pts_arr).all(axis=1)
        n_nan = int((~finite).sum())
        if n_nan:
            logger.warning("Filtered %d NaN/Inf points.", n_nan)
            pts_arr = pts_arr[finite]
            cols_arr = cols_arr[finite]

        # (b) Statistical outlier filter — uses the median (robust to
        # extreme outliers that would skew the mean).  Anything beyond
        # 5× the 99th-percentile distance from median is dropped.
        if len(pts_arr) > 100:
            median = np.median(pts_arr, axis=0)
            d = np.linalg.norm(pts_arr - median, axis=1)
            d_p99 = float(np.percentile(d, 99))
            keep = d <= max(d_p99 * 5, 1e-6)
            n_outliers = int((~keep).sum())
            if n_outliers:
                logger.warning("Filtered %d extreme outliers (d > %.3g, p99=%.3g).",
                                n_outliers, d_p99 * 5, d_p99)
                pts_arr = pts_arr[keep]
                cols_arr = cols_arr[keep]

        # Center the cloud at the median (also robust) and normalise
        # to roughly the unit cube so the viewer's auto-camera math
        # always lands on a predictable distance.
        if len(pts_arr):
            median = np.median(pts_arr, axis=0).astype(np.float32)
            pts_arr -= median
            max_extent = float(np.abs(pts_arr).max()) or 1.0
            pts_arr /= max_extent      # now in roughly [-1, 1]

        _write_splat_inria(pts_arr, cols_arr, out_path)
        # Update local pts for the bbox/return value below
        pts = pts_arr
    else:
        # Fallback: dump a placeholder so the API contract holds.
        pts = np.zeros((1, 3), dtype=np.float32)
        cols = np.array([[200, 200, 200]], dtype=np.uint8)
        _write_splat_inria(pts, cols, out_path)

    bbox = (
        float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 2].min()),
        float(pts[:, 0].max()), float(pts[:, 1].max()), float(pts[:, 2].max()),
    )
    logger.info("TripoSR lift done in %.1fs (n_pts=%d)",
                 time.perf_counter() - t0, len(pts))

    return {
        "path": str(out_path),
        "mesh_path": str(mesh_path) if mesh_path else None,
        "n_points": len(pts),
        "bbox": bbox,
        "preset": "max",
        "method": "triposr",
        # Names of the saved debug-view PNGs, relative to
        # SCRATCH/{out_path.stem}_views/.  Empty list if rendering failed.
        "view_filenames": view_filenames,
        "view_stem": out_path.stem,
    }


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

# Cached rembg session.  rembg loads a ~150 MB U2Net checkpoint on first
# use; we keep it across calls so subsequent lifts are instant.
_REMBG_SESSION = None


def _get_rembg_session():
    """Lazy-load rembg session.  Returns None if rembg not installed."""
    global _REMBG_SESSION
    if _REMBG_SESSION is not None:
        return _REMBG_SESSION
    try:
        from rembg import new_session
        # u2net is the default; works well for most foreground objects.
        _REMBG_SESSION = new_session("u2net")
        logger.info("rembg session loaded (u2net).")
        return _REMBG_SESSION
    except ImportError:
        logger.info("rembg not installed — skipping rembg path. "
                     "pip install rembg --break-system-packages to enable.")
        return None
    except Exception as e:    # noqa: BLE001
        logger.warning("rembg session load failed (%s: %s) — skipping.",
                        type(e).__name__, e)
        return None


def _prepare_for_triposr_rembg(
    rgba: np.ndarray,
    target_size: int = 512,
    *,
    bbox_pad_frac: float = 0.10,
    foreground_ratio: float = 0.85,
) -> Image.Image | None:
    """TripoSR-faithful preprocessing using rembg for foreground extraction.

    Mirrors the official TripoSR ``run.py`` flow exactly:
      1. Crop a generous square around the SAM mask bbox so rembg has
         enough surrounding context to identify the object cleanly.
      2. Run rembg → get an RGBA where alpha is rembg's clean
         foreground prediction (much sharper than SAM + matte refine
         at the edges).
      3. Tight-crop to the rembg alpha bbox.
      4. Square-pad with zeros, then expand to ``1/foreground_ratio``×
         the size with zero padding.
      5. Convert to RGB — alpha is dropped, padding becomes (0,0,0)
         BLACK, exactly matching TripoSR's training distribution.

    Returns None if rembg is unavailable, so the caller can fall back
    to the manual preprocessing.
    """
    session = _get_rembg_session()
    if session is None:
        return None

    from rembg import remove

    # ── Step 1: crop a square around the SAM bbox with padding ──────
    alpha = rgba[..., 3]
    if not (alpha > 32).any():
        logger.warning("[rembg prep] empty SAM mask — cannot crop bbox.")
        return None
    ys, xs = np.where(alpha > 32)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    bw, bh = x1 - x0, y1 - y0
    pad = int(max(bw, bh) * bbox_pad_frac)
    H, W = rgba.shape[:2]
    y0p = max(0, y0 - pad)
    y1p = min(H, y1 + pad)
    x0p = max(0, x0 - pad)
    x1p = min(W, x1 + pad)
    crop_rgb = rgba[y0p:y1p, x0p:x1p, :3].astype(np.uint8)

    # ── Step 2: rembg the crop → clean RGBA ─────────────────────────
    pil_crop = Image.fromarray(crop_rgb)
    rembg_out = remove(pil_crop, session=session)
    if rembg_out.mode != "RGBA":
        rembg_out = rembg_out.convert("RGBA")
    arr = np.array(rembg_out)                        # (H', W', 4)
    a_out = arr[..., 3]
    if not (a_out > 0).any():
        logger.warning("[rembg prep] rembg produced empty alpha.")
        return None
    logger.info("[rembg prep] rembg alpha coverage: %.1f%% of crop "
                "(crop %dx%d, src bbox %dx%d)",
                100.0 * (a_out > 0).mean(),
                arr.shape[1], arr.shape[0], bw, bh)

    # ── Step 3: tight crop to rembg alpha bbox ──────────────────────
    ys2, xs2 = np.where(a_out > 0)
    yy0, yy1 = int(ys2.min()), int(ys2.max()) + 1
    xx0, xx1 = int(xs2.min()), int(xs2.max()) + 1
    fg = arr[yy0:yy1, xx0:xx1]                       # RGBA tight

    # ── Step 4: zero-pad to square, then expand by 1/foreground_ratio ──
    fh, fw = fg.shape[:2]
    sq_side = max(fh, fw)
    py0 = (sq_side - fh) // 2
    px0 = (sq_side - fw) // 2
    sq = np.zeros((sq_side, sq_side, 4), dtype=np.uint8)
    sq[py0:py0 + fh, px0:px0 + fw] = fg

    new_side = int(sq_side / foreground_ratio)
    py1 = (new_side - sq_side) // 2
    px1 = (new_side - sq_side) // 2
    canvas = np.zeros((new_side, new_side, 4), dtype=np.uint8)
    canvas[py1:py1 + sq_side, px1:px1 + sq_side] = sq

    # ── Step 5: convert RGBA → RGB.  Padding (0,0,0,0) → (0,0,0).
    pil_rgb = (Image.fromarray(canvas)
                .convert("RGB")
                .resize((target_size, target_size), Image.LANCZOS))
    return pil_rgb


def _prepare_for_triposr(
    rgba: np.ndarray,
    target_size: int = 512,
    *,
    erode_px: int = 14,
    bg_color: tuple = (0, 0, 0),
    margin: float = 1.176,
) -> Image.Image:
    """Composite RGBA onto a neutral background, centre on a square
    canvas, return PIL RGB.

    Background colour and margin chosen to MATCH TripoSR's official
    `run.py` preprocessing exactly:

        new_image = np.pad(fg, ..., constant_values=0)   # → (0,0,0,0) RGBA
        new_image = PIL.Image.fromarray(new_image).convert("RGB")
        # → (0,0,0) BLACK after alpha drop
        # then resized to foreground_ratio=0.85 (= 1/0.85 ≈ 1.176× pad)

    Earlier versions of this function used WHITE (255) and then GREY
    (127) backgrounds, both of which are out-of-distribution and
    trigger TripoSR's "object on tabletop" hallucination — visible as
    a horizontal gray panel beneath the object in every multi-view
    debug render, regardless of mesh post-processing.  Switching to
    BLACK matches what the model was trained on; the panel hallucination
    largely disappears at the source.

    erode_px : int — shrink the alpha mask by N pixels before
        compositing.  Kills the SAM-edge-bleed "thin panel" artifact.

    bg_color : RGB tuple, default (0, 0, 0) BLACK to match TripoSR's
        official preprocessing.

    margin : float, default 1.176 (= 1/0.85, matching TripoSR's
        default foreground_ratio=0.85).
    """
    rgb = rgba[..., :3].astype(np.uint8)
    alpha_raw = rgba[..., 3].astype(np.uint8)

    # ── Tighten the alpha mask to remove SAM edge bleed ────────────
    # Even small leakage (1-3 px of sofa pixels next to the cushion)
    # confuses TripoSR's geometry — it builds a flat panel for those
    # extra pixels, visible as a gray "wall" sticking out of the
    # object in every multi-view render.  Erode the mask by erode_px
    # pixels using OpenCV (fast, no scipy dependency).
    if erode_px > 0:
        try:
            import cv2
            mask_bin = (alpha_raw > 32).astype(np.uint8) * 255
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                 (2 * erode_px + 1, 2 * erode_px + 1))
            mask_eroded = cv2.erode(mask_bin, kernel, iterations=1)
            # Preserve soft edges where the original alpha was already
            # < 255: take min(eroded_binary_mask, original_alpha).
            alpha = np.minimum(alpha_raw, mask_eroded)
            n_before = int((alpha_raw > 32).sum())
            n_after  = int((alpha > 32).sum())
            logger.info("Mask erosion: %d → %d px (Δ=-%d, %d-px kernel) — "
                        "kills SAM edge bleed for cleaner TripoSR input",
                        n_before, n_after, n_before - n_after, erode_px)
        except ImportError:
            logger.warning("OpenCV not available — skipping mask erosion. "
                           "TripoSR may hallucinate flat panels at mask edges.")
            alpha = alpha_raw
    else:
        alpha = alpha_raw

    # Composite RGB onto bg_color using the (eroded) alpha.
    bg = np.array(bg_color, dtype=np.float32)
    a_f = (alpha.astype(np.float32) / 255.0)[..., None]
    composited = (rgb.astype(np.float32) * a_f
                   + bg[None, None, :] * (1.0 - a_f)).clip(0, 255).astype(np.uint8)

    # Tight crop to the alpha bbox so the object fills the frame.
    alpha_bbox = alpha > 32
    if alpha_bbox.any():
        ys, xs = np.where(alpha_bbox)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        composited = composited[y0:y1, x0:x1]

    # Square pad with the configured margin (default 1.08 = ~7% pad,
    # less than the legacy 1.15× = ~13% pad).  Padding fill = same
    # neutral background as the composite.
    h, w = composited.shape[:2]
    side = int(max(h, w) * margin)
    pad_y = (side - h) // 2
    pad_x = (side - w) // 2
    canvas = np.full((side, side, 3), bg.astype(np.uint8), dtype=np.uint8)
    canvas[pad_y:pad_y + h, pad_x:pad_x + w] = composited

    pil = Image.fromarray(canvas).resize((target_size, target_size),
                                            Image.LANCZOS)
    return pil


def _keep_largest_component(mesh) -> "trimesh.Trimesh":  # type: ignore[name-defined]
    """Drop everything except the largest connected component of `mesh`.

    TripoSR's "ghost panel" hallucination behind objects is often a
    SEPARATE connected component from the object itself — there's a
    sliver of empty space between the object's back face and the
    floating panel.  Splitting by connectivity + keeping the biggest
    piece is a free 1-line fix when that's the case.

    If the panel is fused with the object (sharing edges/vertices),
    connected components return a single piece — this becomes a no-op
    and the panel survives, to be cleaned up by the threshold + colour
    filters elsewhere.
    """
    import trimesh
    try:
        components = mesh.split(only_watertight=False)
    except Exception as e:    # noqa: BLE001
        logger.warning("[mesh cleanup] connected-components split failed (%s) — "
                        "keeping full mesh.", e)
        return mesh
    if len(components) <= 1:
        logger.info("[mesh cleanup] mesh is already a single component (%d faces).",
                    len(mesh.faces))
        return mesh
    # Sort by face count descending; keep only the biggest.
    sizes = [len(c.faces) for c in components]
    biggest_idx = int(np.argmax(sizes))
    kept = components[biggest_idx]
    dropped_total = sum(sizes) - sizes[biggest_idx]
    logger.info("[mesh cleanup] kept largest component: %d faces "
                "(%d components found, dropped %d faces of ghost geometry)",
                len(kept.faces), len(components), dropped_total)
    return kept


def _extract_mesh_skimage(
    model,
    scene_code,
    *,
    resolution: int = 128,
    threshold: float = 25.0,
    device: str = "cpu",
) -> "trimesh.Trimesh | None":  # type: ignore[name-defined]
    """Replacement for ``model.extract_mesh`` using ``skimage.measure.marching_cubes``.

    TripoSR's built-in path uses the ``torchmcubes`` package whose CPU
    fallback (used on Macs without CUDA) returns degenerate vertices
    clustered at one voxel corner — making the resulting mesh unusable.
    skimage's marching_cubes is a mature, pure-C implementation that
    works the same on every platform.

    The flow is otherwise identical to ``TSR.extract_mesh``:
      1. Build a (R, R, R) grid of points in [-radius, +radius].
      2. Query the triplane decoder for density at every grid point.
      3. Run marching_cubes on the (R, R, R) density volume at the
         given threshold.
      4. Map voxel-space vertex coordinates back to world space.

    Returns a ``trimesh.Trimesh`` with no vertex colors (we colour the
    splat ourselves via projection onto the multi-view renders).
    """
    import torch
    import trimesh
    try:
        from skimage import measure as skmeasure
    except ImportError as e:    # noqa: BLE001
        raise RuntimeError("skimage not installed; pip install scikit-image") from e

    radius = float(getattr(model.renderer.cfg, "radius", 0.87))

    # Build the [-radius, +radius] grid using TripoSR's "ij" indexing
    # convention (axis-0=x, axis-1=y, axis-2=z), matching MarchingCubeHelper.
    R = int(resolution)
    coords = torch.linspace(-radius, radius, R, device=device, dtype=torch.float32)
    xx, yy, zz = torch.meshgrid(coords, coords, coords, indexing="ij")
    grid = torch.stack([xx, yy, zz], dim=-1).reshape(-1, 3)    # (R³, 3)

    # Query density in chunks to keep MPS memory in check.  The renderer
    # already supports chunked input via its `chunk_size` config.
    with torch.no_grad():
        out = model.renderer.query_triplane(model.decoder, grid, scene_code)
        density = out["density_act"].view(R, R, R).cpu().numpy().astype(np.float32)

    logger.info("[skimage MC] density volume: shape=%s range=[%.3g, %.3g] mean=%.3g",
                density.shape, float(density.min()), float(density.max()),
                float(density.mean()))

    # marching_cubes finds the iso-surface where density == threshold.
    # spacing maps voxel index step (1) to world-space step.
    spacing = (2 * radius / (R - 1),) * 3
    try:
        verts, faces, _, _ = skmeasure.marching_cubes(
            density, level=threshold, spacing=spacing,
        )
    except (ValueError, RuntimeError) as e:
        # Iso-surface doesn't intersect the volume (e.g. all density
        # below threshold).  Try a lower threshold.
        logger.warning("[skimage MC] no iso-surface at threshold=%.1f (%s) — "
                        "retrying at threshold=10.0", threshold, e)
        verts, faces, _, _ = skmeasure.marching_cubes(
            density, level=10.0, spacing=spacing,
        )

    # skimage returns verts in voxel-grid coordinates that, given
    # `spacing`, are already scaled to world units, but offset to start
    # at 0 instead of -radius.  Shift to centre at origin.
    verts = verts - radius        # (V, 3) world coords in [-radius, +radius]

    if len(verts) == 0:
        logger.warning("[skimage MC] empty mesh — no surface found.")
        return None

    logger.info("[skimage MC] mesh extracted: %d verts, %d faces, "
                "world range x=[%.3g, %.3g] y=[%.3g, %.3g] z=[%.3g, %.3g]",
                len(verts), len(faces),
                float(verts[:, 0].min()), float(verts[:, 0].max()),
                float(verts[:, 1].min()), float(verts[:, 1].max()),
                float(verts[:, 2].min()), float(verts[:, 2].max()))

    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def _sample_vertex_colors_from_views(
    verts: np.ndarray,
    view_images: list[np.ndarray],
    *,
    radius: float = 0.87,
    elevation_deg: float = 15.0,
    camera_distance: float = 1.9,
    fovy_deg: float = 40.0,
    return_ghost_mask: bool = False,
):
    """Photogrammetric texture sampling for TripoSR mesh vertices.

    For each mesh vertex, find the view whose camera direction best
    "sees" it (= maximises dot product with the world-space outward
    direction from origin), then PERSPECTIVE-project the vertex into
    that view's image (matching TripoSR's render() camera setup
    exactly) and sample the RGB.

    This bypasses TripoSR's broken ``query_triplane(...)['color']``
    surface-point pathway and uses the model's own volumetric
    ``render()`` output as the source of truth for color.

    Camera convention (matches ``tsr/utils.py:get_spherical_cameras``):
        right-handed; x back, y right, z up; cameras on a sphere of
        ``camera_distance`` at azimuths 0..2π and elevation
        ``elevation_deg``; ``fovy_deg`` vertical FOV; pinhole projection
        with focal = (H/2) / tan(fovy/2).

    The earlier orthographic-with-radius version was wrong because at
    distance=1.9, fovy=40° the rendered cushion only fills ~60% of the
    256×256 frame — the rest is white margin.  Naïve orthographic
    projection of [-radius, +radius] onto the full image dumped most
    vertices into that white margin, hence ``mean_rgb ≈ [245, 245, 245]``.

    Parameters
    ----------
    verts : (N, 3) float32, in TripoSR world units, expected in
        [-radius, +radius].
    view_images : list of (H, W, 3) uint8 — N views in azimuth order
        starting at 0° (matching ``model.render(scene_codes, n_views=N,
        elevation_deg=elevation_deg, camera_distance=camera_distance,
        fovy_deg=fovy_deg, ...)``).
    radius : float — used only for the per-vertex "best view" selection
        and as a sanity check; the projection itself is perspective.
    elevation_deg, camera_distance, fovy_deg : must match the
        ``model.render`` call that produced view_images.

    Returns
    -------
    (N, 3) uint8 sampled RGB per input vertex.  Vertices that fall
    behind the camera or outside the frame get a fallback colour
    derived from the visible vertices' mean.
    """
    n_views = len(view_images)
    H, W = view_images[0].shape[:2]
    elev_rad = float(np.radians(elevation_deg))
    cos_e, sin_e = float(np.cos(elev_rad)), float(np.sin(elev_rad))

    # Camera positions on the elevation=elevation_deg circle, evenly
    # spaced in azimuth ∈ [0, 360).  Matches ``get_spherical_cameras``.
    az = np.linspace(0.0, 2.0 * np.pi, n_views, endpoint=False, dtype=np.float64)
    cam_pos = camera_distance * np.stack(
        [np.cos(az) * cos_e, np.sin(az) * cos_e, np.full_like(az, sin_e)],
        axis=1,
    )                                                  # (n_views, 3)
    # Lookat / cam-forward = unit vector from camera toward origin.
    lookat = -cam_pos / (np.linalg.norm(cam_pos, axis=1, keepdims=True) + 1e-8)

    # Build right & up exactly like get_spherical_cameras does:
    #   right = normalize(cross(lookat, world_up))
    #   up    = normalize(cross(right, lookat))
    world_up = np.array([0.0, 0.0, 1.0])
    cam_right = np.cross(lookat, world_up[None, :])
    cam_right /= np.linalg.norm(cam_right, axis=1, keepdims=True) + 1e-8
    cam_up = np.cross(cam_right, lookat)
    cam_up /= np.linalg.norm(cam_up, axis=1, keepdims=True) + 1e-8

    # Pick the best view per vertex: vertex direction (from origin)
    # most aligned with the camera's outward direction (-lookat).
    norms = np.linalg.norm(verts, axis=1, keepdims=True) + 1e-8
    v_dir = verts / norms                              # (N, 3)
    dots = v_dir @ (-lookat).T                         # (N, n_views)
    best = np.argmax(dots, axis=1)                     # (N,) view index

    # ── FRONT-VIEW WRAP-AROUND for back-facing vertices ──────────────
    # Bug fix (paper §5.58): TripoSR's back-facing render hallucinations
    # are aggressively darkened by the model itself (no training-data
    # signal for unseen surfaces → NeRF defaults to low luminance).
    # Sampling those dark renders bleeds darkness into back-of-object
    # vertex colors → the user sees "black backs" on cushions / sofas.
    #
    # Pragmatic fix: for any vertex that is more than ~70° off the front
    # camera (i.e. clearly back-facing), force it to sample from view 0
    # (the front view).  The pinhole projection still maps it inside the
    # frame because the camera looks THROUGH the object front to its
    # back-of-object position, so the back vertex picks up the SAME
    # surface colour as the corresponding front vertex on the same
    # outward direction.  This is "wrap-around texturing" — closer to
    # how a uniform-fabric cushion really looks from the back than the
    # hallucinated dark back.  For multi-coloured objects we still lose
    # the back's true colour, but TripoSR never had that information
    # to begin with, so wrap-around is no worse than the hallucination.
    front_dot = v_dir @ (-lookat[0])                   # (N,) scalar
    back_facing = front_dot < 0.30                     # cos(70°) ≈ 0.34
    if back_facing.any():
        n_wrap = int(back_facing.sum())
        best[back_facing] = 0                          # force view 0
        logger.info("[sample_vertex_colors] wrap-around: %d/%d back-facing "
                    "vertices forced to sample from view 0 (front).",
                    n_wrap, len(verts))

    # Pinhole focal length in pixels (assumes square aspect).
    focal = 0.5 * H / float(np.tan(0.5 * np.radians(fovy_deg)))

    # Diagnostic: log per-axis vertex stats so we can see where the
    # mesh actually lives and verify our projection assumptions.
    logger.info("[sample_vertex_colors] verts: n=%d, "
                "x=[%.4g, %.4g] y=[%.4g, %.4g] z=[%.4g, %.4g], radius=%.3f",
                len(verts),
                float(verts[:, 0].min()), float(verts[:, 0].max()),
                float(verts[:, 1].min()), float(verts[:, 1].max()),
                float(verts[:, 2].min()), float(verts[:, 2].max()),
                radius)

    out = np.zeros((len(verts), 3), dtype=np.uint8)
    inside_mask = np.zeros(len(verts), dtype=bool)
    # Track range of projected pixel coords for diagnostics.
    all_u_pix = []
    all_v_pix = []
    for vi in range(n_views):
        sel = best == vi
        if not sel.any():
            continue
        v_sub = verts[sel]                              # (k, 3) world
        # World → camera: vec = v - cam_pos, then dot onto right/up/-lookat.
        vec = v_sub - cam_pos[vi][None, :]              # (k, 3)
        depth = vec @ lookat[vi]                        # positive = in front
        x_cam = vec @ cam_right[vi]
        y_cam = vec @ cam_up[vi]
        # Pinhole projection.  depth must be >0 for visible.  Add a
        # small floor to avoid div-by-zero behind the camera.
        d_safe = np.where(depth > 1e-3, depth, 1e-3)
        u_pix = (x_cam * focal / d_safe) + (W * 0.5)
        v_pix = -(y_cam * focal / d_safe) + (H * 0.5)   # image-y goes down
        all_u_pix.append(u_pix)
        all_v_pix.append(v_pix)

        # Only sample for vertices truly in front + inside frame.
        valid = (depth > 0) & (u_pix >= 0) & (u_pix < W) & (v_pix >= 0) & (v_pix < H)
        sel_idx = np.where(sel)[0]
        valid_idx = sel_idx[valid]
        u_pix_int = np.clip(np.round(u_pix[valid]).astype(int), 0, W - 1)
        v_pix_int = np.clip(np.round(v_pix[valid]).astype(int), 0, H - 1)
        out[valid_idx] = view_images[vi][v_pix_int, u_pix_int]
        inside_mask[valid_idx] = True

    if all_u_pix:
        all_u = np.concatenate(all_u_pix)
        all_v = np.concatenate(all_v_pix)
        logger.info("[sample_vertex_colors] projected pixel range "
                    "(pre-clip): u=[%.1f, %.1f] mean=%.1f, "
                    "v=[%.1f, %.1f] mean=%.1f, image=%dx%d, focal=%.1f",
                    float(all_u.min()), float(all_u.max()), float(all_u.mean()),
                    float(all_v.min()), float(all_v.max()), float(all_v.mean()),
                    W, H, focal)
        inside = ((all_u >= 0) & (all_u < W) & (all_v >= 0) & (all_v < H))
        logger.info("[sample_vertex_colors] %d/%d projected inside image bounds",
                    int(inside.sum()), len(all_u))

    # Vertices that didn't hit the frame at all (back-facing across
    # ALL chosen views, or behind camera): fill with mean of the ones
    # that DID get a colour, so they don't show up as black holes.
    if inside_mask.any() and (~inside_mask).any():
        mean_valid = out[inside_mask].mean(axis=0).astype(np.uint8)
        out[~inside_mask] = mean_valid
        logger.info("[sample_vertex_colors] %d/%d vertices got colour from "
                    "projection; rest filled with mean=%s",
                    int(inside_mask.sum()), len(inside_mask),
                    mean_valid.tolist())

    # ── Ghost vertex detection ─────────────────────────────────────
    # A "ghost" vertex is one that projects to the WHITE background in
    # ALL N views — meaning no view of TripoSR's volumetric render
    # actually sees a surface there.  These are the "wing" / "panel"
    # hallucinations the user sees as flat sheets sticking out of the
    # main object: TripoSR predicts low density there, marching cubes
    # picks it up at threshold, but model.render() decides they're
    # transparent.  We mark them so the caller can drop them.
    #
    # Per-vertex algorithm:
    #   For each of N views:
    #     project vertex
    #     if inside frame & non-white pixel → "seen" in this view
    #   ghost = NOT seen in any view
    ghost_mask = np.ones(len(verts), dtype=bool)    # start all "ghost"
    for vi in range(n_views):
        vec = verts - cam_pos[vi][None, :]                  # (N, 3)
        depth_vi = vec @ lookat[vi]
        x_cam_vi = vec @ cam_right[vi]
        y_cam_vi = vec @ cam_up[vi]
        d_safe_vi = np.where(depth_vi > 1e-3, depth_vi, 1e-3)
        u_vi = (x_cam_vi * focal / d_safe_vi) + (W * 0.5)
        v_vi = -(y_cam_vi * focal / d_safe_vi) + (H * 0.5)
        in_frame = ((depth_vi > 0) & (u_vi >= 0) & (u_vi < W)
                     & (v_vi >= 0) & (v_vi < H))
        if not in_frame.any():
            continue
        u_int = np.clip(np.round(u_vi[in_frame]).astype(int), 0, W - 1)
        v_int = np.clip(np.round(v_vi[in_frame]).astype(int), 0, H - 1)
        sampled = view_images[vi][v_int, u_int]             # (k, 3)
        # "seen" = projects in-frame AND lands on non-white pixel
        # (TripoSR renders objects on white, so any darker pixel
        # represents an actual surface in this view).
        non_white = ~(sampled > 240).all(axis=1)
        # Promote out of ghost-status: clear the bit for verts that
        # had at least one valid in-frame non-white projection.
        idx_in_frame = np.where(in_frame)[0]
        ghost_mask[idx_in_frame[non_white]] = False

    n_ghost = int(ghost_mask.sum())
    if n_ghost:
        logger.info("[sample_vertex_colors] flagged %d/%d vertices as "
                    "ghost (project to white in ALL %d views — likely "
                    "TripoSR's flat-panel hallucination).",
                    n_ghost, len(verts), n_views)

    # Pixels that landed on the white background (TripoSR renders on
    # white) look bad as splat dots.  For vertices whose sampled colour
    # is near-white but they AREN'T flagged as full-ghost (so they're at
    # the silhouette edge), fill with the mean object colour at FULL
    # brightness — NOT darkened.
    #
    # Bug fix (paper §5.58): the previous code multiplied by 0.7, which
    # made silhouette edges DARKER than the actual object body.  This
    # contributed to the "dark ring around lifted objects" complaint.
    # The whole point of replacing white with object-mean is to hide the
    # white background, so darkening the replacement makes no sense — it
    # just creates a different artifact (dark halo instead of white halo).
    # Use the mean object colour at 1.0× to keep the silhouette visually
    # continuous with the object body.
    near_white = (out > 240).all(axis=1) & ~ghost_mask
    if near_white.any() and (~near_white).any():
        mean_obj = out[~near_white & ~ghost_mask].mean(axis=0).astype(np.uint8)
        out[near_white] = mean_obj
        logger.info("[sample_vertex_colors] silhouette repair: %d near-white "
                    "vertices replaced with mean object colour %s (no darken).",
                    int(near_white.sum()), mean_obj.tolist())

    if return_ghost_mask:
        return out, ghost_mask
    return out


def _write_splat_inria(pts: np.ndarray, cols: np.ndarray, path: Path):
    """Write the 32-byte/point INRIA splat layout consumed by viewer.js.

    Layout per point (all little-endian):
        [0..11]   pos x,y,z       float32
        [12..23]  scale x,y,z     float32 (we use a tiny isotropic scale)
        [24..27]  RGBA            uint8
        [28..31]  quat xyzw       int8 packed (-128..127 range)

    CRITICAL: this format is POINT-MAJOR — each point's 32 bytes are
    contiguous (point0[32 bytes], point1[32 bytes], ...).  The earlier
    version of this function wrote attribute-major (all positions, then
    all scales, then all colours, then all quats) which loaded into the
    viewer with completely shuffled per-point reads → bbox math saw
    position bytes interpreted as random parts of scale/colour/quat
    floats → diag = 1e+38 → black viewer.  This bug was the actual root
    cause of the "viewer is black" pain (not NaN, not extreme values).
    """
    n = len(pts)
    pts_f32 = pts.astype(np.float32, copy=False)

    # Per-point row of 32 bytes.  We construct each attribute as a
    # (n, k) byte view, then horizontally stack into a (n, 32) layout.
    pos_bytes = pts_f32.reshape(n, 3).copy().view(np.uint8).reshape(n, 12)

    sc = np.full((n, 3), 0.005, dtype=np.float32)
    sc_bytes = sc.view(np.uint8).reshape(n, 12)

    rgba = np.zeros((n, 4), dtype=np.uint8)
    rgba[:, :3] = cols
    rgba[:, 3] = 255

    qrot = np.tile(np.array([0, 0, 0, 127], dtype=np.int8), (n, 1)).view(np.uint8)

    # Concatenate horizontally so each row = [12 pos][12 scale][4 rgba][4 quat]
    rows = np.concatenate([pos_bytes, sc_bytes, rgba, qrot], axis=1)
    assert rows.shape == (n, 32), f"unexpected layout {rows.shape}"
    buf = rows.tobytes()    # row-major flatten = point-major byte order ✓

    path.write_bytes(buf)
    logger.debug("Wrote %d-point splat → %s (%.1f KB)",
                  n, path, path.stat().st_size / 1024)
