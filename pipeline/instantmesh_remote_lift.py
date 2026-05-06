"""
pipeline/instantmesh_remote_lift.py
====================================
Mac-side adapter that POSTs the lift task to a remote InstantMesh
service (typically running on a school Linux box with NVIDIA GPU,
reachable via SSH tunnel: ``ssh -L 8001:localhost:8001 user@school``).

Drop-in replacement for ``triposr_lift.lift_with_triposr`` —
``server.py`` /api/lift can route to this when ``quality="best-quality"``.

Configuration via environment variables:
    INSTANTMESH_REMOTE_URL    — default http://localhost:8001
    INSTANTMESH_REMOTE_KEY    — optional shared secret (header)
    INSTANTMESH_REMOTE_TIMEOUT — seconds (default 300, lifts take 30-60 s)
"""

from __future__ import annotations

import base64
import io
import logging
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

REMOTE_URL = os.environ.get("INSTANTMESH_REMOTE_URL", "http://localhost:8001")
API_KEY = os.environ.get("INSTANTMESH_REMOTE_KEY", "")
TIMEOUT_S = int(os.environ.get("INSTANTMESH_REMOTE_TIMEOUT", "300"))


def health_check() -> dict | None:
    """GET /health — returns the remote's status dict or None on failure."""
    try:
        import requests
    except ImportError:
        logger.warning("`requests` not installed — pip install requests")
        return None
    try:
        r = requests.get(f"{REMOTE_URL}/health", timeout=5)
        if r.ok:
            return r.json()
    except Exception as e:    # noqa: BLE001
        logger.warning("Remote health check failed: %s", e)
    return None


def lift_with_instantmesh_remote(
    rgba: np.ndarray,
    out_path: Path,
    caption: str = "",
    *,
    n_splat_points: int = 60_000,
) -> dict:
    """Send RGBA to the remote InstantMesh service; write artifacts locally.

    Same return-dict shape as ``triposr_lift.lift_with_triposr`` so the
    /api/lift endpoint can route to either path transparently.
    """
    import requests

    t0 = time.perf_counter()

    # ── Encode RGBA → PNG bytes (preserves alpha cleanly) ─────────────
    pil = Image.fromarray(rgba, "RGBA")
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    img_bytes = buf.getvalue()

    logger.info("POST %s/lift (image=%dx%d, %.0f KB, timeout=%ds)",
                 REMOTE_URL, rgba.shape[1], rgba.shape[0],
                 len(img_bytes) / 1024, TIMEOUT_S)

    files = {"image": ("input.png", img_bytes, "image/png")}
    data = {"caption": caption, "api_key": API_KEY,
            "n_splat_points": str(n_splat_points)}

    try:
        r = requests.post(f"{REMOTE_URL}/lift", files=files, data=data,
                           timeout=TIMEOUT_S)
    except requests.exceptions.ConnectionError as e:
        raise RuntimeError(
            f"Cannot reach remote InstantMesh at {REMOTE_URL}.  "
            f"Is the SSH tunnel up?  ssh -L 8001:localhost:8001 user@school. "
            f"Underlying error: {e}"
        ) from e
    except requests.exceptions.Timeout as e:
        raise RuntimeError(
            f"Remote InstantMesh timed out after {TIMEOUT_S}s.  "
            f"Increase INSTANTMESH_REMOTE_TIMEOUT env var if cold-starting "
            f"(weight download)."
        ) from e

    if not r.ok:
        raise RuntimeError(
            f"Remote lift failed: HTTP {r.status_code} — {r.text[:300]}"
        )

    payload = r.json()

    # ── Write splat to local disk ─────────────────────────────────────
    out_path.write_bytes(base64.b64decode(payload["splat_b64"]))

    # ── Write mesh.obj sibling if returned ────────────────────────────
    mesh_path = None
    if payload.get("mesh_obj_b64"):
        mesh_path = out_path.with_suffix(".obj")
        mesh_path.write_bytes(base64.b64decode(payload["mesh_obj_b64"]))

    # ── Write multi-view debug PNGs ──────────────────────────────────
    view_filenames: list[str] = []
    if payload.get("view_pngs_b64"):
        views_dir = out_path.parent / f"{out_path.stem}_views"
        views_dir.mkdir(exist_ok=True)
        for old in views_dir.glob("view_*.png"):
            try:
                old.unlink()
            except OSError:
                pass
        for item in payload["view_pngs_b64"]:
            (views_dir / item["name"]).write_bytes(
                base64.b64decode(item["b64"])
            )
            view_filenames.append(item["name"])

    logger.info("Remote InstantMesh lift done in %.1fs "
                 "(n_pts=%d, %d views, mesh=%s)",
                 time.perf_counter() - t0,
                 payload["n_points"], len(view_filenames),
                 "yes" if mesh_path else "no")

    return {
        "path": str(out_path),
        "mesh_path": str(mesh_path) if mesh_path else None,
        "n_points": payload["n_points"],
        "bbox": tuple(payload["bbox"]),
        "preset": payload.get("preset", "best-quality"),
        "method": payload.get("method", "instantmesh-remote"),
        "view_filenames": view_filenames,
        "view_stem": out_path.stem,
    }
