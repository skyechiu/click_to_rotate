"""
remote/instantmesh_server.py
=============================
Lightweight FastAPI service that wraps pipeline.instantmesh_lift for
remote execution on a Linux + CUDA box.

Deploy on the school computer:

    # 1. Push click_to_rotate to the school box (git or scp).
    # 2. Clone InstantMesh next to it:
    cd ~
    git clone https://github.com/TencentARC/InstantMesh.git
    # 3. Install deps in a fresh conda env (Python 3.10/3.11 strongly recommended):
    conda create -n imesh python=3.11 -y
    conda activate imesh
    cd ~/click_to_rotate
    pip install -r requirements.txt           # main project requirements
    cd ~/InstantMesh
    pip install -r requirements.txt           # InstantMesh requirements
    # nvdiffrast and texture_baker WILL build correctly here (CUDA available).
    # 4. Run this server:
    cd ~/click_to_rotate
    python remote/instantmesh_server.py --port 8001

On your Mac, set up an SSH port forward:

    ssh -L 8001:localhost:8001 you@school.box

Mac-side click_to_rotate's /api/lift will route quality="best-quality"
requests to http://localhost:8001/lift, which the SSH tunnel forwards
to the school box's port 8001.
"""

from __future__ import annotations

import argparse
import base64
import io
import logging
import os
import secrets
import sys
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image

# Make `pipeline.*` importable when running from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline.instantmesh_lift import lift_with_instantmesh    # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("instantmesh-remote")

API_KEY = os.environ.get("INSTANTMESH_REMOTE_KEY", "")
SCRATCH = Path(os.environ.get("INSTANTMESH_SCRATCH",
                                str(Path(__file__).resolve().parent / "_scratch")))
SCRATCH.mkdir(parents=True, exist_ok=True)
log.info("scratch dir: %s", SCRATCH)
if API_KEY:
    log.info("API key auth enabled (%d chars)", len(API_KEY))
else:
    log.warning("No API key set — service is open.  "
                 "Set INSTANTMESH_REMOTE_KEY for shared-secret auth.")

app = FastAPI(title="instantmesh-remote", version="0.1")


@app.get("/health")
def health():
    """Quick liveness probe; the Mac client uses this to verify reachability."""
    # Try to peek at the model cache without forcing a load.
    from pipeline import instantmesh_lift
    loaded = (instantmesh_lift._CACHED.get("pipeline") is not None and
              instantmesh_lift._CACHED.get("lrm") is not None)
    return {
        "status": "ok",
        "service": "instantmesh-remote",
        "model_loaded": loaded,
        "auth_required": bool(API_KEY),
    }


@app.post("/warmup")
def warmup():
    """Force model load.  Call once after server start to pre-pay the
    cold-start cost (~30 s + 5 GB download on first ever run)."""
    from pipeline.instantmesh_lift import _get_instantmesh
    bundle = _get_instantmesh()
    if bundle is None:
        raise HTTPException(503, "InstantMesh failed to load — see server log.")
    return {"status": "ready"}


@app.post("/lift")
async def lift(
    image: UploadFile = File(...),
    caption: str = Form(""),
    api_key: str = Form(""),
    n_splat_points: int = Form(60000),
):
    if API_KEY and api_key != API_KEY:
        raise HTTPException(401, "Bad or missing API key.")

    # ── Decode RGBA PNG ────────────────────────────────────────────
    raw = await image.read()
    try:
        pil = Image.open(io.BytesIO(raw))
        if pil.mode != "RGBA":
            pil = pil.convert("RGBA")
        rgba = np.array(pil, dtype=np.uint8)
    except Exception as e:    # noqa: BLE001
        raise HTTPException(400, f"Invalid image: {type(e).__name__}: {e}")

    log.info("Lift request: shape=%s caption=%r n_splat_points=%d",
             rgba.shape, caption, n_splat_points)

    # ── Run InstantMesh ────────────────────────────────────────────
    out_stem = secrets.token_hex(8)
    out_path = SCRATCH / f"{out_stem}.splat"
    try:
        info = lift_with_instantmesh(
            rgba, out_path=out_path, caption=caption,
            n_splat_points=n_splat_points,
        )
    except Exception as e:    # noqa: BLE001
        log.exception("InstantMesh lift failed")
        raise HTTPException(500,
                             f"Lift failed: {type(e).__name__}: {e}")

    # ── Read artifacts and base64-encode them for the JSON response ──
    splat_path = Path(info["path"])
    splat_b64 = base64.b64encode(splat_path.read_bytes()).decode()

    mesh_b64 = None
    if info.get("mesh_path"):
        mp = Path(info["mesh_path"])
        if mp.exists():
            mesh_b64 = base64.b64encode(mp.read_bytes()).decode()

    views_dir = splat_path.parent / f"{splat_path.stem}_views"
    view_pngs_b64 = []
    for fn in info.get("view_filenames") or []:
        p = views_dir / fn
        if p.exists():
            view_pngs_b64.append({
                "name": fn,
                "b64": base64.b64encode(p.read_bytes()).decode(),
            })

    log.info("Lift OK: %d points, %d views, mesh=%s",
             info["n_points"], len(view_pngs_b64),
             "yes" if mesh_b64 else "no")

    # ── Cleanup local scratch (we've encoded everything) ───────────
    try:
        splat_path.unlink(missing_ok=True)
        if info.get("mesh_path"):
            Path(info["mesh_path"]).unlink(missing_ok=True)
        if views_dir.exists():
            for f in views_dir.glob("*"):
                f.unlink(missing_ok=True)
            views_dir.rmdir()
    except Exception:    # noqa: BLE001
        pass

    return JSONResponse({
        "splat_b64": splat_b64,
        "mesh_obj_b64": mesh_b64,
        "view_pngs_b64": view_pngs_b64,
        "n_points": info["n_points"],
        "bbox": list(info["bbox"]),
        "method": info["method"],
        "preset": info["preset"],
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--host", default="127.0.0.1",
                        help="Use 127.0.0.1 + SSH tunnel.  "
                             "Use 0.0.0.0 only if your firewall is set up.")
    parser.add_argument("--warmup", action="store_true",
                        help="Pre-load InstantMesh weights at startup "
                             "(takes ~30 s + first-time 5 GB download).")
    args = parser.parse_args()

    if args.warmup:
        log.info("Warming up InstantMesh weights …")
        from pipeline.instantmesh_lift import _get_instantmesh
        if _get_instantmesh() is None:
            log.error("InstantMesh failed to load.  Aborting startup.")
            sys.exit(1)
        log.info("Warmup complete.")

    uvicorn.run(app, host=args.host, port=args.port)
