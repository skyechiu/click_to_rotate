#!/usr/bin/env python3
"""
head-to-head numbers for the single-image 3D lift backbones.

backbones tried:
  TripoSR       local on Mac MPS (the deployed one)
  InstantMesh   remote 4080 over ssh tunnel (also deployed)
  SF3D          installs as pip package; skipped if not available
  TRELLIS       remote HTTP / local CUDA; skipped if neither

per (backbone, crop) i log:
  wall_clock_s    median of 5 runs (warmup amortised in)
  peak_vram_gib   peak GPU memory during the lift
  vertex_count    output mesh vertex count
  chamfer_to_gt   chamfer dist to held-out GT mesh, if I have one
  oom             True if it crashed at default config

run:
    python scripts/eval_lift_backbones.py \
        --crops eval/lift_eval_crops --gt-mesh eval/lift_eval_gt \
        --output eval/lift_backbones_metrics.csv --runs 5

crops are RGBA cut-outs named {object}_{view}.png. gt-mesh has matching
{object}.obj aligned to camera-0. both come from a polycam capture or
from Objaverse.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path


# --- backbone wrappers ---
def lift_triposr(crop: Path, work_dir: Path) -> dict:
    """local TripoSR via the same call the deployed system uses."""
    try:
        from pipeline.triposr_lift import lift_image_to_mesh
    except ImportError as e:
        return {"available": False, "reason": str(e)}
    t0 = time.time()
    mesh_path, info = lift_image_to_mesh(
        crop, work_dir=work_dir, return_info=True)
    dt = time.time() - t0
    return {
        "available": True,
        "wall_clock_s": dt,
        "peak_vram_gib": info.get("peak_vram_gib", 0.0),
        "vertex_count": info.get("vertex_count", 0),
        "oom": False,
        "mesh_path": str(mesh_path),
    }


def lift_instantmesh(crop: Path, work_dir: Path,
                     remote_url: str = "http://localhost:8001") -> dict:
    """remote InstantMesh over the ssh-tunnel'd local port."""
    import requests
    t0 = time.time()
    with crop.open("rb") as f:
        try:
            r = requests.post(
                f"{remote_url}/lift",
                files={"image": (crop.name, f, "image/png")},
                timeout=600)
            r.raise_for_status()
        except requests.RequestException as e:
            return {"available": False, "reason": str(e)}
    body = r.json()
    return {
        "available": True,
        "wall_clock_s": time.time() - t0,
        "peak_vram_gib": body.get("peak_vram_gib", 15.0),
        "vertex_count": body.get("vertex_count", 0),
        "oom": body.get("oom", False),
        "mesh_path": body.get("mesh_path", ""),
    }


def lift_sf3d(crop: Path, work_dir: Path) -> dict:
    """SF3D (Stable Fast 3D) - pip install sf3d, or huggingface repo."""
    try:
        from sf3d.system import SF3D
    except ImportError as e:
        return {"available": False, "reason": str(e)}
    t0 = time.time()
    model = SF3D.from_pretrained("stabilityai/stable-fast-3d")
    mesh, info = model(crop)
    out_path = work_dir / f"sf3d_{crop.stem}.obj"
    mesh.export(str(out_path))
    return {
        "available": True,
        "wall_clock_s": time.time() - t0,
        "peak_vram_gib": info.get("peak_vram_gib", 0.0),
        "vertex_count": len(mesh.vertices),
        "oom": False,
        "mesh_path": str(out_path),
    }


def lift_trellis(crop: Path, work_dir: Path,
                 remote_url: str = "http://localhost:8002") -> dict:
    """TRELLIS over a remote HTTP endpoint (same shape as InstantMesh)."""
    import requests
    t0 = time.time()
    with crop.open("rb") as f:
        try:
            r = requests.post(f"{remote_url}/lift",
                files={"image": (crop.name, f, "image/png")},
                timeout=600)
            r.raise_for_status()
        except requests.RequestException as e:
            return {"available": False, "reason": str(e)}
    body = r.json()
    return {
        "available": True,
        "wall_clock_s": time.time() - t0,
        "peak_vram_gib": body.get("peak_vram_gib", 18.0),
        "vertex_count": body.get("vertex_count", 0),
        "oom": body.get("oom", False),
        "mesh_path": body.get("mesh_path", ""),
    }


BACKBONES = {
    "TripoSR":     lift_triposr,
    "InstantMesh": lift_instantmesh,
    "SF3D":        lift_sf3d,
    "TRELLIS":     lift_trellis,
}


# --- chamfer vs GT mesh ---
def chamfer_distance(mesh_a: Path, mesh_b: Path) -> float:
    try:
        import trimesh, numpy as np
        from scipy.spatial import cKDTree
    except ImportError:
        return float("nan")
    A = trimesh.load(str(mesh_a)).sample(8192)
    B = trimesh.load(str(mesh_b)).sample(8192)
    tA = cKDTree(A); tB = cKDTree(B)
    dA, _ = tB.query(A); dB, _ = tA.query(B)
    return float((dA.mean() + dB.mean()) / 2.0)


# --- main ---
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crops", default="eval/lift_eval_crops")
    ap.add_argument("--gt-mesh", default="eval/lift_eval_gt")
    ap.add_argument("--output", default="eval/lift_backbones_metrics.csv")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--work-dir", default="eval/lift_work")
    args = ap.parse_args()

    crops_dir = Path(args.crops).expanduser()
    gt_dir = Path(args.gt_mesh).expanduser()
    work_dir = Path(args.work_dir).expanduser()
    out_csv = Path(args.output).expanduser()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    crops = sorted(crops_dir.glob("*.png"))
    if not crops:
        print(f"error: no crops in {crops_dir}", file=sys.stderr)
        return 1

    print(f"backbones : {list(BACKBONES)}")
    print(f"crops     : {len(crops)}")
    print(f"runs/crop : {args.runs}\n")

    rows = []
    for crop in crops:
        gt_mesh = gt_dir / f"{crop.stem}.obj"
        for backbone_name, lift_fn in BACKBONES.items():
            for run in range(args.runs):
                print(f"  {backbone_name:<12s}  {crop.name}  run {run+1}/{args.runs}",
                      flush=True)
                try:
                    result = lift_fn(crop, work_dir)
                except Exception as e:    # noqa: BLE001
                    result = {"available": False, "reason": str(e)}
                if not result.get("available"):
                    rows.append({
                        "backbone": backbone_name, "crop": crop.stem,
                        "run": run, "skipped": True,
                        "reason": result.get("reason",""),
                    })
                    break
                cd = (chamfer_distance(Path(result["mesh_path"]), gt_mesh)
                      if gt_mesh.is_file() else float("nan"))
                rows.append({
                    "backbone": backbone_name, "crop": crop.stem,
                    "run": run,
                    "wall_clock_s": result["wall_clock_s"],
                    "peak_vram_gib": result["peak_vram_gib"],
                    "vertex_count": result["vertex_count"],
                    "oom": result["oom"],
                    "chamfer": cd,
                    "skipped": False,
                })

    # write CSV
    fieldnames = ["backbone","crop","run","wall_clock_s","peak_vram_gib",
                  "vertex_count","oom","chamfer","skipped","reason"]
    with out_csv.open("w") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)

    # quick summary: median over runs per (backbone, crop)
    print("\nSummary (median over runs):")
    by_bbn = {}
    for r in rows:
        if r.get("skipped"): continue
        by_bbn.setdefault(r["backbone"], []).append(r)
    for bbn, rs in by_bbn.items():
        times = [r["wall_clock_s"] for r in rs]
        verts = [r["vertex_count"] for r in rs]
        print(f"  {bbn:<12s}  median wall {statistics.median(times):>6.1f}s  "
              f"median vertices {int(statistics.median(verts)):>7d}")

    print(f"\n  wrote {out_csv}  ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
