"""
runtime_breakdown.py — End-to-end pipeline timing.

Drives `python server.py` over HTTP through one full pipeline run and
records wall-clock time per stage.  Output → JSON for plotting.

Usage:

    python experiments/runners/runtime_breakdown.py
    python experiments/runners/runtime_breakdown.py --photo path/to/photo.jpg \\
        --style cyberpunk_neon --click 1000,800

Note: model-load cost shows up on first call only; the JSON records two
runs (cold + warm) so the paper can quote both.  Click coordinates
default to image centre, which usually hits the central object.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import time
from pathlib import Path

import requests
from PIL import Image

SERVER = "http://127.0.0.1:8000"


def post(endpoint: str, **kwargs):
    r = requests.post(f"{SERVER}{endpoint}", timeout=240, **kwargs)
    r.raise_for_status()
    return r


def run_once(photo: Path, style: str, click_xy: tuple[int, int]) -> dict:
    """One full pipeline pass; returns timings dict."""
    timings: dict[str, float] = {}

    # 1. Upload
    t = time.perf_counter()
    with open(photo, "rb") as f:
        r = post("/api/upload", files={"file": f})
    image_id = r.json()["image_id"]
    w, h = r.json()["w"], r.json()["h"]
    timings["1_upload"] = time.perf_counter() - t

    # 2. Depth
    t = time.perf_counter()
    post("/api/depth", json={"image_id": image_id})
    timings["2_depth"] = time.perf_counter() - t

    # 3. Stylize (1 of 28 — single style; the parallel-3 case is just 3×)
    t = time.perf_counter()
    r = post("/api/stylize", json={"image_id": image_id, "style_id": style})
    timings["3_stylize"] = time.perf_counter() - t
    stylized_b64 = r.json()["stylized_b64"]

    # 4. Use stylized → working scene
    t = time.perf_counter()
    post("/api/use_stylized", json={
        "image_id": image_id, "stylized_b64": stylized_b64,
    })
    timings["4_use_stylized"] = time.perf_counter() - t

    # 5. Click + SAM2 segmentation
    cx, cy = click_xy
    t = time.perf_counter()
    r = post("/api/click", json={"image_id": image_id, "x": cx, "y": cy})
    timings["5_click_sam2"] = time.perf_counter() - t
    candidates = r.json()["candidates"]
    if not candidates:
        raise RuntimeError(f"SAM2 returned no candidates at ({cx}, {cy})")
    mask_b64 = candidates[0]["mask_b64"]

    # 6. Lift to 3D (TripoSR by default — quality=max)
    t = time.perf_counter()
    post("/api/lift", json={
        "image_id": image_id, "mask_b64": mask_b64,
        "quality": "max", "auto_route": False,
    })
    timings["6_lift_3d"] = time.perf_counter() - t

    timings["total"] = sum(v for k, v in timings.items() if k != "total")
    timings["_image_id"] = image_id
    timings["_image_size"] = [w, h]
    return timings


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--photo", default=None,
                    help="path to test photo; default: first file in inputs/")
    ap.add_argument("--style", default="watercolor",
                    help="style id used for the stylize step")
    ap.add_argument("--click", default=None,
                    help="click coords as 'x,y'; default: image centre")
    ap.add_argument("--out", default="experiments/outputs/runtime.json")
    args = ap.parse_args()

    photo = Path(args.photo) if args.photo else next(
        (p for p in sorted(Path("experiments/inputs").iterdir())
         if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")),
        None)
    if photo is None or not photo.exists():
        print("[runtime] No test photo found in experiments/inputs/.",
              file=sys.stderr)
        return 2
    print(f"[runtime] Photo: {photo}")
    img = Image.open(photo)
    if args.click:
        cx, cy = map(int, args.click.split(","))
    else:
        cx, cy = img.size[0] // 2, img.size[1] // 2
    print(f"[runtime] Click coords: ({cx}, {cy}) of {img.size}")
    print(f"[runtime] Style: {args.style}")

    try:
        requests.get(f"{SERVER}/api/health", timeout=2).raise_for_status()
    except Exception as e:
        print(f"[runtime] Server unreachable at {SERVER}: {e}",
              file=sys.stderr)
        return 2

    print("\n=== Cold run (first call — includes model load) ===")
    cold = run_once(photo, args.style, (cx, cy))
    for k in sorted(k for k in cold.keys() if not k.startswith("_")):
        print(f"  {k:<20} {cold[k]:.2f}s")

    print("\n=== Warm run (model already loaded) ===")
    warm = run_once(photo, args.style, (cx, cy))
    for k in sorted(k for k in warm.keys() if not k.startswith("_")):
        print(f"  {k:<20} {warm[k]:.2f}s")

    out = {
        "photo": str(photo),
        "image_size": cold["_image_size"],
        "style": args.style,
        "click_xy": [cx, cy],
        "cold_run": {k: v for k, v in cold.items() if not k.startswith("_")},
        "warm_run": {k: v for k, v in warm.items() if not k.startswith("_")},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[runtime] Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
