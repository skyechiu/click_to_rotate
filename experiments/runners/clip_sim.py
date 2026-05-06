"""
clip_sim.py — Stylization-fidelity quantitative experiment.

For every (test photo, style) pair, computes the CLIP image-text cosine
similarity between the stylized output and the style's prompt.  Higher =
output reliably matches what the prompt asked for.

Output: experiments/outputs/clip_sim.csv

Usage (with `python server.py` already running):

    python experiments/runners/clip_sim.py

Optional flags:

    --inputs experiments/inputs/        # where to find test photos
    --output experiments/outputs/clip_sim.csv
    --styles golden_hour,cyberpunk_neon  # comma-separated subset
    --skip-fallback                       # skip rows where stylize fell back
"""
from __future__ import annotations

import argparse
import base64
import csv
import io
import sys
import time
from pathlib import Path

import requests
import torch
from PIL import Image

SERVER = "http://127.0.0.1:8000"


# --------------------------------------------------------------------------- #
# HTTP helpers (talk to server.py over loopback)
# --------------------------------------------------------------------------- #

def upload(img_path: Path) -> str:
    with open(img_path, "rb") as f:
        r = requests.post(f"{SERVER}/api/upload", files={"file": f}, timeout=30)
    r.raise_for_status()
    return r.json()["image_id"]


def depth(image_id: str) -> None:
    r = requests.post(f"{SERVER}/api/depth", json={"image_id": image_id}, timeout=120)
    r.raise_for_status()


def stylize(image_id: str, style_id: str) -> tuple[bytes, bool, float]:
    r = requests.post(f"{SERVER}/api/stylize", json={
        "image_id": image_id, "style_id": style_id,
    }, timeout=240)
    r.raise_for_status()
    d = r.json()
    return base64.b64decode(d["stylized_b64"]), bool(d.get("fallback")), float(d.get("elapsed_s", 0))


def get_styles() -> list[dict]:
    r = requests.get(f"{SERVER}/api/styles", timeout=10)
    r.raise_for_status()
    return r.json()["styles"]


# --------------------------------------------------------------------------- #
# CLIP scoring
# --------------------------------------------------------------------------- #

def load_clip(device: str):
    """Lazy-load OpenCLIP ViT-B/32.  Larger ViT-L/14 would be more accurate
    but ~3x slower and ~3x heavier — overkill for ranking 28 styles."""
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k",
    )
    model = model.to(device).eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    return model, preprocess, tokenizer


def clip_score(model, preprocess, tokenizer, image_pil: Image.Image,
                prompt: str, device: str) -> float:
    image = preprocess(image_pil).unsqueeze(0).to(device)
    # CLIP context window = 77 tokens.  Long style prompts get truncated;
    # we pre-trim to keep the most informative leading tokens.
    text = tokenizer([prompt[:300]]).to(device)
    with torch.no_grad():
        img_feat = model.encode_image(image)
        txt_feat = model.encode_text(text)
        img_feat /= img_feat.norm(dim=-1, keepdim=True)
        txt_feat /= txt_feat.norm(dim=-1, keepdim=True)
        sim = (img_feat @ txt_feat.T).item()
    return sim


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default="experiments/inputs",
                    help="directory of test photos")
    ap.add_argument("--output", default="experiments/outputs/clip_sim.csv")
    ap.add_argument("--styles", default=None,
                    help="comma-separated subset of style ids; default all 28")
    ap.add_argument("--skip-fallback", action="store_true",
                    help="omit rows where /api/stylize fell back to original")
    args = ap.parse_args()

    inputs_dir = Path(args.inputs)
    inputs = sorted(p for p in inputs_dir.iterdir()
                    if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
    if not inputs:
        print(f"[clip_sim] No test photos in {inputs_dir}/. "
              f"Drop 3 indoor photos there and re-run.", file=sys.stderr)
        return 2
    print(f"[clip_sim] {len(inputs)} test photos: "
          f"{', '.join(p.name for p in inputs)}")

    # Verify server is up
    try:
        requests.get(f"{SERVER}/api/health", timeout=2).raise_for_status()
    except Exception as e:
        print(f"[clip_sim] Cannot reach {SERVER} — is `python server.py` "
              f"running?  Underlying error: {e}", file=sys.stderr)
        return 2

    all_styles = get_styles()
    # Skip section dividers (the JSON has fake entries with `_section` keys)
    all_styles = [s for s in all_styles if "id" in s]
    if args.styles:
        wanted = set(args.styles.split(","))
        all_styles = [s for s in all_styles if s["id"] in wanted]
    print(f"[clip_sim] {len(all_styles)} styles to test.")

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"[clip_sim] Loading CLIP ViT-B/32 on {device} …")
    model, preprocess, tokenizer = load_clip(device)

    rows: list[dict] = []
    for img_path in inputs:
        print(f"\n=== {img_path.name} ===")
        try:
            image_id = upload(img_path)
            depth(image_id)
        except Exception as e:
            print(f"[clip_sim] upload/depth failed for {img_path}: {e}",
                  file=sys.stderr)
            continue

        for style in all_styles:
            sid = style["id"]
            t0 = time.time()
            try:
                stylized_bytes, fallback, server_elapsed = stylize(image_id, sid)
            except Exception as e:
                print(f"  {sid:<25} ERROR  {e}")
                continue
            wall = time.time() - t0

            if args.skip_fallback and fallback:
                print(f"  {sid:<25} skipped (fallback)")
                continue

            stylized_pil = Image.open(io.BytesIO(stylized_bytes)).convert("RGB")
            try:
                sim = clip_score(model, preprocess, tokenizer,
                                  stylized_pil, style["prompt"], device)
            except Exception as e:
                print(f"  {sid:<25} CLIP error  {e}")
                continue

            tag = "FALLBACK" if fallback else ""
            print(f"  {sid:<25} sim={sim:.4f}  ({wall:.1f}s wall)  {tag}")
            rows.append({
                "photo": img_path.stem,
                "style_id": sid,
                "style_name": style["name"],
                "category": style.get("category", "other"),
                "clip_sim": round(sim, 4),
                "stylize_elapsed_s": round(server_elapsed, 2),
                "fallback": int(fallback),
            })

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        else:
            f.write("# no rows produced — check server health and inputs\n")
    print(f"\n[clip_sim] Wrote {args.output} ({len(rows)} rows).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
