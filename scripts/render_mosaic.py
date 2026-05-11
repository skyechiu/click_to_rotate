#!/usr/bin/env python3
"""
N rows of scenes x M cols of styles -> one mosaic png.

same layout I used for the NYU v2 route_A mosaic in the abandoned
prototype, except here the cells come from the deployed pipeline
(compel long prompts + per-style strengths + multi-anchor presets).

start server.py (no LIGHTWEIGHT) then:
    python scripts/render_mosaic.py \
        --inputs static/hero \
        --styles watercolor,studio_ghibli,van_gogh,oil_painting,monet,charcoal_sketch \
        --output static/paper-figures/figure_current_mosaic.png \
        --cell 420

every readable image in --inputs becomes a row. styles are comma-sep
preset ids from presets/styles.json; "Original" is auto-prepended as
the first column. failed cells go grey, error to stderr.
"""
from __future__ import annotations

import argparse
import base64
import io
import sys
import time
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageFont


# --- server calls ---

def upload(server: str, path: Path) -> str:
    with path.open("rb") as f:
        r = requests.post(
            f"{server}/api/upload",
            files={"file": (path.name, f, _guess_mime(path))},
            timeout=60,
        )
    r.raise_for_status()
    return r.json()["image_id"]


def stylize(server: str, image_id: str, style_id: str,
            base_size: int = 768, mode: str = "img2img",
            use_canny: bool = True) -> Image.Image:
    payload = {
        "image_id": image_id,
        "style_id": style_id,
        "mode": mode,
        "use_canny": use_canny,
        "base_size": base_size,
    }
    r = requests.post(f"{server}/api/stylize", json=payload, timeout=600)
    r.raise_for_status()
    body = r.json()
    raw = base64.b64decode(body["stylized_b64"])
    return Image.open(io.BytesIO(raw)).convert("RGB")


def _guess_mime(p: Path) -> str:
    return {
        ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
        ".webp": "image/webp", ".heic": "image/heic",
    }.get(p.suffix.lower(), "application/octet-stream")


# --- mosaic compose ---

def _font(size: int) -> ImageFont.ImageFont:
    for path in (
        "/System/Library/Fonts/Supplemental/Helvetica.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/Library/Fonts/Arial.ttf",
    ):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def compose_mosaic(rows: list[tuple[str, list[tuple[str, Image.Image]]]],
                   cell_w: int, out_path: Path) -> None:
    n_rows = len(rows)
    n_cols = len(rows[0][1])
    pad = 6
    label_h = 18
    title_h = 26
    cell_h = rows[0][1][0][1].size[1]

    total_w = pad + n_cols * (cell_w + pad)
    total_h = title_h + n_rows * (cell_h + label_h + pad) + pad

    canvas = Image.new("RGB", (total_w, total_h), "white")
    d = ImageDraw.Draw(canvas)
    font_col = _font(13)
    font_row = _font(11)

    # column titles
    for j, (col_name, _) in enumerate(rows[0][1]):
        x = pad + j * (cell_w + pad)
        d.text((x + cell_w // 2, title_h // 2), col_name,
               fill="black", anchor="mm", font=font_col)

    # rows
    for i, (row_name, cells) in enumerate(rows):
        y0 = title_h + i * (cell_h + label_h + pad)
        for j, (_, im) in enumerate(cells):
            x = pad + j * (cell_w + pad)
            canvas.paste(im, (x, y0))
        d.text((pad + cell_w // 2, y0 + cell_h + label_h // 2),
               row_name, fill="black", anchor="mm", font=font_row)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, optimize=True)
    print(f"\n  wrote  {out_path}  ({total_w}x{total_h} px)")


# --- main ---
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", default="static/hero",
                    help="directory with input photos")
    ap.add_argument("--styles",
                    default="watercolor,studio_ghibli,van_gogh,oil_painting,monet,charcoal_sketch",
                    help="comma-separated style preset IDs")
    ap.add_argument("--output",
                    default="static/paper-figures/figure_current_mosaic.png")
    ap.add_argument("--server", default="http://localhost:8000")
    ap.add_argument("--cell", type=int, default=420,
                    help="cell width in pixels")
    ap.add_argument("--base-size", type=int, default=768,
                    help="diffusion base size; 768 fast preview, 1536 final")
    ap.add_argument("--no-canny", action="store_true",
                    help="disable Canny ControlNet")
    ap.add_argument("--limit", type=int, default=None,
                    help="optional limit on number of rows")
    args = ap.parse_args()

    in_dir = Path(args.inputs)
    if not in_dir.is_dir():
        print(f"error: --inputs {in_dir} is not a directory", file=sys.stderr)
        return 1

    images = sorted(p for p in in_dir.iterdir()
                    if p.suffix.lower() in
                       (".jpg", ".jpeg", ".png", ".webp", ".heic"))
    if args.limit:
        images = images[: args.limit]
    if not images:
        print(f"error: no images in {in_dir}", file=sys.stderr)
        return 1
    styles = [s.strip() for s in args.styles.split(",") if s.strip()]

    print(f"input dir : {in_dir}  ({len(images)} images)")
    print(f"styles    : {styles}")
    print(f"server    : {args.server}")
    print(f"cell w    : {args.cell} px\n")

    rows: list[tuple[str, list[tuple[str, Image.Image]]]] = []

    for img_path in images:
        print(f"[{img_path.name}]", flush=True)
        try:
            image_id = upload(args.server, img_path)
        except Exception as e:    # noqa: BLE001
            print(f"  ! upload failed: {e}", file=sys.stderr)
            continue

        original = Image.open(img_path).convert("RGB")
        cell_h = int(args.cell * original.size[1] / original.size[0])
        original = original.resize((args.cell, cell_h), Image.LANCZOS)
        cells: list[tuple[str, Image.Image]] = [("Original", original)]

        for style_id in styles:
            t0 = time.time()
            try:
                im = stylize(args.server, image_id, style_id,
                             base_size=args.base_size,
                             use_canny=not args.no_canny)
                im = im.resize((args.cell, cell_h), Image.LANCZOS)
                cells.append((style_id, im))
                print(f"  + {style_id:24s}  {time.time()-t0:6.1f}s")
            except Exception as e:    # noqa: BLE001
                print(f"  ! {style_id:24s}  failed: {e}", file=sys.stderr)
                placeholder = Image.new("RGB", (args.cell, cell_h),
                                         (220, 220, 220))
                cells.append((f"{style_id} (failed)", placeholder))
        rows.append((img_path.stem, cells))

    if not rows:
        print("nothing to compose; aborting.", file=sys.stderr)
        return 1

    compose_mosaic(rows, cell_w=args.cell, out_path=Path(args.output))
    return 0


if __name__ == "__main__":
    sys.exit(main())
