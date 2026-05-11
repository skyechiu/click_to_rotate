#!/usr/bin/env python3
"""
4 hero photos paired with their Depth Anything V2 depth viz,
laid out as a 4-row 2-col mosaic for the paper.

each row = (original photo, magma-colourmapped depth).
server.py has to be running (no LIGHTWEIGHT). takes about a minute.

usage:
    python scripts/render_hero_depths.py \
        --output static/paper-figures/figure_hero_depths.png \
        --cell 480
"""
from __future__ import annotations

import argparse
import io
import sys
import time
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageFont


HEROES = [
    ("static/hero/kitchen_forest_green.webp",        "Forest-Green Kitchen"),
    ("static/hero/living_room_beige.webp",           "Warm-Minimalism Living Room"),
    ("static/hero/living_room_celadon_sofa.jpg",     "Celadon Sofa Living Room"),
    ("static/hero/bedroom_canopy_maximalist.webp",   "Maximalist Canopy Bedroom"),
]


def _mime(p: Path) -> str:
    return {
        ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
        ".webp": "image/webp", ".heic": "image/heic",
    }.get(p.suffix.lower(), "application/octet-stream")


def upload(server: str, path: Path) -> str:
    with path.open("rb") as f:
        r = requests.post(
            f"{server}/api/upload",
            files={"file": (path.name, f, _mime(path))},
            timeout=60,
        )
    r.raise_for_status()
    return r.json()["image_id"]


def compute_depth(server: str, image_id: str) -> None:
    r = requests.post(f"{server}/api/depth",
                      json={"image_id": image_id}, timeout=600)
    r.raise_for_status()


def fetch_depth_viz(server: str, image_id: str) -> Image.Image:
    r = requests.get(f"{server}/api/depth_download/{image_id}",
                     params={"fmt": "color"}, timeout=120)
    r.raise_for_status()
    return Image.open(io.BytesIO(r.content)).convert("RGB")


def _font(size: int) -> ImageFont.ImageFont:
    for p in ("/System/Library/Fonts/Supplemental/Helvetica.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", default="http://localhost:8000")
    ap.add_argument("--output",
                    default="static/paper-figures/figure_hero_depths.png")
    ap.add_argument("--cell", type=int, default=480,
                    help="cell width (each row has two cells side by side)")
    args = ap.parse_args()

    rows = []
    for rel, label in HEROES:
        in_path = Path(rel)
        if not in_path.is_file():
            print(f"  ! skip, not found: {rel}", file=sys.stderr)
            continue
        print(f"[{in_path.name}]", flush=True)

        t0 = time.time()
        image_id = upload(args.server, in_path)
        compute_depth(args.server, image_id)
        depth_im = fetch_depth_viz(args.server, image_id)
        orig_im = Image.open(in_path).convert("RGB")

        # resize both to the same target width, keep aspect from original
        target_w = args.cell
        h = int(target_w * orig_im.size[1] / orig_im.size[0])
        orig_im = orig_im.resize((target_w, h), Image.LANCZOS)
        depth_im = depth_im.resize((target_w, h), Image.LANCZOS)
        rows.append((label, orig_im, depth_im))
        print(f"  done in {time.time()-t0:.1f}s")

    if not rows:
        print("nothing to compose.", file=sys.stderr)
        return 1

    # 2x2 grid: each cell holds (original on top, depth below, label under).
    # crop all images to the median aspect so the grid is tidy.
    aspects = sorted(im.size[0] / im.size[1] for _, im, _ in rows)
    target_aspect = aspects[len(aspects) // 2]
    cell_w = args.cell
    img_h = int(round(cell_w / target_aspect))

    def fit(im: Image.Image) -> Image.Image:
        w, h = im.size
        a = w / h
        if a > target_aspect:
            new_w = int(round(h * target_aspect))
            x0 = (w - new_w) // 2
            im = im.crop((x0, 0, x0 + new_w, h))
        elif a < target_aspect:
            new_h = int(round(w / target_aspect))
            y0 = (h - new_h) // 2
            im = im.crop((0, y0, w, y0 + new_h))
        return im.resize((cell_w, img_h), Image.LANCZOS)

    rows = [(label, fit(orig), fit(depth)) for label, orig, depth in rows]

    pad_outer = 12
    pad_col = 14            # gap between the two columns
    pad_row = 16            # gap between top and bottom rows
    pair_gap = 4            # gap between original and depth inside a cell
    label_h = 26
    title_h = 38

    cell_block_h = img_h + pair_gap + img_h + label_h

    cols = 2
    n_rows = (len(rows) + cols - 1) // cols
    total_w = pad_outer + cols * cell_w + (cols - 1) * pad_col + pad_outer
    total_h = (title_h
               + n_rows * cell_block_h
               + (n_rows - 1) * pad_row
               + pad_outer)

    canvas = Image.new("RGB", (total_w, total_h), "white")
    d = ImageDraw.Draw(canvas)
    f_title = _font(17)
    f_label = _font(13)
    f_row_tag = _font(10)

    d.text((total_w // 2, title_h // 2),
           "Depth Anything V2 on the four hero scenes "
           "(top: input, bottom: depth - magma, brighter = closer)",
           fill="black", anchor="mm", font=f_title)

    for i, (label, orig_im, depth_im) in enumerate(rows):
        r = i // cols
        c = i % cols
        x = pad_outer + c * (cell_w + pad_col)
        y = title_h + r * (cell_block_h + pad_row)
        canvas.paste(orig_im,  (x, y))
        canvas.paste(depth_im, (x, y + img_h + pair_gap))
        # tiny "input" / "depth" tags in the corner of each sub-image
        d.text((x + 4, y + 2),
               "input",  fill=(255, 255, 255), font=f_row_tag, anchor="lt")
        d.text((x + 4, y + img_h + pair_gap + 2),
               "depth",  fill=(255, 255, 255), font=f_row_tag, anchor="lt")
        # cell label
        ly = y + img_h + pair_gap + img_h
        d.text((x + cell_w // 2, ly + label_h // 2),
               label, fill="black", anchor="mm", font=f_label)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, optimize=True)
    print(f"\n  wrote {out}  ({total_w}x{total_h} px, "
          f"{n_rows}x{cols} grid, aspect={target_aspect:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
