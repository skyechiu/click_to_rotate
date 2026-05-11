#!/usr/bin/env python3
"""
same as render_all_styles.py but the mosaic is grouped by category.
each category becomes its own horizontal band with a header above it,
so the paper can talk about interior/cinematic/illustration/etc one
group at a time instead of one big undifferentiated grid.

usage (server must be running, no LIGHTWEIGHT mode):
    python scripts/render_all_styles_by_category.py \
        --input  static/hero/living_room_celadon_sofa.jpg \
        --output static/paper-figures/figure_all_styles_by_cat_celadon.png \
        --cell 320

category order is: interior, photography, archviz, cinematic, illustration, mood
(roughly photoreal -> stylised top to bottom). pass --order to override.

failed cells stay grey, the rest of the grid still saves.
"""
from __future__ import annotations

import argparse
import base64
import io
import sys
import time
from collections import OrderedDict
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageFont


DEFAULT_ORDER = [
    "interior", "photography", "archviz",
    "cinematic", "illustration", "mood",
]


# --- server calls ---
def list_styles(server: str) -> list[dict]:
    r = requests.get(f"{server}/api/styles", timeout=30)
    r.raise_for_status()
    body = r.json()
    if isinstance(body, dict) and "styles" in body:
        body = body["styles"]
    return [s for s in body
            if isinstance(s, dict) and s.get("id") and s.get("category")]


def upload(server: str, path: Path) -> str:
    with path.open("rb") as f:
        r = requests.post(
            f"{server}/api/upload",
            files={"file": (path.name, f, _mime(path))},
            timeout=60,
        )
    r.raise_for_status()
    return r.json()["image_id"]


def stylize(server: str, image_id: str, style_id: str,
            base_size: int = 768,
            structure_strength: float | None = None) -> Image.Image:
    payload = {
        "image_id": image_id,
        "style_id": style_id,
        "mode": "img2img",
        "use_canny": True,
        "base_size": base_size,
    }
    if structure_strength is not None:
        payload["structure_strength"] = float(structure_strength)
    r = requests.post(f"{server}/api/stylize", json=payload, timeout=600)
    r.raise_for_status()
    raw = base64.b64decode(r.json()["stylized_b64"])
    return Image.open(io.BytesIO(raw)).convert("RGB")


def _mime(p: Path) -> str:
    return {
        ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
        ".webp": "image/webp", ".heic": "image/heic",
    }.get(p.suffix.lower(), "application/octet-stream")


# --- mosaic compose ---
def _font(size: int) -> ImageFont.ImageFont:
    for p in (
        "/System/Library/Fonts/Supplemental/Helvetica.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def compose_by_category(bands, cols, cell_w, out_path, title=""):
    """bands = list of (category_name, [(sid, name, image), ...])."""
    if not bands:
        raise SystemExit("nothing to compose")
    cell_h = bands[0][1][0][2].size[1]
    pad = 8
    label_h = 22
    title_h = 38
    cat_band_h = 30

    # how many rows per band, accounting for cols
    rows_per_band = [(-(-len(cells) // cols)) for _, cells in bands]

    total_w = pad + cols * (cell_w + pad)
    total_h = title_h + pad
    for n in rows_per_band:
        total_h += cat_band_h + n * (cell_h + label_h + pad) + pad

    canvas = Image.new("RGB", (total_w, total_h), "white")
    d = ImageDraw.Draw(canvas)
    f_title = _font(16)
    f_cat = _font(14)
    f_label = _font(11)

    if title:
        d.text((total_w // 2, title_h // 2),
               title, fill="black", anchor="mm", font=f_title)

    y = title_h + pad
    for (cat, cells), n_rows in zip(bands, rows_per_band):
        # category header (left-aligned, with underline)
        d.text((pad + 4, y + cat_band_h // 2),
               f"{cat.upper()}  ({len(cells)})",
               fill=(60, 60, 60), anchor="lm", font=f_cat)
        d.line([(pad, y + cat_band_h - 2),
                (total_w - pad, y + cat_band_h - 2)],
               fill=(180, 180, 180), width=1)
        y += cat_band_h

        # cells inside the band
        for i, (sid, name, im) in enumerate(cells):
            r = i // cols
            c = i % cols
            x = pad + c * (cell_w + pad)
            cy = y + r * (cell_h + label_h + pad)
            canvas.paste(im, (x, cy))
            d.text((x + cell_w // 2, cy + cell_h + label_h // 2),
                   name, fill="black", anchor="mm", font=f_label)
        y += n_rows * (cell_h + label_h + pad) + pad

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, optimize=True)
    print(f"\n  wrote  {out_path}  ({total_w}x{total_h} px, "
          f"{sum(len(c) for _,c in bands)} cells across {len(bands)} categories)")


# --- main ---
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--server", default="http://localhost:8000")
    ap.add_argument("--cell", type=int, default=320)
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--base-size", type=int, default=768)
    ap.add_argument("--order", default=",".join(DEFAULT_ORDER),
                    help="comma-sep category order, top to bottom")
    ap.add_argument("--limit-per-cat", type=int, default=None,
                    help="optional cap on styles per category (sanity check)")
    ap.add_argument("--no-original", action="store_true",
                    help="skip the ORIGINAL band at the top")
    args = ap.parse_args()

    in_path = Path(args.input).expanduser()
    if not in_path.is_file():
        print(f"error: --input {in_path} not found", file=sys.stderr)
        return 1

    print(f"server : {args.server}")
    print(f"input  : {in_path.name}")
    print("fetching style list...", flush=True)
    styles = list_styles(args.server)
    print(f"got {len(styles)} styles")

    # group by category
    order = [c.strip() for c in args.order.split(",") if c.strip()]
    groups = OrderedDict((c, []) for c in order)
    extras = OrderedDict()  # categories not in --order go to the bottom
    for s in styles:
        c = s["category"]
        if c in groups:
            groups[c].append(s)
        else:
            extras.setdefault(c, []).append(s)
    for c, lst in extras.items():
        groups[c] = lst

    print("upload...", flush=True)
    image_id = upload(args.server, in_path)

    target_w = args.cell
    bands = []
    total_done = 0
    total = sum(len(v) for v in groups.values())

    # ORIGINAL band at the top so the paper has a source reference cell
    if not args.no_original:
        src = Image.open(in_path).convert("RGB")
        h = int(target_w * src.size[1] / src.size[0])
        src = src.resize((target_w, h), Image.LANCZOS)
        bands.append(("original", [("__original__", in_path.stem, src)]))

    for cat, lst in groups.items():
        if not lst:
            continue
        if args.limit_per_cat:
            lst = lst[: args.limit_per_cat]
        print(f"\n[{cat}]  {len(lst)} styles")
        cells = []
        for s in lst:
            sid = s["id"]; name = s.get("name", sid)
            t0 = time.time()
            try:
                im = stylize(args.server, image_id, sid,
                             base_size=args.base_size,
                             structure_strength=s.get("recommended_strength"))
                h = int(target_w * im.size[1] / im.size[0])
                im = im.resize((target_w, h), Image.LANCZOS)
                cells.append((sid, name, im))
                total_done += 1
                print(f"  [{total_done:>2}/{total}]  {sid:<28s}  "
                      f"{time.time()-t0:>5.1f}s")
            except Exception as e:    # noqa: BLE001
                print(f"  ! {sid:<28s}  FAILED: {e}", file=sys.stderr)
                h = int(target_w * 2 / 3)
                placeholder = Image.new("RGB", (target_w, h), (220, 220, 220))
                cells.append((sid, f"{name} (failed)", placeholder))
        bands.append((cat, cells))

    compose_by_category(
        bands, cols=args.cols, cell_w=target_w,
        out_path=Path(args.output),
        title=f"All styles by category - {in_path.stem}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
