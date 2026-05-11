#!/usr/bin/env python3
"""
one photo, every style preset, glued into a single mosaic.

usage (server has to be running, no LIGHTWEIGHT mode):
    python scripts/render_all_styles.py \
        --input  static/hero/living_room_celadon_sofa.jpg \
        --output static/paper-figures/figure_all_styles_mosaic.png \
        --cols 7 --cell 320

reads /api/styles live so it doesn't matter if the preset count drifts.
a preset that fails just becomes a grey tile; the rest of the grid saves.

flags i actually use:
  --base-size 768   ~25s/style on M4, good for previews. 1536 for final.
  --limit 8         sanity check first before all 59 styles.
  --include / --exclude   filter by category.
"""
from __future__ import annotations

import argparse
import base64
import io
import math
import sys
import time
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageFont


# --- server calls ---
def list_styles(server: str) -> list[dict]:
    r = requests.get(f"{server}/api/styles", timeout=30)
    r.raise_for_status()
    # /api/styles can return either { styles: [...] } or a list
    body = r.json()
    if isinstance(body, dict) and "styles" in body:
        return [s for s in body["styles"] if isinstance(s, dict) and s.get("id")]
    if isinstance(body, list):
        return [s for s in body if isinstance(s, dict) and s.get("id")]
    raise RuntimeError(f"unexpected /api/styles response: {type(body).__name__}")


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
            structure_strength: float | None = None,
            controlnet_scale: float | None = None) -> Image.Image:
    # pass per-style recommended_strength through. without it the server
    # falls back to 0.72 default and the mosaic ends up looking just
    # like the original photo — took me a day to figure that out.
    payload = {
        "image_id": image_id,
        "style_id": style_id,
        "mode": "img2img",
        "use_canny": True,
        "base_size": base_size,
    }
    if structure_strength is not None:
        payload["structure_strength"] = float(structure_strength)
    # cn_scale is read from styles.json by stylize.py itself; not a request field.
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


def compose(cells: list[tuple[str, str, Image.Image]],
            cols: int, cell_w: int, out_path: Path,
            input_name: str = "") -> None:
    """cells = list of (style_id, display_name, image)."""
    if not cells:
        raise SystemExit("no cells to compose")
    cell_h = cells[0][2].size[1]
    pad = 8
    label_h = 22
    title_h = 32
    rows = math.ceil(len(cells) / cols)

    total_w = pad + cols * (cell_w + pad)
    total_h = title_h + rows * (cell_h + label_h + pad) + pad
    canvas = Image.new("RGB", (total_w, total_h), "white")
    d = ImageDraw.Draw(canvas)
    f_title = _font(15)
    f_label = _font(11)

    if input_name:
        d.text((total_w // 2, title_h // 2),
               f"All styles · {input_name}",
               fill="black", anchor="mm", font=f_title)

    for i, (sid, name, im) in enumerate(cells):
        r = i // cols; c = i % cols
        x = pad + c * (cell_w + pad)
        y = title_h + r * (cell_h + label_h + pad)
        canvas.paste(im, (x, y))
        d.text((x + cell_w // 2, y + cell_h + label_h // 2),
               name, fill="black", anchor="mm", font=f_label)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, optimize=True)
    print(f"\n  wrote  {out_path}  ({total_w}x{total_h} px, "
          f"{len(cells)} styles in {rows} rows x {cols} cols)")


# --- main ---
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True,
                    help="single photo to render through every style")
    ap.add_argument("--output", default="static/paper-figures/figure_all_styles_mosaic.png")
    ap.add_argument("--server", default="http://localhost:8000")
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--cell", type=int, default=320, help="cell width in px")
    ap.add_argument("--base-size", type=int, default=768,
                    help="diffusion working resolution: 768 fast preview, 1536 final")
    ap.add_argument("--include", default="",
                    help="comma-separated category whitelist")
    ap.add_argument("--exclude", default="",
                    help="comma-separated category blacklist")
    ap.add_argument("--limit", type=int, default=None,
                    help="optional cap on how many styles to render")
    args = ap.parse_args()

    in_path = Path(args.input).expanduser()
    if not in_path.is_file():
        print(f"error: --input {in_path} does not exist", file=sys.stderr)
        return 1

    print(f"server : {args.server}")
    print(f"input  : {in_path.name}")

    print(f"fetching style list ...", flush=True)
    styles = list_styles(args.server)
    if args.include:
        whitelist = {s.strip() for s in args.include.split(",")}
        styles = [s for s in styles if s.get("category") in whitelist]
    if args.exclude:
        blacklist = {s.strip() for s in args.exclude.split(",")}
        styles = [s for s in styles if s.get("category") not in blacklist]
    if args.limit:
        styles = styles[: args.limit]
    if not styles:
        print("error: no styles selected after filtering", file=sys.stderr)
        return 1
    print(f"will render {len(styles)} styles")

    print(f"uploading ...", flush=True)
    image_id = upload(args.server, in_path)

    print(f"original size on disk: "
          f"{Image.open(in_path).size}")
    target_w = args.cell
    cells: list[tuple[str, str, Image.Image]] = []
    for i, s in enumerate(styles, 1):
        sid = s["id"]; name = s.get("name", sid)
        t0 = time.time()
        try:
            strength_req = s.get("recommended_strength")
            cn_req = s.get("controlnet_scale")
            im = stylize(args.server, image_id, sid,
                         base_size=args.base_size,
                         structure_strength=strength_req,
                         controlnet_scale=cn_req)
            h = int(target_w * im.size[1] / im.size[0])
            im = im.resize((target_w, h), Image.LANCZOS)
            # print what we actually asked for so silent server-side
            # overrides show up at a glance
            print(f"  [{i:>2}/{len(styles)}]  {sid:<28s}  "
                  f"str={strength_req!s:>5} cn={cn_req!s:>5}  "
                  f"{time.time()-t0:>6.1f}s")
            cells.append((sid, name, im))
        except Exception as e:    # noqa: BLE001
            print(f"  [{i:>2}/{len(styles)}]  {sid:<28s}  FAILED: {e}",
                  file=sys.stderr)
            h = int(target_w * 2 / 3)
            placeholder = Image.new("RGB", (target_w, h), (220, 220, 220))
            cells.append((sid, f"{name} (failed)", placeholder))

    compose(cells, cols=args.cols, cell_w=target_w,
            out_path=Path(args.output), input_name=in_path.stem)
    return 0


if __name__ == "__main__":
    sys.exit(main())
