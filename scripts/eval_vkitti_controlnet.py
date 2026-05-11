#!/usr/bin/env python3
"""
score the 6 v-kitti2 controlnet checkpoints with numbers instead of A/B.

two metrics per (checkpoint, style):
  CLIP-score: how close the output is to the style text prompt
              in CLIP embedding space. higher = looks more like the style.
  FID       : how close the output distribution is to a reference bank
              of real images in that style. lower = closer to target.

  pip install --break-system-packages torch open_clip_torch pytorch-fid

style_reference_bank/ needs a sub-dir per style with ~20 real images
(only FID needs this; CLIP-score doesn't). produces a per-frame CSV
and a FID summary CSV.

run:
    python scripts/eval_vkitti_controlnet.py \
        --checkpoints ~/Desktop/testwork/V-KITTI\ 2/checkpoints \
        --eval-frames ~/Desktop/testwork/V-KITTI\ 2/vkitti_2.0.3_rgb/Scene01/clone \
        --style-refs  ~/Desktop/testwork/V-KITTI\ 2/style_reference_bank \
        --num-frames 20
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

try:
    import torch
    from PIL import Image
    import open_clip
except ImportError as e:
    print(f"error: missing dependency ({e}). "
          f"Install with: pip install torch open_clip_torch pytorch-fid",
          file=sys.stderr)
    sys.exit(1)


# --- CLIP score ---
STYLE_PROMPTS = {
    "studio_ghibli":      "a Studio Ghibli animation cel, hand-painted backgrounds",
    "pixar_3d":           "a Pixar 3D animated film still, cinematic lighting",
    "shinkai_anime":      "a Makoto Shinkai anime frame, vivid skies, soft cel shading",
    "van_gogh_impasto":   "a Van Gogh oil painting with visible impasto brushstrokes",
    "watercolour":        "a watercolour painting on Arches cold-press paper",
}


def build_clip(device: str = "cpu"):
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k")
    model.to(device).eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    return model, preprocess, tokenizer


@torch.no_grad()
def clip_score(model, preprocess, tokenizer, image: Image.Image,
               text: str, device: str = "cpu") -> float:
    img = preprocess(image).unsqueeze(0).to(device)
    tok = tokenizer([text]).to(device)
    image_features = model.encode_image(img)
    text_features = model.encode_text(tok)
    image_features /= image_features.norm(dim=-1, keepdim=True)
    text_features /= text_features.norm(dim=-1, keepdim=True)
    return float((image_features @ text_features.T).item())


# --- FID ---
def compute_fid(reference_dir: Path, generated_dir: Path,
                device: str = "cpu") -> float:
    """thin wrapper around pytorch-fid so I can call it inline."""
    try:
        from pytorch_fid.fid_score import calculate_fid_given_paths
    except ImportError:
        return float("nan")
    fid = calculate_fid_given_paths(
        [str(reference_dir), str(generated_dir)],
        batch_size=8, device=device, dims=2048, num_workers=0)
    return float(fid)


# --- inference (needs diffusers + the trained controlnet) ---
def render_checkpoint(ckpt_dir: Path, eval_frames: list[Path],
                      style_id: str, out_dir: Path,
                      device: str = "cpu") -> list[Path]:
    """run one checkpoint on a batch of frames for one style. returns
    the list of png paths it wrote. the exact diffusers wiring is in
    testwork/V-KITTI 2/vkitti2_controlnet_v2.ipynb; this is the same
    thing without the notebook scaffolding."""
    from diffusers import StableDiffusionControlNetPipeline, ControlNetModel
    cnet = ControlNetModel.from_pretrained(str(ckpt_dir))
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5", controlnet=cnet,
        safety_checker=None).to(device)
    prompt = STYLE_PROMPTS[style_id]
    out_dir.mkdir(parents=True, exist_ok=True)
    generated = []
    for f in eval_frames:
        cond = Image.open(f.with_suffix(".depth.png"))   # log-depth condition
        result = pipe(prompt, image=cond, num_inference_steps=20).images[0]
        out = out_dir / f"{f.stem}_{style_id}.png"
        result.save(out)
        generated.append(out)
    return generated


# --- main ---
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoints",
        default="~/Desktop/testwork/V-KITTI 2/checkpoints",
        help="directory containing v1, v2, ..., v6 sub-directories")
    ap.add_argument("--eval-frames",
        default="~/Desktop/testwork/V-KITTI 2/vkitti_2.0.3_rgb/Scene01/clone",
        help="directory of V-KITTI 2 RGB frames used as eval set")
    ap.add_argument("--style-refs",
        default="~/Desktop/testwork/V-KITTI 2/style_reference_bank",
        help="directory containing one sub-dir per style of reference images")
    ap.add_argument("--output", default="eval/vkitti_controlnet_metrics.csv")
    ap.add_argument("--num-frames", type=int, default=20)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    ckpt_root = Path(args.checkpoints).expanduser()
    frame_root = Path(args.eval_frames).expanduser()
    refs_root = Path(args.style_refs).expanduser()
    out_csv = Path(args.output).expanduser()
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    if not ckpt_root.is_dir():
        print(f"error: checkpoints dir not found: {ckpt_root}", file=sys.stderr)
        return 1

    checkpoints = sorted(
        [d for d in ckpt_root.iterdir() if d.is_dir() and d.name.startswith("v")])
    if not checkpoints:
        print(f"error: no v* sub-directories in {ckpt_root}", file=sys.stderr)
        return 1

    frames = sorted(frame_root.glob("*.jpg"))[: args.num_frames]
    if not frames:
        frames = sorted(frame_root.glob("*.png"))[: args.num_frames]
    if not frames:
        print(f"error: no frames in {frame_root}", file=sys.stderr)
        return 1

    print(f"checkpoints : {[c.name for c in checkpoints]}")
    print(f"frames      : {len(frames)} from {frame_root}")
    print(f"styles      : {list(STYLE_PROMPTS)}")
    print(f"device      : {args.device}\n")

    model, preprocess, tokenizer = build_clip(args.device)

    rows = []
    fid_rows = []
    for ckpt in checkpoints:
        out_ckpt_dir = out_csv.parent / "renders" / ckpt.name
        for style_id, prompt in STYLE_PROMPTS.items():
            gen_dir = out_ckpt_dir / style_id
            print(f"  render  {ckpt.name}/{style_id} ...", flush=True)
            generated = render_checkpoint(
                ckpt, frames, style_id, gen_dir, args.device)

            # clip-score per frame
            for img_path in generated:
                im = Image.open(img_path).convert("RGB")
                cs = clip_score(model, preprocess, tokenizer, im, prompt,
                                args.device)
                rows.append({"checkpoint": ckpt.name, "style": style_id,
                             "frame": img_path.stem, "clip_score": cs})

            # FID aggregated over the style
            ref_dir = refs_root / style_id
            if ref_dir.is_dir():
                fid = compute_fid(ref_dir, gen_dir, args.device)
            else:
                fid = float("nan")
            fid_rows.append({"checkpoint": ckpt.name, "style": style_id,
                             "fid": fid})

    # save CSVs
    with out_csv.open("w") as f:
        w = csv.DictWriter(f, fieldnames=["checkpoint","style","frame","clip_score"])
        w.writeheader(); w.writerows(rows)
    fid_csv = out_csv.with_name(out_csv.stem + "_fid.csv")
    with fid_csv.open("w") as f:
        w = csv.DictWriter(f, fieldnames=["checkpoint","style","fid"])
        w.writeheader(); w.writerows(fid_rows)

    print(f"\n  wrote {out_csv}  ({len(rows)} per-frame rows)")
    print(f"  wrote {fid_csv}  ({len(fid_rows)} FID summary rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
