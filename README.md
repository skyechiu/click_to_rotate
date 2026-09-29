# AI Scene Manipulation Pipeline

**Portfolio:** https://skyechiu.com

**🚀 Live demo:** [huggingface.co/spaces/skye6/room_remix-demo](https://huggingface.co/spaces/skye6/room_remix-demo)

> Cloud demo runs the **depth + stylize** path only. Click-to-segment, erase, and per-object 3D lift were left out of the deployment — they're slow or unstable on the free-tier CPU. Run the full pipeline locally via the Quick start below.

**Single-image multi-style scene editor with per-object 3D lift.**
Upload a photograph, get 53 stylised re-renderings, click any object,
rotate it as a 3D mesh in the browser.

[![Mac](https://img.shields.io/badge/macOS-Apple%20Silicon-black?logo=apple)](https://www.apple.com/macos/)
[![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python)](https://www.python.org/)
[![Stable Diffusion](https://img.shields.io/badge/Stable%20Diffusion-1.5-purple)](https://huggingface.co/runwayml/stable-diffusion-v1-5)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## What it does

Built as an MSc Generative AI for Media project (NCCA Bournemouth, 2026).
Wires thirteen open-source models from five research groups into a
five-minute browser workflow that runs on a consumer Apple Silicon
laptop, with one optional CUDA workstation for the heaviest backbone.

| Step | Model | Where it runs |
|---|---|---|
| Depth | Depth Anything V2 (Large) | Mac MPS |
| Caption | BLIP-Large + Claude Sonnet 4.5 vision (opt.) | Mac MPS + Anthropic API |
| Stylise (53 presets) | Realistic Vision V5.1 + ControlNet (Depth + Canny) | Mac MPS |
| Click → mask | SAM 2 (Hiera-Large) | Mac MPS |
| Auto-detect gallery | SAM 2 AutoMaskGenerator + CLIP | Mac MPS |
| 3D lift (fast) | TripoSR | Mac MPS |
| 3D lift (quality) | InstantMesh | Remote RTX 4080 (SSH tunnel) |
| Erase / replace | LaMa + SD inpaint | Mac MPS |

53 style presets across 6 categories: interior, photography, archviz,
cinematic, illustration, mood.

---

## Quick start (3 steps, ~5 minutes on a Mac)

```bash
git clone https://github.com/skyechiu/room_remix.git
cd room_remix
pip install -r requirements.txt
python server.py
```

Open **[http://localhost:8000](http://localhost:8000)** in any browser
once the terminal prints `Application startup complete`.

The landing page has four clickable hero photos (forest-green kitchen,
warm-minimalism living room, celadon-sofa living room, maximalist
canopy bedroom). Clicking any one runs the full pipeline without you
needing to upload anything.

### Cross-platform

The system auto-detects compute device (`pipeline/common.py:auto_device`):

1. **CUDA** (NVIDIA GPU on Windows / Linux)
2. **MPS** (Apple Silicon Mac)
3. **CPU** (fallback, slow but works)

### Lightweight mode (no model downloads, UI-only)

```bash
LIGHTWEIGHT=1 python server.py        # macOS / Linux
$env:LIGHTWEIGHT="1"; python server.py  # Windows PowerShell
```

Useful for kicking the tyres on the UI without the ~8 GB first-launch
model download. Stylise returns HTTP 503; everything else works.

---

## Architecture

```
                                     CONSUMER MAC                       SCHOOL WORKSTATION
                                  ┌────────────────────────────┐        ┌──────────────────┐
                                  │  FastAPI orchestrator      │        │  InstantMesh     │
   Browser  ──── HTTP ────────►   │  ──┬── depth_adapter       │        │  (CUDA 16 GiB)   │
   (anywhere)                     │    ├── caption             │        │                  │
                                  │    ├── stylize             │        └────────▲─────────┘
                                  │    │   (SD-1.5 + 2× ControlNet)              │
                                  │    ├── click_segment       │     SSH tunnel  │
                                  │    │   (SAM 2 + CLIP)      │ ────────────────┘
                                  │    ├── classify            │     (optional)
                                  │    └── triposr_lift  ─── local fallback
                                  └────────────────────────────┘
```

Heterogeneous deployment: orchestration on Mac, lift backbone behind one
HTTP contract that hot-swaps between local TripoSR and remote InstantMesh.
When the SSH tunnel drops, the lift route silently falls back to TripoSR
and surfaces the substitution with a visible amber banner (no silent
failure).

---

## Reproducibility scripts

```bash
python scripts/render_mosaic.py --help              # scene × style mosaic
python scripts/render_all_styles.py --help          # one input × every style
python scripts/render_all_styles_by_category.py     # category-grouped mosaic
python scripts/render_hero_depths.py                # 2×2 hero + depth figure
python scripts/eval_lift_backbones.py --help        # TripoSR vs InstantMesh vs SF3D vs TRELLIS
python scripts/eval_vkitti_controlnet.py --help     # CLIP-score + FID over 6 checkpoints
```

---

## Critical reflective paper

Available on request (the MSc submission paper, 38 pages). Email
**skyechiu@outlook.com** if you'd like a copy.

Headline findings the paper documents:

- 53-style preset library calibration: per-style strength + ControlNet
  conditioning scale, four-version caption sanitiser iteration history,
  multi-anchor prompt construction as the fix for LAION pollution
- Quantitative ControlNet checkpoint selection on V-KITTI 2 (six
  checkpoints, CLIP-score + FID)
- Head-to-head 3D lift comparison: TripoSR vs InstantMesh vs SF3D vs
  TRELLIS (wall-clock, peak VRAM, vertex count, OOM rate, Chamfer)
- Four abandoned indoor prototypes preserved with their outputs as
  primary evidence rather than as background, including one with
  measured negative ablation results (NC2 −83%, NC3 −51%)
- Seven-theme critical reflection on the silent-failure pattern,
  calibration-versus-prompt-engineering, memory budgets meeting
  deployment hardware, and the LAION-pollution attractor

---

## Tech stack

`FastAPI` · `PyTorch` · `diffusers` · `transformers` · `Compel`
(long-prompt encoder) · `SAM 2` · `Depth Anything V2` · `TripoSR` ·
`InstantMesh` · `LaMa` (Fourier-conv inpainting) · `rembg` (U²-Net) ·
`scikit-image` (marching cubes) · `trimesh` · `pillow_heif` (HEIC)

---

## License

MIT — see [LICENSE](LICENSE).

## Citation

If this project helped your work, please cite the MSc paper (available
on request, contact above).
