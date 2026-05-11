#!/usr/bin/env bash
# packs everything into ~/Desktop/SkyeChiu_MSc_GenAI_Submission_2026/.
# skips cache/, __pycache__/, build artefacts, raw datasets. keeps source,
# presets, paper pdf, figures, prototype notebooks. about 500MB out.
# run: bash ~/Desktop/click_to_rotate/scripts/build_submission.sh

set -e

SUB=~/Desktop/SkyeChiu_MSc_GenAI_Submission_2026
SRC_CR=~/Desktop/click_to_rotate
SRC_TW=~/Desktop/testwork

echo "Building submission at: $SUB"
rm -rf "$SUB"
mkdir -p "$SUB"

# 00 paper
mkdir -p "$SUB/00_FINAL_paper"
cp "$SRC_CR/critical_reflective_paper_draft.pdf"  "$SUB/00_FINAL_paper/FINAL_paper.pdf"
cp "$SRC_CR/critical_reflective_paper_draft.md"   "$SUB/00_FINAL_paper/FINAL_paper_source.md"
cp -R "$SRC_CR/static/paper-figures"               "$SUB/00_FINAL_paper/figures"
echo "  done: 00_FINAL_paper"

# ────────────────────────────────────────────────────────────────────
# 01 deployed system source
mkdir -p "$SUB/01_FINAL_deployed_system"
rsync -a \
    --exclude 'cache/' \
    --exclude '__pycache__/' \
    --exclude '.git/' \
    --exclude 'dist/' \
    --exclude 'experiments/' \
    --exclude '*.log' \
    --exclude '*.aux' \
    --exclude '*.out' \
    --exclude '*.tex' \
    --exclude 'critical_reflective_paper_draft.*' \
    --exclude '*.tmp' \
    --exclude '*.pptx' \
    "$SRC_CR/" "$SUB/01_FINAL_deployed_system/"
echo "  done: 01_FINAL_deployed_system"

# 02 rendered outputs
mkdir -p "$SUB/02_FINAL_outputs"
cp "$SRC_CR/static/paper-figures/figure_all_styles_mosaic.png"      "$SUB/02_FINAL_outputs/FINAL_all_53_styles_mosaic.png"     2>/dev/null || true
cp "$SRC_CR/static/paper-figures/figure_indoor_sofa_success.png"    "$SUB/02_FINAL_outputs/FINAL_indoor_sofa_success.png"
cp "$SRC_CR/static/paper-figures/figure_indoor_kitchen_failure.png" "$SUB/02_FINAL_outputs/dialectical_kitchen_failure.png"
cp "$SRC_CR/static/paper-figures/figure_vkitti2_mosaic.png"         "$SUB/02_FINAL_outputs/FINAL_vkitti2_6x6_mosaic.png"
cp "$SRC_CR/static/paper-figures/figure_vkitti2_v1_shadow_failure.png" "$SUB/02_FINAL_outputs/vkitti2_v1_shadow_failure.png"
cp "$SRC_CR/static/paper-figures/figure_cityscapes_depth_overview.png" "$SUB/02_FINAL_outputs/cityscapes_depth_overview.png"
cp "$SRC_CR/static/paper-figures/figure_nyu2_indoor_mosaic.png"     "$SUB/02_FINAL_outputs/nyu2_prototype_mosaic.png"
cp "$SRC_CR/static/paper-figures/figure_nyu2_label_noise.png"       "$SUB/02_FINAL_outputs/nyu2_label_noise.png"
cp "$SRC_CR/static/paper-figures/figure_nyu2_normal_map_failure.png" "$SUB/02_FINAL_outputs/nyu2_normal_map_failure.png"
cp "$SRC_CR/static/paper-figures/figure_depthsr_final_chart.png"    "$SUB/02_FINAL_outputs/depthsr_training_chart.png"
echo "  done: 02_FINAL_outputs"

# 03 abandoned prototypes + outdoor strands
mkdir -p "$SUB/03_trial_and_error_prototypes"

# (a) NYU v2 ControlNet synthesis (source notebooks + key outputs only)
mkdir -p "$SUB/03_trial_and_error_prototypes/01_nyu_v2_controlnet_synthesis"
rsync -a --include '*.ipynb' --include '*.py' --include '*.md' \
    --include '*.png' --include '*.json' --include '*/' --exclude '*' \
    "$SRC_TW/nyu/" \
    "$SUB/03_trial_and_error_prototypes/01_nyu_v2_controlnet_synthesis/"

# (b) Multi-Person 3D Reconstruction Framework
mkdir -p "$SUB/03_trial_and_error_prototypes/02_multi_person_3d_recon"
rsync -a --exclude '__pycache__/' \
    --exclude '*.pth' --exclude '*.pt' \
    "$SRC_TW/Multi-Person_3D_Recon_Framework/" \
    "$SUB/03_trial_and_error_prototypes/02_multi_person_3d_recon/"

# (c) depth-sr (with trained checkpoints kept, they are small)
mkdir -p "$SUB/03_trial_and_error_prototypes/03_depth_super_resolution"
rsync -a --exclude '__pycache__/' --exclude 'data/middlebury' --exclude 'data/bfm' \
    --exclude 'nyu_data/' \
    "$SRC_TW/depth-sr/" \
    "$SUB/03_trial_and_error_prototypes/03_depth_super_resolution/"

# (d) Spatial-Aware Latent Diffusion (source + ablation JSON)
mkdir -p "$SUB/03_trial_and_error_prototypes/04_spatial_aware_latent_diffusion"
rsync -a --exclude '__pycache__/' --exclude 'nyu_data/' \
    --exclude 'outputs/point_clouds' --exclude 'outputs/finetune' \
    "$SRC_TW/spatial_synthesis/" \
    "$SUB/03_trial_and_error_prototypes/04_spatial_aware_latent_diffusion/"

# (e) Cityscapes pipeline (notebooks + first-frame output samples only)
mkdir -p "$SUB/03_trial_and_error_prototypes/05_outdoor_cityscapes_pipeline"
rsync -a --include '*.ipynb' --include '*.py' --include '*.md' \
    --include '01_depth/*overview*' --include '04_compare/*' \
    --include '*/' --exclude '*' \
    "$SRC_TW/cityscapes_pipeline/" \
    "$SUB/03_trial_and_error_prototypes/05_outdoor_cityscapes_pipeline/"

# (f) V-KITTI 2 ControlNet training (notebooks + multistyle + mosaics)
mkdir -p "$SUB/03_trial_and_error_prototypes/06_outdoor_vkitti2_controlnet"
rsync -a --include '*.ipynb' --include '*.py' --include '*.md' \
    --include 'multistyle/*' --include '*mosaic*' \
    --include '*/' --exclude '*' \
    "$SRC_TW/V-KITTI 2/" \
    "$SUB/03_trial_and_error_prototypes/06_outdoor_vkitti2_controlnet/"

echo "  done: 03_trial_and_error_prototypes"

# 04 standalone eval/render scripts
mkdir -p "$SUB/04_supporting_materials"
cp "$SRC_CR/scripts/eval_vkitti_controlnet.py"  "$SUB/04_supporting_materials/"
cp "$SRC_CR/scripts/eval_lift_backbones.py"      "$SUB/04_supporting_materials/"
cp "$SRC_CR/scripts/render_mosaic.py"            "$SUB/04_supporting_materials/"
cp "$SRC_CR/scripts/render_all_styles.py"        "$SUB/04_supporting_materials/"
echo "  done: 04_supporting_materials"

# top-level README
cat > "$SUB/README.md" <<'EOF'
# MSc Generative AI for Media: Final Submission

**Author:** Skye Chiu
**Institution:** NCCA, Bournemouth University
**Module:** Critical Reflective Paper
**Date:** May 2026

This bundle is the final submission. Folders are numbered in the order the
assessor is expected to read them.

## What to read first

1. Open **`00_FINAL_paper/FINAL_paper.pdf`**. This is the marked
   document. Everything in the rest of the bundle is supporting evidence
   referenced by the paper.
2. Open **`01_FINAL_deployed_system/README.md`**. It tells you how to
   start the live website on a Mac and what to click. Five minutes of
   setup, no specialist hardware.
3. Skim **`02_FINAL_outputs/`** for the rendered images that the paper's
   figures came from. `FINAL_all_53_styles_mosaic.png` is the headline
   output of the deployed multi-style library.
4. **`03_trial_and_error_prototypes/`** has the four abandoned prototypes
   and the outdoor strand. Each sub-folder is one prototype with its
   own notebooks, output figures, and (where it exists) `README.md`.

## Folder map

```
00_FINAL_paper/                          marked deliverable
├── FINAL_paper.pdf                      the document the assessor marks
├── FINAL_paper_source.md                pandoc source
└── figures/                             all paper figures, indexed

01_FINAL_deployed_system/                live website source code
├── README.md                            how to run on a Mac
├── server.py                            FastAPI orchestrator
├── pipeline/                            backbone wrappers
├── static/                              SPA frontend + assets
├── presets/styles.json                  the 53 style preset library
└── scripts/                             reproducibility scripts

02_FINAL_outputs/                        rendered figures from the system
├── FINAL_all_53_styles_mosaic.png       deployed system × one input
├── FINAL_indoor_sofa_success.png        successful multi-style example
├── FINAL_vkitti2_6x6_mosaic.png         trained outdoor ControlNet
├── dialectical_kitchen_failure.png      paired failure example
├── nyu2_*.png                           abandoned prototype outputs
└── depthsr_*.png                        depth-sr training results

03_trial_and_error_prototypes/           the abandoned prototypes
├── 01_nyu_v2_controlnet_synthesis/      eight-notebook chain on NYU v2
├── 02_multi_person_3d_recon/            multi-person occlusion framework
├── 03_depth_super_resolution/           RGB-guided depth SR on Middlebury
├── 04_spatial_aware_latent_diffusion/   ablation table with negative gains
├── 05_outdoor_cityscapes_pipeline/      stereo depth on Cityscapes
└── 06_outdoor_vkitti2_controlnet/       v1 to v6 training notebooks

04_supporting_materials/                 standalone evaluation scripts
├── eval_vkitti_controlnet.py            CLIP-score + FID over 6 checkpoints
├── eval_lift_backbones.py               TripoSR vs InstantMesh vs SF3D
├── render_mosaic.py                     scene × style mosaic
└── render_all_styles.py                 one input × every style
```

## Reproducibility

The deployed system at `01_FINAL_deployed_system/` runs end-to-end on a
consumer Apple Silicon laptop with 16 GiB unified memory. Model weights
are downloaded on first launch via HuggingFace (about 8 GB, one-off).
The optional remote InstantMesh backbone requires an SSH tunnel to a
CUDA workstation; the deployed system falls back to local TripoSR with
a visible amber banner when the tunnel is unavailable.

All paper figures are reproducible from the scripts in
`04_supporting_materials/`. See each script's `--help` for usage.

## AI tool use disclosure (NCCA requirement)

Generative AI assistance was used for code review and for drafting of
this paper. All final decisions, integration design, model training,
and claims are the author's own.

## Contact

hifour666@gmail.com
EOF
echo "  done: top-level README"

# per-folder READMEs
cat > "$SUB/01_FINAL_deployed_system/README.md" <<'EOF'
# Deployed System — How to Run

This folder contains the source code of the deployed click_to_rotate
single-image multi-style scene editor with per-object 3D lift.
Open it locally on a Mac in three steps.

## Prerequisites

- macOS with Apple Silicon (M1 / M2 / M3 / M4)
- Python 3.11 or newer
- 16 GiB unified memory (8 GiB works in `LIGHTWEIGHT=1` mode, with
  stylise disabled)
- About 8 GB free disk for first-run model downloads
- A modern browser (Safari, Chrome, Firefox)

## Step 1 — install dependencies

Open a Terminal in this folder and run:

```bash
pip install -r requirements.txt
```

This installs FastAPI, PyTorch with MPS support, diffusers,
transformers, Compel, scikit-image, trimesh, rembg, pillow_heif,
and a handful of small utilities. The full list is in
`requirements.txt`.

## Step 2 — start the server

```bash
python server.py
```

The first launch downloads roughly 8 GB of model weights from
HuggingFace into `cache/` and prints a "Models loaded" line in the
Terminal. After that, the server listens on `http://localhost:8000`.

Optional: to skip the heavy models and only test the UI, prefix with
`LIGHTWEIGHT=1`:

```bash
LIGHTWEIGHT=1 python server.py
```

In LIGHTWEIGHT mode the stylise step returns HTTP 503; everything
else (upload, depth, segmentation, viewer) still works.

## Step 3 — open the browser

Visit `http://localhost:8000` in any modern browser. The wizard is
self-explanatory; the four landing-page example tiles are clickable
and run the full pipeline without needing a user upload.

Suggested first session for the assessor (about 5 minutes):

1. Click the "Celadon Sofa" example tile on the landing page.
2. On the depth + caption screen, verify the depth map and caption
   look plausible. Click Next.
3. On the style picker, select Studio Ghibli, Van Gogh, and
   Watercolor. Click Generate.
4. Wait about 30 seconds for the three previews. Pick the one you
   like; the system re-renders it at 1536 px.
5. On the segmentation screen, the auto-detect gallery shows 12
   labelled object tiles. Click the sofa tile to install its mask.
6. Click Lift. The system routes to InstantMesh if the SSH tunnel
   to a CUDA workstation is open; otherwise it falls back to local
   TripoSR with a visible amber banner explaining the substitution.
7. Drag inside the viewer to rotate the lifted sofa.

## Optional remote backbone

InstantMesh requires CUDA; we deploy it on a school RTX 4080
workstation reached over an SSH tunnel. To enable, set
`INSTANTMESH_REMOTE_URL=http://localhost:8001` and open the tunnel:

```bash
ssh -L 8001:localhost:8001 user@school.workstation
# in the remote shell:
python remote/instantmesh_server.py
```

Without the tunnel, the deployed system silently falls back to
local TripoSR and shows an amber banner. This is by design (the
silent-failure pattern documented in §9.1 of the paper).

## Reproducing the paper figures

```bash
python scripts/render_mosaic.py --help       # scene × style mosaic
python scripts/render_all_styles.py --help   # one input × every style
```

See the paper §7 (Quantitative Evaluation) for the full set.
EOF

cat > "$SUB/03_trial_and_error_prototypes/README.md" <<'EOF'
# Trial-and-Error Prototypes

Six prototypes were built before the deployed click_to_rotate system
converged. Each is preserved with its own notebooks and output figures.

| Folder | Status | Why it was abandoned |
|---|---|---|
| 01_nyu_v2_controlnet_synthesis | abandoned | Notebook hosted, no user surface; multi-style buried; dataset label noise |
| 02_multi_person_3d_recon | abandoned | Narrow vertical; TripoSR on segmented person crop already works |
| 03_depth_super_resolution | abandoned | Horizontal capability; Depth Anything V2 already covers it |
| 04_spatial_aware_latent_diffusion | abandoned | Ablation showed NC2 −83 % and NC3 −51 % |
| 05_outdoor_cityscapes_pipeline | research strand | Kept as separate system, not integrated |
| 06_outdoor_vkitti2_controlnet | research strand | v2 checkpoint deployed for outdoor; v1, v3, v4, v6 archived |

Each abandonment is analysed in §8 of the paper.
EOF

echo "  done: per-folder READMEs"
echo ""
echo "Submission built: $SUB"
echo "Size:"
du -sh "$SUB"
echo ""
echo "Verify with: ls -R $SUB | head -60"
