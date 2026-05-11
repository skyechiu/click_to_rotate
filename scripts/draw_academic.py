"""
Redraw all schematic diagrams in academic/research-paper style.
Conventions:
  - Times-like serif labels via mathtext fallback
  - Black ink, single mid-grey for fills, ONE accent (warm grey)
  - 1.0 pt strokes everywhere (thin)
  - Sharp rectangles (no rounded corners)
  - Compact: more information density, smaller text
  - Explicit data-flow arrows annotated with the message they carry
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mp
from matplotlib.patches import FancyArrowPatch
from pathlib import Path

# academic palette
INK     = "#101010"
SUB     = "#404040"
LIGHT   = "#888888"
FILL    = "#F2F1ED"   # very pale stone
ACCENT  = "#5A2A1F"   # dark brick — single accent

LW = 0.8
FW = 1.0
plt.rcParams["font.family"] = "serif"
plt.rcParams["mathtext.fontset"] = "stix"

def box(ax, x, y, w, h, top, body=None, top_size=8.6, body_size=7.4,
        fill=True, label_color=INK):
    rect = mp.Rectangle((x, y), w, h, linewidth=FW,
                        edgecolor=INK, facecolor=FILL if fill else "white")
    ax.add_patch(rect)
    ax.text(x + w/2, y + h - 0.7, top, ha="center", va="top",
            fontsize=top_size, fontweight="bold", color=label_color)
    if body:
        ax.text(x + w/2, y + h - 2.6, body, ha="center", va="top",
                fontsize=body_size, color=SUB, linespacing=1.30)

def arrow(ax, x0, y0, x1, y1, label=None, label_pos="mid", color=INK,
          ls="-", lw=LW, label_size=7.0, dy=0.4, label_above=True):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1),
        arrowstyle="-|>", mutation_scale=10, lw=lw, color=color, ls=ls))
    if label:
        if label_pos == "mid":
            mx = (x0 + x1) / 2; my = (y0 + y1) / 2
        else:
            mx, my = label_pos
        ax.text(mx, my + (dy if label_above else -dy), label,
                ha="center", va="bottom" if label_above else "top",
                fontsize=label_size, color=color, fontstyle="italic")


# =============================================================
# 1. INDOOR PIPELINE (academic redraw)
# =============================================================
fig, ax = plt.subplots(figsize=(11, 3.2), dpi=200)
ax.set_xlim(0, 100); ax.set_ylim(0, 22); ax.axis("off")

stages = [
    ("Source",        ["upload", "EXIF · HEIC"]),
    ("Caption + Depth", ["BLIP / Claude", "Depth Anything V2"]),
    ("Stylise × N",   ["SD-1.5 + Realistic V5.1", "ControlNet (D, C)"]),
    ("Auto-detect",   ["SAM 2 AutoMask", "CLIP labels"]),
    ("Click + 11 masks", ["SAM 2 click", "SDF granularity"]),
    ("3D Lift",       ["TripoSR (MPS)", "InstantMesh (CUDA)"]),
]
n = len(stages); w = 14.4; h = 12; gap = 1.4
left = (100 - n*w - (n-1)*gap)/2; y = 6
for i, (top, body) in enumerate(stages):
    x = left + i*(w + gap)
    box(ax, x, y, w, h, f"{i+1}. {top}",
        "\n".join(body), top_size=8.4, body_size=7.0)
    if i < n-1:
        arrow(ax, x+w, y+h/2, x+w+gap, y+h/2)

# small sub-text


plt.savefig("static/paper-figures/figure_indoor_thinking.png",
            dpi=240, bbox_inches="tight", facecolor="white")
plt.close()
print("✓ indoor")


# =============================================================
# 2. OUTDOOR PIPELINE (academic redraw, two strands)
# =============================================================
fig, ax = plt.subplots(figsize=(11, 4.4), dpi=200)
ax.set_xlim(0, 100); ax.set_ylim(0, 34); ax.axis("off")

# strand A: stereo-depth benchmark
strand_a = [
    ("Cityscapes pair",  ["L, R 16-bit"]),
    ("Rectify · SGBM",   ["calibrated f, B", "Z = f·B/d"]),
    ("Far-clip · denoise", ["d > 1 px", "80 m clip"]),
    ("Benchmark",        ["AbsRel · RMSE", "δ-thresholds"]),
]
# strand B: train ControlNet + render
strand_b = [
    ("V-KITTI 2 frame",  ["clone / fog", "morning / sunset"]),
    ("Pre-process depth", ["log + CLAHE", "γ-lift + USM"]),
    ("Train ControlNet", ["v1 → v6", "5 outdoor styles"]),
    ("Render mosaic",    ["6 scenes × 6", "qualitative A/B"]),
]
def row(stages, y, label_left):
    n = len(stages); w = 17; h = 10; gap = 2.0
    left = (100 - n*w - (n-1)*gap)/2
    for i, (t, b) in enumerate(stages):
        x = left + i*(w + gap)
        box(ax, x, y, w, h, t, "\n".join(b),
            top_size=8.0, body_size=6.8)
        if i < n-1:
            arrow(ax, x+w, y+h/2, x+w+gap, y+h/2)
    ax.text(left - 1.5, y + h/2, label_left,
            ha="right", va="center", fontsize=8.2,
            fontweight="bold", color=INK)

row(strand_a, 23, "(A)")
row(strand_b,  6, "(B)")

# vertical link: depth → conditioning
ax.add_patch(FancyArrowPatch((50, 22), (50, 16),
    arrowstyle="-|>", mutation_scale=10, lw=LW, color=ACCENT, linestyle="--"))
ax.text(51.0, 19, "depth used as ControlNet conditioning map",
        fontsize=7.2, color=ACCENT, fontstyle="italic")



plt.savefig("static/paper-figures/figure_outdoor_thinking.png",
            dpi=240, bbox_inches="tight", facecolor="white")
plt.close()
print("✓ outdoor")


# =============================================================
# 3. SCHOOL WORKSTATION DEPLOYMENT
# =============================================================
fig, ax = plt.subplots(figsize=(11, 3.4), dpi=200)
ax.set_xlim(0, 100); ax.set_ylim(0, 22); ax.axis("off")

nodes = [
    ( 6, 5,  16, 12, "Browser",
        ["any OS", "single-page app"]),
    (28, 5,  16, 12, "Cloudflare\nQuick Tunnel",
        ["public URL", "→ home Mac:8000"]),
    (50, 3,  20, 16, "Home Mac (always on)",
        ["FastAPI · uvicorn :8000", "Depth Anything V2", "BLIP, SAM 2, CLIP",
         "SD-1.5 + ControlNet", "TripoSR, LaMa"]),
    (76, 5,  18, 12, "School RTX 4080",
        ["Ubuntu", "InstantMesh only", "reached over SSH"]),
]
for x, y, w, h, t, b in nodes:
    box(ax, x, y, w, h, t, "\n".join(b),
        top_size=8.2, body_size=6.8)

arrow(ax, 22, 11, 28, 11, label="HTTPS")
arrow(ax, 44, 11, 50, 11, label="loopback")
arrow(ax, 70, 11, 76, 11, label="SSH -L 8001", color=ACCENT)
# return arrow
ax.add_patch(FancyArrowPatch((76, 8), (70, 8),
    arrowstyle="-|>", mutation_scale=8, lw=LW, color=ACCENT, ls="--"))
ax.text(73, 6.5, "splat / mesh", ha="center", va="top",
        fontsize=6.8, color=ACCENT, fontstyle="italic")



plt.savefig("static/paper-figures/figure_school_workstation.png",
            dpi=240, bbox_inches="tight", facecolor="white")
plt.close()
print("✓ deployment")


# =============================================================
# 4. OPEN-SOURCE MODEL STACK
# =============================================================
fig, ax = plt.subplots(figsize=(11, 5.5), dpi=200)
ax.set_xlim(0, 100); ax.set_ylim(0, 38); ax.axis("off")

cols = [
    ("Perception", [
        ("Depth Anything V2",   "Yang et al., 2024b · monocular depth"),
        ("BLIP-Large",          "Li et al., 2022 · scene caption"),
        ("Claude Sonnet 4.5",   "Anthropic, 2024 · vision caption"),
        ("SAM 2 (Hiera-L)",     "Ravi et al., 2024 · click + auto-mask"),
        ("CLIP ViT-B/32",       "Radford et al., 2021 · zero-shot label"),
    ]),
    ("Diffusion / Stylise", [
        ("Stable Diffusion 1.5", "Rombach et al., 2022 · base"),
        ("Realistic Vision V5.1","SG-161222 · img2img weights"),
        ("ControlNet D + C",    "Zhang et al., 2023 · structure"),
        ("Compel",              "Marchand, 2024 · long-prompt encoder"),
        ("RAFT-Stereo",         "Lipson et al., 2021 · outdoor depth"),
    ]),
    ("3D Reconstruction", [
        ("TripoSR",             "Tochilkin et al., 2024 · single-view"),
        ("InstantMesh",         "Xu et al., 2024 · multi-view + LRM"),
        ("Zero123++",           "behind InstantMesh"),
        ("scikit-image MC",     "marching cubes mesh extraction"),
        ("trimesh",             "mesh I/O · USDZ export"),
    ]),
    ("Inpaint / Auxiliary", [
        ("Big-LaMa",            "Suvorov et al., 2022 · object erase"),
        ("rembg / U²-Net",      "alpha matting"),
        ("pillow_heif",         "HEIC decode"),
        ("FastAPI / uvicorn",   "server"),
        ("cloudflared / SSH",   "deployment"),
    ]),
]
n = 4; w = 22; h = 32; gap = 1.0
left = (100 - n*w - (n-1)*gap)/2
yc = 18; htop = 3.0
for i, (title, items) in enumerate(cols):
    x = left + i*(w + gap)
    # outer box
    ax.add_patch(mp.Rectangle((x, yc - h/2), w, h,
        linewidth=FW, edgecolor=INK, facecolor="white"))
    # header strip
    ax.add_patch(mp.Rectangle((x, yc + h/2 - htop), w, htop,
        linewidth=0, facecolor=INK))
    ax.text(x + w/2, yc + h/2 - htop/2, title,
            ha="center", va="center", color="white",
            fontsize=8.4, fontweight="bold")
    yi = yc + h/2 - htop - 1.3
    for name, desc in items:
        ax.text(x + 0.7, yi, name, ha="left", va="top",
                fontsize=7.6, fontweight="bold", color=INK)
        ax.text(x + 0.7, yi - 1.2, desc, ha="left", va="top",
                fontsize=6.4, color=SUB, fontstyle="italic")
        yi -= 4.5

plt.savefig("static/paper-figures/figure_model_stack.png",
            dpi=240, bbox_inches="tight", facecolor="white")
plt.close()
print("✓ model stack")


# =============================================================
# 5. END-TO-END PIPELINE OVERVIEW (Fig 1)
# =============================================================
fig, ax = plt.subplots(figsize=(11, 3.0), dpi=200)
ax.set_xlim(0, 100); ax.set_ylim(0, 18); ax.axis("off")

stages = [
    ("Source",          ["upload"]),
    ("Caption · Depth", ["BLIP / Depth-V2"]),
    ("Multi-style",     ["SD-1.5 + ControlNet"]),
    ("Auto-detect",     ["SAM 2 AutoMask"]),
    ("Click + masks",   ["SAM 2 click"]),
    ("3D Lift",         ["TripoSR / InstantMesh"]),
]
n = len(stages); w = 14.4; h = 9; gap = 1.4
left = (100 - n*w - (n-1)*gap)/2; y = 5
for i, (top, body) in enumerate(stages):
    x = left + i*(w + gap)
    box(ax, x, y, w, h, top, "\n".join(body), top_size=8.0, body_size=6.8)
    if i < n-1:
        arrow(ax, x+w, y+h/2, x+w+gap, y+h/2)
# below: outdoor branch annotation
ax.add_patch(FancyArrowPatch((50, y), (50, 1.6),
    arrowstyle="-|>", mutation_scale=8, lw=LW, color=ACCENT, ls=":"))
ax.text(50, 0.6, "outdoor strand reuses contract — separate notebook chain (§4.5)",
        ha="center", va="bottom", fontsize=7.0, color=ACCENT, fontstyle="italic")
# OOM fallback note
ax.add_patch(FancyArrowPatch((left + (n-1)*(w+gap) + w/2, y),
                              (left + (n-1)*(w+gap) + w/2, 1.6),
    arrowstyle="-|>", mutation_scale=8, lw=LW, color=ACCENT, ls=":"))
ax.text(left + (n-1)*(w+gap) + w/2, 0.6,
        "OOM → silent fallback → TripoSR (§7.6)",
        ha="center", va="bottom", fontsize=7.0, color=ACCENT, fontstyle="italic")

plt.savefig("static/paper-figures/figure_pipeline.png",
            dpi=240, bbox_inches="tight", facecolor="white")
plt.close()
print("✓ pipeline overview")
