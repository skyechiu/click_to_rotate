"""Draw end-to-end pipeline as a single-row diagram. Wide canvas avoids overlap."""
import matplotlib.pyplot as plt
import matplotlib.patches as mp
from matplotlib.patches import FancyArrowPatch
from pathlib import Path

INK = "#1A1A1A"; SUB = "#666666"; ORANGE = "#B84610"
PANEL = "#FAFAF8"; BORDER = "#E5E2DC"
GREEN = "#2F7D5C"; BLUE = "#3B5BA9"

fig, ax = plt.subplots(figsize=(18, 5.6), dpi=200)
ax.set_xlim(0, 100); ax.set_ylim(0, 36)
ax.axis("off")

stages = [
    ("1. Source",          "photo upload\nor hero example",                                  INK),
    ("2. Caption + Depth", "BLIP / Claude vision\n+ Depth Anything V2",                      BLUE),
    ("3. Multi-Style",     "SD-1.5 + Realistic Vision\n+ ControlNet (D + C)\n× 3 candidates", ORANGE),
    ("4. Auto-Detect",     "SAM 2 AutomaticMaskGen\n→ top 12 + CLIP labels",                 BLUE),
    ("5. Click + 11 masks","SAM 2 click + SDF\ngranularity slider",                          BLUE),
    ("6. 3D Lift",         "TripoSR  (Mac MPS)\nInstantMesh  (4080 remote)",                 GREEN),
]
n = len(stages)
w, h = 14.0, 13.0
y_box = 8
gap = 1.3
total_w = n * w + (n - 1) * gap
left = (100 - total_w) / 2

for i, (top, bot, c) in enumerate(stages):
    xc = left + w/2 + i * (w + gap)
    box = mp.FancyBboxPatch(
        (xc - w/2, y_box), w, h,
        boxstyle="round,pad=0.35,rounding_size=1.0",
        linewidth=1.2, edgecolor=BORDER, facecolor=PANEL)
    ax.add_patch(box)
    ax.add_patch(mp.Rectangle((xc - w/2, y_box), 0.55, h, color=c, zorder=2))
    ax.text(xc, y_box + h - 2.5, top, ha="center", va="top",
            fontsize=10.5, fontweight="bold", color=INK)
    ax.text(xc, y_box + h - 6.0, bot, ha="center", va="top",
            fontsize=9.0, color=SUB, linespacing=1.4)
    if i < n - 1:
        x0 = xc + w/2 + 0.15
        x1 = x0 + gap - 0.30
        ax.add_patch(FancyArrowPatch((x0, y_box + h/2), (x1, y_box + h/2),
            arrowstyle="-|>", mutation_scale=14, lw=1.4, color=INK))

# annotations
last_xc = left + w/2 + (n-1) * (w + gap)
third_xc = left + w/2 + 2 * (w + gap)
ax.annotate("OOM → silent fallback\nto local TripoSR  (§5.10)",
            xy=(last_xc, y_box - 0.2),
            xytext=(last_xc, y_box - 4.3),
            ha="center", va="top", fontsize=8.4, color=ORANGE,
            arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=0.9))
ax.annotate("outdoor preset cluster (§4.4)\nscoped out — separate pipeline",
            xy=(third_xc, y_box - 0.2),
            xytext=(third_xc, y_box - 4.3),
            ha="center", va="bottom", fontsize=8.4, color=SUB, style="italic",
            arrowprops=dict(arrowstyle="-|>", color=SUB, lw=0.9, ls="dotted"))

# title
ax.text(50, 33.0,
        "click-to-rotate — end-to-end pipeline",
        ha="center", va="top", fontsize=12.5, fontweight="bold", color=INK)
ax.text(50, 30.4,
        "single photograph → 3 stylised candidates → masked region → triangle mesh / Gaussian splat in <60 s on a laptop",
        ha="center", va="top", fontsize=9.0, color=SUB, style="italic")

# legend
ly = 1.0
ax.add_patch(mp.Rectangle((10, ly), 0.7, 1.0, color=ORANGE))
ax.text(11.0, ly + 0.5, "diffusion (SD-1.5)", fontsize=8.5, color=INK, va="center")
ax.add_patch(mp.Rectangle((30, ly), 0.7, 1.0, color=BLUE))
ax.text(31.0, ly + 0.5, "perception (SAM 2 / Depth / CLIP)", fontsize=8.5, color=INK, va="center")
ax.add_patch(mp.Rectangle((62, ly), 0.7, 1.0, color=GREEN))
ax.text(63.0, ly + 0.5, "3D reconstruction (TripoSR / InstantMesh)", fontsize=8.5, color=INK, va="center")

out = Path("static/paper-figures/figure_pipeline.png")
plt.savefig(out, dpi=220, bbox_inches="tight",
            facecolor="white", edgecolor="none")
print(f"✓ wrote {out}")
