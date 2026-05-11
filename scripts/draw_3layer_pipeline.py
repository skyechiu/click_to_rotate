"""
Three layer diagrams (one per layer) — each rendered as its own clean figure
so the type stays large and the boxes do not overlap. Combined in LaTeX as
Fig. 1 (a) (b) (c).
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image
from pathlib import Path

INK="#0F1014"; SUB="#3F3F46"; GREY="#7A7A82"
L1_FILL="#E6F0F8"; L1_LINE="#1F4E79"; L1_BOX="#2C5282"
L2_FILL="#E1EEDC"; L2_LINE="#2F7D32"; L2_BOX="#3F8F44"
L3_FILL="#F8E5CC"; L3_LINE="#B8541E"; L3_BOX="#C0651E"
PURPLE="#6E48AA"

plt.rcParams["font.family"] = "serif"

def setup(figsize):
    fig, ax = plt.subplots(figsize=figsize, dpi=200)
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    return fig, ax

def panel(ax, x, y, w, h, fill, line, label):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=1.4",
        linewidth=1.2, edgecolor=line, facecolor=fill))
    ax.text(x + 1.4, y + h - 1.6, label, ha="left", va="top",
            fontsize=14, fontweight="bold", color=line)

def box(ax, x, y, w, h, top, body=None, accent=L1_BOX,
        ts=11, bs=9, fill="white", dashed=False):
    ax.add_patch(Rectangle((x, y), w, h,
        linewidth=0.9, edgecolor=accent, facecolor=fill,
        linestyle="--" if dashed else "-"))
    ax.text(x + w/2, y + h - 1.2, top, ha="center", va="top",
            fontsize=ts, fontweight="bold", color=INK)
    if body:
        ax.text(x + w/2, y + h - 3.0, body, ha="center", va="top",
                fontsize=bs, color=SUB, linespacing=1.3,
                fontstyle="italic" if dashed else "normal")

def thumb(ax, x, y, w, h, path, frame=GREY):
    p = Path(path)
    if p.exists():
        im = Image.open(p).convert("RGB")
        ax.imshow(im, extent=(x, x+w, y, y+h),
                  aspect="auto", interpolation="bilinear", zorder=2)
    ax.add_patch(Rectangle((x, y), w, h,
        linewidth=0.6, edgecolor=frame, facecolor="none", zorder=3))

def arrow(ax, x0, y0, x1, y1, label=None, color=INK, ls="-",
          lw=1.0, ts=8.5, label_pos=None, above=True):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1),
        arrowstyle="-|>", mutation_scale=12, lw=lw, color=color,
        linestyle=ls))
    if label:
        if label_pos: mx, my = label_pos
        else: mx, my = (x0+x1)/2, (y0+y1)/2
        ax.text(mx, my + (1.2 if above else -1.2), label,
                ha="center", va="bottom" if above else "top",
                fontsize=ts, color=color, fontstyle="italic")

# =============================================================
# LAYER 1 — Understand
# =============================================================
fig, ax = setup((14, 6.5))
panel(ax, 1, 1, 98, 98, L1_FILL, L1_LINE, "Layer 1 — Understand")

# user photo
thumb(ax, 4, 70, 12, 18, "scripts/thumbs/user_photo.png", L1_BOX)
ax.text(10, 89.5, "User photo", ha="center", va="bottom",
        fontsize=11, fontweight="bold", color=INK)

# image_id box
box(ax, 4, 55, 12, 10, "image_id",
    "16-bit hex,\ncached for session", accent=GREY,
    ts=10, bs=8, dashed=True)
arrow(ax, 10, 70, 10, 65, ls="--", color=GREY, lw=0.7)

# EXIF box
box(ax, 19, 75, 14, 12, "EXIF fix +\nHEIC decode", None, accent=L1_BOX, ts=11)
arrow(ax, 16, 80, 19, 80, label="input image", ts=8)

# Working RGB thumb
thumb(ax, 36, 70, 12, 18, "scripts/thumbs/working_rgb.png", L1_BOX)
ax.text(42, 89.5, "Working RGB",
        ha="center", va="bottom", fontsize=11, fontweight="bold", color=INK)
arrow(ax, 33, 80, 36, 80, label="working RGB\n(1536 px)", ts=8)

# 3 branches
def branch(y, label):
    box(ax, 53, y-3, 16, 6, label, None, accent=L1_BOX, ts=10.5)
arrow(ax, 48, 84, 53, 88, color=L1_BOX, lw=0.7)
arrow(ax, 48, 80, 53, 80, color=L1_BOX, lw=0.7)
arrow(ax, 48, 76, 53, 71, color=L1_BOX, lw=0.7)
branch(88, "BLIP / Claude")
branch(80, "Depth Anything V2")
branch(72, "Canny edges")

# raw caption
box(ax, 73, 84, 22, 8, "raw caption (~244 words)",
    "contains material / colour /\nlighting descriptors",
    accent=L1_BOX, ts=10, bs=7.5)
arrow(ax, 69, 88, 73, 88, label="raw caption", ts=8)

# depth thumb
thumb(ax, 73, 75, 22, 7, "scripts/thumbs/depth_map.png", L1_BOX)
ax.text(84, 74, "depth map", ha="center", va="top",
        fontsize=9, color=SUB, fontstyle="italic")
arrow(ax, 69, 80, 73, 78.5, label="depth map", ts=8)

# canny thumb
thumb(ax, 73, 64, 22, 7, "scripts/thumbs/canny.png", L1_BOX)
ax.text(84, 63, "canny edges", ha="center", va="top",
        fontsize=9, color=SUB, fontstyle="italic")
arrow(ax, 69, 72, 73, 67.5, label="canny edges", ts=8)

# SANITISE
box(ax, 19, 38, 18, 10, "SANITISE",
    "regex strip\nmaterial / colour /\nlighting adjectives",
    accent=L1_BOX, ts=11, bs=8)

# sanitised caption
box(ax, 42, 38, 28, 10, "sanitised caption (~116 words)",
    "object types + spatial relations",
    accent=L1_BOX, ts=10.5, bs=8.5)
arrow(ax, 37, 43, 42, 43, label=None, lw=0.9)

# arrow from raw caption down to SANITISE
arrow(ax, 73, 84, 28, 48, ls="-", lw=0.9, color=L1_BOX,
      label="raw caption", ts=8, label_pos=(50, 60), above=False)

# 4 output tensor labels with arrows down
def out_token(xc, label):
    box(ax, xc-12, 18, 24, 6, label, None,
        accent=L1_LINE, ts=10, fill=L1_FILL)
out_token(20, "RGB tensor")
out_token(48, "text prompt")
out_token(75, "depth condition")

# bottom edge condition (since 3 vs 4 doesn't fit, keep 3)
ax.text(20, 12, "to Layer 2: Generate", ha="center", fontsize=9,
        color=L1_LINE, fontstyle="italic")

# arrows from Working RGB → RGB tensor
arrow(ax, 42, 70, 20, 24, ls="-", lw=0.9, color=L1_BOX)
# from sanitised caption → text prompt
arrow(ax, 56, 38, 48, 24, ls="-", lw=0.9, color=L1_BOX)
# from depth map → depth condition
arrow(ax, 84, 75, 75, 24, ls="-", lw=0.9, color=L1_BOX)

# down arrows
for x in (20, 48, 75):
    arrow(ax, x, 18, x, 12, color=L2_LINE, lw=2.6)

plt.savefig("static/paper-figures/figure_pipeline_layer1.png",
            dpi=240, bbox_inches="tight", facecolor="white")
plt.close()
print("✓ layer1")


# =============================================================
# LAYER 2 — Generate
# =============================================================
fig, ax = setup((14, 6.5))
panel(ax, 1, 1, 98, 98, L2_FILL, L2_LINE, "Layer 2 — Generate")

# Inputs from L1 (left)
box(ax, 4, 30, 18, 60, "Inputs from Layer 1", "", accent=L2_BOX, ts=11)
items = [("working RGB", "scripts/thumbs/working_rgb.png"),
         ("sanitised caption", None),
         ("depth condition", "scripts/thumbs/depth_map.png"),
         ("canny edges", "scripts/thumbs/canny.png")]
for i, (lab, p) in enumerate(items):
    yy = 80 - i*12
    if p: thumb(ax, 5.5, yy, 8, 6, p)
    else:
        ax.add_patch(Rectangle((5.5, yy), 8, 6,
            linewidth=0.5, edgecolor=GREY, facecolor="#FAFAFA"))
        ax.text(5.5+4, yy+3, "T", ha="center", va="center",
                fontsize=11, color=GREY)
    ax.text(14.5, yy+3, lab, ha="left", va="center",
            fontsize=9.5, color=SUB)

# × 3 parallel candidates header
ax.text(60, 92, "× 3 parallel candidates",
        ha="center", va="top", fontsize=12, fontweight="bold",
        color=L2_LINE, fontstyle="italic")

# Three candidates
def candidate(xc, name, thumb_path):
    ax.add_patch(Rectangle((xc-12, 30), 24, 60,
        linewidth=0.8, edgecolor=L2_LINE, facecolor="white",
        linestyle="--"))
    ax.text(xc, 88, f"Candidate {name} pipeline",
            ha="center", va="top", fontsize=11, fontweight="bold",
            color=L2_LINE)
    box(ax, xc-10, 76, 20, 8, "Compel\nlong-prompt encoder",
        "caption + style + negative",
        accent=L2_BOX, ts=10, bs=7.5)
    arrow(ax, xc, 76, xc, 73, lw=0.9, label="encoded prompt", ts=8)
    box(ax, xc-10, 60, 20, 12, "SD-1.5 +\nRealistic Vision V5.1",
        "img2img", accent=L2_BOX, ts=10.5, bs=8.5)
    box(ax, xc+2, 60, 8, 8, "ControlNet", None, accent=L2_BOX, ts=9.5)
    ax.text(xc+6, 61, "depth +\nedge cond.",
            ha="center", va="top", fontsize=7, color=SUB,
            fontstyle="italic")
    arrow(ax, xc+2, 65, xc, 65, ls=":", color=GREY, lw=0.7)
    arrow(ax, xc, 60, xc, 56, lw=0.9, label="img2img latent", ts=8)
    thumb(ax, xc-10, 38, 20, 16, thumb_path, L2_BOX)
    ax.text(xc, 36, f"candidate {name}\n@ 768 px",
            ha="center", va="top", fontsize=10, color=INK,
            fontweight="bold")

candidate(35, "A", "scripts/thumbs/candidate_A.png")
candidate(60, "B", "scripts/thumbs/candidate_B.png")
candidate(85, "C", "scripts/thumbs/candidate_C.png")

# Strength annotation
ax.text(60, 30, "strength per style: 0.74 – 0.95",
        ha="center", va="top", fontsize=9, color=SUB, fontstyle="italic")

# Bottom row: user picks 1 → re-render → working scene
arrow(ax, 35, 38, 50, 22, lw=0.8); arrow(ax, 60, 38, 56, 22, lw=0.8)
arrow(ax, 85, 38, 65, 22, lw=0.8)
box(ax, 28, 12, 22, 8, "user picks 1", None, accent=L2_LINE,
    ts=11.5, fill="#FFF5DD")
arrow(ax, 50, 16, 56, 16, label="selected\ncandidate", ts=8)
box(ax, 56, 12, 20, 8, "re-render @ 1536 px", None, accent=L2_LINE,
    ts=10.5, fill="#FFF5DD")
arrow(ax, 76, 16, 82, 16, label="high-res\nscene", ts=8)
ax.add_patch(Rectangle((82, 11), 14, 10,
    linewidth=1.4, edgecolor=L2_LINE, facecolor=L2_LINE))
ax.text(89, 18, "WORKING\nSCENE", ha="center", va="top",
        fontsize=10.5, fontweight="bold", color="white")
ax.text(89, 13.5, "(passed to L3)", ha="center", va="top",
        fontsize=7.5, color="white", fontstyle="italic")

plt.savefig("static/paper-figures/figure_pipeline_layer2.png",
            dpi=240, bbox_inches="tight", facecolor="white")
plt.close()
print("✓ layer2")


# =============================================================
# LAYER 3 — Operate on chosen scene
# =============================================================
fig, ax = setup((14, 7.5))
panel(ax, 1, 1, 98, 98, L3_FILL, L3_LINE, "Layer 3 — Operate on chosen scene")

# Working scene token at top
ax.add_patch(Rectangle((42, 88), 16, 8,
    linewidth=1.2, edgecolor=L3_LINE, facecolor=L2_LINE))
ax.text(50, 94, "WORKING SCENE", ha="center", va="top",
        fontsize=10.5, fontweight="bold", color="white")
ax.text(50, 90.5, "(1536 px)", ha="center", va="top",
        fontsize=8, color="white", fontstyle="italic")

# Splits into LEFT and RIGHT
arrow(ax, 45, 88, 22, 76, lw=0.9, label=None)
arrow(ax, 55, 88, 70, 76, lw=0.9, label=None)

# LEFT — Mask acquisition
ax.text(4, 81, "LEFT  ·  Mask acquisition",
        ha="left", va="top", fontsize=11, fontweight="bold", color=L3_LINE)

# Path A — automatic
ax.text(4, 76, "Path A — automatic",
        ha="left", va="top", fontsize=10, color=L3_LINE)
box(ax, 4, 67, 18, 7, "SAM 2 AutoMaskGen",
    "~50–200 raw masks",
    accent=L3_BOX, ts=10, bs=7.5)
arrow(ax, 13, 67, 13, 64, lw=0.7)
box(ax, 4, 56, 18, 7, "filter",
    "area 0.5%–40% +\nstability ≥ 0.92 + IoU-NMS",
    accent=L3_BOX, ts=10, bs=7.2)
arrow(ax, 13, 56, 13, 53, lw=0.7)
box(ax, 4, 47, 18, 5, "top 12 + CLIP labels",
    None, accent=L3_BOX, ts=10)
arrow(ax, 13, 47, 13, 44, lw=0.7)
thumb(ax, 4, 37, 18, 6, "scripts/thumbs/gallery.png", L3_BOX)
ax.text(13, 35.5, "AUTO-GALLERY", ha="center", va="top",
        fontsize=9, color=SUB, fontstyle="italic")

# Path B — manual
ax.text(26, 76, "Path B — manual",
        ha="left", va="top", fontsize=10, color=L3_LINE)
box(ax, 26, 70, 16, 5, "user click", None, accent=L3_BOX, ts=10)
arrow(ax, 34, 70, 34, 67, lw=0.7)
box(ax, 26, 61, 16, 5, "SAM 2 click prompt", None, accent=L3_BOX, ts=10)
arrow(ax, 34, 61, 34, 58, lw=0.7)
box(ax, 26, 50, 16, 7, "11 masks SDF-interp.",
    "part → object → scene",
    accent=L3_BOX, ts=10, bs=7.2)
arrow(ax, 34, 50, 34, 47, lw=0.7)
box(ax, 26, 42, 16, 4, "brush refine ±", None, accent=L3_BOX, ts=10)
arrow(ax, 34, 42, 34, 39, lw=0.7)
box(ax, 26, 34, 16, 4, "mask + label", None, accent=L3_BOX, ts=10,
    fill="#FFEEDC")

# ACTIVE MASK — combined node
arrow(ax, 22, 40, 47, 50, lw=0.8, label="candidate masks", ts=8.5,
      label_pos=(34, 47), above=True)
arrow(ax, 42, 36, 47, 50, lw=0.8)
thumb(ax, 47, 50, 12, 11, "scripts/thumbs/mask.png", PURPLE)
ax.text(53, 62, "ACTIVE MASK",
        ha="center", va="bottom", fontsize=11, fontweight="bold", color=PURPLE)

# RIGHT — Isolate, route, lift
ax.text(62, 81, "RIGHT  ·  Isolate, route, lift",
        ha="left", va="top", fontsize=11, fontweight="bold", color=L3_LINE)

# ISOLATE
box(ax, 62, 60, 14, 16, "ISOLATE", None, accent=L3_BOX, ts=10.5)
ax.text(69, 73, "crop to bbox\n(padded)\n\nmatte refine\n(guidedFilter /\nbilateral)\n\npre-lift SR\nif mask <5%\n  Lanczos+unsharp\n  OR SDx4 latent",
        ha="center", va="top", fontsize=7.5, color=SUB, linespacing=1.30)
arrow(ax, 59, 55, 62, 68, lw=0.8, label=None)

# ROUTE
box(ax, 79, 60, 19, 16, "ROUTE",
    "CLIP label +\nWide-Blob heuristic",
    accent=L3_BOX, ts=10.5, bs=8)
ax.text(88.5, 70, "if textile / furniture /\nsoft-object →  Best Quality",
        ha="center", va="top", fontsize=8, color=INK, linespacing=1.4)
ax.text(88.5, 66.5, "if mask area > 25%\n→ flat-panel rejection",
        ha="center", va="top", fontsize=8, color=INK, linespacing=1.4)
ax.text(88.5, 63, "else default → Max",
        ha="center", va="top", fontsize=8, color=INK)
arrow(ax, 76, 68, 79, 68, lw=0.8)

# Two routes Max + Best Quality
arrow(ax, 88, 60, 50, 30, lw=0.9, label="Max", ts=9)
arrow(ax, 88, 60, 78, 30, lw=0.9, label="Best Quality", ts=9, above=False)

# Max chain (left lower)
def small(x, y, w, h, label):
    box(ax, x, y, w, h, label, None, accent=L3_BOX, ts=8.5)
small(4, 22, 16, 8, "TripoSR\nlocal Mac MPS\nsingle-view triplane")
arrow(ax, 20, 26, 22, 26, lw=0.7)
small(22, 22, 16, 8, "marching cubes\n+ wrap-around\nview-0 colour")
arrow(ax, 38, 26, 40, 26, lw=0.7)
thumb(ax, 40, 21, 14, 10, "scripts/thumbs/chair_lift.png", L3_BOX)
ax.text(47, 19.5, "mesh + Gaussian splat",
        ha="center", va="top", fontsize=9, fontweight="bold", color=INK)

# Best Quality chain (right lower)
small(58, 22, 16, 8, "InstantMesh\nremote RTX 4080\nSSH-tunnel POST")
arrow(ax, 74, 26, 76, 26, lw=0.7)
small(76, 22, 16, 8, "Zero123++\n→ LRM\n→ FlexiCubes")
arrow(ax, 84, 22, 84, 18, lw=0.7)
thumb(ax, 78, 8, 12, 9, "scripts/thumbs/chair_lift.png", L3_BOX)
ax.text(84, 7, "mesh + splat",
        ha="center", va="top", fontsize=9, fontweight="bold", color=INK)

# OOM fallback (visible)
arrow(ax, 70, 22, 38, 32, lw=0.9, ls="--", color=L3_LINE,
      label="OOM / silent fallback → Max + amber banner",
      ts=8, label_pos=(54, 32.5), above=True)

# user override + EDIT
ax.text(54, 14, "user can override via Quality dropdown",
        ha="center", va="center", fontsize=8, color=L3_LINE,
        fontstyle="italic")

box(ax, 4, 4, 92, 5, "EDIT / ITERATE",
    "LaMa erase  →  SD inpaint replace (new prompt)  →  session history stack (undo)",
    accent=L3_BOX, ts=9.5, bs=8, fill="#FFEEDC")

plt.savefig("static/paper-figures/figure_pipeline_layer3.png",
            dpi=240, bbox_inches="tight", facecolor="white")
plt.close()
print("✓ layer3")
