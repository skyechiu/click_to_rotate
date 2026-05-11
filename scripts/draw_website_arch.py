"""
Draw the deployment architecture: client → tunnel → home Mac MPS → SSH → school RTX 4080.
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mp
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from pathlib import Path

INK = "#1A1A1A"; SUB = "#666666"; ORANGE = "#B84610"
PANEL = "#FAFAF8"; BORDER = "#E5E2DC"
GREEN = "#2F7D5C"; BLUE = "#3B5BA9"; GREY = "#777777"

fig, ax = plt.subplots(figsize=(13, 6.6), dpi=200)
ax.set_xlim(0, 100); ax.set_ylim(0, 50)
ax.axis("off")

def panel(xc, yc, w, h, top, lines, accent, label_pos="top"):
    box = FancyBboxPatch((xc - w/2, yc - h/2), w, h,
        boxstyle="round,pad=0.4,rounding_size=1.2",
        linewidth=1.3, edgecolor=BORDER, facecolor=PANEL)
    ax.add_patch(box)
    ax.add_patch(mp.Rectangle((xc - w/2, yc - h/2), 0.7, h, color=accent, zorder=2))
    ax.text(xc, yc + h/2 - 2.5, top, ha="center", va="top",
            fontsize=11, fontweight="bold", color=INK)
    body = "\n".join(lines)
    ax.text(xc, yc + h/2 - 6.0, body, ha="center", va="top",
            fontsize=8.6, color=SUB, linespacing=1.5)

# Three columns
# 1. Client
panel(12, 28, 18, 22, "User device",
      ["browser (any OS)", "click-to-rotate webapp",
       "FastAPI client → SPA",
       "splat / mesh viewer",
       "WebGL Gaussian-splat"], INK)

# 2. Cloudflare tunnel (middle box, smaller)
panel(36, 28, 18, 22, "Cloudflare tunnel",
      ["cloudflared client", "lives on home Mac",
       "ephemeral *.trycloudflare.com",
       "no port-forwarding,",
       "no public-IP exposure"], BLUE)

# 3. Home Mac MPS (right column, large)
panel(62, 28, 22, 22, "Home Mac · MPS",
      ["FastAPI · uvicorn :8000",
       "indoor full pipeline:",
       "  Depth Anything V2",
       "  SD-1.5 + ControlNet",
       "  SAM 2 + CLIP",
       "  TripoSR (Mac MPS)",
       "  LaMa erase + replace"], ORANGE)

# 4. School RTX 4080 (right-most)
panel(88, 28, 18, 22, "School RTX 4080",
      ["Ubuntu workstation",
       "InstantMesh remote",
       "Zero123++ + LRM",
       "FlexiCubes gridₛ=512",
       "16 GiB VRAM (deploy-realism)",
       "OOM → silent fallback"], GREEN)

# arrows
def arrow(x0, x1, y, color=INK, ls="-", label=None, ly=None):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y),
        arrowstyle="-|>", mutation_scale=16, lw=1.6, color=color, ls=ls))
    if label:
        ax.text((x0+x1)/2, ly or y+1.5, label, ha="center", va="bottom",
                fontsize=8.4, color=color, style="italic")

arrow(21, 27, 28, INK, label="HTTPS")
arrow(45, 51, 28, INK, label="HTTP localhost")
arrow(73, 79, 28, GREEN, label="SSH-tunnel POST /lift", ly=29.5)
arrow(79, 73, 25, GREEN, ls="--", label="splat / mesh response", ly=22)

# Title strip
ax.text(50, 47,
        "click-to-rotate — deployment architecture",
        ha="center", va="top", fontsize=13.5, fontweight="bold", color=INK)
ax.text(50, 44.4,
        "thin client over the public internet → home Mac orchestrates → school workstation only for the heavy 3D-lift backbone",
        ha="center", va="top", fontsize=9.5, color=SUB, style="italic")

# Footer notes
ax.text(50, 11,
        "design rationale: place every fast / interactive endpoint (caption, depth, multi-style, segmentation, TripoSR) on the always-on home Mac so latency",
        ha="center", va="top", fontsize=8.6, color=GREY)
ax.text(50, 8.5,
        "is RTT-dominated, not GPU-queueing-dominated; reserve the school workstation only for InstantMesh — the one workload that physically cannot run on MPS.",
        ha="center", va="top", fontsize=8.6, color=GREY)
ax.text(50, 5,
        "Failure modes — cloudflared restart re-issues a new URL (acceptable for demo); SSH tunnel drop reverts the lift route to local TripoSR (visible amber banner, §5.6).",
        ha="center", va="top", fontsize=8.4, color=ORANGE, style="italic")

out = Path("static/paper-figures/figure_deployment_arch.png")
plt.savefig(out, dpi=220, bbox_inches="tight",
            facecolor="white", edgecolor="none")
print(f"✓ wrote {out}")
