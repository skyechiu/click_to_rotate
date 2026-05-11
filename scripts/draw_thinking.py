"""Draw four diagrams that explain how the project was thought about, not how it runs."""
import matplotlib.pyplot as plt
import matplotlib.patches as mp
from matplotlib.patches import FancyArrowPatch
from pathlib import Path

INK="#1A1A1A"; SUB="#666666"; ORANGE="#B84610"; BLUE="#3B5BA9"; GREEN="#2F7D5C"
PURPLE="#6E48AA"; PANEL="#FAFAF8"; BORDER="#E5E2DC"

def box(ax, xc, yc, w, h, top, body, accent, title_size=11, body_size=8.6):
    ax.add_patch(mp.FancyBboxPatch((xc-w/2,yc-h/2),w,h,
        boxstyle="round,pad=0.4,rounding_size=1.0",
        linewidth=1.2,edgecolor=BORDER,facecolor=PANEL))
    ax.add_patch(mp.Rectangle((xc-w/2,yc-h/2),0.55,h,color=accent,zorder=2))
    ax.text(xc,yc+h/2-2.3,top,ha="center",va="top",fontsize=title_size,fontweight="bold",color=INK)
    ax.text(xc,yc+h/2-5.4,body,ha="center",va="top",fontsize=body_size,color=SUB,linespacing=1.45)

def arrow(ax,x0,y0,x1,y1,color=INK,ls="-",lw=1.4):
    ax.add_patch(FancyArrowPatch((x0,y0),(x1,y1),arrowstyle="-|>",
        mutation_scale=14,lw=lw,color=color,ls=ls))

# ---------- 1. INDOOR PIPELINE THINKING ----------
fig,ax = plt.subplots(figsize=(13,5.5),dpi=200)
ax.set_xlim(0,100); ax.set_ylim(0,32); ax.axis("off")
ax.text(50,30.5,"Indoor Pipeline (deployed)",ha="center",va="top",fontsize=13,fontweight="bold",color=INK)
ax.text(50,28.4,"every step has a visible UI surface; segmentation runs once at upload, lift runs on demand",
        ha="center",va="top",fontsize=9.5,color=SUB,style="italic")

stages=[
    ("user photo","upload, EXIF fix, HEIC decode",INK),
    ("understand","BLIP-Large + Claude vision\nDepth Anything V2",BLUE),
    ("style x N","SD-1.5 + Realistic Vision\n+ ControlNet (depth+canny)",ORANGE),
    ("segment","SAM 2 auto-mask gallery\n+ optional click",BLUE),
    ("lift one","TripoSR (Mac MPS)\nor InstantMesh (remote)",GREEN),
    ("edit / iterate","LaMa erase, SD inpaint,\nundo / re-render",ORANGE),
]
n=len(stages); w=14; h=14; gap=1.6
left=(100 - n*w - (n-1)*gap)/2
y=14
for i,(t,b,c) in enumerate(stages):
    xc = left + w/2 + i*(w+gap)
    box(ax,xc,y,w,h,t,b,c,11,8.6)
    if i<n-1:
        arrow(ax,xc+w/2+0.2, y, xc+w/2+gap-0.2, y)
ax.text(50,3,"key idea: 'breadth then depth' — show many candidates first (style × N), let user pick one, then go deep on that one (lift / edit).",
        ha="center",va="center",fontsize=9.2,color=SUB,style="italic")
plt.savefig("static/paper-figures/figure_indoor_thinking.png",dpi=210,bbox_inches="tight",facecolor="white")
plt.close()
print("indoor thinking ✓")

# ---------- 2. OUTDOOR PIPELINE THINKING ----------
fig,ax = plt.subplots(figsize=(13,6.5),dpi=200)
ax.set_xlim(0,100); ax.set_ylim(0,40); ax.axis("off")
ax.text(50,38.5,"Outdoor Pipeline (research strand)",ha="center",va="top",fontsize=13,fontweight="bold",color=INK)
ax.text(50,36.4,"benchmark-driven, notebook-hosted; trained own ControlNet on V-KITTI 2 because indoor priors did not transfer",
        ha="center",va="top",fontsize=9.5,color=SUB,style="italic")
# row 1
stages_top=[
    ("stereo pair","Cityscapes left/right",INK),
    ("rectify + SGBM","OpenCV stereoRectify\ndisparity → metric depth",BLUE),
    ("clip + denoise","far-clip 80 m\nbilateral on depth",BLUE),
    ("benchmark","AbsRel · RMSE · δ\nvs V-KITTI 2 GT, KITTI Velodyne",GREEN),
]
# row 2
stages_bot=[
    ("V-KITTI 2 frame","clone / fog / morning / sunset",INK),
    ("preprocess depth","log-depth + CLAHE\n+ gamma-lift + USM sharpen",BLUE),
    ("train ControlNet","5 styles · v1→v6\n(Ghibli, Pixar 3D, Anime,\nVan Gogh, Watercolour)",PURPLE),
    ("multi-style render","6 scenes × 6 styles\nmosaic for visual A/B",ORANGE),
]
def row(stages,y):
    n=len(stages); w=18; h=14; gap=2
    left=(100 - n*w - (n-1)*gap)/2
    for i,(t,b,c) in enumerate(stages):
        xc = left + w/2 + i*(w+gap)
        box(ax,xc,y,w,h,t,b,c,10.5,8.4)
        if i<n-1:
            arrow(ax,xc+w/2+0.2, y, xc+w/2+gap-0.2, y)
row(stages_top, 26)
row(stages_bot, 9)
ax.text(50,17.5,"two strands — depth-from-stereo (top) is for the metric ground truth; depth-conditioned stylise (bottom) is the rendering output we trained.",
        ha="center",va="center",fontsize=9.0,color=SUB,style="italic")
plt.savefig("static/paper-figures/figure_outdoor_thinking.png",dpi=210,bbox_inches="tight",facecolor="white")
plt.close()
print("outdoor thinking ✓")

# ---------- 3. SCHOOL WORKSTATION / WEBSITE ----------
fig,ax = plt.subplots(figsize=(13,5.0),dpi=200)
ax.set_xlim(0,100); ax.set_ylim(0,30); ax.axis("off")
ax.text(50,28.5,"School-Workstation-Backed Website",ha="center",va="top",fontsize=13,fontweight="bold",color=INK)
ax.text(50,26.4,"home Mac runs the website and the fast endpoints; the school computer is reached over SSH for one heavy job",
        ha="center",va="top",fontsize=9.5,color=SUB,style="italic")
nodes=[
    (10,15,12,15,"any browser","HTTPS",INK),
    (28,15,12,15,"cloudflared","public *.trycloudflare.com URL\n→ home Mac:8000",BLUE),
    (52,15,18,18,"home Mac (always on)","FastAPI · uvicorn :8000\nDepth · BLIP · SD-1.5\nControlNet · SAM 2 · TripoSR\nLaMa · CLIP",ORANGE),
    (80,15,16,15,"school RTX 4080","Ubuntu workstation\nInstantMesh only\n(reached via SSH tunnel\non /lift requests)",GREEN),
]
for xc,yc,w,h,t,b,c in nodes:
    box(ax,xc,yc,w,h,t,b,c,10.5,8.4)
arrow(ax,16,15,22,15)
arrow(ax,34,15,43,15)
arrow(ax,61,15,72,15,GREEN)
ax.text(67,17.2,"SSH -L 8001",ha="center",fontsize=8.4,style="italic",color=GREEN)
ax.text(50,3.5,"Failure modes — cloudflared restart re-issues the URL (acceptable for demo);  SSH tunnel drop reverts /lift to local TripoSR with a visible amber banner.",
        ha="center",va="center",fontsize=9.0,color=SUB,style="italic")
plt.savefig("static/paper-figures/figure_school_workstation.png",dpi=210,bbox_inches="tight",facecolor="white")
plt.close()
print("school workstation ✓")

# ---------- 4. OPEN-SOURCE MODEL ATTRIBUTION ----------
fig,ax = plt.subplots(figsize=(13,7.5),dpi=200)
ax.set_xlim(0,100); ax.set_ylim(0,46); ax.axis("off")
ax.text(50,44.5,"Open-Source Models in the System",ha="center",va="top",fontsize=13,fontweight="bold",color=INK)
ax.text(50,42.5,"thirteen models from five research groups, grouped by what task they perform",
        ha="center",va="top",fontsize=9.5,color=SUB,style="italic")

# Four columns: Perception · Diffusion · 3D · Inpainting
cols=[
    ("Perception",BLUE,[
        ("Depth Anything V2","Yang et al., 2024b · monocular depth"),
        ("BLIP-Large","Li et al., 2022 · scene caption"),
        ("Claude Sonnet 4.5","Anthropic, 2024 · vision caption"),
        ("SAM 2 (Hiera-Large)","Ravi et al., 2024 · click + auto"),
        ("CLIP ViT-B/32","Radford et al., 2021 · zero-shot label"),
    ]),
    ("Diffusion",ORANGE,[
        ("Stable Diffusion 1.5","Rombach et al., 2022 · base"),
        ("Realistic Vision V5.1","SG-161222 · img2img"),
        ("ControlNet (depth+canny)","Zhang et al., 2023 · structure"),
        ("Compel","Marchand, 2024 · long prompts"),
        ("RAFT-Stereo","Lipson et al., 2021 · outdoor depth"),
    ]),
    ("3D Lift",GREEN,[
        ("TripoSR","Tochilkin et al., 2024 · single-view"),
        ("InstantMesh","Xu et al., 2024 · multi-view + LRM"),
        ("Zero123++","behind InstantMesh"),
        ("scikit-image marching cubes","mesh extraction"),
        ("trimesh","mesh I/O · USDZ export"),
    ]),
    ("Inpaint / Aux",PURPLE,[
        ("Big-LaMa","Suvorov et al., 2022 · erase"),
        ("rembg / U²-Net","alpha matting"),
        ("pillow_heif","HEIC decode"),
        ("FastAPI / uvicorn","server"),
        ("cloudflared / SSH","deployment"),
    ]),
]
n=4; w=22; h=33; gap=1.3
left=(100 - n*w - (n-1)*gap)/2
yc=20
for i,(title,c,items) in enumerate(cols):
    xc = left + w/2 + i*(w+gap)
    ax.add_patch(mp.FancyBboxPatch((xc-w/2,yc-h/2),w,h,
        boxstyle="round,pad=0.4,rounding_size=1.0",
        linewidth=1.2,edgecolor=BORDER,facecolor=PANEL))
    ax.add_patch(mp.Rectangle((xc-w/2,yc+h/2-3.0),w,3.0,color=c,zorder=2))
    ax.text(xc,yc+h/2-1.5,title,ha="center",va="center",fontsize=11,fontweight="bold",color="white")
    yi = yc + h/2 - 5.5
    for name,desc in items:
        ax.text(xc-w/2+1.5,yi,name,ha="left",va="top",fontsize=9.2,fontweight="bold",color=INK)
        ax.text(xc-w/2+1.5,yi-1.7,desc,ha="left",va="top",fontsize=7.8,color=SUB,style="italic")
        yi -= 5.0
plt.savefig("static/paper-figures/figure_model_stack.png",dpi=210,bbox_inches="tight",facecolor="white")
plt.close()
print("model stack ✓")
