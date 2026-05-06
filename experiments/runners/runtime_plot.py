"""
runtime_plot.py — Horizontal bar chart of per-stage runtime.

Reads experiments/outputs/runtime.json and produces a side-by-side
cold/warm bar chart suitable for the paper.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# Paper-friendly colours.
COLD_COLOR = "#94A3B8"   # muted slate — first-call overhead
WARM_COLOR = "#0071E3"   # accent blue — steady-state cost

STEP_LABELS = {
    "1_upload":       "Upload",
    "2_depth":        "Depth (Anything V2)",
    "3_stylize":      "Stylize (SD-1.5 + ControlNet)",
    "4_use_stylized": "Confirm working scene",
    "5_click_sam2":   "Click → SAM2 segmentation",
    "6_lift_3d":      "Lift to 3D (TripoSR)",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="experiments/outputs/runtime.json")
    ap.add_argument("--out",  default="experiments/figures/runtime.png")
    args = ap.parse_args()

    data = json.loads(Path(args.json).read_text())
    cold = data["cold_run"]
    warm = data["warm_run"]
    steps = [k for k in STEP_LABELS if k in cold]
    labels = [STEP_LABELS[s] for s in steps]
    cold_t = [cold[s] for s in steps]
    warm_t = [warm[s] for s in steps]

    y = np.arange(len(steps))
    h = 0.4

    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)
    ax.barh(y - h / 2, cold_t, h, label="Cold (first call, includes model load)",
            color=COLD_COLOR, edgecolor="white", linewidth=0.5)
    ax.barh(y + h / 2, warm_t, h, label="Warm (model already loaded)",
            color=WARM_COLOR, edgecolor="white", linewidth=0.5)

    # Numeric labels
    max_t = max(cold_t + warm_t)
    for yi, ct, wt in zip(y, cold_t, warm_t):
        ax.text(ct + max_t * 0.005, yi - h / 2, f"{ct:.1f}s",
                va="center", fontsize=9, color="#475569")
        ax.text(wt + max_t * 0.005, yi + h / 2, f"{wt:.1f}s",
                va="center", fontsize=9, color="#0071E3", fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("seconds (wall-clock)")
    ax.set_title(
        f"End-to-end pipeline runtime per stage  ·  "
        f"image {data['image_size'][0]}×{data['image_size'][1]}  ·  "
        f"style: {data['style']}\n"
        f"Total: cold {sum(cold_t):.1f}s  →  warm {sum(warm_t):.1f}s  "
        f"(speedup {sum(cold_t)/sum(warm_t):.1f}× after model warm-up)",
        fontsize=10, pad=12,
    )
    ax.set_xlim(0, max_t * 1.15)
    ax.grid(axis="x", alpha=0.3, linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=9, frameon=False)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(args.out, dpi=150)
    plt.close(fig)
    print(f"[plot] Wrote {args.out}")
    print(f"[plot] Cold total: {sum(cold_t):.1f}s   "
          f"Warm total: {sum(warm_t):.1f}s")


if __name__ == "__main__":
    main()
