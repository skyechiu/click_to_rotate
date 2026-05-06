"""
clip_sim_plot.py — Generate paper-ready bar chart from clip_sim.csv.

Output: experiments/figures/clip_sim.png — one bar per style, error bars
across input photos, coloured by category.  Hard-baked colours match
the project's PPT palette so the figure looks consistent in the paper.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# Match the project palette (cf. PPT).  Categories that don't appear in
# the CSV simply aren't drawn — no harm.
CAT_COLORS = {
    "photoreal":    "#FF6B6B",
    "cinematic":    "#FF6B6B",
    "scifi":        "#0071E3",
    "fantasy":      "#8B5CF6",
    "modern":       "#F59E0B",
    "classical":    "#F59E0B",
    "minimal":      "#F59E0B",
    "architecture": "#F59E0B",
    "horror":       "#1F2937",
    "retro":        "#10B981",
    "anime":        "#E91E63",
    "illustration": "#E91E63",
    "other":        "#64748B",
}
# Order categories so similar ones group together on the x-axis.
CAT_ORDER = [
    "photoreal", "cinematic",
    "scifi", "fantasy",
    "modern", "classical", "minimal", "architecture",
    "horror", "retro",
    "anime", "illustration",
    "other",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="experiments/outputs/clip_sim.csv")
    ap.add_argument("--out", default="experiments/figures/clip_sim.png")
    ap.add_argument("--include-fallback", action="store_true",
                    help="include rows where stylize fell back (default: drop)")
    args = ap.parse_args()

    df = pd.read_csv(args.csv, comment="#")
    if df.empty:
        print(f"[plot] {args.csv} is empty — nothing to plot.")
        return
    if not args.include_fallback:
        df = df[df["fallback"] == 0]

    # Aggregate per style: mean and std across photos.
    grp = (df.groupby(["style_id", "style_name", "category"])["clip_sim"]
             .agg(["mean", "std", "count"]).reset_index())
    grp["std"] = grp["std"].fillna(0)
    # Stable sort: by category-rank, then by mean within category (high → low).
    grp["cat_rank"] = grp["category"].map(
        {c: i for i, c in enumerate(CAT_ORDER)}).fillna(99)
    grp = grp.sort_values(["cat_rank", "mean"], ascending=[True, False])

    colors = [CAT_COLORS.get(c, "#888") for c in grp["category"]]

    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=150)
    x = range(len(grp))
    ax.bar(x, grp["mean"], yerr=grp["std"], color=colors,
           alpha=0.88, edgecolor="white", linewidth=0.5,
           error_kw={"linewidth": 0.8, "ecolor": "#444"})

    ax.set_xticks(list(x))
    ax.set_xticklabels(grp["style_name"], rotation=42, ha="right",
                        fontsize=9)
    ax.set_ylabel("CLIP-similarity (output ↔ style prompt)")
    ax.set_title(
        "Stylization fidelity per style — CLIP image-text similarity\n"
        f"(N = {grp['count'].iloc[0]} test photos per style; "
        "higher = output more closely matches what the prompt asked for)",
        fontsize=11, pad=12,
    )
    ax.set_ylim(0, max(grp["mean"]) * 1.18)
    ax.grid(axis="y", alpha=0.3, linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Legend by category
    seen = []
    handles = []
    for cat in CAT_ORDER:
        if cat in set(grp["category"]) and cat not in seen:
            handles.append(plt.Rectangle((0, 0), 1, 1, color=CAT_COLORS[cat]))
            seen.append(cat)
    ax.legend(handles, seen, loc="upper right", fontsize=9, frameon=False,
              ncol=2, title="Category")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(args.out, dpi=150)
    plt.close(fig)

    # Also dump a per-category summary table to stdout — handy for the paper.
    summary = (df.groupby("category")["clip_sim"]
                  .agg(["mean", "std", "min", "max", "count"])
                  .round(4).reset_index().sort_values("mean", ascending=False))
    print("\nPer-category CLIP-similarity summary:")
    print(summary.to_string(index=False))
    print(f"\n[plot] Wrote {args.out}")


if __name__ == "__main__":
    main()
