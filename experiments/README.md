# Quantitative experiments

Self-contained scripts that generate paper-ready quantitative figures.
All scripts assume `python server.py` is running on `http://127.0.0.1:8000`.

## Setup (one-time)

```bash
pip install --break-system-packages requests pillow pandas matplotlib \
  scikit-image open-clip-torch
```

Drop **3 indoor test photos** (PNG / JPG) into `experiments/inputs/`. They
become the consistent test set across every experiment so results are
comparable across figures.

## Run order (recommended)

```bash
# 1. CLIP-similarity (28 styles × 3 photos ≈ 15-25 min on Mac M2)
python experiments/runners/clip_sim.py
python experiments/runners/clip_sim_plot.py        # → figures/clip_sim.png

# 2. Pipeline runtime breakdown (30 sec)
python experiments/runners/runtime_breakdown.py
python experiments/runners/runtime_plot.py         # → figures/runtime.png
```

## What each experiment shows

### `clip_sim` — Stylization fidelity

For every (test photo, style) pair, computes the CLIP image-text
cosine similarity between the stylized output and the style's prompt.

**Higher = stylization actually matches what the prompt asked for.**

This is the single most important quantitative figure for the paper —
it directly answers "does my system reliably produce the requested
style?" across all 28 styles.

### `runtime_breakdown` — End-to-end timing

Times each pipeline stage on a single representative input. Outputs a
horizontal bar chart that goes straight into the paper's "Implementation
Details" section.
