# click_to_rotate — Click an Object, Rotate It in 3D

A **single-click → 3D-rotate** demo for stylized indoor scenes. Inspired by
Adobe Photoshop's *Rotate Object* feature (Project Turn Style), but extended
to non-photoreal scenes (Cyberpunk, Ghibli, etc.).

```
You see a stylized image  →  click an object  →  it lifts to 3D
→  drag to rotate  →  commit  →  it bakes back into the scene
```

## Pipeline (5 stages)

1. **Click → Mask** — SAM2 in click-prompt mode (Adobe's segmentation step)
2. **Isolate** — crop, centre, transparent background
3. **Lift to Splats** — image → 3D Gaussian Splats.  **Two paths**:
   * **legacy (`fast` / `full`)** — depth-backproject from the front view.
     Cheap (~3 s) but the splats are isotropic dots and the geometry
     "deforms" when rotated more than ~30°.
   * **v2 multi-view (`medium` / `high` / `max`)** — joint multi-view
     diffusion (ImageDream / MVDream) → per-view normals (Marigold) →
     cross-view pointmap prior (DUSt3R) → differentiable 3DGS optimisation
     with four regularisation terms → optional SDS refinement (SD-1.5 as
     critic).  Slower (3–10 min) but produces clean anisotropic Gaussians
     that hold up under 360° rotation.
4. **Render Preview** — low-res Three.js render in the browser, rotates at 60 fps
5. **Style-Harmonize Composite** — bake the rotated object back into the
   stylized scene.  Two paths, both implemented:
   * **v1** — alpha-feather composite (always works, <50 ms, no model)
   * **v2** — SD-1.5 inpaint on a *seam band* + IP-Adapter style guidance
     from the scene itself.  Object interior and far background stay
     bit-exact; only the seam is regenerated to reconcile lighting and
     palette.  This is the **paper contribution slot** — see
     `pipeline/style_harmonize.py` for the full implementation.

### Quality presets (the dropdown in the UI)

| Preset    | Time on M2 | Pipeline                                                    | When to use            |
|-----------|------------|-------------------------------------------------------------|------------------------|
| `fast`    | 3 s        | depth-backproject only                                      | UI smoke test          |
| `full`    | 60 s       | depth + Zero123-plus back-fill                              | Single-pass demo       |
| `medium`  | 3 min      | ImageDream + 4 reg-terms + GS optim                         | Default for "doesn't deform" |
| `high`    | 5 min      | medium + Marigold normals + SDS refine                      | Recommended for paper figs |
| `max`     | 10 min     | high + DUSt3R pointmap prior                                | Best quality, "max" stability |

## Mac compatibility

Tested on Apple Silicon (M-series). All ML steps support MPS.

| Stage                       | Memory | Time on M2  | Required? |
|-----------------------------|--------|-------------|-----------|
| SAM2-small (click)          | ~600 MB | 0.5–1 s    | Yes       |
| Depth Anything V2 small     | ~400 MB | 0.5–1 s    | Yes       |
| Zero123-plus (back fill)    | ~5 GB   | 15–25 s    | Optional  |
| Style-Harmonize (SD+IP-Adp) | ~6 GB   | 25–40 s    | Optional  |
| Browser GS renderer         | <100 MB | 60 fps     | Yes       |

**Fast path** (SAM2 + depth only): under 3 s end-to-end.
**Full path** (with Zero123 + Harmonize): ~60 s end-to-end.

Both paths work on the same Mac — switch via the *Quality* toggle in the UI.

## Install

```bash
cd click_to_rotate
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The first run downloads SAM2 (~150 MB) and Depth Anything V2 (~400 MB) into
`./cache/`.  Zero123-plus and Stable-Diffusion+IP-Adapter download lazily
on first use of the *Full* quality preset.

## Run

```bash
python server.py
# → open http://127.0.0.1:8000 in your browser
```

The page shows: **upload box → image canvas → quality toggle → 3D viewer**.

## Folder layout

```
click_to_rotate/
├── README.md                this file
├── requirements.txt
├── server.py                FastAPI app, serves static/ + 5 endpoints
├── pipeline/
│   ├── common.py            device, paths, lazy-load helpers
│   ├── click_segment.py     ① SAM2 click → mask
│   ├── object_isolate.py    ② crop / centre / transparent-bg
│   ├── lift_to_splat.py     ③ image → 3D Gaussian Splats (.splat file)
│   ├── render_views.py      ④ optional Zero123-plus back-side fill
│   └── style_harmonize.py   ⑤ composite rotated object back into scene
├── static/                  vanilla HTML+JS frontend (no build step)
│   ├── index.html
│   ├── app.js               click / rotate / commit interaction
│   ├── viewer.js            Three.js point-based GS renderer
│   └── style.css
├── cache/                   model + scratch downloads (gitignored)
└── examples/                drop your stylized PNGs here
```

## Endpoints (for power users)

| Method | Path                  | Body                                 | Returns                      |
|--------|-----------------------|--------------------------------------|------------------------------|
| POST   | `/api/upload`         | image file                           | `{image_id, w, h}`           |
| POST   | `/api/click`          | `{image_id, x, y}`                   | `{mask_png_b64, bbox}`       |
| POST   | `/api/lift`           | `{image_id, mask_b64, quality}`      | `{splat_url, n_points}`      |
| POST   | `/api/harmonize`      | `{image_id, splat_url, view_matrix}` | `{composite_png_b64}`        |
| GET    | `/api/health`         | —                                    | model load status            |

## Provenance

This folder reuses ideas from your `spatial_synthesis` work:
- SAM2 wrapper pattern from `spatial_synthesis/core/segmentor.py`
- Depth Anything V2 wrapper from `depth_pipeline/indoor/02_depth_anything_v2.py`
- 3D Gaussian Splat representation from `spatial_synthesis/core/gaussian_splat.py`

## Limits

* GS-LRM (Adobe's image-to-3D backbone) is **not** included — it requires
  ~16 GB GPU. We use depth+backproject on the isolated object instead, which
  works well because objects have clear boundaries and rich texture (the
  failure mode of scene-level depth is avoided).
* The v2 Style-Harmonize uses SD-1.5 inpaint at 512×512 native resolution
  on a focused crop around the seam — keeps quality high without sending
  the whole scene through diffusion.  IP-Adapter (`h94/IP-Adapter`,
  ~700 MB) is the style anchor; it makes the regenerated seam band
  pick up the scene's stylistic palette without any prompt tuning.
* Default seam band parameters (`dilate=18 px, erode=4 px, feather=5 px`)
  were chosen for 1024-ish stylized renders; tune in
  `_diffusion_harmonize` for very small / very large objects.
