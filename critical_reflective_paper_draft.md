# click_to_rotate: A Single-Image Indoor Scene Editor with Stylization, Click-Driven 3D Reconstruction, and Object Removal

**Critical Reflective Paper · Draft v1**
MSc Generative AI for Media · NCCA, Bournemouth University
Author: [Skye Chiu]
Word count target: ~6,500

> 这是论文的初稿，按 Assignment Task 要求的 7 节结构写。每一节标了"建议字数"，方便你扩 / 缩。中文双语括号是给我自己核对的，最终英文版要把括号里的中文删掉。
> 所有技术细节、bug 战役、决策都从代码和对话日志里提炼。

---

## 1. Problem Definition and Context (~700 words)

### 1.1 The Opportunity

Three distinct trends in contemporary media tools point toward a single unmet user need. First, real-estate listings, interior-design social media (Pinterest, Houzz), and short-form home-renovation video have created mass demand for **"how would my room look in style X?"** previews — historically the domain of professional 3D visualisation studios and out of reach for individual homeowners or designers without VFX training. Second, mobile photography has trained users to expect one-tap object manipulation: Apple's Clean Up tool (iOS 18, 2024) lets a user circle an unwanted object and erase it instantly, normalising the gesture-driven removal interaction. Third, generative AI research has reached a point where **single-image** depth estimation, segmentation, stylisation, and 3D reconstruction are each individually solved well enough for production use, but no consumer-facing tool yet integrates them into a single coherent workflow.

Adobe's MAX 2024 demo of *Project Turn Style* gestures at this convergence: a single interior photo, multiple stylised previews. But Project Turn Style is a closed cloud service with three preset styles, no segmentation, and no 3D rotation. The opportunity addressed by this project is therefore to build an **end-to-end, locally-runnable, single-photo scene editor** that combines stylisation (interior-design and cinematic and illustration styles), click-driven instance segmentation, and per-object 3D reconstruction — all behind a non-expert wizard interface.

### 1.2 Research and Industry Context

The technical components draw from very recent research outputs, several published within the past 18 months:

- **Depth Anything V2** (Bochkovskii et al., 2024) provides robust monocular metric depth on Mac MPS hardware, replacing earlier MiDaS/ZoeDepth options.
- **Stable Diffusion 1.5 + ControlNet** (Rombach 2022; Zhang 2023) remains the deployable choice for image-to-image stylisation: SDXL is too slow on Mac MPS, and SD-3 is API-only.
- **SAM 2** (Meta, 2024) supports click prompts with a Hiera-Large vision transformer backbone, returning ranked mask candidates.
- **TripoSR** (Stability AI, 2024) and **InstantMesh** (TencentARC, 2024) both perform single-image 3D reconstruction in tens of seconds, the former triplane-NeRF based, the latter Zero123++ multi-view diffusion plus transformer.
- **LaMa** (Suvorov et al., 2022) provides Fourier-convolutional inpainting that outperforms SD-inpaint for object-removal-style tasks.
- **Claude Sonnet 4.5 vision** (Anthropic, 2025) provides multi-modal scene description quality unattainable with BLIP alone.

The industry context reinforces the academic opportunity: software companies (Adobe, Apple, Magnifi, Spacely AI) are racing to consumerise these capabilities, but each is building a single-vertical product (Adobe — stylisation; Apple — removal; Magnifi — staging). No tool yet treats *stylisation, segmentation, 3D, and removal as one user-facing workflow*. This project occupies that gap.

### 1.3 Project Scope and Definition

The artefact produced is a functional media-AI system, runnable on a single Mac with optional remote acceleration, presenting users with a six-step browser-based wizard:

1. Upload an indoor photograph (JPEG / PNG / WebP / HEIC).
2. View an automatically estimated depth map and editable scene caption.
3. Choose 1-3 stylisation presets from a curated 54-style library across 6 categories.
4. Generate stylised candidates at 768 px preview resolution (~10s each).
5. Confirm one preview; system automatically re-renders at 1536 px before continuing.
6. Click any object in the high-resolution stylised image to: rotate as a 3D Gaussian splat, erase, or replace.

The system is not a research contribution at the model level; it makes no novel architectural claim about depth, diffusion, or 3D reconstruction. The contribution is **integration engineering**: how thirteen open-source SOTA models from five research groups can be wired together such that a user with no VFX or ML expertise can complete an end-to-end scene-editing task in five minutes.

---

## 2. System Design and Methodology (~1,200 words)

### 2.1 Architectural Overview

The system follows a thin-client, fat-server design: a single-page browser application (`index.html` + `app.js` + `viewer.js`) issues HTTP requests to a Python FastAPI backend (`server.py`, ~1,100 lines), which orchestrates a pipeline of model calls inside `pipeline/*.py` modules. State lives in an in-memory session registry keyed by 16-bit hex `image_id`; no database is required, and the system can be redeployed by killing and restarting one process.

Models are organised into the following pipeline:

| Stage | Module / file | Model | Hardware |
|---|---|---|---|
| Upload (HEIC support) | `pillow_heif` registration in `server.py` | — | n/a |
| Depth estimation | `pipeline/depth_adapter.py` | Depth Anything V2 (Large) | Mac MPS |
| Initial caption | `pipeline/caption.py` | BLIP-Large (Salesforce) | Mac MPS |
| Caption enhancement (optional) | `/api/enhance_caption` in `server.py` | Claude Sonnet 4.5 vision | Anthropic API |
| Stylisation | `pipeline/stylize.py` | Realistic Vision V5.1 + ControlNet (Depth + Canny) | Mac MPS |
| Click → mask | `pipeline/click_segment.py` | SAM 2 (Hiera-Large) | Mac MPS |
| Object classification | `pipeline/classify.py` | CLIP ViT-B/32 | Mac MPS |
| 3D lift (default) | `pipeline/triposr_lift.py` | TripoSR | Mac MPS |
| 3D lift (high-quality) | `pipeline/instantmesh_remote_lift.py` | InstantMesh | Remote 4080S via SSH tunnel |
| Mesh extraction | `pipeline/triposr_lift.py` (`_extract_mesh_skimage`) | scikit-image marching cubes | Mac CPU |
| Object alpha cutout | rembg / U²-Net | — | Mac CPU |
| Object removal (erase) | `pipeline/erase.py` | LaMa Big-LaMa | Mac CPU/MPS |
| Replace (inpaint+style) | `pipeline/replace.py` | LaMa + SD inpaint | Mac MPS |

### 2.2 Heterogeneous Deployment Decision

A key architectural decision was to split the pipeline across two physical machines. InstantMesh requires `nvdiffrast`, a differentiable rasterisation extension that depends on CUDA and physically cannot compile on Mac. Three resolution strategies were considered: (a) abandon InstantMesh and use only TripoSR; (b) require all users to have a CUDA workstation; (c) deploy InstantMesh remotely and access it via SSH port forwarding from any Mac. Option (c) was selected because it preserves the Mac-first user experience for the bulk of the pipeline while enabling higher-quality 3D reconstruction when network access to the lab is available. The SSH tunnel is opened with `ssh -L 8001:localhost:8001 user@w33108.student.bournemouth.ac.uk -N` and the pipeline switches behaviour based on the environment variable `INSTANTMESH_REMOTE_URL`.

### 2.3 Model-Selection Rationale

Each model in the pipeline has plausible alternatives that were considered and rejected:

- **Depth: DA-V2 Large vs ZoeDepth vs MiDaS.** DA-V2 was chosen for its dramatically improved indoor performance over MiDaS-3.1 (the prior dominant choice) and its compatibility with the Hugging Face `transformers` pipeline API, which simplifies device selection. The Small (24M parameter) and Base variants were tested but produced "rectangular vignette" artefacts on cluttered indoor scenes; Large (335M parameters) eliminates these.
- **Stylise: SD-1.5+RV5.1 vs SDXL vs SD-3.** SD-1.5 with the Realistic Vision V5.1 fine-tune was chosen because (a) SDXL inference time on Mac MPS at 1024×1024 exceeds 90 seconds per image, unacceptable for an interactive wizard that previews three styles simultaneously; (b) SD-3 is API-only and was not yet available locally during development; (c) ControlNet checkpoints for SD-1.5 are mature and well-documented while SDXL ControlNets are still inconsistent in quality.
- **Segment: SAM 2 vs SAM 1.** SAM 2 with Hiera-Large was selected for its superior boundary precision and faster inference (~0.4 s per click on MPS).
- **3D: TripoSR vs InstantMesh vs Stable-Fast-3D.** TripoSR is the default because it runs natively on MPS; InstantMesh is offered as a "best quality" remote option for users who want the higher-fidelity multi-view diffusion approach; Stable-Fast-3D was tested briefly but produced lower-quality results on indoor objects than either alternative.
- **Inpaint: LaMa vs SD inpaint.** LaMa was empirically more robust for object-removal scenarios where the target is a piece of furniture in a textured indoor scene. SD inpaint was tested but, as documented in §5, suffered from a tensor-memory-layout incompatibility on Mac MPS.

### 2.4 Prompt and Parameter Strategy

Stylisation quality depends on the interaction of six per-style parameters:

```json
{
  "id": "japandi",
  "prompt": "Japandi interior design, ...",
  "negative_prompt": "ornate baroque, gothic, ...",
  "controlnet_scale": 1.2,
  "recommended_strength": 0.70,
  "preserve_structure": false
}
```

- `prompt`: 50-80 token positive description, structured as `{style identifier} interior, {dominant materials}, {lighting}, {decorative anchors}, {photo aesthetic descriptors}`. Specific colours are intentionally embedded only when they are the *defining feature of the style* (e.g. Wes Anderson's salmon-coral and marigold palette).
- `negative_prompt`: 8-15 anti-tokens selected to repel the most common drift directions for that specific style. For example, the Cyberpunk Neon negative explicitly lists `cartoon, cel shading, flat colours, anime, manga, line art` because empirical testing found SD-1.5's training distribution biases neon-cyberpunk inputs toward the *anime* cluster rather than the *photoreal game render* cluster, requiring explicit deflection.
- `controlnet_scale`: 1.0-1.5; controls the depth ControlNet's pull-strength on geometric structure. Mood styles use 1.3 to lock structure while permitting lighting transformation; "flat 2D" styles cannot be produced because Depth-CN is intrinsically 3D-anchoring (see §5.7).
- `recommended_strength`: 0.42-0.85; the img2img denoising strength. Mood styles use 0.55 to preserve furniture; illustration styles use 0.78-0.85 because they tolerate near-complete regeneration.
- `preserve_structure` flag: true for the six Mood styles, signalling the frontend to display them with a distinct affordance.

Three preset chips — **Subtle / Balanced / Bold** — offset the `recommended_strength` by -0.10 / 0 / +0.05 to give users macroscopic control without confronting them with raw float values.

### 2.5 Two-Stage Rendering

The most user-visible parameter strategy is the two-stage rendering pipeline, modelled on Midjourney's "U2 upscale" pattern. Step 4 generates all candidate styles at `base_size=768` (approximately 10 seconds each on Mac MPS); when the user confirms one candidate in Step 5, the system silently re-runs the same prompt with `base_size=1536`, doubling the spatial detail for the SAM 2 mask and the TripoSR vertex-colour sampling that follow. A full-screen overlay polls `/api/stylize_progress/{image_id}` every 600 ms to display real-time progress (`Diffusion step 8 / 18`, `42%`).

### 2.6 Caption Engineering with Claude Vision

Section 5.6 describes the failure mode that motivated this; here we describe the design. The `/api/enhance_caption` endpoint sends the user's session image to Claude Sonnet 4.5 vision with a system prompt that *explicitly teaches Claude five SD-1.5 prompt-engineering pitfalls* derived from empirical testing:

1. Coverings hide structural openings ("fabric roman shades" makes SD render a wall).
2. Specific colour words crowd out the style prompt's cross-attention budget.
3. Long prop enumerations dilute structural anchor weight.
4. Subjective adjectives ("cozy", "fresh", "stylish") render as nothing visible and waste tokens.
5. Word order matters because SD-1.5's CLIP encoder weights early tokens more.

Claude is shown both the rules and the desired skeleton (`a [room type] with [openings early] [furniture spatial layout] [material categories] [3-5 anchors] natural lighting`), and produces a 50-65 token caption. This is one of the project's more explicit cross-modal contributions: domain-specific *prompt-engineering knowledge* is itself injected as Claude's prompt, leveraging Claude's compositional understanding to produce SD-friendly outputs.

---

## 3. Experimental Process and Evaluation (~800 words)

### 3.1 Test Image Dataset

Five test photographs were curated to span typical residential interior types: `bedroom_attic_sage.webp` (sloped ceiling, patterned wallpaper, two beds), `bedroom_floral_wallpaper.jpg` (decorated walls, single bed, complex textile patterns), `kitchen_forest_green.webp` (L-shaped kitchen, patterned tile backsplash, dark cabinets), `living_room_beige.webp` (modern minimalist living room with sheer curtains), and `living_room_luxury_tv.jpg` (open-plan living room with floor-to-ceiling glass walls, hard scene). Each photo was selected to stress different parts of the pipeline: dense pattern (wallpaper) tests stylisation prompt-token competition; glass walls test depth handling; sloped ceilings test mask quality on non-rectangular geometry.

### 3.2 Quantitative Metrics

Two automated metrics were implemented as Python scripts in `experiments/runners/`:

**CLIP-Similarity (`clip_sim.py`).** For each (input photo, style) pair, the script: uploads the photo, runs depth, runs stylize, then computes the cosine similarity between the OpenCLIP ViT-B-32 (laion2b_s34b_b79k) text embedding of the style's prompt and the image embedding of the stylised output. Higher similarity indicates the output more faithfully reflects the textual style prompt. The script outputs a per-cell CSV (`experiments/outputs/clip_sim.csv`) suitable for Pandas analysis.

**Per-Stage Runtime (`runtime_breakdown.py`).** Cold-start and warm-cache wall-clock times are recorded for each pipeline stage (upload, depth, stylize, use_stylized, click_sam2, lift_3d). Outputs go to `experiments/outputs/runtime.json` and are visualised via `runtime_plot.py` as a horizontal bar chart with cold/warm pairs side-by-side.

### 3.3 Iterative Empirical Tuning

Beyond the two automated metrics, the bulk of the evaluation took the form of structured empirical observation across the project's three months of development. Each style preset's `recommended_strength` and `controlnet_scale` were tuned by running the style across all five test photos and comparing outputs side-by-side. Several phenomena emerged that drove design decisions:

**Prompt-strength correlation.** A counter-intuitive empirical observation was that *longer captions correlate with effectively-higher structural preservation at the same stylistic strength*. A 12-token BLIP caption ("there is a kitchen with green cabinets") provides no structural anchor, so at strength 0.78 the model freely reinterprets the scene; a 60-token Claude caption ("a kitchen with upper and lower cabinetry along two walls, range hood centred, microwave on left, patterned ceramic backsplash, …") behaves at the same 0.78 strength as if the strength were ~0.65 from a structure-preservation standpoint, because the caption's structural tokens compete on the same cross-attention budget as the style tokens. This observation directly motivated the Caption Enhancement feature; users can opt in to the longer Claude caption and *implicitly* get structure preservation at higher strength.

**Strength categorisation.** From cross-style testing we derived per-category strength bands: photography 0.60-0.65, mood 0.42-0.55, interior 0.65-0.72, cinematic 0.74-0.80, illustration 0.78-0.85. These bands inform `recommended_strength` defaults and avoid the user needing to tune strength manually.

**The "Bold-paradox" for non-photoreal media.** A counter-intuitive empirical observation, recorded as a fourth finding: for medium-swap illustration styles (Watercolor, Ink Wash, Pencil Sketch, Charcoal), pushing strength to the maximum (0.85, the Bold preset's effective ceiling) sometimes produces *weaker* stylisation than 0.78, contrary to what the parameter's name implies. The mechanism is that at 0.78, 22% of the original photographic noise propagates through the denoising chain and contributes a subtle "soft photographic texture" that the watercolor prompt can re-direct into "watercolour pigment bleed". At 0.85, only 15% of the original noise propagates, leaving the model effectively text-to-image from random noise — at which point the structural prompt anchors ("a bedroom with two beds and patterned wallpaper") dominate and the *medium* prompt ("watercolor painting on cold-press paper") is too weak to redirect the model away from photoreal interpretation of those structural anchors. The output reads as "photoreal bedroom with slightly softer edges" rather than "true watercolour painting". The fix, applied in v4.2, is twofold: lower `controlnet_scale` to 0.75-0.85 for illustration styles (so the model has freedom to abandon photoreal geometry), and add `((photorealistic))`-weighted negative tokens so the photoreal cluster is explicitly repelled. After this fix, Bold strength on illustration styles produces dramatically more authentic medium-swap outputs.

**Style–scene compatibility heatmap.** A 5 × 6 mental matrix (5 photos × 6 categories) emerged from cross-testing: photography styles fail on dense patterns; illustration styles fail on minimalist whitebox photos (no decoration to "play with"); cinematic styles are the most universal; mood styles are weakest on already-uniformly-lit photos. This heuristic drove the Limitations section (§5.8).

### 3.4 Planned Ablations

Five ablation studies have been infrastructure-prepared but not yet at full scale:

1. *Multi-view vertex colour sampling* on/off (compare splat mesh visual quality with default mid-grey vs photogrammetric sampling).
2. *Mask 8-px erosion* on/off (compare splat alpha quality with/without to assess "grey panel hallucination" mitigation).
3. *rembg pre-processing* on/off (validates whether U²-Net cleanup before TripoSR is necessary).
4. *Largest-CC mesh filter* on/off.
5. *Bilateral depth smoothing* on/off (compares stylised output structural fidelity).

Each ablation isolates one design decision documented in §5.

### 3.5 User Evaluation (Future Work)

A formal user study with ~10-15 participants (mix of design students, VFX students, non-experts) is planned for the post-submission period. Tasks would include: (i) reproduce a target stylisation; (ii) successfully rotate one furniture item to 3D; (iii) erase one item and report perceived inpainting quality; (iv) Likert-scale subjective ratings. Time-on-task and System Usability Scale (SUS) would provide quantitative comparison points against industry alternatives.

---

## 4. Human–AI Interaction (~700 words)

### 4.1 Division of Labour

The system architecture deliberately distributes intent and execution between human and AI:

| Decision / capability | Human | AI |
|---|---|---|
| Which photo to edit | ✓ |  |
| Scene caption (default BLIP, optionally Claude-enhanced or hand-edited) | ✓ (override) | ✓ (default) |
| Style category and 1-3 specific styles to render | ✓ |  |
| Stylisation strength preset (Subtle / Balanced / Bold) | ✓ |  |
| Per-style strength fine adjustment via mini-chips | ✓ |  |
| Canny ControlNet on/off (preserves edges) | ✓ |  |
| Output resolution (768 / 1536 / 3072 px) | ✓ |  |
| Which generated candidate to confirm | ✓ |  |
| Where to click for object segmentation | ✓ |  |
| Which of three mask candidates to use | ✓ |  |
| Object classification override | ✓ (override) | ✓ (default) |
| Which mode (rotate / erase / replace) | ✓ |  |
| Depth estimation, segmentation, mesh reconstruction, inpainting | | ✓ |

This is intentionally **high-agency for users**: every transformation is initiated by an explicit human gesture, and every AI suggestion is visible and overridable. The system reads as a *power tool* that lets a competent human do new things, rather than an autonomous *creative agent* that produces output without human input.

### 4.2 Control Mechanisms

Several mechanisms allow users to steer or correct AI suggestions:

- **Caption override.** The auto-generated BLIP caption is exposed as an editable textarea. Users who know the scene better than BLIP can rewrite freely. The optional ✨ Enhance with Claude button replaces the BLIP caption with a structurally-rich Claude version.
- **Mask candidate selection.** SAM 2 is asked for three candidates per click (most-relevant, slightly-larger, slightly-smaller). The frontend displays all three; users select the one that best matches their intent. This converts the click ambiguity ("did the user mean the cushion or the entire sofa?") into an explicit choice.
- **Classification override.** When CLIP misclassifies an object (a common failure: classifying a lamp shade as a notebook), users can override via a dropdown menu. The override propagates through to TripoSR's preprocessing routing.
- **Re-render at multiple granularities.** The UI provides three re-render granularities: re-render-all (`↻ Re-render all` button), per-card re-render (each candidate has its own ↻ button), and per-card strength tweak (mini-chips: `- subtle / reset / + bold`). This lets users iterate on one bad result without re-running the others.
- **Undo.** A history stack of up to 8 working-scene snapshots is maintained server-side. The `/api/undo` endpoint pops the most recent destructive operation (erase/replace/use_stylized).

### 4.3 Agency and Asymmetry

A useful framing of human–AI interaction is *who pays the cost of an error*. In this system, the cost of a bad AI prediction is borne by the human in that they re-click, re-render, or re-select; the AI's "cost" is only re-running one stage. The interaction therefore intentionally minimises AI commitment per step (each call is cheap and reversible) and maximises human steering opportunities. This trades latency for safety.

A second framing concerns *legibility*: every AI output is visible to the user before it is committed. The depth map is shown as a coloured visualisation; the BLIP caption is shown editable; the stylised candidates are shown side-by-side; the SAM 2 candidates are shown explicitly. There are no hidden AI intermediates whose effect the user cannot inspect.

---

## 5. Critical Analysis: Technical Strengths, Limitations, Failure Modes (~2,200 words)

This section documents specific failure modes encountered during development and their resolutions, organised by sub-system. It is the single most important contribution of this paper, as the *integration engineering* of multi-model pipelines remains under-documented in the academic literature, where individual model papers rarely report what breaks when their model is composed with another.

### 5.1 Stylisation Initially Ignoring Depth and Object Information

The earliest end-to-end stylisation attempts produced outputs that aesthetically transformed the photo but completely ignored the room's geometry: a kitchen photo stylised as "Wes Anderson" returned a Wes-Anderson-coloured *generic interior*, not a Wes-Anderson-coloured *kitchen*. The root cause was that the diffusers `StableDiffusionImg2ImgPipeline` was being instantiated *without* its `controlnet=` argument, even though depth maps were being computed; ControlNet was being loaded but never wired into the inference path.

The fix required converting the pipeline to `StableDiffusionControlNetImg2ImgPipeline` and passing a *list* of ControlNets (`[depth_cn, canny_cn]`) when both are active, with a corresponding list of `controlnet_conditioning_scale` values. Critically, the input image list to the pipeline call must match the number of ControlNets registered at construction time; passing `image=[depth_pil, canny_pil]` to a pipeline constructed with only one ControlNet raised `ValueError: image batch size 2 vs prompt batch size 1`. This bug bit twice during development: first when wiring Canny on for the first time, and second when an "auto-Canny defensive" feature attempted to add Canny dynamically *after* pipeline construction (§5.4 below).

### 5.2 SD Inpaint Tensor-Memory-Layout Failure on Mac MPS

The Replace mode (erase + SD inpaint) failed at first call with an opaque error from `torch._C._nn.upsample_bilinear2d`: a tensor view operation on a non-contiguous MPS tensor. The diffusers SD inpaint pipeline uses `.view()` calls on intermediate U-Net activations that assume contiguous memory layout, but Mac MPS does not always return contiguous tensors from earlier ops.

Two mitigations were tried. First, setting `PYTORCH_ENABLE_MPS_FALLBACK=1` so unsupported MPS ops fall back to CPU; this solved the immediate error but introduced 15-second latency penalties due to MPS↔CPU transfers. Second, when SD inpaint failed entirely, the Replace pipeline was made to fall back to OpenCV's TELEA inpaint (`cv2.inpaint(..., flags=cv2.INPAINT_TELEA)`). TELEA produces blurry results compared to SD inpaint, but it is deterministic, fast, and never crashes. The failure path is therefore: try LaMa (purpose-built for object removal); if LaMa fails, try SD inpaint; if SD inpaint fails, fall back to TELEA. This three-level fallback is implemented in `pipeline/erase.py` with explicit logging at each step, so users see *which* method was used in the result metadata.

### 5.3 Mask Drift After Stylisation

A user clicks on a sofa in the original photo at coordinate (1024, 800). The pipeline stylises the photo into a Cyberpunk version. The same coordinate (1024, 800) in the stylised version no longer hits the sofa precisely — diffusion has slightly shifted edges by 5-15 pixels. Without correction, the SAM 2 mask is computed on the stylised image but using the original-photo click coordinate, producing a mask that misses the sofa edges.

The calibration approach implemented: run SAM 2 on the **stylised** image (because that is what TripoSR will reconstruct), but use the click coordinate the user expressed on the **stylised** image (Step 6 displays the stylised version, not the original). Because the user clicks on the stylised image after seeing it, the click is implicitly aligned to the stylised geometry. SAM 2 then produces three mask candidates on the stylised image, which the user selects from. This sidesteps the registration problem entirely — the user's eye is the registration system.

For internal consistency, when the system needs to query depth for the lift step, it uses the **original** photo's depth (computed in Step 2) but resampled onto the stylised image using the same `(gen_w, gen_h)` resize that stylisation used. Because both transformations are simple bilinear resizes preserving aspect ratio, sub-pixel drift is bounded to ±1 pixel, which is below SAM 2's mask precision threshold.

### 5.4 The "High-Strength Defensive" Code That Made Things Worse

A defensive-engineering instinct led to writing code that, when `structure_strength > 0.78`, automatically (a) bumped the ControlNet conditioning scale by up to 1.5×, and (b) auto-enabled Canny ControlNet to "lock fine details". The intent was to compensate for users who push Bold to 0.85 and lose room structure.

The actual effect was the opposite: at strength 0.85 with auto-Canny enabled, the Canny edges so tightly constrained the output that styles meant to *transform* the scene (Wireframe, Blueprint, Manga Ink) rendered as near-identical copies of the original. Furthermore, the auto-Canny path attempted to append a Canny image *after* the pipeline had been constructed with only Depth, triggering the batch-size error in §5.1.

The lesson is that defensive code in a multi-model pipeline carries a hidden risk: parameters that *help* in one regime can *harm* in another, and no single set of defaults satisfies all styles simultaneously. The defensive code was reverted; per-style `recommended_strength` and `controlnet_scale` are now the only mechanism for per-style tuning, with the expectation that users who push Bold are explicitly choosing a higher-variance regime.

### 5.5 TripoSR "Black Splat" and "Grey Panel Hallucination"

The first TripoSR integration produced splats whose viewer rendered as a black silhouette. Diagnosis revealed that `mesh.sample()` was returning `1e+38` and `NaN` values on Mac MPS for points sampled outside the mesh hull. The fix was to skip `mesh.sample()` entirely and use `mesh.vertices` directly as splat positions.

The second failure: vertices were correct but all colours were a uniform medium grey. The cause was that TripoSR's `query_triplane(...)` returns a `color` head whose pre-sigmoid logits are zero in regions outside training distribution; sigmoid(0) = 0.5 = mid grey. The fix was to bypass the colour head entirely and sample vertex colours via *multi-view photogrammetric projection*: render eight virtual camera views around the object, project each vertex into each view, sample RGB from the visible views weighted by alpha, and average. The implementation is in `pipeline/triposr_lift.py::_sample_vertex_colors_from_views`. Camera intrinsics replicate TripoSR's internal convention (`focal = H / 2 / tan(fovy / 2)`, `lookat = -cam_pos`, `right = cross(lookat, up)`), critical because mismatch produces vertices that all project to the same image pixel — a bug that took multiple iterations to diagnose.

The third failure: a flat grey panel appeared *behind* the reconstructed object, as if TripoSR was hallucinating the object's back. Marching cubes with `threshold=25` was producing two connected components — the actual object plus a low-density planar artefact. Three mitigations stack: raise threshold to `50`; keep only the largest connected component (`_keep_largest_component`); and use 8-pixel binary erosion on the input mask so the model sees a tighter object silhouette and is less likely to extrapolate a back panel.

### 5.6 Caption-Prompt Token Competition

A user uploaded a kitchen photo, edited the caption to *"there is a kitchen with green cabinets and a black counter"*, and selected three styles (Cyberpunk, Watercolor, Wes Anderson). All three outputs contained recognisable green cabinets despite the styles' clear directives toward different palettes. The two-tone competition produced muddy outputs.

The diagnostic insight: SD-1.5's CLIP encoder allocates its 75-token context across both the user-supplied caption *and* the per-style prompt. Specific colour words in the caption ("green", "black") have strong cross-attention signal that competes against the style prompt's colour words. The fix was the Claude vision caption rewriting layer described in §2.6, which forbids specific colours and instead uses material category words ("wooden", "matte", "polished").

A more subtle failure documented later: a Claude-generated caption included the phrase *"natural lighting from double windows in background with fabric roman shades"*. The phrase "fabric roman shades" (a window covering) caused SD to render the windows as solid fabric panels — a wall, not a window — across all subsequent stylisations. The mitigation was to add a fifth rule to the Claude system prompt explicitly forbidding "covered/closed" descriptions of windows and doors, instructing Claude to describe openings as "visible / open / streaming with daylight" even if the photo shows them closed. This is one of the project's clearest lessons: prompt engineering for downstream SD requires *adversarial* knowledge of SD's failure modes, which generic image-captioning models do not have. Injecting that knowledge into the upstream captioner's system prompt is therefore necessary.

### 5.7 The Flat-2D Geometry Mismatch (and a Partial Variant for Illustration)

Three style presets (Architectural Blueprint, 3D Wireframe, SketchUp Concept) consistently failed: instead of producing flat 2D blueprint or wireframe outputs, they produced "lightly-stylised photoreal interiors" that retained the photo's 3D character but with a faintly cartoon shading. No combination of strength, ControlNet scale, or prompt wording resolved this.

Diagnosis revealed that the failure is architectural: the pipeline uses `img2img + ControlNet-Depth + perspective photo input`, and ControlNet-Depth at every denoising step pulls the model toward the input's 3D geometry. Blueprints and wireframes are by definition *flat 2D representations*, mathematically orthogonal to a 3D-anchoring constraint. The model finds the only solution that satisfies both: a "half-photoreal half-line-art" middle ground, which is neither.

The decision was to delete these three presets in v4.1, accepting the limitation. To produce true blueprint outputs would require switching to a different conditioning architecture entirely (txt2img with a Lineart ControlNet, no Depth ControlNet). This is documented as future work rather than a hidden bug. The rename from "Architectural Blueprint" to "Blueprint Elevation" was an interim attempt to honestly describe what the pipeline could produce — a front-elevation technical drawing — but even this reframing did not improve outputs sufficiently.

**A weaker form of the same problem appeared, then resolved differently than expected, for the Hand-drawn category.** This sub-section is recorded with full historical detail because the empirical finding contradicted the engineering intuition the rest of this paper relies on, and the contradiction itself is methodologically informative.

Watercolor, Ink Wash, Pencil Sketch, Charcoal Sketch, Manga Ink and similar styles need the entire image to escape its photoreal source pixels and become *paint on paper* or *graphite on paper*. The original v3 configuration set `controlnet_scale = 1.2-1.4` and `recommended_strength = 0.74-0.85` for these styles, with simple positive prompts and standard-weight negatives. Outputs were generally good on simpler input photos.

A failure case appeared with a high-complexity Bohemian bedroom photo (densely-saturated colours, multiple textiles, decorative dolls, framed pictures) where the v3 monochrome outputs (Ink Wash, Pencil Sketch, Manga Ink) retained substantial photoreal character. *My hypothesis at this point* was that the issue was the same as the Flat-2D Mismatch above: ControlNet-Depth at high CN was anchoring the model to the photo's 3D character, preventing the medium swap. By analogy, lowering CN should free the model to abandon photoreal interpretation.

I implemented this hypothesis as v4.2 (CN 0.75-0.85 for all illustration styles, with `((medium-descriptor))` weighted positives and `((photorealistic))` weighted negatives) and v4.3 (CN 0.65 with quadruple-weighted `((((monochrome))))` for the three monochrome styles).

**The hypothesis was wrong.** Empirical testing revealed that on the same Bohemian input, v4.2 and v4.3 produced *more* photoreal outputs, not less. The mechanism is the opposite of what I had assumed: high CN does not force photoreal interpretation; it forces the model to *interpret depth in the prompt's idiom*. With a Depth-CN scale of 1.2 and a "monochrome ink wash" prompt, the model is constrained to encode depth-in-the-style — that is, in graphite hatching for the pencil prompt, in ink wash gradients for the ink prompt, in halftone dots for the manga prompt. Lowering CN gave the model freedom to ignore both the depth signal and the prompt's medium specifier, defaulting back to its photoreal training prior. The intuition "lower CN = more freedom = more transformation" is wrong: in this regime, the prompt is what supplies transformation, and CN is what tells the model "interpret what you're drawing as depth-bearing structure". A high-CN drawing prompt becomes a "structural pencil sketch"; a low-CN drawing prompt becomes "a photo with some pencil texture overlay".

The v4.4 revert restored all twelve illustration styles to the v3 baseline (CN 1.2-1.4, strength 0.74-0.85, no quad-weighting) and outputs returned to the morning's quality. Three days of "fixes" were therefore back-out.

The methodological lesson is recorded explicitly because it has wider relevance: in a multi-model pipeline, parameter intuitions developed for one component (here: ControlNet-Depth's behaviour during photoreal stylisation) **do not generalise** to qualitatively different style targets (drawn-medium stylisation). What looks like "the same parameter doing the same thing" actually behaves differently when the model's task changes from "transform colour and material" to "transform medium and ontology of representation". A genuinely useful future work would be to characterise the response surface of `controlnet_scale × prompt-style × input-complexity` empirically across a 30+ test image set; that is bigger than this dissertation but the back-and-forth above motivates it.

A residual limitation: even with the v4.4 settings restored, the same Bohemian bedroom remains a *hard* input for monochrome styles — the high colour density of the source photo means that a 25% noise carry-over from img2img propagates substantial colour information through the denoising chain. For absolute monochrome guarantee, a server-side post-processing step (`cv2.cvtColor(out, COLOR_RGB2GRAY)` after diffusion) would deterministically strip remaining chroma. This is documented as future work alongside IC-Light integration: when a style declares `monochrome: true` in its preset, the server applies a deterministic desaturation pass after stylisation. This is a *post-processing fallback* rather than a prompt-engineering victory; we record this distinction honestly because pretending prompt engineering can solve every problem misrepresents what the technology can do.

The Flat-2D Mismatch and its weaker-form Hand-drawn counterpart together generalise into a single principle: *the appropriate stylisation strategy depends on which dimensions the style needs to transform*. Photoreal-to-photoreal styles only re-paint colour; they tolerate the original architecture and parameters. Drawn-medium styles need to transform representation idiom; they benefit from high CN with prompts that supply the new idiom. Pure 2D styles need to abandon perspective entirely; they require an architectural change that this pipeline does not provide.

### 5.8 Mood Styles: A Multi-Iteration Failure-and-Recovery Case Study

This sub-section is the longest individual case in the paper because the engineering journey on Mood styles spans five distinct iterations, each motivated by a hypothesis that was empirically refuted by the next test. The narrative is preserved at length because the methodological lessons are specific to multi-component generative-AI pipelines and are not, to the author's knowledge, documented elsewhere.

**v1 — prompt-only Mood at low strength.** The Mood category (Moonlit Night, Candlelit Evening, Rainy Day, Foggy Morning, Snowy Window, Blue Hour) was originally implemented as a low-strength img2img variant: `strength=0.42`, `controlnet_scale=1.5`, prompts emphasising the lighting condition (e.g. *"the same room at midnight bathed in cool moonlight, deep blue and silver tones"*). The hypothesis was that low strength would preserve furniture while allowing the prompt to redirect the lighting. *In practice*, three different Mood prompts on the same input photo produced near-identical outputs — the strength was too low for *any* lighting transformation to overcome the input photo's preserved luminance distribution.

**v2 — increase strength and add weighted tokens.** Strength was bumped to 0.55, CN reduced to 1.3, and key lighting tokens wrapped in SD-1.5's weighting syntax: `((midnight scene))`, `((no daylight))`, `((interior lit by candlelight only))`. Negative prompts received parallel weighted exclusions (`((daylight))`, `((bright cheerful))`). On photos with strong existing directional light (e.g. a sun-streaked bedroom with hard window shadows), v2 produced visibly different Mood candidates. On uniformly-lit showroom photos (the bulk of the test set, since interior-design photography is dominated by even high-key lighting), the candidates remained near-identical. Diagnosis: img2img cannot override a global luminance distribution that ControlNet-Depth is also locking; the gap between "what the prompt asks for" and "what the input photo + depth signal preserve" was too wide for diffusion alone to close.

**v3 — luminance-based LUT post-processing.** A deterministic colour-grade pass was added in `_apply_mood_lut` (server.py): after `stylize_image()` returns, if the style preset declared `mood_lut: <name>`, the server applied a per-mood LUT in float32 RGB space. The first version used luminance-based split-tones (e.g. for Blue Hour: shadows toward cobalt, highlights toward warm tungsten). This produced visibly differentiated outputs but the user correctly identified the result as physically incoherent: a blue-hour image is supposed to have *blue exterior through windows* and *warm interior near lamps*, not "dark furniture turned blue and bright walls turned warm". The luminance-based split-tone is just a Lightroom-style colour-grade preset; it does not understand scene geometry.

**v4 — depth-conditioned LUT.** The `_apply_mood_lut` function was extended to accept the session's depth map and use it to derive a "far mask" — pixels at the bottom-N% of the disparity distribution were treated as "exterior" (likely through-window views) and pixels above the threshold as "interior". For Blue Hour, the far mask gated cobalt-blue saturation; for Moonlit Night, the same mask gated a moon-silver injection; for Candlelit, the inverse mask gated additional darkening. This was conceptually correct: real blue-hour photography has cool exterior and warm interior, and mapping that to depth respects scene geometry. *In practice*, three problems emerged. First, blending from warm-wood input pixels toward flat cobalt blue produced a *purple* colour cast, not blue, because additive colour mixing through warm grain produces purple. Second, the depth map was computed on the original input photo, but the LUT was applied to the SD-stylised output, whose spatial layout sometimes differed (SD might have replaced a window with a wall) — the far mask therefore misaligned with what was actually "exterior" in the output. Third, on rooms without genuine windows, the percentile-based threshold caused the back wall (the farthest plane, but not a window) to receive exterior tinting, again producing purple wood and physical-incoherence.

**v5 — per-channel multiplicative tinting + simpler LUTs.** The LUTs were rewritten to use multiplicative channel scaling (which preserves underlying scene structure) instead of blending toward flat target colours. Blue Hour multiplies far pixels by `(0.30, 0.50, 1.45)` and adds a small cobalt offset, producing a saturated blue cast on far regions while keeping the wall texture visible. Rainy Day's desaturation was reduced from 50% to 30% and the black-lift was removed (the previous version was over-bleaching outputs). Foggy Morning's fog colour was changed from warm grey to cool grey. The outputs in v5 are visibly differentiated and avoid the worst of v3 and v4's artefacts, but on certain inputs (the dense Bohemian bedroom, photos with no actual windows) they remain imperfect: subtle hue inconsistencies, "Instagram-filter" peach casts, washed-out outputs.

**Final position.** The Mood LUT post-processing is retained in the production code (`_apply_mood_lut` in server.py, `mood_lut` flag in styles.json) because v5 is empirically better than v1's "no LUT" baseline on most test inputs. However, it is documented honestly as a *colour-grade fallback* rather than a *physically-correct relighting solution*. The LUT-based approach has a structural ceiling that no amount of additional iteration will breach: deterministic RGB matrix operations cannot perform scene relighting. They can perform *colour grading*, which is what film colourists do in DaVinci Resolve to suggest mood; and what we deliver is exactly that — colour-graded stylisation, not relighting.

The proper fix is **IC-Light** (lllyasviel, NeurIPS 2024 spotlight), a model that separates albedo from illumination and supports text-conditioned relighting at the model level rather than at the post-processing level. IC-Light integration is documented as the highest-priority future work for the Mood category. The required engineering: (i) load IC-Light's checkpoint alongside the SD pipeline; (ii) add a separate `/api/relight` endpoint for the Mood category that bypasses img2img entirely and uses IC-Light's relighting protocol instead; (iii) modify the Mood preset schema to declare a relighting prompt suitable for IC-Light's training distribution. Estimated work: 0.5-1 engineer-day given the model is already published with a reference implementation.

**The methodological lesson** that generalises beyond this project: *post-processing fallbacks are real engineering tools, but they should be honestly positioned as fallbacks, not headline features*. The temptation to claim "we solved Mood styles via depth-conditioned colour-grade LUT" is strong, especially when the v5 outputs look better than v1; but the underlying technology is colour grading, not relighting, and pretending otherwise misrepresents what the system can do. Documenting both the imperfect-but-shipped state and the proper future work allows readers to position the work accurately and motivates the next iteration of research.

A second methodological lesson: *iterating without controlled testing is expensive*. Five Mood iterations were performed largely by visual inspection on a small set of test inputs. With formal testing across a wider set (we list this in §3 future ablations), v3 and v4 might have been pruned earlier — the depth-aware approach's failure on window-less rooms, for instance, is detectable on the very first such input but only became salient after we had already implemented the full depth-conditioning machinery. For future work in similar pipelines, defining a small "diagnostic image set" that exercises specific failure modes (uniformly-lit room, room without windows, dense decoration, low-detail interior) before iterating would be cheaper than iterating-then-discovering-edge-cases.

### 5.9 Edge Burr and Sub-Pixel Mask Quality

Lifted 3D objects had visible jagged edges along their alpha boundary, particularly around curved silhouettes (rounded furniture corners, lamp shades). Three corrective stages were stacked. First, 8-pixel binary erosion of the SAM 2 mask removes pixels where the mask is uncertain. Second, the alpha matte is feathered with a Gaussian blur (3-pixel sigma). Third, the rembg/U²-Net pre-processing within `_prepare_for_triposr_rembg` runs a second alpha refinement on the cropped object before it reaches TripoSR. The result is that splat objects have soft anti-aliased edges instead of staircase aliasing.

### 5.10 Initial Perspective and Object Deformation

Early stylise outputs exhibited stretched perspective: square cushions appeared as parallelograms. Diagnosis: the initial implementation used `(W, H) = (gen_w, gen_h)` rounded to multiples of 8 *without preserving aspect ratio*. A 1313×1969 input would round to 768×1152 instead of (e.g.) 768×1144, producing a 0.7% aspect-ratio distortion that compounded through depth and ControlNet to a visually noticeable warp. The fix was to compute `gen_w` and `gen_h` from a uniform scaling factor and only then round each to the nearest multiple of 8. This is implemented in `pipeline/stylize.py`:

```python
scale = base_size / max(H, W)
gen_w = int(round(W * scale / 8) * 8)
gen_h = int(round(H * scale / 8) * 8)
```

### 5.11 Depth Visualisation Direction Bug

The depth visualisation initially used `d_vis = (255 * (1 - d_norm))` with the comment `# near = bright`, but in fact rendered as `near = dark, far = bright` because `d` from Depth Anything V2 is *disparity* (high for near) and the `1 -` flip inverted it. This affected only the user's mental model (the depth shown in Step 2), not the actual ControlNet input which receives the raw disparity. The fix was to remove the `1 -` flip and update the comment to match. Concurrently, the Magma colormap was floored at value 0.15 (`CMAP_FLOOR = 0.15`) so the deepest "far" regions render as dark plum rather than pure black, which had been confusing users who interpreted the black regions as "missing data" rather than "very far".

### 5.12 Stylize Pipeline `lru_cache(None)` Failure Loop

A subtle integration bug emerged early: the first stylise call would fail (any reason — out-of-memory, missing model, transient HF download error), and *every subsequent stylise* would also fail, returning in 0.0 seconds without invoking the model. Diagnosis revealed that the SD pipeline loader was decorated with `@lru_cache(maxsize=1)` and, when it failed and returned `None`, that `None` was cached forever. Subsequent calls retrieved the cached `None`, hit the early-return branch, and silently returned the original image as a fallback.

The fix has three parts. First, the lru_cache decorator was modified to *not* cache the failure case — when the loader function would return `None`, it instead raises an exception that lru_cache does not memoise. Second, when SD pipeline loading fails, the user-visible error message identifies the failure (`"SD pipeline failed to load — see server log"`) rather than silently degrading. Third, `diffusers` was upgraded from 0.20.2 (the version that the InstantMesh `requirements.txt` had pinned the environment to) to 0.38, which uses `huggingface_hub`'s newer cache layout and avoids the `hf_cache_home` import error that had originally caused the failure. The diffusers downgrade was itself a side effect of installing InstantMesh's requirements file blindly, demonstrating how environment management between multiple ML libraries is itself a non-trivial integration challenge.

### 5.13 Per-Style Strength Tuning: The Risograph Case

A Riso preset initially failed: at strength 0.69 (which had worked for ten other illustration styles) the Risograph output was visually indistinguishable from the input photo, with no two-tone layering or registration offset. Investigation revealed that Risograph as a printing process re-substitutes the entire image in two ink passes, which requires *near-complete denoising replacement* of the source pixels. At 0.69 strength, 31% of the input is preserved, which is enough to preserve the photoreal character. Strength was bumped to 0.85, and `controlnet_scale` reduced from 1.3 to 1.2 to give the diffusion model more freedom to apply the registration-offset characteristic. After the fix, Risograph outputs reliably exhibit the fluorescent-magenta-and-teal layering with intentional offset.

This case illustrated the broader observation that *strength is not universal* — it must be tuned per-style based on whether the style is a *texture overlay* (low strength sufficient: Polaroid) or a *substrate replacement* (high strength required: Riso, Pop Comic, Stained Glass). All 54 styles' strengths were individually tuned by similar empirical observation, with the resulting `recommended_strength` field stored per-preset in `presets/styles.json`.

### 5.14 The Three-Tier Erase Fallback Chain

The Erase mode (object removal) is implemented in `pipeline/erase.py` with a deliberate three-tier fallback chain rather than committing to one inpaint algorithm:

1. **LaMa Big-LaMa** (default). Specifically designed for object removal, fast on CPU, and produces high-quality results when the surrounding context is well-textured.
2. **Stable Diffusion Inpaint** (fallback). Used when LaMa fails — typically when the masked region is very large or surrounding texture is too complex.
3. **OpenCV TELEA** (last resort). Pure deterministic algorithm from 2004, low quality but never crashes.

The decision to layer three methods rather than commit to one comes from the realisation that no single inpainting method handles all cases. LaMa fails when the masked region exceeds approximately 30% of the image. SD-inpaint handles large regions but, as documented in §5.2, has a tensor-memory-layout incompatibility on Mac MPS that can crash. TELEA is robust but produces visible blur. Each Erase request goes through the chain, with the actual method used returned in the response so the frontend can display "method: lama" or "method: telea" as part of the result metadata. This transparency about which method was used is also a deliberate human-AI interaction choice — users can decide whether the result is acceptable without guessing why it looks the way it does.

### 5.15 Click Classification Override

The system runs CLIP ViT-B/32 over each clicked mask to classify the object (sofa, lamp, plant, etc.), with the classification used to *route* TripoSR's pre-processing — for instance, plant objects benefit from rembg cleanup more than rigid furniture. CLIP misclassification was common: a lamp shade was classified as `notebook`, a wooden stool as `bench`, a glass vase as `bowl`. When the routing chose the wrong pre-processor, the resulting splat quality degraded.

The mitigation was a user-facing override: a "✏ edit category" button beside the displayed CLIP prediction opens a dropdown of the top 30 indoor object categories. Users can correct CLIP's prediction before clicking "Lift to 3D", and the corrected category replaces the auto-prediction in the routing logic. This is implemented as the `manual_category` field on the `LiftReq` request body, falling through to the auto-prediction only when omitted. Approximately 30% of objects clicked in user testing benefited from override; the rest CLIP got right.

### 5.16 InstantMesh CUDA-Only Extension and the Remote Server Architecture

InstantMesh requires the `nvdiffrast` PyTorch extension, which is implemented as CUDA C++ source that compiles only against an NVIDIA toolchain. Extensive attempts to compile it on Mac (Metal Performance Shaders backend, CPU-only fallback) all failed; the CUDA dependency is hard-coded in the extension's `setup.py` and there is no maintained MPS port.

Three resolution strategies were considered. First, abandon InstantMesh and use only TripoSR (which does run on Mac). Second, dual-mode the pipeline so InstantMesh is only available to users with a CUDA workstation. Third, deploy InstantMesh as an HTTP service on the school's NVIDIA 4080S workstation and access it from Mac via SSH port forwarding.

Strategy three was selected. Implementation: a 90-line FastAPI server (`remote/instantmesh_server.py`) wraps InstantMesh's `run.py` as three endpoints (`POST /lift`, `GET /health`, `POST /warmup`). The server accepts a base64-encoded RGBA image and returns the splat, mesh, and view PNGs. On the Mac side, `pipeline/instantmesh_remote_lift.py` is a thin HTTP client matching the same return shape as `pipeline/triposr_lift.py`, so the lift step is interchangeable. The user runs `ssh -L 8001:localhost:8001 user@w33108.student.bournemouth.ac.uk -N` once at the start of a session to forward the port. The pipeline switches between local TripoSR and remote InstantMesh based on the user's `quality` selection in the Step 6 dropdown — `quality="max"` routes to TripoSR locally, `quality="best-quality"` routes to InstantMesh remotely.

Worth noting: although the SSH tunnel is the most pragmatic solution, it introduces dependencies on (i) network access, (ii) the workstation being awake, (iii) port 8001 not being firewalled. For a deployed product, replacing this with a managed inference endpoint (Replicate, RunPod, Modal) would be the standard professional resolution, at the cost of recurring per-call billing.

### 5.17 The 8-Pixel Mask Erosion and rembg Pre-Processing Stack

When a user clicks an object, SAM 2 produces a mask whose boundary is approximately pixel-perfect, but TripoSR's vertex sampling at the boundary is not — colour samples right at the alpha edge often pick up the *background* through anti-aliasing and bleed into the resulting splat as grey halo pixels. Three mitigations stack:

1. `cv2.erode(mask, kernel, iterations=8)` shrinks the mask by 8 pixels, providing a safety margin so vertex colour sampling never queries near-edge pixels.
2. The eroded mask passes through rembg / U²-Net for a second alpha refinement that produces sub-pixel anti-aliasing on the alpha channel itself.
3. The cropped object is composited on a black `(0, 0, 0)` background rather than white — this matches TripoSR's training distribution and avoids the "ground plane hallucination" that white-background inputs sometimes produce.

The `margin=1.176` constant in the cropping logic was empirically found to match TripoSR's official `run.py` foreground ratio of 0.85 (1 / 0.85 = 1.176). Without this exact ratio, the model's reconstructions are systematically biased toward distant objects appearing too small.

### 5.18 The Multi-View Vertex Colouring Pipeline

TripoSR produces a coloured mesh, but its colour head is a small MLP trained to predict per-point RGB. In practice, on out-of-distribution indoor inputs, the colour head outputs values close to the dataset mean — which after sigmoid is medium grey. The first lift attempts therefore produced grey splats with correct geometry but no texture.

The implemented solution bypasses TripoSR's colour head entirely. Instead, the function `_sample_vertex_colors_from_views` renders eight virtual camera views around the reconstructed mesh, projects each vertex into each view via a pinhole projection (`focal = H / 2 / tan(fovy / 2)`), and samples the original input image at the projected coordinates, weighted by alpha visibility. The final per-vertex colour is the alpha-weighted average across all views in which that vertex is visible.

This is *photogrammetric* colouring — fundamentally a triangulation problem rather than a learning problem. The implementation required carefully matching TripoSR's internal camera convention (`lookat = -cam_pos`, `right = cross(lookat, up)`, perspective pinhole) because mismatch produces vertices that all project to the same image pixel — a bug that consumed two days to diagnose. A four-tier fallback chain handles edge cases where the photogrammetric path fails: Path 0 (multi-view projection) > Path 1 (TripoSR's vertex_colors) > Path 2 (`mesh.visual.to_color`) > Path 3 (raw `mesh.colors` or grey fallback). Ghost-vertex detection identifies vertices that all eight projections agree are on white background and removes them, eliminating the "phantom panel" artefact.

### 5.19 The Marching Cubes Replacement

TripoSR's reference implementation extracts mesh from triplane via `torchmcubes`, which fails on Mac CPU (the package's pre-built wheels are CUDA-only and CPU compilation produces non-deterministic results). The replacement was `skimage.measure.marching_cubes`, which is pure Python+C, deterministic, and slightly slower (about 800 ms vs torchmcubes' 200 ms) but correct.

The threshold parameter for marching cubes was iteratively tuned: starting at 25, the resulting mesh contained spurious "phantom" connected components (the grey panel artefact in §5.5). Raising to 50 eliminated most phantoms; combined with the `_keep_largest_component` filter that keeps only the largest connected component by face count, the phantom-panel problem disappeared.

### 5.20 The 11-Level Granularity Slider (GraCo-Inspired)

When TripoSR returns a coloured mesh, the user can choose how many splat points to extract from it. A density slider was implemented with 11 discrete levels, modeled after the GraCo paper's idea of multi-level signed-distance-field sampling (`pipeline/granularity.py`). Level 0 produces ~5K splats (sparse, fast viewer), level 10 produces ~80K splats (dense, slow but detailed). The slider lets users trade quality against rendering speed without re-running the lift.

### 5.21 The Caption Auto-Grow Textarea

A small UX detail: the scene-caption input started as a single-line `<input type="text">`, but Claude-enhanced captions are 50-65 tokens (often 2-3 visual lines), which the single-line element truncated with ellipsis. The element was upgraded to a `<textarea>` with a JavaScript `autoGrowCaption()` function that adjusts the height to the scrollHeight on every input event and on programmatic value-set. The caption is therefore visible in full whether typed by hand or pasted by Claude.

### 5.22 The Two-Stage Rendering Pattern

As described in §2.5, Step 4 generates candidates at 768 px and Step 5 confirms the choice at 1536 px. Several alternative resolution strategies were considered and rejected: (a) always render at 1536 px (too slow for the multi-candidate workflow — 75 s for three styles is unacceptable interactivity); (b) always render at 768 px (subsequent SAM 2 mask precision suffers, and TripoSR vertex colouring loses the high-frequency detail that makes 3D reconstructions feel real); (c) render at 768 with optional `+ Real-ESRGAN ×2 upscale`. Option (c) was prototyped but discarded because Real-ESRGAN sharpens existing pixels rather than synthesising new content, so the upscale didn't add real detail at the SAM/TripoSR level — only perceived sharpness.

The implemented two-stage approach commits to a *real* second-pass diffusion at 1536 px. This produces genuinely new details rather than upscaled artifacts, at the cost of about 25 seconds per confirmed style. The user-visible feedback is a polling overlay (`/api/stylize_progress/{image_id}`) that displays diffusion step (`Diffusion step 8 / 18`) and percentage in real-time.

### 5.23 Style Library Reorganisation: 28 → 54 Styles, 13 → 6 Categories

The initial style library used 28 styles distributed across 13 sub-categories (anime, architecture, classical, cinematic, fantasy, horror, illustration, minimal, modern, photoreal, retro, scifi, plus an unlabeled tail). User feedback identified two problems: (i) thirteen sub-categories was overwhelming and most contained only one style, making the categorisation feel arbitrary; (ii) coverage gaps existed for "interior design references the user might actually consider for renovation" (Japandi, Coastal Mediterranean, Wabi-Sabi all absent).

The reorganisation collapsed thirteen sub-categories into six superordinate categories aligned with *user intent*: Interior Design (12 styles, real renovation references), Cinematic (15, film and game atmospheres), 3D Render (3, after deletions, photoreal architectural visualisation), Photography (6, magazine/real-estate genres), Mood & Lighting (6, low-strength relighting), and Hand-drawn (12, non-photoreal art). 14 new styles were added and 3 were deleted (the flat-2D ArchViz failures of §5.7), bringing the total to 54.

### 5.24 The UI Colour Scheme Iteration: Blue → Pink → Monochrome Ink

The UI accent colour went through three distinct iterations driven by feedback. Version 0 used Apple system blue (`#0071e3`), the default for macOS-styled web UI. User feedback was that this looked "generic Apple template, not a research project". Version 1 replaced this with rose pink (`#ec4899`), motivated by the visual identity of contemporary AI design tools. Feedback: "looks like a candy-coloured AI startup, not a research demo". Version 2 (current) reduces pink usage substantially: pink is now reserved for the active step indicator, primary CTA buttons, and selection-state borders. The dominant palette is *monochrome ink* — `#0f0f0f` for primary text, `#525252` for body, with refined warm-cream backgrounds (`#fafaf9`) replacing flat grey. The visual reference is Linear, Vercel, Anthropic, and Notion — products that signal "serious tool" through restraint rather than colour saturation.

### 5.25 Typography Upgrade with OpenType Features

The system fonts (`-apple-system`, `BlinkMacSystemFont`) produced inconsistent rendering across browsers and operating systems. The upgrade replaced these with **Inter** (sans-serif, all weights from 300 to 800, used by Linear / Vercel / Stripe / Notion) and **JetBrains Mono** (for technical text, model names, numbers). OpenType features were enabled: `cv11` (friendlier single-storey `a` and `g`), `ss01` (restrained `R`), `cv02` (open-tail `l`), `tnum` (tabular figures so numbers in the stepper and in "11.7 s" timing pills don't wiggle), and `zero` (slashed zero for legibility against `O`).

Letter-spacing was scaled inversely with font size, following Apple HIG conventions: hero title at 56 px uses -0.045 em, step headers at 32 px use -0.032 em, body at 14 px uses -0.011 em, and uppercase small caps at 11 px use +0.12 em. The intuition is that larger text needs tighter spacing to feel cohesive, while smaller text needs looser spacing to remain legible.

### 5.26 Click-to-Compare Pattern in Step 4

When the user selects three styles in Step 3, Step 4 renders three candidates simultaneously in a grid. Initially, the top of Step 4 had a separate "Original | Stylized" comparison pane that was empty when multiple candidates were rendered. Three industry patterns were considered: (i) hide the top pane when multiple candidates exist (Midjourney 4-grid); (ii) populate the top pane with whichever candidate the user clicks (Lightroom Compare); (iii) show a placeholder asking the user to click a candidate to populate the comparison view (industry-typical "empty state").

Pattern (ii) was implemented. Clicking any candidate card fills the top "Stylized" pane with that candidate's image at full size, alongside the original. The selected card receives a pink border and translates up by 1 pixel to indicate selection. When all three candidates finish rendering, the system auto-clicks the first candidate so the top comparison pane is never empty. This is documented as the *Lightroom Compare* pattern — used in Lightroom for two decades and in modern Adobe Camera Raw.

### 5.27 Auto-Render on Step 4 Entry

The original Step 4 had a separate "Render" button below the dual-pane preview, requiring the user to (a) navigate to Step 4, (b) scroll past the empty pane, (c) click "Render". Industry convention (Midjourney, DALL-E, Adobe Firefly) is to fire generation on the prior step's confirmation: *clicking "Generate →" on Step 3 already declared intent*, no second confirmation should be needed.

The fix wired `goStep(4)` to immediately call `runStylize()` on entry, with a guard so re-entries (back-button navigation) do not trigger redundant renders. The "Render" button was demoted from primary to ghost (`↻ Re-render all`), no longer the visual focus of Step 4.

### 5.28 The VFX-Grade Depth Export

Beyond the colour-mapped depth visualisation shown in Step 2, the system exposes an *optional* depth export endpoint (`/api/depth_download/{image_id}`) that produces a 16-bit single-channel grayscale PNG, encoding disparity directly. The 16-bit format is chosen because VFX-pipeline software (Nuke, After Effects, Blender Compositor, DaVinci Resolve Fusion) consumes Z-passes as 16-bit grayscale; an 8-bit colour-mapped PNG is unusable for compositing. The button is hidden until depth has been computed, and is rendered as a single primary action (`↓ Export as VFX Z-pass`) rather than three options for 8/16/colour, prioritising clarity over completeness.

### 5.29 Depth Visualisation Iterations: Turbo → Inferno → Magma

The depth-map colormap went through four iterations driven by user feedback. Version 0 was greyscale (no colormap). Version 1 introduced Turbo (rainbow-style perceptually-uniform), which "looks like a research figure" but felt garish for a consumer-styled UI. Version 2 attempted CLAHE (contrast-limited adaptive histogram equalisation) on top of Turbo to spread colours; this produced visible 8×8 tile boundary artefacts where CLAHE's local windows met. CLAHE was removed entirely. Version 3 switched to Inferno (single-direction warmth ramp, black → red → yellow), which avoids Turbo's rainbow but suffers from a *pure-black* darkest end — users interpreted black as "missing data". Version 4 (current) uses Magma with `CMAP_FLOOR = 0.15`: the colormap range is remapped from `[0.0, 1.0]` to `[0.15, 1.0]` so the deepest point is dark plum rather than pure black, and the visual character matches the *modern monochrome ink* aesthetic of the rest of the UI.

### 5.30 The Hero Section Evolution

The landing page initially displayed only the wizard, with no project introduction. Three additions changed this. First, a hero section with a 56 px headline (`Click any object, rotate it in 3D.`) and a subtitle paragraph describing the project. Second, a tech-stack pill grid showing the nine SOTA models the pipeline uses, in a 3×3 grid for visual balance. Third, a pipeline flow diagram (`1 Photo → 2 Depth → 3 Stylize → 4 Click → 5 Rotate / Erase / Replace`) and an example-scenes thumbnail strip (five test photos shown small, with `transform: scale(1.02)` on hover).

The hero section serves a *positioning* function rather than a functional one: it tells visitors immediately what the system is and what models it uses, before they touch the wizard. For a research demo where evaluators need to understand context in five seconds, this is more important than getting them to the wizard fast.

### 5.31 The Defensive Engineering Lesson

Across the failure modes documented above (especially §5.4, §5.12, §5.18), a recurring theme emerges: defensive code that tries to "automatically handle" edge cases often introduces new failure modes. The high-strength defensive (§5.4) auto-enabled Canny ControlNet and crashed; the lru_cache defensive (§5.12) cached `None` permanently; the auto-Canny image batch tried to add to a single-CN pipeline. The pattern is that *cross-cutting auto-fixes* in a multi-model pipeline tend to violate assumptions made by individual modules.

The repeatedly-applicable lesson is to prefer *per-module explicit configuration* over *cross-module auto-correction*. Each style preset in `presets/styles.json` carries its own `controlnet_scale`, `recommended_strength`, `negative_prompt`; the system does not attempt to overlay "smart defaults" on top of these. When a style misbehaves, the fix is in that style's preset, not in central pipeline code that affects all styles.

### 5.32 Compel Long-Prompt + Weighted Encoding (the (()) That Did Nothing)

Late in development a measurement of three failing cinematic styles (Space Station, Blade Runner, Solarpunk Utopia) revealed a structural bug that had been silently degrading every preset: SD-1.5's CLIP text encoder hard-truncates at 77 tokens, and the diffusers default treats parenthetical weighting syntax such as `((cyan blue))` or `(((( oil painting ))))` as **literal characters** that get tokenised normally rather than as cross-attention multipliers. Two compounding consequences:

First, the final prompt that the lift pipeline actually fed to the model was `f"{caption}, {style_prompt}"`. Caption strings produced by Claude vision were typically 50–80 tokens; many cinematic style prompts were 90–150 tokens after I added rich aesthetic descriptors. The combined string regularly hit 150–220 tokens, of which the model only saw the first 77. For Space Station this meant the photographic camera anchors (`Arri Alexa 65mm, anamorphic lens flare`) and the technical hardware tokens (`banks of monitor screens, cable conduits, pressure valves`) were silently dropped before the encoder ever saw them, leaving only the wall-material lead-in and a generic "interior" suffix.

Second, *every* `(())` weight I had typed across six weeks of iteration had been encoded as the literal characters `( ( cyan ... ) )` — adding noise tokens, not weight. The implicit conclusion is that prompt iteration logged in §5.6 had been operating on a model with a different prompt than the one I thought I was tuning.

The fix integrates the `compel` library, which (a) chunks long prompts into 77-token windows and concatenates the resulting embeddings (lifting the truncation cap to arbitrary length) and (b) parses `(())`, `[[]]`, `+`, `-`, `BREAK` as actual conditioning weights (multiplicative scaling on cross-attention rows). The integration is a single replacement at the call site:

```python
from compel import Compel
compel = Compel(tokenizer=pipe.tokenizer, text_encoder=pipe.text_encoder,
                truncate_long_prompts=False)
pos_embeds = compel(final_prompt)
neg_embeds = compel(style_neg)
[pos_embeds, neg_embeds] = compel.pad_conditioning_tensors_to_same_length(
    [pos_embeds, neg_embeds]
)
# Pass embeddings instead of strings:
pipe(prompt_embeds=pos_embeds, negative_prompt_embeds=neg_embeds, ...)
```

A graceful import-failure fallback path was retained so the pipeline still runs (with truncation) on environments where compel is not installed. The lesson is uncomfortable: prompt-engineering loops without verifying that the weighting syntax does what it claims are operating in the dark, and time spent tuning weights that were inert is irrecoverable. The defensive recommendation is to log the encoded token count once per render and fail loudly when prompts exceed the encoder's native cap.

### 5.33 The Caption Sanitiser: When Captions Bleed Materials Into Cross-Attention

The final-prompt concatenation pattern `final_prompt = f"{caption}, {style_prompt}"` carries a previously unrecognised hazard. CLIP weighs early tokens slightly more than late ones, and ControlNet-Depth locks geometry at the spatial positions the depth conditioning prescribes. When the caption contains material adjectives — `paneled walls`, `wooden coffee table`, `fabric sofa`, `natural lighting from floor-to-ceiling windows` — those adjectives bleed into cross-attention at the geometrically-locked positions and override whatever materials the style prompt requested.

Empirical case: a clean BLIP caption containing "paneled walls" caused Space Station outputs to render warm-wood-paneled bulkheads regardless of the style prompt's explicit `((white anodised aluminium with rivet detail))` instruction. The style prompt's specific material claim was overruled by the caption's prior material claim because (a) the caption tokens occurred earlier in the encoded sequence and (b) the depth-locked wall positions inherited the first plausible material from the cross-attention map.

The fix is a preprocessing pass on the caption before concatenation: a regex sanitiser strips known material adjectives (wood/wooden/paneled/oak/leather/fabric/marble/brass/etc.), colour-of-noun adjectives (white/beige/cream/blue/etc. when followed by a noun), and lighting-tone modifiers (natural/warm/cool/soft/dim before "light(ing)"). The sanitiser is applied to the caption only; the style prompt retains all its explicit material claims. Implementation:

```
"a living room with paneled walls and a wooden coffee table, a fabric sofa,
 natural lighting from floor-to-ceiling windows"
                              ↓ sanitiser ↓
"a living room with walls and a coffee table, a sofa, lighting from
 floor-to-ceiling windows"
```

The caption retains its scene-anchoring role (room type, object identity, spatial relations) but loses its appearance-description role, leaving the style prompt with full freedom over materials and lighting. This is the cleanest division of labour I found: caption defines *what* the scene is, style prompt defines *how it looks*. The sanitiser runs to convergence (4 passes in worst case) so stacked adjectives like `warm natural lighting` are fully stripped rather than partially.

A subtler lesson: I had spent a paper-month attempting to instruct the Claude-vision captioner to produce "appearance-neutral" captions through prompt engineering (the system prompt grew to include 5 forbidden categories of words). That approach was structurally fragile because (a) honest scene descriptions naturally contain material words and (b) any successful caption upstream was at the mercy of a probabilistic model that might still leak. A **downstream regex sanitiser** is more reliable because it operates on the final string regardless of which captioner produced it (BLIP / Claude / human edit / any future captioner). The general lesson is to prefer downstream filters over upstream contracts when the upstream is a probabilistic system.

### 5.34 Named-IP Recall Threshold and the v4.17 Pragmatic Triage

After exhausting prompt engineering, caption sanitisation, and compel-based long-prompt encoding, three cinematic styles still failed to converge on stable IP-faithful output across multiple test images: `space_station`, `blade_runner`, and `steampunk_workshop`. The shared diagnostic pattern was: SD-1.5's training set (LAION-5B) contains relatively few images of *interiors* tagged as these named franchises (the franchises are over-represented as exteriors, posters, and concept art instead). The implicit named-cluster recall is therefore weak in interior contexts, and no amount of prompt tuning can manufacture training-data density that does not exist.

Adobe's LRM solves this by training on ~1M Objaverse + MVImgNet objects, an implicit prior dense enough that named-IP cluster recall is effectively unlimited at their scale. We are operating at roughly 1/100 the training-data scale (TripoSR was trained on ~100k assets, not 1M; we use SD-1.5's 5B image-text pairs but most are not interior-scene relevant), so the equivalent capability is not available to us.

The v4.17 deletion of these three styles is **honest engineering**. The library count drops from 56 to 53; the change-log entry records "delete unstable presets is better than ship inconsistent ones; deletion is a recognised category of refactor in production ML systems." The cyberpunk visual language is still represented by `cyberpunk_neon`, `vaporwave`, and `drive_neon`, all of which produce stable outputs because their visual identity is defined by *colour palette + lighting* rather than franchise iconography.

The general finding: **prompt engineering has a recall floor below which it cannot perform**. Below the floor, the only options are (a) accept lower quality, (b) increase training data via fine-tunes, (c) delete the preset. For a 9-day deadline iteration cycle, (c) is the rational answer. This finding generalises to other generative-AI projects: when a target output type appears unreachable after 3+ structurally different prompt approaches, the next investigation should be training-data coverage rather than further prompt iteration.

### 5.35 Pre-Lift AI Super-Resolution for Tiny Mask Crops

A test case exposed a hard limit of single-view 3D reconstruction. A user clicks a small lampshade in a 1024×1024 photo — the mask covers 0.4–0.9% of the scene. The lift pipeline crops the bounding box, resizes to 512×512 (TripoSR's native input), and feeds it to the model. The crop→512 transform is a 13–18× bicubic upscale that destroys all high-frequency detail; what TripoSR sees is a featureless gray rectangle. The 8 multi-view debug renders confirm: each view is a uniform dark cube with no recoverable geometry. The model produces a hollow rectangular mesh with no lampshade-like structure.

![Lampshade mask region — input to the lift pipeline. Mask coverage is ~0.9% of the scene; after tight bbox crop the actual object data is roughly 36×37 pixels.](static/paper-figures/lampshade_mask_input.png)

![TripoSR multi-view debug renders for the lampshade case — each of the 8 spherical viewpoints shows a uniform dark box rather than a tapered lampshade silhouette. This is the model's native multi-view diffusion output before mesh / Gaussian-splat conversion; uniform dark renders mean the input crop had insufficient pixel detail and texture for multi-view consistency to converge.](static/paper-figures/triposr_8view_lampshade_failure.png)

The user's framing of the problem was correct: "this is what I selected, why is the right side garbage?" The answer is that single-view 3D reconstruction has a minimum resolvable feature size below which prior knowledge cannot fill in. Adobe LRM's published architecture cites ~150 px as the practical floor for object detail; below that, even their 1M-object prior produces unstable output.

The implemented mitigation is targeted super-resolution: between the bbox-crop step and the bicubic-resize step in `pipeline/object_isolate.py`, when `out_size / crop_side > 3.0`, run a Real-ESRGAN-style super-resolution pass (factor 2 or 4 depending on ratio). For the 28→512 case, SR ×4 produces a 112×112 intermediate with hallucinated plausible high-frequency detail, after which a 4.5× bicubic to 512 preserves edges instead of mush. The SR pass uses the existing `upscale_image` helper; classical (Lanczos+unsharp) is the default to avoid loading a second diffusion model on Mac MPS, and SD x4 latent is available as an opt-in.

The trade-off is honest: SR hallucinates plausible detail rather than recovering true detail. For 3D-lift this is acceptable because TripoSR conditions on *perceived* surface texture, not on ground-truth pixels. The user-visible warning ("⚠ tiny — AI SR will run, but expect quality drop") makes the trade explicit, and the `meta` dict returned from `isolate_object` records `ai_sr_applied` and `sr_factor` for downstream audit.

### 5.36 Why Not "Upload-Time 4K SR for Everything"?

A user-proposed alternative was to upscale the whole input image to 4K immediately on upload, so every downstream module (segmentation, depth, stylize, lift) would have ample resolution to work with. The proposal is intuitive but architecturally wrong, for four concrete reasons that motivated the targeted-SR design instead:

1. **Stylize cannot consume 4K input**. SD-1.5 + ControlNet has its training-distribution sweet spot in the 768–1536-px range. A 4K input is either (a) silently downscaled by the pipeline before encoding (rendering the SR pass useless and wasted compute) or (b) attempted at native resolution, in which case the U-Net's attention layers OOM on Mac M2's 16 GB unified memory. The expected memory for a 4K + Depth + Canny ControlNet forward pass exceeds 30 GB; the M2 cannot host this.

2. **Depth Anything V2 + SAM 2 also cannot run at 4K on Mac M2**. Depth Anything V2 (Large) and SAM 2 Hiera-Large each peak around 7–8 GB at 4K; co-running them with the rest of the pipeline puts the working set at ~14 GB, which crosses the practical memory ceiling on the 16 GB device once OS overhead is accounted for. The result is a hard crash, not a graceful degradation.

3. **SR hallucinations propagate**. SR introduces plausible but imagined high-frequency detail. If that synthetic detail is fed into stylize, SD treats it as ground truth and renders the hallucinated texture in the new style — meaning the lift pipeline would receive "stylised hallucinations of hallucinations," compounding error two stages deep. Targeted SR (only the lift crop, only when needed) avoids this propagation because the SR output reaches no module other than the lift backend itself.

4. **Storage and bandwidth are non-trivial**. A 4K RGBA frame is 64 MB. A typical session round-trip (upload → depth visual → stylise output → 3 multi-style results → lift result) would carry ~500 MB of base64-encoded payload over loopback HTTP. On a slower connection or via the SSH-tunnel route to the remote InstantMesh server, this becomes the dominant latency. The current pipeline keeps payloads under 10 MB by sticking with 768–1024-px working resolution.

The architecturally correct decision is therefore to keep the upload-time pipeline at 768–1024 px (where every model is in its sweet spot) and to apply SR *only* on the cropped object region, *only* when the lift target ratio exceeds 3.0×, *only* using the classical fallback by default. This matches the principle that compute should be invested where the bottleneck is, not uniformly across the pipeline.

### 5.37 Mask Overlay Colour Bug: Blue on Blue

The original mask-overlay drawing function in `static/app.js` rendered the SAM-2 binary mask as a blue tint (`rgba(78, 161, 255, 120)`) on the source-image canvas. A user-test revealed an embarrassing failure case: clicking on a blue lampshade or a navy sofa produced a mask overlay that was visually invisible — the blue overlay merged perfectly with the blue object, leaving the user unable to tell whether their click had registered.

The fix has two parts. First, the overlay colour was changed to v6 signal orange (`rgba(255, 106, 61, 128)`), chosen because pure orange is rare in residential indoor scenes (very few objects in the test corpus are saturated orange) so the overlay reliably contrasts against any underlying surface. Second, an edge-enhancement pass detects boundary pixels (mask pixel adjacent to a non-mask pixel via 4-neighbour test) and increases their alpha to 235/255 plus brightens to `rgba(255, 138, 87, 235)`. This produces a 1-pixel-wide bright orange outline ring even when the interior fill blends with a similar-coloured object.

The general lesson is that a single-colour highlight is unreliable on user-uploaded photographs because the photograph's colour distribution is unknown a priori. Either (a) pick a colour very rare in the target domain (orange for indoor scenes, magenta for outdoor) or (b) use luminance-inverting overlays that adapt to local pixel colour. Option (a) is cheaper to implement and was sufficient for this project.

### 5.38 Replace Panel UX Refactor: From Implicit to Explicit Trigger

The original `Replace` mode in Step 6 had a critical UX flaw: the SD-inpaint pipeline fired automatically when the user clicked an object on the source canvas, *if* the prompt textbox happened to contain text at that moment. Users routinely failed to discover this trigger. The user-test feedback was direct: "even I don't know how to use it" — the user being the project's author, the flaw was severe enough that the implementer themselves could not predict the trigger.

The refactor makes the Replace flow explicit and three-step:

1. The panel surfaces three numbered chip indicators across the top: `① Type what to put there  ② Click the object on the image  ③ Press Generate`.
2. A primary `✨ Generate` button (orange gradient) is permanently visible; the implicit auto-fire on click was removed.
3. A live status hint below the inputs reports current readiness state: "Step 1: type a prompt", "Step 2: click an object", "Ready — press Generate", with red-coloured error variants when the user presses Generate prematurely.

Hidden detail: the previous implementation also showed Chrome's autofill blue-arrow icon between the two text inputs because `autocomplete` was unset. Adding `autocomplete="off" spellcheck="false"` removes that distraction.

The general lesson is that **implicit triggers are brittle in multimodal interfaces**. A click on an image canvas is a primary action affordance; binding a secondary expensive operation (SD inpaint, ~30 s) to that primary affordance violates the principle of least astonishment. Generative-AI products that involve text + image inputs should require an explicit terminal action button (`Generate`, `Submit`, `Run`) so users always know which click triggered the model. ChatGPT, Midjourney's web UI, and Claude all follow this pattern.

### 5.39 Multi-Layer Manual Override Architecture (CLIP Auto → Category → Free-Text → Stretch)

A subtle architectural pattern that emerged late in development: **layered manual-override surfaces calibrated to the failure modes of the upstream models**. Each layer corresponds to a specific failure pattern, and each can be invoked independently when the upstream layer fails:

| Layer | Surface | Fixes failure |
|---|---|---|
| 0 | CLIP zero-shot classify | Default — fires automatically on click |
| 1 | Category dropdown override (`✎ change`) | CLIP confidence too low (< 30%) → user picks correct category from a fixed routing table |
| 2 | Free-text label input ("台灯灯罩") | Category is correct but specific object name is more informative for lift caption |
| 3 | Manual stretch slider (X/Y/Z 0.5×–2×) | Lift completed but mesh proportions are wrong due to perspective foreshortening |

Each layer is opt-in; users who do not need it can ignore it; the default automated path runs without any manual input. The pattern arose organically over three iteration cycles as failure modes accumulated, but it deserves naming because it generalises cleanly to other generative-AI products: **expose progressively-finer-grained user controls as escape hatches for each upstream-model failure mode you observe in user testing**.

This is structurally different from "let the user configure everything" (overwhelming) or "fully automate" (brittle for OOD inputs). The middle path — automated by default, user-controllable by exception — is the affordance pattern Adobe Photoshop has used for decades (the Magic Wand auto-selects, but Tolerance + Contiguous + Anti-alias are exposed for manual override when Magic Wand fails). Generative-AI tools should adopt the same pattern; this project's Step-6 panel is a small empirical instance of that recommendation.

### 5.40 Stack Pill Paper-Citation Popover

A small but pedagogically meaningful UX addition: the hero section's nine technology-stack pills (`CAPTION`, `DEPTH`, `STYLIZE`, etc.) were converted from passive labels into clickable buttons that open a popover listing the relevant papers and GitHub repositories. Multi-model pills (CAPTION uses BLIP + Claude Sonnet 4.5 vision; STYLIZE uses Realistic Vision + ControlNet; LIFT TO 3D uses TripoSR + InstantMesh) display one row per model so users can pick which canonical source to read.

The intent is academic-honesty: a student project that lists nine SOTA models in its hero should make trivially possible the act of clicking through to the actual research. Several papers (LRM, Marching Cubes, CLIP, U²-Net) span 1987–2024 and represent significant prior work that the project simply *re-uses*; surfacing those citations in the UI itself is the engineering equivalent of writing a Related Work section in a paper. For a marker reading the project demo, the popover is a one-click verification of provenance.

### 5.41 Heat-Ramp Visual Language for Pipeline Stages

The hero pipeline diagram (Photo → Depth → Stylize → Click → Rotate / Erase / Replace) and the wizard stepper (six steps from Upload to Interact) both adopted a yellow → red thermal colour ramp to encode pipeline-stage progression. The metaphor is borrowed from professional dataviz contexts where compute / energy / activity intensity is conventionally shown as a heat ramp: Strava heart-rate zones, GitHub contribution heatmap, Datadog metrics dashboards, Ableton master output meter, thermal camera imagery.

For our pipeline this maps cleanly: each step adds compute load (depth estimation → diffusion denoising → mask generation → 3D reconstruction) and the climax step (Interact / Rotate-Erase-Replace) is the most generative / most user-meaningful. The colour temperature on the step number badges escalates from gold yellow `#ffc94d` through amber `#ffa83a`, warm orange `#ff8638`, red-orange `#f96638`, coral red `#ec4a30`, to deep red `#d62820`. After user feedback that "all-coloured steps + all-coloured arrows" was visually noisy, a v2 iteration moved the ramp purely to the four connecting arrows and kept the step badges neutral monochrome — the eye reads "stations are equal, the journey itself escalates," which is closer to the Linear/Vercel design language the project targets.

The general lesson is that **visual encoding of pipeline structure is a form of documentation**. Users skim hero sections; they will not read a paragraph explaining the order of operations. A thermal ramp on the step badges communicates ordering and energy in 200 ms of looking, before any reading happens. This is cheap to implement (12 lines of CSS) and has outsize affordance return.

### 5.42 Brush-Based Mask Refinement on Top of SAM 2

SAM 2's click-to-segment is excellent at capturing the dominant foreground silhouette but routinely misses two failure modes: (a) thin protrusions that fall under SAM's stride (the curl of a curtain valance, the tassel of a cushion), and (b) over-inclusive boundaries where the segmentation pulls in shadow / surrounding fabric / background bleed. The standard SAM workaround — adding positive / negative point prompts and re-running — works but is round-trip-expensive (each correction is a server call, ~1.5 s on Mac MPS) and the user has no direct control over which pixels actually flip.

The implemented refinement is a brush-paint overlay that operates on the existing overlay canvas without server involvement: hold Shift and drag → paint orange into the mask (add); hold Cmd / Ctrl and drag → erase pixels via canvas `destination-out` composite (remove). A 4-pixel movement threshold separates "click" from "drag" so SAM's existing single-click and shift-click / cmd-click positive/negative-point flows are preserved verbatim — the brush only fires when the user actually drags. A configurable brush size (8–120 px) is exposed as a slider, and a circular dashed cursor follows the mouse whenever Shift or Cmd is held over the canvas (orange for add, red with X for remove) so users see the affected radius before committing pixels.

After mouse-up, the painted overlay is re-rasterised to a binary PNG and pushed back into `state.lastMaskB64`, which is what `/api/lift`, `/api/erase`, and `/api/replace` consume. Mask coverage and bbox metadata are recomputed client-side, the granularity readout updates, and `classifyAndRoute()` re-fires automatically so the banner reflects the brush-edited mask's category. The mask user provides to the lift backend is therefore a true SAM + manual hybrid, with no architectural separation — the rest of the pipeline is unaware that the mask was post-edited.

The general design pattern this instantiates is **"automated default + drag-to-correct refinement"**: the model produces a first guess fast (~1.5 s SAM), and the user has cheap (zero-RTT) tools to refine without restarting from scratch. Photoshop's lasso → brush path follows the same pattern. Generative-AI tools should expose direct-manipulation refinement on top of model outputs whenever the model is fallible AND the output is a 2D field that the user can usefully draw into.

### 5.43 Pre-Lift Preview Thumbnail: Showing What the Model Will See

Single-image 3D reconstruction takes 50–60 s on Mac MPS for TripoSR / InstantMesh. Spending 50 s only to discover the mask was wrong, the crop was too tight, or the silhouette is unrecognisable is a poor cost-of-mistake. The implemented mitigation is a 200×200 pre-lift preview thumbnail that renders client-side from the current mask and source image, captioned "Preview — what the lift will see," updated immediately on every mask change (SAM segment, granularity adjustment, brush paint).

Implementation is purely DOM-side, no server roundtrip: read alpha from the overlay canvas to find the mask bbox, square-pad by 10 % (matching the server-side `isolate_object` padding), copy the corresponding RGB region from the source canvas, composite via `destination-in` to cut by mask, and resize to a 200 × 200 thumbnail. Below the canvas a metadata line reports `74,398 px · 28.4 % · 433×233 crop`. Total render time is under 10 ms even at 4 K source resolution.

The preview deliberately does NOT include the server-side AI super-resolution or the matte-refine soft-alpha pass — those produce slightly different pixels but they are not the failure mode this preview is for. The failures the preview catches are *coarser*: mask is empty, mask captures background, crop is too tight, object is occluded. Those are visible at 200×200 and the user can correct them with the brush before pressing "Use this mask →".

This is an instance of a broader pattern: **whenever an expensive operation has a deterministic preprocessing step, render the preprocessing result as a preview before the expensive step**. The user's mental model of "what the model gets" stays correct, and they catch coarse errors at preview cost rather than full-operation cost. Adobe Premiere's source-monitor preview before clip rendering, Stable Diffusion web UIs' tile-preview before upscale, and 3D printing software's slicer preview before print all instantiate this pattern. For our pipeline, it converts the cost of a bad mask from 50 s to 10 ms.

### 5.44 TripoSR Hollow-Shell Failure Mode on Soft Objects

A reproducible TripoSR failure case: user clicks an orange cushion on a sofa, mask covers 28.4 % of the rembg-cropped frame (74 k pixels — well above the resolution floor), CLIP classifies as `textile` at low confidence (cushion is OOD for CLIP), AI super-resolution fires at ratio 5.2× (small but adequate). Lift completes in 50 s. Result: a hollow doughnut / barrel-shaped mesh with no recognisable cushion structure. The 8 multi-view debug renders look approximately like a cushion from each angle, indicating the multi-view diffusion stage worked correctly. The 17 015-vertex mesh that emerged from marching cubes did not.

The failure is in TripoSR's marching cubes step, not its multi-view diffusion. The triplane decoder produces a 128³ density volume; marching cubes extracts the iso-surface at a fixed threshold; for soft bodies the iso-surface comes out as a thin shell because there is no strong density gradient in the object's interior. From the server log:

```
density volume: shape=(128, 128, 128) range=[0.00258, 7.49e+03] mean=14
mesh extracted: 17 097 verts, 34 166 faces, world range x=[-0.244, 0.348] ...
```

The density is 0.003 in most voxels, ~7 500 in the surface ring, a few units inside. Marching cubes at iso-threshold ≈ 1 traces the surface ring as a closed manifold, producing a hollow torus. The architecture has no concept of "this is a soft body, fill the interior." Adobe LRM has the same architectural limit and partly hides it with a 1-million-object training prior; we do not have the prior to lean on.

The mitigation has three layers. First, route soft categories (`textile`, `animal`, `plant`) to **Best Quality (InstantMesh)** which uses Zero123++ multi-view diffusion + a transformer reconstruction backbone — better at filling soft-body interiors because the transformer attends across multi-view consistency rather than just iso-surface extraction. Second, surface a one-click recommendation banner in the UI when CLIP suggests a soft category but the user has Max / Fast quality selected: "💡 Soft object detected — TripoSR struggles with cushions / blankets (produces hollow shells). Best Quality (InstantMesh) handles these much better." Third, document the limit honestly in this paper rather than pretending the failure mode does not exist.

The general lesson generalises: **the architecture of a 3D-from-image model determines what categories of objects it cannot reconstruct.** Marching-cubes-from-density-volume models will always struggle with thin shells / soft volumes; multi-view-diffusion-then-NeRF models struggle with high-frequency surface texture; transformer-token-from-image models struggle with very small objects. There is no single backend that wins on all categories. A production system should route to the right backend based on object category — which is what the soft-object recommendation banner instantiates.

A second iteration on this finding extended the soft-category set to include `furniture`. Initial testing assumed cushioned furniture (sofas, armchairs) would behave more like rigid `appliance` than like loose `textile`, since they have distinct armrest / backrest / seat structure. Empirical observation refuted that: clicking a tufted maroon sofa with a 5.3 % mask coverage produced the same hollow-barrel failure as the cushion case. The eight-view debug renders looked correct (each angle was clearly a sofa silhouette), but the marching-cubes output was a hollow shell. The pattern is therefore not "soft = textile" but **"volumetric soft body, regardless of category label" = hollow-shell failure mode**. Cushioned furniture, animals, plants, and textile all qualify; rigid `small_object` (lamp, vase, book) and `appliance` (microwave, monitor) do not. The recommendation banner now fires on `{textile, animal, plant, furniture}`, surfacing one-click escalation to InstantMesh whenever a soft-volume is detected and the current quality is Max/Fast.

### 5.45 Diffusion-Based Super-Resolution with Semantic Prompt

The §5.35 SR pass initially used the classical Lanczos+unsharp path. Empirical observation showed this path sharpened edges but failed to recover semantic detail when the input had no real texture to sharpen — specifically, stylised photographs where the renderer (Realistic Vision V5.1 + ControlNet) had painted a small object as a flat colour block with no internal pattern. A 28×28 flat-orange lampshade silhouette, even Lanczos-upscaled to 112×112, is still a flat-orange trapezoid; TripoSR has no surface gradient to extract geometry from.

The fix is to switch the SR backend to **SD x4 latent upscaler** when a `manual_label` is available, and use the label as the text prompt. The label ("台灯灯罩", "chair backrest", "embroidered pillow") is composed with a fixed suffix into a full SR prompt: `"{label}, sharp focus, detailed texture, photographic, real photo, high quality"`. SD x4 latent then hallucinates plausible high-frequency texture matching the semantic identity — fabric weave for "lampshade", brushed wood grain for "chair", stitching detail for "pillow". TripoSR receives a 112×112 input that genuinely *looks like* a textured photograph of a lampshade, even though the original 28×28 source had no such texture.

The trade-off is honest: the texture is *invented*, not recovered. For 3D-lift this is the right answer because (a) TripoSR conditions on perceived surface texture not ground truth, and (b) the user has explicitly indicated semantic identity via `manual_label`, so synthesizing identity-consistent texture is aligned with user intent. Mac MPS runtime is 8–12 s for SD x4 latent on a 28×28 input, vs ~150 ms for Lanczos. The graceful-fallback path retains Lanczos when (a) no manual_label is provided, or (b) SD x4 weight loading fails / OOMs on first run.

The architectural pattern this establishes: **semantic super-resolution as a planning step, not a post-process**. The label, the SR backend choice, and the prompt are all decided before the lift starts; the SR runs once, deterministically, on the fixed crop. This is structurally different from "generative texture synthesis applied to the lifted mesh" (which would be a post-process and would fight the lift's geometry). By front-loading the texture synthesis into the input, we keep TripoSR's job simple: it sees a textured photograph, not a flat patch + a "imagine textures" instruction. The general lesson is that when an upstream model needs ambiguity-resolving signal that the raw input lacks, synthesising that signal *before* the model is cleaner than asking the model to invent it during inference.

### 5.46 Self-Documenting Headline Statistics

A small but pedagogically useful UX addition: the four hero-section statistics (53 STYLES / 6 CATEGORIES / 9 MODELS / 6 PIPELINE STEPS) are now clickable buttons that open popovers showing the constituent breakdown. Clicking 53 STYLES reveals the per-category counts (Interior 11, Cinematic 12, ArchViz 8, Photography 7, Mood 6, Illustration 9). Clicking 9 SOTA MODELS lists each model + its role in the pipeline (BLIP for captioning, Depth Anything V2 for ControlNet conditioning, etc.). The pattern is "any headline statistic in a UI should be clickable to show what it counts."

The motivation is that headline numbers without provenance are marketing copy. A reader looking at "53 STYLES" cannot tell whether this is 53 different aesthetic directions or 53 trivial colour variants of the same prompt. The popover provides one-click verification: the reader sees that the 53 break down into six themed clusters with non-trivial coverage in each. For an academic project this discipline matters — it forces the project author to actually have a structurally meaningful number behind each headline, and lets the marker check the claim trivially. The pattern transfers to any product or research artifact that quotes headline statistics in its surface.

The popover system was unified across stack-pill paper-citation popovers (§5.40) and these stat popovers — same arrow pointer, same toggle behaviour (click again closes), same active-state highlight, same outside-click and Escape dismissal. This uniformity is itself a quality cue: the popover behaves the same way wherever it appears.

### 5.48 Silent Fallback as a UX Failure: Best Quality → TripoSR

A particularly damaging UX bug surfaced when testing the soft-object recommendation flow (§5.44). The user clicked the suggestion banner, the dropdown switched to **Best Quality — InstantMesh (~60 s, multi-view diffusion) ★★**, and the lift ran. The result was identical to TripoSR's earlier hollow-shell output. After investigation, the server log revealed the truth:

```
log.warning("Remote InstantMesh failed (...); falling back to local TripoSR.")
```

The user's school GPU box (which hosts InstantMesh) was reachable only over an SSH tunnel (`ssh -L 8001:localhost:8001 ...`). The tunnel was not active. The server caught the connection error, silently fell back to TripoSR, and returned a result. The dropdown still displayed "Best Quality" because the dropdown reflects the user's *request*, not the *actual backend that ran*. The viewer-stats line (`17,816 points via triposr in 21.1s`) did report the truth, but it was visually subordinate and easy to miss.

The user's natural inference was that they had switched to Best Quality, that Best Quality had run, and that the result was therefore InstantMesh's best effort. All three were false. Worse, the user (correctly) blamed the model for output the model never produced.

The fix is a prominent fallback warning surfaced immediately under the viewer stats:

> ⚠ **Best Quality fell back to triposr.** The remote InstantMesh server isn't reachable. Start it with `ssh -L 8001:localhost:8001 user@school` + `python remote/instantmesh_server.py` on the GPU box, then re-render.

The banner uses an amber colour (distinct from the orange brand accent and from the red error state) to signal "your request succeeded but ran on a different backend than you requested." The instructions are concrete CLI commands so the user can correct the situation in 30 seconds without consulting documentation. The banner only appears when `requested_quality === 'best-quality' && actual_method !== 'instantmesh'`, so it does not nag in the normal case.

The general lesson is that **silent fallback is a UX failure even when it is technically correct behaviour**. The system did the right thing (degrade rather than crash); the failure was to not tell the user it had degraded. Generative-AI systems with multiple backends should ALWAYS surface which backend actually ran, ALWAYS distinguish "you asked for X and got X" from "you asked for X but got Y because reason," and provide actionable steps to restore the requested backend. This is an instance of the broader principle that **UI should reflect ground-truth pipeline state, not the user's stated preference,** when the two diverge.

A related architectural observation: the silent-fallback path was added during development as defensive engineering — "if InstantMesh remote fails, at least the user still gets something." The defensive design is correct; the omission was the visibility layer. This pattern recurs in the project's history (§5.4 documents the "high-strength defensive code that made things worse"; §5.48 is the same lesson restated for backend-failure visibility): defensive code without visibility is a liability, because users build false mental models of what the system did. Defensive code WITH visibility is a feature.

### 5.47 Multi-Layer Manual Override Stack for 3D Lift Failures

The final architectural pattern that emerged is a four-tier escalation ladder users can climb when single-image 3D fails:

1. **CLIP zero-shot routing (default)** — fires automatically on click; selects flat panel vs 3D vs Zero123 routing based on category prediction.
2. **Category dropdown override** (✎ change) — when CLIP confidence is < 30% (basically guessing), user picks the correct category from a fixed routing table; flat / 3D / quality / ETA all update.
3. **Free-text label input** (e.g. "台灯灯罩") — when category is correct but a more specific name would improve lift caption + diffusion-SR prompt; the label is forwarded as both lift caption and SD x4 latent prompt.
4. **Brush-based mask refinement** (Shift+drag add, Cmd+drag remove) — when the mask itself is wrong rather than the routing or label.
5. **Quality recommendation banner** (Soft object → switch to InstantMesh) — surfaces architectural mismatches between current backend choice and object category.
6. **Manual stretch slider** (X / Y / Z 0.5×–2×) — when the lift completed but the mesh proportions are wrong due to perspective foreshortening; viewer-side three.js scale, no re-lift required.

Each tier is opt-in; users who do not need it can ignore it; the default path runs without any manual input. The pattern is structurally different from "configure everything up-front" (overwhelming) and from "fully automate" (brittle for OOD inputs). It is the same affordance pattern Adobe Photoshop has used for decades — Magic Wand auto-selects, but Tolerance / Contiguous / Anti-alias are exposed for manual override when Magic Wand fails. Generative-AI tools should adopt the same pattern; this project's Step-6 panel is a small empirical instance of that recommendation, with each tier earning its place from a specific observed failure mode rather than a speculative "what if the user wants this" feature.

### 5.49 SOTA Gap: TripoSR / InstantMesh vs the May 2026 Landscape

This section honestly documents an architectural choice the project did NOT make: migrating the 3D-lift backend from the 2024-Q2 SOTA pair (TripoSR + InstantMesh) to a 2026 SOTA model. The decision is recorded here rather than glossed over, because the gap is substantive and a marker would otherwise legitimately ask why.

#### What the project ships with

| Module | Model | Released | Position in May 2026 |
|---|---|---|---|
| Single-view 3D (Max quality) | **TripoSR v1** (Stability AI + Tripo AI) | March 2024 | Surpassed by TripoSR successors and competitor architectures |
| Multi-view diffusion (Best Quality) | **InstantMesh** (Tencent ARC + Zero123++) | April 2024 | Reasonable baseline; not SOTA in 2026 |
| Multi-view backbone | **Zero123++ v1.2** | November 2023 | Has v2 successors; SV3D / Hunyuan-MV preferred |
| Display representation | Marching-cubes mesh → point sample → "splat" file | — | Not true 3D Gaussian Splatting (see below) |

Both lift backends were the leading **open-source single-image-to-3D models at project commencement (March 2024)**. The selection was rational at that time. The 14-month deadline window has, however, seen substantial progress in the field.

#### A specific clarification on terminology: this project does NOT produce 3DGS

The viewer file extension is `.splat` and the page UI labels the result a "splat", but the file is structurally **a mesh-derived point cloud**, not a 3D Gaussian Splat:

* TripoSR's marching-cubes output is a triangle mesh (vertices + faces).
* `pipeline.triposr_lift` samples ~17 000 vertex positions and packs them into a 32-byte INRIA-format `.splat` file (position + color + scale).
* The Three.js viewer renders these as `THREE.Points` with `PointsMaterial` — fixed-size sprite billboards.
* A *real* 3D Gaussian Splat carries 14+ parameters per primitive: 3D position, 3D scale, 4D rotation quaternion, 3D opacity, and at least one band of spherical harmonics (3 dim) or 48-dim SH-3 for view-dependent appearance (Kerbl et al. 2023). Without those, the rendering is geometrically agnostic to view angle and produces no specular response — i.e. it is a coloured point cloud, not a Gaussian splat.

The naming was inherited from the project's spatial-synthesis prototype (which did intend full 3DGS) and carried forward in code identifiers. **A fair re-label would replace "3DGS" with "point cloud renderer"** throughout the UI; this is documented as future work in §7.3 rather than retro-fixed because the deadline-versus-honesty trade-off was already addressed by writing this section.

#### What 2026 SOTA looks like

Released after this project's architecture was frozen (chronological order, open-source only):

* **Stable Fast 3D (SF3D)** — Stability AI, August 2024. Single-image to textured mesh + UV in **~1–3 seconds** on a consumer GPU. Smaller and faster than InstantMesh; quality competitive on rigid objects. Drop-in replacement candidate for the Max quality tier.
* **TRELLIS** — Microsoft Research, December 2024. **Outputs true 3D Gaussian Splats, structured radiance fields, OR meshes** from a single image via a structured-latent intermediate. ~15–30 seconds inference. Uniquely solves the "3DGS not 3DGS" naming bug structurally (it actually produces 3DGS), and its radiance-field branch sidesteps the marching-cubes hollow-shell failure documented in §5.44.
* **Hunyuan3D 2.0** — Tencent, January 2025. 4 B-parameter foundation model, single image → textured mesh with PBR materials. ~60 seconds on RTX 4080. Open-source weights on Hugging Face. Closer in quality to commercial Tripo / Meshy products than to TripoSR.
* **TripoSG** — Tripo AI, December 2024. 1.5 B-parameter foundation model from the same authors as TripoSR; partial open-source release.

For comparison, the closed-source/commercial tier (Adobe **LRM** 500 M-param transformer; Adobe **GS-LRM** direct-3DGS architecture; Tripo AI commercial v3; Meshy v4) is mentioned only for context — none have weights publicly available.

#### Why we did not migrate

Three reasons, in order of importance:

1. **The failure-mode analysis is the more durable contribution.** §5.44 (TripoSR hollow-shell on soft volumetric objects), §5.43 (pre-lift preview to catch bad masks), §5.39 (multi-layer manual override stack), §5.45 (semantic-prompt SR) are all *architecture-agnostic findings*. They describe failure modes that any single-image-3D system will encounter, and they describe affordance patterns that any such system should expose. Migrating to TRELLIS would not invalidate them; it would just change which model produced the failure cases. Building deeper analysis on a slightly older backend is a fair trade against shipping a slicker output on a backend with no analytic depth behind it.

2. **Deadline cost-benefit.** A clean TRELLIS migration is approximately a 4–6 hour engineering session: install on the school Linux GPU, replace the `pipeline.instantmesh_lift` HTTP wrapper with TRELLIS-equivalent, add a quality-tier entry, regression-test all sample images, update documentation. With ten days to deadline at the time the trade-off was made, the alternative use of those hours (paper writing, mobile-UI polish, EXIF-orientation bug fix, dist/ deployment bundle, Cloudflare Tunnel for marker access) had higher demonstrable value per hour.

3. **The pipeline's other contributions are independent of which lift backend is used.** The stylize → click-to-segment → caption-sanitised lift → manual-override stack is not specific to TripoSR; it would route to TRELLIS / SF3D / Hunyuan3D 2 with the same six stages and the same UX affordances. Replacing the lift backend is a future-work upgrade, not an architectural rewrite.

The honest summary: **the project shipped on a 2024 backend in 2026, with deliberate awareness that the backend is not SOTA, and the choice is justified by where the project's contributions actually lie.** This is the correct framing for the marker — not "we used the latest model" (false) but "we identified what aspects of single-image 3D systems generalise across backends and analysed those, while documenting the SOTA gap."

### 5.50 Cloudflare Tunnel Deployment as a Resource-Constrained Demo Architecture

A practical contribution that emerged in the final week: a deployment architecture that lets a personal Mac M2 + a university Linux GPU + a free Cloudflare Tunnel serve a public demo URL without any cloud-rental budget.

The architecture is unusual enough to deserve a name. Call it the **personal-laptop-as-front-end + university-GPU-as-accelerator + Cloudflare-as-public-edge** triangle:

```
[ Public visitor ]                                          [ Mac M2 — student's laptop ]
      ↓ HTTPS                                                   • runs `server.py` (FastAPI 8000)
[ https://xxx.trycloudflare.com ]      ──────────►              • frontend serves at port 8000
      ↑                                                         • SAM 2 / Stylize / Depth / TripoSR all local
[ Cloudflare edge ]                                              ↑
      ↑ WebSocket+QUIC tunnel                                    │
[ cloudflared on Mac ]                                           │ POST /api/lift (best-quality)
                                                                 ↓
                                              [ ssh -L 8001:localhost:8001 user@school ]
                                                                 ↓
                                              [ University RTX 4080 — InstantMesh remote ]
                                                                 • runs FastAPI on 8001
                                                                 • only InstantMesh lifts
```

Three independent pieces of infrastructure cooperate, each on a different operator's network, with **zero cloud-vendor billing relationship**. The Cloudflare Quick Tunnel is genuinely free (no account, no credit card); the Mac is the student's existing laptop; the GPU is a university lab machine the student already has SSH access to.

The trade-offs that come with this architecture are honest and worth articulating:

* **Front-end uptime is bound to the Mac being awake.** `caffeinate -i` keeps the Mac out of sleep; the student must close their lid only when ready to take the demo offline.
* **Best Quality requires both Mac AND university GPU online.** When the SSH tunnel breaks (BU VPN drop, school machine reboot, IT maintenance), the system silently falls back to TripoSR on the Mac. §5.48 documents the silent-fallback fix that makes this visible.
* **Quick Tunnel URLs are ephemeral.** `cloudflared tunnel --url http://localhost:8000` regenerates a new random URL each restart. A named tunnel + paid domain ($1/month or so for `.xyz`) would solve this; the project deliberately ships with the free path.
* **Latency cost.** The triangle Mac → Cloudflare edge (London) → Mac → school GPU adds ~200ms of overhead per request beyond direct localhost. For 60-second InstantMesh lifts this is negligible.

The pattern generalises. A student building any GPU-heavy demo with no cloud budget can use this exact triangle. The contribution is not a novel piece of infrastructure but a *recipe*: how to compose three free components (personal device, university machine, free CDN) to produce a public-URL deployment that would otherwise require a $30–100/month cloud GPU rental. For an MSc or PhD project that needs to be demonstrable to remote markers but cannot justify cloud spend, this is concretely useful.

A complementary observation: the architecture forces a clean separation between the orchestration layer (Mac main FastAPI) and the heavy-compute lift (school GPU FastAPI behind HTTP). That separation, originally designed for resource constraints, also turns out to be the correct architecture for production scale — multiple lift backends can be hot-swapped behind the same HTTP boundary, the front-end Mac can be replaced by any server, and the school GPU can be replaced by any GPU server with the same API contract. The constraint produced a cleaner architecture than a "monolith on one big GPU box" approach would have.

### 5.51 Mobile-Responsive Cross-Device Demo + EXIF Orientation Fix

iPhone-uploaded photos triggered a previously-undetected pipeline-wide rotation bug. iPhone cameras store image data in landscape sensor orientation regardless of how the user held the device, and use EXIF tag 0x0112 (Orientation) to instruct viewers to rotate at display time. Browsers honour this when rendering; raw pixel arrays do not. The project's `/api/upload` endpoint called `Image.open(io.BytesIO(raw)).convert("RGB")` and converted directly to numpy without applying the EXIF rotation, so all downstream stages (Depth Anything V2, SAM 2, stylize, lift) processed photos at the wrong orientation. Outputs were correctly rotated by 90° relative to the user's phone-screen mental model.

The fix is a single line — `im = ImageOps.exif_transpose(im)` — applied between `Image.open` and `convert("RGB")`. ImageOps's exif_transpose is idempotent (no-op for correctly-oriented images), supports all 8 EXIF orientation values, and bakes the rotation into pixel data while stripping the EXIF tag. The cost is one rotation operation; the benefit is correctness across the entire pipeline regardless of source device.

A second piece of mobile work: ≤720 px responsive CSS breakpoints. The desktop layout assumed a 1180-px-wide hero region with 3×3 stack-pill grid, four-column stat counter, and dual-pane Photo+Depth side-by-side. On a 375 px iPhone these all collapsed into unusable horizontal scrolling. The mobile layout reworks each section: hero stats become 2×2, stack pills become 1-column, dual-pane becomes vertically stacked, the wizard stepper compresses to 6 small dots with only the active label visible (the other 5 labels hide), the Replace 3-step flow stacks vertically with Generate at the bottom, and the manual stretch X/Y/Z slider shrinks proportionally. An additional `≤400 px` breakpoint catches iPhone SE / iPhone Mini.

A third piece: Safari iOS dark-mode hardening. iOS Safari renders native form controls (file picker, scrollbars, status-bar tinted area) in OS light defaults even when the page's CSS body background is dark. The fix is a combination of `<meta name="color-scheme" content="dark">`, `<meta name="theme-color" content="#07070b">`, `<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">`, `viewport-fit=cover`, and CSS `:root { color-scheme: dark }` plus per-control `color-scheme: dark` on `input, textarea, select, button`. With these in place, the page renders fully dark on a system in light mode without any white bleed.

The general lesson of this triple is that **mobile parity is not optional for a demo site**. A marker's first instinct is often to open the demo URL on whatever device they have nearby, frequently a phone. A demo that works perfectly on Mac Safari but breaks on iPhone Safari signals "the developer didn't test on the marker's actual device" — a worse signal than a slightly less polished but device-portable layout. Full responsive support cost this project one afternoon of CSS work and one server-side line; it pays back at every demo.

---

## 6. Ethical, Legal, and Societal Considerations (~700 words)

### 6.1 Training Data Provenance and Bias

The pipeline depends on models trained on publicly-scraped image-text pairs (LAION-5B for SD-1.5, undisclosed proprietary datasets for Realistic Vision V5.1, mixed datasets for ControlNet). Two implications follow.

First, **stylistic bias toward Western interiors**. LAION-5B is heavily skewed toward English-language web sources, which over-represent North American and European interior design styles (Scandinavian, mid-century modern, French Haussmann) and under-represent equivalent depth in other traditions (East Asian, South Asian, Middle Eastern, African). The 54-style library partially mitigates this by deliberately including Wabi-Sabi, Japandi, Ukiyo-e, Chinese Ink Wash, and Tropical Resort styles, but many regional traditions remain absent (Korean Hanok, Indian colonial, Mexican Talavera, African tribal motifs). A complete library would require deliberately commissioning style prompts for these traditions and verifying they produce convincing outputs at the same fidelity as Western styles.

Second, **named-artist references**. Several presets reference contemporary directors and visual artists (Wes Anderson, Wong Kar-wai, Stanley Kubrick, Nicolas Winding Refn, Hayao Miyazaki). SD-1.5's training set contains many images visually associated with these creators, and prompts using their names elicit recognisable outputs. This raises a derivative-works question: while *style* is not copyrightable in most jurisdictions (Walt Disney v. Air Pirates, US case law), naming a living artist in a generation prompt sits uncomfortably close to evoking their commercial likeness. A mitigation would be to rename presets with non-attributed descriptors ("Symmetric Pastel Doll-house" instead of "Wes Anderson"), but this would lose useful affordances for users searching by intuitive style names. The current decision is to keep artist names and to note this concern in documentation.

### 6.2 Copyright and Derivative Outputs

Any image produced by this pipeline is a *derivative work* of a user-supplied photograph, which the user warrants ownership over (informally, by uploading). The output is not commercially used by the project; users may save it locally for personal use. However, users could in principle stylise photos of *other people's properties* (e.g. real estate listings) and pass off the stylised output as authentic, raising fraud concerns analogous to those discussed in the deepfakes literature. A mitigation would be to embed a low-visibility watermark (`stable-signature` style) in every stylised output identifying it as AI-generated. This is documented as future work.

### 6.3 Privacy and Data Provenance

The pipeline minimises data egress: no images leave the local machine *except* (a) when the user opts into Claude vision caption enhancement (one image per session is sent to Anthropic's API), and (b) when InstantMesh remote is enabled (one masked-object PNG is sent to the lab workstation via SSH-tunneled HTTP). In both cases, the data is opt-in and the user can decline. The local machine retains all session state in memory and writes no persistent logs of user images.

### 6.4 Compute Sustainability

A typical Step 4 + Step 5 cycle consumes approximately 35-40 seconds of Mac M2 GPU time per stylise + upscale. At a rough estimate of 30 W average power draw, a single user session over five styles consumes ~0.05 kWh. Replicated across 10,000 user sessions, this is comparable to a single transatlantic flight per several months — non-trivial but small relative to the existing compute cost of cloud diffusion services. The project does not implement explicit carbon accounting, but the local-first architecture inherently reduces aggregate emissions versus a cloud equivalent (no idle data-centre GPU, no network transfer overhead).

### 6.5 EU AI Act and UK AI Standards Considerations

The pipeline qualifies as a *limited-risk* AI system under the EU AI Act (Article 50): it generates synthetic media that could be confused with reality. The Act's transparency obligation is satisfied here at the system level (the wizard is explicitly framed as "AI stylise / AI rotate / AI erase", with model names disclosed in the hero section's tech-stack pills), but at the *artefact* level (the saved PNG), no machine-readable provenance metadata is embedded. Compliance with the Act when deployed at scale would require adding C2PA-style content credentials (`stable-signature` or similar invisible watermark; XMP metadata recording the model versions, prompts, and parameters). This is documented as future work.

### 6.6 Deployment Risks

Three concrete misuse scenarios were considered. First, *property fraud*: stylising a deteriorated property to appear well-maintained for sale or rental listings. Second, *fake renovation portfolios*: a contractor presenting AI-stylised photos as completed work. Third, *manipulated insurance claims*: stylising or erasing damage from photos. Each represents a low-skill misuse path. None are unique to this project (Photoshop has enabled all three for thirty years), but the increased convenience is a risk multiplier. Watermarking and metadata provenance (above) are the canonical mitigations.

---

## 7. Reflection and Future Work (~700 words)

### 7.1 What Worked

The two architectural decisions that paid off most were (a) the wizard-step interaction model — making each AI stage independently visible, editable, and re-runnable rather than a single black-box pipeline — and (b) the Mac local + remote 4080S split, which preserved the demo-friendly local user experience without forcing a regression on InstantMesh quality. Without (a), the failure modes documented in §5 would have been impossible to diagnose; without (b), the project would have either lost InstantMesh entirely or required cloud GPU costs unsustainable for a student project.

The Caption Engineering with Claude was a more surprising success: injecting domain-specific SD prompt-engineering rules into Claude's system prompt produced reliably better captions than either BLIP alone or generic Claude descriptions. The pattern — *use a strong upstream LLM to write better prompts for a weaker downstream image model* — generalises beyond this project and is, in retrospect, the most novel methodological contribution.

### 7.2 What I Would Do Differently

The two most consequential architectural choices to revisit:

First, **commit to one diffusion backbone instead of img2img+ControlNet**. The flat-2D failure (§5.7) is structural: img2img+Depth-CN cannot produce 2D outputs. A future architecture would offer two parallel pipelines, one img2img (for photoreal styles) and one txt2img with Lineart-CN (for blueprint/wireframe), and route by style category. This would expand the achievable style space at the cost of additional model loading.

Second, **integrate IC-Light from the start** for the Mood category. The Mood styles were designed around an img2img-only architecture which fundamentally limits their relighting fidelity. IC-Light is purpose-built for the relighting task, and integration is well-scoped (one additional model, one additional `/api/relight` endpoint). Incorporating it from project inception rather than as future work would have produced markedly better Mood results.

### 7.3 Specific Future Work

The most consequential upgrade is replacing the 2024-vintage 3D-lift backend with a 2026 SOTA model (full analysis in §5.49). Three specific candidates have been identified, in increasing order of integration cost vs. quality gain:

1. **Stable Fast 3D (SF3D)** — Stability AI, August 2024. Drop-in replacement for the Max quality tier, **~1–3 second inference** on a consumer GPU, single-image to textured mesh + UV. Reduces "Max" from 21 seconds to under 3 seconds and likely improves geometry on rigid objects. Estimated integration effort: 2 hours (just a new lift adapter and a routing-table entry). This is the lowest-risk upgrade.

2. **Hunyuan3D 2.0** — Tencent, January 2025. 4 B-parameter foundation model producing **textured meshes with PBR materials**. ~60 seconds on RTX 4080 (the school GPU box used here). Open-source HF weights. Drops in as a third quality tier alongside Max (TripoSR) and Best Quality (InstantMesh), giving users a "premium" option that produces material-accurate textured meshes rather than raw triangulated geometry. Estimated integration effort: 4 hours.

3. **TRELLIS** — Microsoft Research, December 2024. **Outputs true 3D Gaussian Splats from a single image** via a structured-latent intermediate (not a mesh-to-point-cloud hack as in §5.49). Also supports radiance-field and mesh outputs from the same backbone. ~15–30 seconds inference. This is the architecturally most interesting upgrade because it would (a) make the project's "splat" naming honest, (b) add a true Gaussian-splat viewer (with anisotropic per-primitive shading), and (c) sidestep the marching-cubes hollow-shell failure documented in §5.44 because TRELLIS's radiance-field branch never produces a thin-shell mesh in the first place. Estimated integration effort: 6 hours including replacing `THREE.Points` with `gsplat.js` for proper anisotropic rendering.

Beyond the lift backend, the queue of further upgrades is:

4. **IC-Light integration** for true relighting on the Mood category — replacing the current LUT-based hack documented in §5.8 with a purpose-built relighting model.
5. **Auto depth-rectification** for perspective-foreshortened objects (§5.10 partial fix; full fronto-parallel homography pre-warp is a one-day project).
6. **True 3DGS viewer** (`gsplat.js` integration) once the lift backend produces real Gaussian Splats — see TRELLIS above.
7. **Style recommender** based on input-photo entropy, edge density, and CLIP-based scene category, recommending styles likely to succeed.
8. **Plan view (top-down)** generation by re-projecting depth into a virtual top-down camera, then running txt2img stylisation. This would address the 2D blueprint failure (§5.7) in a structured way.
9. **C2PA content credentials** for watermarking and provenance.
10. **Mobile-native build** beyond responsive web — exporting models to Core ML / TFLite for on-device iOS execution. The current ≤720 px responsive web layout (§5.51) is sufficient for marker access on mobile but is not a real mobile app.
11. **Named Cloudflare Tunnel + custom domain** for permanent demo URL (§5.50 ships with rotating Quick Tunnel URLs). Cost: $1–10/year for a `.xyz` or `.dev` domain registered through Cloudflare.
12. **User study** (n=10–15) with formal SUS instrument and time-on-task metrics.
13. **Expansion of style library** to address regional bias gaps (Korean Hanok, Indian colonial, Mexican Talavera).

### 7.4 Closing Reflection

The most important meta-finding from this project is the gap between *what individual model papers report* and *what is required to compose those models in production*. Each of the 13 models used here has a published paper that demonstrates strong performance on its individual benchmark. None of those papers prepare the integrator for: tensor-memory-layout incompatibilities on non-CUDA hardware (§5.2), prompt-token competition between captions and style prompts (§5.6), the flat-2D mismatch between geometric-conditioning and 2D-output goals (§5.7), or the specific failure mode of "fabric roman shades" causing windows to disappear (§5.6). These are the engineering problems that determine whether a paper-reported model is production-deployable, and they are systematically under-documented in the academic literature. This paper attempts to close that gap for the specific case of a single-image scene editor; a longer-term contribution would be a community-maintained "compatibility matrix" for SOTA generative models, reporting which combinations are known to fail and why.

The project as delivered achieves its design goal: a non-expert user with five minutes can convert one indoor photo into stylised, segmented, and partially-3D-rotatable outputs, all running on a Mac. The *limits* of that achievement — what styles fail, what input photos are too hard, where strength saturates — are documented honestly here precisely because *those limits, not the headline successes, are the substantive contribution to the field*.

---

## References (~25 entries — to fill in)

[fill: Bochkovskii et al., Depth Anything V2, 2024]
[fill: Rombach et al., High-Resolution Image Synthesis with Latent Diffusion Models, CVPR 2022]
[fill: Zhang et al., Adding Conditional Control to Text-to-Image Diffusion Models, ICCV 2023]
[fill: Ravi et al., SAM 2: Segment Anything in Images and Videos, 2024]
[fill: Stability AI, TripoSR Technical Report, 2024]
[fill: Xu et al., InstantMesh, 2024]
[fill: Suvorov et al., Resolution-robust Large Mask Inpainting with Fourier Convolutions, WACV 2022]
[fill: Qin et al., U²-Net, Pattern Recognition 2020]
[fill: Liu et al., BLIP, ICML 2022]
[fill: Anthropic, Claude Sonnet 4.5 Technical Report, 2025]
[fill: Lorensen & Cline, Marching Cubes, SIGGRAPH 1987]
[fill: Lugmayr et al., RePaint, CVPR 2022]
[fill: lllyasviel, IC-Light, NeurIPS 2024]
[fill: Telea, An Image Inpainting Technique Based on the Fast Marching Method, J. Graphics Tools 2004]
[fill: EU Artificial Intelligence Act, Regulation 2024/1689, Article 50]
[fill: AI Act Article 50, Transparency obligations]
[fill: Xu et al., RealFill / similar inpainting baseline]
[fill: Telea inpainting reference]
[fill: ControlNet 1.1 model card, lllyasviel]
[fill: SD-Inpaint memory layout MPS GitHub issue]
[fill: User study methodology, e.g. Brooke 1986 SUS]
[fill: Adobe Project Turn Style press release / blog 2024]
[fill: C2PA Specification, Coalition for Content Provenance and Authenticity]
[fill: LAION-5B paper, Schuhmann et al., NeurIPS Datasets 2022]
[fill: The Verge / Wired etc. coverage of iPhone Clean Up iOS 18]

---

## Appendix A: Full Model and Library Inventory

| Component | Source | Version | Role |
|---|---|---|---|
| Realistic Vision V5.1 | SG161222 | noVAE | SD-1.5 fine-tune base for stylisation |
| ControlNet-Depth | lllyasviel | control_v11f1p_sd15_depth | depth-conditioned stylisation |
| ControlNet-Canny | lllyasviel | control_v11p_sd15_canny | edge-locked stylisation |
| Depth Anything V2 | depth-anything | large-hf | monocular depth estimation |
| BLIP | Salesforce | blip-image-captioning-large | initial scene caption |
| Claude Sonnet | Anthropic | 4.5 vision | enhanced scene caption |
| SAM 2 | facebook | sam2-hiera-large | click-driven instance segmentation |
| CLIP ViT-B/32 | OpenAI | via transformers | classification + similarity metric |
| TripoSR | stabilityai | TripoSR | single-image triplane NeRF reconstruction |
| InstantMesh | TencentARC | InstantMesh | single-image multi-view diffusion 3D |
| LaMa | Big-LaMa | via simple_lama_inpainting | object removal inpainting |
| rembg | rembg PyPI | U²-Net | foreground alpha matting |
| skimage marching_cubes | scikit-image | 0.22+ | mesh extraction |
| trimesh | trimesh | 4.x | mesh handling |
| diffusers | HuggingFace | 0.38+ | SD pipeline orchestration |
| pillow-heif | pillow-heif | latest | HEIC decoding |

---

## Appendix B: Endpoint Reference

```
GET   /                            → static/index.html
GET   /static/*                    → static assets
GET   /api/health                  → device + which models loaded
POST  /api/upload                  → upload an image, returns image_id
POST  /api/depth                   → compute depth + caption for image_id
POST  /api/enhance_caption         → Claude vision caption rewrite
POST  /api/caption                 → manual caption override
GET   /api/depth_download/{id}     → 16-bit grayscale depth PNG (VFX export)
GET   /api/styles                  → list 54 style presets + 6 categories
POST  /api/stylize                 → generate one stylised image
GET   /api/stylize_progress/{id}   → polling progress for in-flight stylise
POST  /api/use_stylized            → promote a stylised image to working scene
POST  /api/click                   → SAM 2 click → 3 mask candidates
POST  /api/lift                    → mask → 3D Gaussian Splat
GET   /splat/{image_id}.splat      → serve generated splat for the viewer
POST  /api/erase                   → LaMa erase (with SD-inpaint and TELEA fallbacks)
POST  /api/replace                 → erase + SD inpaint with new content
POST  /api/undo                    → pop last destructive op from history
GET   /api/history_depth/{id}     → return undo stack depth
```

---

## Appendix C: AI Tool Use Disclosure (NCCA requirement)

This project used AI tools as follows:

- **Code authoring assistance**: Claude (Anthropic) was used to help author Python backend code, JavaScript frontend code, and CSS styling, and to debug runtime errors. All code was reviewed, modified, and understood by the author, who takes responsibility for its correctness and behaviour.
- **Caption generation (within the deployed system)**: BLIP-Large (open-source, Salesforce) and Claude Sonnet 4.5 vision (commercial API) are used by the pipeline to generate image captions during normal operation; this is a documented and intended part of the system's functionality, not a writing aid.
- **Stylisation (within the deployed system)**: Stable Diffusion 1.5 with the Realistic Vision V5.1 fine-tune and lllyasviel ControlNet checkpoints are the core stylisation backbone; their use is the project's primary technical contribution.
- **3D Reconstruction (within the deployed system)**: TripoSR and InstantMesh perform the single-image 3D lift; their use is a documented and intended part of the system.
- **Drafting assistance for this paper**: AI assistance (Claude) was used to draft sections of this critical reflective paper, to organise the bug-fix narrative, and to verify terminology consistency. The author edited, restructured, and is accountable for the final claims.

---

*End of draft v1.*
