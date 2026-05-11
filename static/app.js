/*
 * app.js — click_to_rotate full pipeline wizard
 * ==============================================
 * Step 1: upload  →  Step 2: depth  →  Step 3: pick style  →
 * Step 4: stylize →  Step 5: confirm →  Step 6: click (rotate or erase)
 */

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

const MAX_STYLES = 3;

const state = {
  imageId: null,
  imageWH: [0, 0],
  selectedStyles: [],         // up to MAX_STYLES style objects
  stylizedResults: [],        // {style, b64} per rendered style
  pickedResultIdx: null,      // which result the user chose in Step 5
  selectedStyle: null,        // back-compat: mirrors selectedStyles[0]
  stylizedReady: false,
  lastMaskB64: null,
  pasteBbox: null,
  splatLoaded: false,
  step: 1,
  granLevels: [],
  granIdx: 0,
  // Classify override — when the user picks a category from the
  // banner's "✎ change" dropdown, we stash the key here and pass it as
  // `manual_category` on the next /api/lift call.  Cleared whenever a
  // new mask is selected (each click → fresh classification round).
  manualCategory: null,
  // Free-text object label — user types something specific like
  // "台灯灯罩" (lamp shade) or "chair backrest", which is passed to the
  // 3D-lift backend as the caption.  More informative than the whole-
  // scene caption when only one object is being lifted.
  manualLabel: null,
  // Cached list of available categories from the most recent /api/classify
  // response — used to populate the override dropdown.
  classifyAvailable: [],
};

let viewer = null;

// Defensive helper — bind handler only if element exists
const bind = (sel, evt, handler) => {
  const el = $(sel);
  if (el) el.addEventListener(evt, handler);
  else console.warn('Element not found, skipping handler:', sel);
};

// ── boot ─────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', async () => {
  // Step 1
  bind('#upload-btn', 'click', (ev) => {
    ev.preventDefault();
    $('#file-input').click();
  });
  bind('#file-input', 'change', onUpload);
  bind('#goto-2', 'click', () => goStep(2));
  // "Choose a different photo" — resets to the empty upload state and
  // re-opens the OS file picker.  Lets the user swap the source image
  // without having to refresh the page or restart the wizard.
  bind('#reupload-btn', 'click', (ev) => {
    ev.preventDefault();
    resetUploadState();
    $('#file-input').value = '';      // allow re-picking the same file
    $('#file-input').click();
  });
  // Auto-save the scene caption when user finishes editing it.  blur is
  // the natural "I'm done typing" signal.  We used to also save on Enter,
  // but the field is now a <textarea> (Claude-vision captions can be 2-3
  // lines) so Enter just inserts a newline; user clicks elsewhere to save.
  bind('#scene-caption', 'blur', saveCaption);
  // Auto-grow the textarea as content changes so multi-line captions
  // (especially Claude-enhanced ones) are fully visible without scroll.
  bind('#scene-caption', 'input', () => autoGrowCaption());
  // ✨ Enhance with Claude — replaces BLIP's short caption with a richer
  // Claude-vision description (structure + layout + materials, colour-
  // neutral so it doesn't fight the style prompt).
  bind('#enhance-caption-btn', 'click', enhanceCaption);
  // ↓ Optional VFX export — 16-bit grayscale Z-pass for Nuke/AE/Blender.
  bind('#dl-depth-vfx', 'click', downloadDepthVFX);

  // dragover on body
  document.body.addEventListener('dragover', (e) => { e.preventDefault();
    $('#upload-drop')?.classList.add('drag'); });
  document.body.addEventListener('dragleave', () => $('#upload-drop')?.classList.remove('drag'));
  document.body.addEventListener('drop', (e) => {
    e.preventDefault(); $('#upload-drop')?.classList.remove('drag');
    if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]);
  });

  // Hero examples — populate the strip from /static/hero/examples.json,
  // wire each tile to fetch+upload the curated image, and the ⓘ badge to
  // reveal the Claude-engineered prompt that produced it.
  populateHeroExamples().catch(err => {
    console.warn('[hero] failed to load examples:', err);
  });

  // Auto-gallery collapse toggle
  bind('#auto-gallery-toggle', 'click', () => {
    const ag = document.getElementById('auto-gallery');
    if (ag) ag.classList.toggle('collapsed');
  });

  // Step 2 → 6 navigation buttons
  bind('#goto-3', 'click', () => goStep(3));
  await loadStyles();
  // Step 3 → Step 4: clicking "Generate →" already declares intent to
  // render, so we auto-fire runStylize on entry instead of forcing the
  // user to scroll past the controls and click "Render" again.
  // Midjourney / DALL·E / Firefly all do this — no double-confirm.
  bind('#goto-4', 'click', () => {
    goStep(4);
    // Don't re-render if results are already on screen (user came back via Back).
    const grid = document.getElementById('multi-results');
    const hasResults = grid && grid.querySelectorAll('.multi-card[data-b64]').length > 0;
    if (!hasResults) {
      // Defer one frame so the wizard transition animation doesn't fight
      // the spinner cards being mounted.
      requestAnimationFrame(() => runStylize());
    }
  });
  // Manual "Re-render all" button stays available — useful when user
  // tweaks the global strength / canny without changing style selection.
  bind('#run-stylize', 'click', runStylize);
  bind('#goto-5', 'click', () => goStep(5));
  bind('#goto-6', 'click', confirmStylized);

  // Back buttons
  $$('.back-btn').forEach(b =>
    b.addEventListener('click', () => goStep(parseInt(b.dataset.target))));

  // Undo button — pops last erase/replace/use_stylized from server-side
  // history stack and refreshes the working canvas.
  bind('#undo-btn', 'click', onUndo);

  // Step 6 click+interact handlers
  bind('#overlay-canvas', 'click', onCanvasClick);
  bind('#commit-btn', 'click', onCommit);
  bind('#reset-cam', 'click', () => viewer && viewer.reset());
  bind('#close-composite', 'click', () => $('#composite-pane').classList.add('hidden'));
  bind('#download-btn', 'click', downloadComposite);

  // GraCo granularity slider
  bind('#gran-slider', 'input', onGranSliderChange);
  bind('#gran-confirm', 'click', onGranConfirm);

  // Classify override — "✎ change" button + dropdown for fixing
  // wrong CLIP predictions before lift.
  bind('#classify-edit-btn', 'click', onClassifyEditClick);
  bind('#classify-override-select', 'change', onClassifyOverrideChange);
  bind('#classify-override-cancel', 'click', onClassifyOverrideCancel);
  bind('#classify-override-apply', 'click', onClassifyOverrideApply);
  // Enter inside the label field also applies (faster UX than mouse-to-button)
  bind('#classify-override-label', 'keydown', (ev) => {
    if (ev.key === 'Enter') {
      ev.preventDefault();
      onClassifyOverrideApply();
    }
  });

  // Show/hide the replace prompt row when mode changes
  document.querySelectorAll('input[name="action-mode"]').forEach(r =>
    r.addEventListener('change', () => {
      const isReplace = document.querySelector('input[name="action-mode"]:checked').value === 'replace';
      const row = $('#replace-row');
      if (row) row.classList.toggle('hidden', !isReplace);
      if (isReplace) updateReplaceStatusHint();
    })
  );

  // Explicit Generate button for Replace mode — primary action.
  bind('#replace-generate-btn', 'click', () => {
    const prompt = ($('#replace-prompt')?.value || '').trim();
    const hint = $('#replace-status-hint');
    if (!prompt) {
      if (hint) hint.innerHTML = '<span class="error">Type a prompt first</span> — what should replace the masked area?';
      $('#replace-prompt')?.focus();
      return;
    }
    if (!state.lastMaskB64) {
      if (hint) hint.innerHTML = '<span class="error">Click the object on the image first</span> — we need a mask before generating.';
      return;
    }
    runReplace();
  });

  // Enter inside the prompt input also generates
  bind('#replace-prompt', 'keydown', (ev) => {
    if (ev.key === 'Enter') {
      ev.preventDefault();
      $('#replace-generate-btn')?.click();
    }
  });
  bind('#replace-style-hint', 'keydown', (ev) => {
    if (ev.key === 'Enter') {
      ev.preventDefault();
      $('#replace-generate-btn')?.click();
    }
  });
  // Live update the 3-step hint as the user types / clicks
  bind('#replace-prompt', 'input', updateReplaceStatusHint);

  // ── Brush mask refinement ────────────────────────────────────────────
  // Dual-mode click handler:
  //   - Click without movement → SAM 2 segment (old behaviour, kept).
  //   - Drag with shift OR cmd held → brush paint into the mask.
  //     shift+drag = add to mask (orange brush)
  //     cmd/ctrl+drag = erase from mask (red brush with X)
  // Movement threshold 4 px separates click from drag.  Brush size is
  // configurable via the #brush-size slider (image-coord pixels).
  bind('#brush-size', 'input', () => {
    const s = parseInt($('#brush-size').value, 10) || 36;
    state.brushSize = s;
    const out = $('#brush-size-val');
    if (out) out.textContent = `${s} px`;
    // Update visible cursor radius right away if it's currently shown
    syncBrushCursorSize();
  });
  // Initialise brush state from default slider value
  state.brushSize = parseInt($('#brush-size')?.value || '36', 10);
  bindBrushCanvas();

  // Stretch sliders — each axis pushes a viewer.setMeshScale update.
  // Reset button returns all three to 1.0×.
  function applyStretch() {
    if (!viewer || !viewer.setMeshScale) return;
    const sx = parseFloat($('#stretch-x')?.value || '1') || 1;
    const sy = parseFloat($('#stretch-y')?.value || '1') || 1;
    const sz = parseFloat($('#stretch-z')?.value || '1') || 1;
    viewer.setMeshScale(sx, sy, sz);
    const fmt = (v) => `${v.toFixed(2)}×`;
    if ($('#stretch-x-val')) $('#stretch-x-val').textContent = fmt(sx);
    if ($('#stretch-y-val')) $('#stretch-y-val').textContent = fmt(sy);
    if ($('#stretch-z-val')) $('#stretch-z-val').textContent = fmt(sz);
  }
  bind('#stretch-x', 'input', applyStretch);
  bind('#stretch-y', 'input', applyStretch);
  bind('#stretch-z', 'input', applyStretch);
  bind('#stretch-reset', 'click', () => {
    ['#stretch-x', '#stretch-y', '#stretch-z'].forEach(s => {
      const el = $(s);
      if (el) el.value = '1.0';
    });
    applyStretch();
  });

  // Initialise 3D viewer (graceful)
  try {
    if (typeof THREE === 'undefined') throw new Error('THREE not loaded');
    if (typeof THREE.OrbitControls === 'undefined') throw new Error('OrbitControls not loaded');
    viewer = new SplatViewer($('#viewer-canvas'));
  } catch (e) {
    console.error('3D viewer init failed:', e);
  }

  // Device tag
  try {
    const h = await fetch('/api/health').then(r => r.json());
    const tag = $('#device-tag');
    if (tag) tag.textContent = `device: ${h.device}`;
  } catch (_) { /* server may still be booting */ }
});


// ── step navigation ─────────────────────────────────────────────────
function goStep(n) {
  state.step = n;
  $$('.wizard-step').forEach(el => {
    el.classList.toggle('hidden', parseInt(el.dataset.step) !== n);
  });
  $$('#stepper .step').forEach(el => {
    const sn = parseInt(el.dataset.step);
    el.classList.toggle('active', sn === n);
    el.classList.toggle('done', sn < n);
  });

  // Trigger lazy actions when entering certain steps
  if (n === 2 && state.imageId) loadDepth();
  if (n === 4 && state.selectedStyle) {
    $('#active-style-label').textContent = state.selectedStyle.name;
  }
  if (n === 5 && state.stylizedReady) {
    showConfirmGrid();
  }
  if (n === 6 && state.imageId) {
    initSourceCanvas();
    refreshUndoButton();
    // Kick off auto-detect in the background.  Gallery shows up after
    // ~10s without blocking the user — they can click manually in the
    // meantime, and the gallery appears as soon as detection finishes.
    // Re-entering Step 6 with the same image hits the server-side cache.
    if (!state._autoDetectRunning) {
      state._autoDetectRunning = true;
      startAutoDetect(state.imageId)
        .catch(err => console.warn('[auto_detect] background start failed:', err))
        .finally(() => { state._autoDetectRunning = false; });
    }
  }
}


// ── Step 1 — upload ─────────────────────────────────────────────────
function onUpload(ev) {
  const f = ev.target.files[0];
  if (f) handleFile(f);
}

/* ════════════════════════════════════════════════════════════════════════
 * Auto-detect gallery (paper §5.62) — multi-object selection surface
 * ──────────────────────────────────────────────────────────────────────
 * Calls /api/auto_detect after image upload, renders 12 thumbnails of
 * detected objects, lets the user pick one to lift.  Falls back silently
 * to the manual click-to-segment flow if SAM 2 auto-mask is unavailable.
 * ════════════════════════════════════════════════════════════════════════ */
async function startAutoDetect(imageId) {
  if (!imageId) return;
  const wrap = document.getElementById('auto-gallery');
  const loading = document.getElementById('auto-gallery-loading');
  const elapsedEl = document.getElementById('auto-gallery-elapsed');
  if (loading) loading.classList.remove('hidden');
  if (wrap) wrap.classList.add('hidden');

  // Live elapsed-time counter so user sees the ~10s detection isn't stuck.
  const t0 = Date.now();
  const tick = setInterval(() => {
    if (elapsedEl) elapsedEl.textContent =
      `${((Date.now() - t0) / 1000).toFixed(1)}s`;
  }, 200);

  let resp;
  try {
    resp = await fetch('/api/auto_detect', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image_id: imageId, max_objects: 12 }),
    });
  } finally { clearInterval(tick); }

  if (loading) loading.classList.add('hidden');

  if (!resp.ok) {
    console.warn('[auto_detect] failed:', resp.status, resp.statusText);
    return;
  }
  const d = await resp.json();
  const objs = d.objects || [];
  if (!objs.length) {
    console.info('[auto_detect] returned 0 objects, falling back to manual click.');
    return;
  }

  state.autoObjects = objs;
  renderAutoGallery(objs);
}

function renderAutoGallery(objs) {
  const wrap = document.getElementById('auto-gallery');
  const grid = document.getElementById('auto-gallery-grid');
  const countEl = document.getElementById('auto-gallery-count');
  if (!wrap || !grid) return;
  grid.innerHTML = '';
  if (countEl) countEl.textContent = `(${objs.length})`;

  // Sort: primary by confidence DESC, secondary by area_frac DESC.
  // High-confidence "labelled" objects rank first; bigger objects within
  // a confidence tier float up.  This puts the obvious "sofa / lamp"
  // tiles on top instead of buried under low-confidence surface masks.
  const sorted = [...objs].sort((a, b) => {
    if (Math.abs(b.confidence - a.confidence) > 0.03)
      return b.confidence - a.confidence;
    return b.area_frac - a.area_frac;
  });

  for (const obj of sorted) {
    const tile = document.createElement('button');
    tile.type = 'button';
    tile.className = 'auto-tile';
    tile.dataset.label = obj.label;
    tile.title = `${obj.label} (${Math.round(obj.confidence * 100)}%) — ${
      (obj.area_frac * 100).toFixed(1)}% of image`;

    // Render the masked object on a small canvas: source-image cropped to
    // bbox, alpha-multiplied by the mask.  Done client-side so we don't
    // need a separate /api/auto_detect_thumbnail endpoint.
    const canvas = document.createElement('canvas');
    canvas.width = 144; canvas.height = 144;
    canvas.className = 'auto-tile-canvas';
    paintAutoTileCanvas(canvas, obj);

    const conf = Math.round(obj.confidence * 100);
    const confClass = conf >= 60 ? 'auto-tile-conf--high'
                    : conf >= 30 ? 'auto-tile-conf--mid'
                                 : 'auto-tile-conf--low';

    tile.appendChild(canvas);
    const bar = document.createElement('div');
    bar.className = 'auto-tile-bar';
    bar.innerHTML =
      `<span class="auto-tile-label">${obj.label}</span>` +
      `<span class="auto-tile-conf ${confClass}">${conf}%</span>`;
    tile.appendChild(bar);

    tile.addEventListener('click', () => onAutoTileClick(obj));
    grid.appendChild(tile);
  }

  wrap.classList.remove('hidden');
  // Update granularity-row, status bar etc. so user sees how to proceed.
  const sb = document.getElementById('status-bar');
  if (sb) sb.innerHTML =
    `Picked from gallery? Or click any object below for manual selection.`;
}

/* Paint one auto-tile thumbnail: take the masked region from src-canvas,
   draw it into the tile's 144×144 canvas with transparent background. */
function paintAutoTileCanvas(canvas, obj) {
  const src = document.getElementById('src-canvas');
  if (!src || !state.imageWH) return;

  const [W, H] = state.imageWH;
  const [x0, y0, x1, y1] = obj.bbox;
  const cropW = Math.max(1, x1 - x0);
  const cropH = Math.max(1, y1 - y0);

  // Off-screen canvas: image-resolution crop with mask alpha.
  const off = document.createElement('canvas');
  off.width = cropW; off.height = cropH;
  const octx = off.getContext('2d');
  octx.drawImage(src, x0, y0, cropW, cropH, 0, 0, cropW, cropH);

  // Apply mask alpha — decode the mask PNG, AND with crop alpha.
  const maskImg = new Image();
  maskImg.onload = () => {
    // Mask PNG is full-image-sized; we need to crop it to the bbox first.
    const maskFull = document.createElement('canvas');
    maskFull.width = W; maskFull.height = H;
    maskFull.getContext('2d').drawImage(maskImg, 0, 0, W, H);
    const maskCrop = maskFull.getContext('2d').getImageData(x0, y0, cropW, cropH);

    // Multiply: alpha = src.a × (mask.r > 127 ? 255 : 0)
    const cropData = octx.getImageData(0, 0, cropW, cropH);
    for (let i = 0; i < cropData.data.length; i += 4) {
      cropData.data[i + 3] = (maskCrop.data[i] > 127) ? 255 : 0;
    }
    octx.putImageData(cropData, 0, 0);

    // Render the masked crop centre-fit into the tile's 144×144 canvas.
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, 144, 144);
    const scale = 0.92 * Math.min(144 / cropW, 144 / cropH);
    const dispW = cropW * scale, dispH = cropH * scale;
    const dx = (144 - dispW) / 2, dy = (144 - dispH) / 2;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(off, dx, dy, dispW, dispH);
  };
  maskImg.src = `data:image/png;base64,${obj.mask_b64}`;
}

/* User picked an object from the gallery — install its mask as the
   working selection, render it on the overlay canvas, open the
   confirm panel, classify it, and let user proceed to Lift. */
async function onAutoTileClick(obj) {
  if (!state.imageId) return;

  // Find this object's index in the cached gallery so the server can
  // promote its mask to sess["last_mask"].  Without this server-side
  // promotion, /api/classify returns 400 because last_mask isn't set.
  const idx = (state.autoObjects || []).indexOf(obj);
  if (idx < 0) {
    console.warn('[auto_tile] picked object not found in state.autoObjects');
    return;
  }

  // 1. Install the mask on the overlay canvas (so it's visible).
  drawMaskOverlay(obj.mask_b64);
  state.lastMaskB64 = obj.mask_b64;
  state.lastBbox = obj.bbox;
  state.manualLabel = obj.label;     // pre-fill the lift caption hint

  // 2. Status update — show the auto-detect's CLIP label inline.
  const sb = document.getElementById('status-bar');
  if (sb) sb.innerHTML =
    `Selected: <strong>${obj.label}</strong> (${Math.round(obj.confidence * 100)}% conf, ` +
    `${(obj.area_frac * 100).toFixed(1)}% of image). ` +
    `Click <strong>Use this mask →</strong> to proceed.`;

  // 3. Promote this auto-mask to the server's sess["last_mask"] so the
  // existing classify / confirm / lift endpoints (all of which read
  // sess["last_mask"]) see this selection instead of returning 400.
  try {
    const r = await fetch('/api/use_auto_mask', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image_id: state.imageId, object_idx: idx }),
    });
    if (!r.ok) {
      console.warn('[auto_tile] use_auto_mask failed:', r.status);
      return;
    }
  } catch (e) {
    console.warn('[auto_tile] use_auto_mask threw:', e);
    return;
  }

  // 4. Now that the server has the mask, fire classify+route so the
  // soft-object banner / quality auto-promote logic still runs.
  if (typeof classifyAndRoute === 'function') {
    classifyAndRoute().catch(() => {});
  }

  // 5. Update the lift-preview PIP if visible.
  try { renderLiftPreview(); } catch (_) {}

  // 6. Reveal the gran-row so the "Use this mask →" button appears.
  // Auto-tile selection bypasses onCanvasClick (which is what normally
  // shows the gran-row + populates the slider), so without this the
  // user has no visible button to confirm the auto-tile selection.
  // We hide the granularity-slider + anchors (meaningless here since we
  // already chose one specific auto-mask) and re-style the button label
  // to confirm what they picked.
  const granRow = document.getElementById('gran-row');
  const granConfirm = document.getElementById('gran-confirm');
  const granSlider = document.getElementById('gran-slider');
  const granReadout = document.getElementById('gran-readout');
  const granAnchors = document.querySelectorAll('#gran-row .gran-anchor');
  if (granRow) granRow.classList.remove('hidden');
  if (granSlider) granSlider.style.display = 'none';
  if (granReadout) granReadout.style.display = 'none';
  granAnchors.forEach(el => { el.style.display = 'none'; });
  if (granConfirm) {
    granConfirm.disabled = false;
    granConfirm.textContent = `Use "${obj.label}" → Confirm`;
  }
}

/* ════════════════════════════════════════════════════════════════════════
 * Hero example strip — clickable, no-upload starting points.
 *
 * Fetches /static/hero/examples.json (curated metadata + Claude-engineered
 * prompts), renders 4 tiles, and wires:
 *   - tile click           → fetches the image, builds a synthetic File,
 *                            calls handleFile() so the rest of the upload
 *                            flow runs identically to a real upload.
 *   - ⓘ badge click/hover  → reveals a popover with the prompt + design
 *                            keywords that produced the image.
 *
 * The prompts double as educational content (good prompts read like
 * cinematography briefs) and as a reproducibility artifact for paper §5.x.
 * ════════════════════════════════════════════════════════════════════════ */
async function populateHeroExamples() {
  const strip = document.getElementById('hero-examples-strip');
  if (!strip) return;

  let manifest;
  try {
    const r = await fetch('/static/hero/examples.json', { cache: 'no-cache' });
    manifest = await r.json();
  } catch (e) {
    console.warn('[hero] examples.json unreadable, using fallback:', e);
    return;  // strip stays empty — graceful degradation
  }

  const examples = manifest.examples || [];
  strip.innerHTML = '';

  for (const ex of examples) {
    const tile = document.createElement('button');
    tile.type = 'button';
    tile.className = 'hero-example-tile';
    tile.dataset.exampleId = ex.id;
    tile.title = `${ex.name} — click to use as input`;

    // Inner layout: image + name overlay + ⓘ badge
    const escapedPrompt = (ex.prompt || '').replace(/"/g, '&quot;')
                                            .replace(/</g, '&lt;');
    tile.innerHTML =
      `<img class="hero-example-img" src="/static/hero/${ex.filename}" ` +
            `alt="${ex.name}" loading="lazy">` +
      `<div class="hero-example-overlay">` +
      `  <span class="hero-example-name">${ex.name}</span>` +
      `  <span class="hero-example-tag">${ex.tagline || ''}</span>` +
      `</div>` +
      `<button type="button" class="hero-example-info-btn" ` +
              `aria-label="Show prompt that produced this image" ` +
              `data-example-id="${ex.id}">ⓘ</button>` +
      `<span class="hero-example-cta">Use this scene →</span>`;

    // Tile click → load as input.  Stop propagation if user clicked the
    // info button so the tile doesn't ALSO trigger a load.
    tile.addEventListener('click', async (ev) => {
      if (ev.target.closest('.hero-example-info-btn')) return;
      ev.preventDefault();
      await loadHeroExample(ex);
    });

    strip.appendChild(tile);
  }

  // Wire all info buttons after the strip is fully populated.
  strip.querySelectorAll('.hero-example-info-btn').forEach((btn) => {
    btn.addEventListener('click', (ev) => {
      ev.stopPropagation();
      ev.preventDefault();
      const exId = btn.dataset.exampleId;
      const ex = examples.find(e => e.id === exId);
      if (ex) showExamplePromptPopover(btn, ex);
    });
  });
}

/* Fetch the curated image, wrap it in a File, and reuse handleFile() so
   the upload flow is identical to a real user upload — same /api/upload
   call, same depth/caption pipeline kicks off, same wizard advance.

   ── Curated scene caption injection ─────────────────────────────────
   After the upload finishes, we POST the example's `scene_caption` to
   /api/caption.  This OVERWRITES whatever short BLIP caption the
   server auto-generated ("there is a kitchen with green cabinets and a
   black counter") with our Claude-engineered structural description
   (~70 nouns, material-aware, layout-explicit, no style language).

   Why bother:
     1. Better SD ControlNet anchoring — when you stylize this scene
        through 53 styles, SD reads the caption as the "what to
        preserve" specification.  A 70-noun caption gives ControlNet
        far more pegs to hold onto than BLIP's 8-word skeleton.
     2. No extra API call — Claude vision /api/enhance_caption costs
        ~2-4 s; we already have a Claude-quality caption pre-baked.
     3. Reproducibility — every demo using this hero example sees
        the SAME caption, so paper screenshots are deterministic.
   The user can still edit the text in Step 2 if they want.            */
async function loadHeroExample(ex) {
  const url = `/static/hero/${ex.filename}`;
  const drop = document.getElementById('upload-drop');
  if (drop) drop.innerHTML =
    `<span class="hint">Loading example: <strong>${ex.name}</strong>…</span>`;

  // Smoothly scroll to the upload step so the user sees the progress.
  const tryAnchor = document.getElementById('try');
  if (tryAnchor) tryAnchor.scrollIntoView({ behavior: 'smooth', block: 'start' });

  try {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`HTTP ${r.status} fetching ${url}`);
    const blob = await r.blob();
    // Synthesise a File so handleFile() can FormData-append it just like
    // a real upload.  MIME type matters — let the blob keep its own.
    const ext = ex.filename.split('.').pop() || 'jpg';
    const file = new File([blob], `example_${ex.id}.${ext}`,
                          { type: blob.type || 'image/jpeg' });
    await handleFile(file);

    // After upload completes, inject the curated Claude caption — best-
    // effort, non-fatal if the API is unreachable (LIGHTWEIGHT mode etc).
    if (ex.scene_caption && state.imageId) {
      try {
        const capResp = await fetch('/api/caption', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            image_id: state.imageId,
            caption: ex.scene_caption,
          }),
        });
        if (capResp.ok) {
          // If the user is already on Step 2, update the textarea live.
          const ta = document.getElementById('scene-caption');
          if (ta) {
            ta.value = ex.scene_caption;
            try { autoGrowCaption(); } catch (_) {}
          }
          console.log('[hero] curated Claude caption injected for', ex.id);
        }
      } catch (err) {
        console.warn('[hero] caption injection failed (non-fatal):', err);
      }
    }
  } catch (err) {
    console.error('[hero] loadHeroExample failed:', err);
    if (drop) drop.innerHTML =
      `<span class="hint error">Couldn't load example — ${err.message}</span>`;
  }
}

/* Lightweight prompt popover — toggles a fixed-position card showing the
   image's Claude-engineered text-to-image prompt, design keywords, and
   recommended diffusion settings. */
let _examplePopActive = null;
function showExamplePromptPopover(anchor, ex) {
  // Close any existing popover (toggle behaviour).
  if (_examplePopActive) {
    const wasFor = _examplePopActive.dataset.exampleId;
    _examplePopActive.remove();
    _examplePopActive = null;
    if (wasFor === ex.id) return;  // re-clicking same trigger → close only
  }

  const pop = document.createElement('div');
  pop.className = 'hero-example-popover';
  pop.dataset.exampleId = ex.id;

  const kws = (ex.design_keywords || []).map(k =>
    `<span class="hep-kw">${k}</span>`
  ).join('');
  const lifts = (ex.good_for_lift || []).map(k =>
    `<code>${k}</code>`
  ).join(' · ');

  pop.innerHTML =
    `<button class="hep-close" type="button" aria-label="Close">×</button>` +
    `<div class="hep-title">${ex.name}</div>` +
    `<div class="hep-tagline">${ex.tagline || ''}</div>` +
    `<div class="hep-section-label">Claude-engineered prompt</div>` +
    `<div class="hep-prompt">${ex.prompt}</div>` +
    (ex.negative_prompt ?
      `<div class="hep-section-label">Negative prompt</div>` +
      `<div class="hep-prompt hep-prompt-neg">${ex.negative_prompt}</div>` : '') +
    (kws ? `<div class="hep-section-label">Design keywords</div>` +
           `<div class="hep-keywords">${kws}</div>` : '') +
    (lifts ? `<div class="hep-section-label">Try lifting these</div>` +
             `<div class="hep-lifts">${lifts}</div>` : '') +
    `<button class="hep-copy" type="button">⧉ Copy prompt</button>` +
    `<button class="hep-use primary" type="button">Use this scene →</button>`;

  document.body.appendChild(pop);
  _examplePopActive = pop;

  // Position relative to the anchor (info button)
  const r = anchor.getBoundingClientRect();
  const popW = Math.min(420, window.innerWidth - 24);
  let left = r.left + r.width / 2 - popW / 2;
  left = Math.max(12, Math.min(window.innerWidth - popW - 12, left));
  let top = r.bottom + window.scrollY + 10;
  pop.style.cssText +=
    `width:${popW}px;left:${left}px;top:${top}px;position:absolute`;

  // Wire popover buttons
  pop.querySelector('.hep-close').addEventListener('click', () => {
    pop.remove();
    if (_examplePopActive === pop) _examplePopActive = null;
  });
  pop.querySelector('.hep-copy').addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(ex.prompt);
      const btn = pop.querySelector('.hep-copy');
      const orig = btn.textContent;
      btn.textContent = '✓ Copied';
      setTimeout(() => { btn.textContent = orig; }, 1500);
    } catch (_) { /* clipboard blocked */ }
  });
  pop.querySelector('.hep-use').addEventListener('click', () => {
    pop.remove();
    if (_examplePopActive === pop) _examplePopActive = null;
    loadHeroExample(ex);
  });

  // Click outside → close
  setTimeout(() => {
    const onDocClick = (ev) => {
      if (!pop.contains(ev.target) && !anchor.contains(ev.target)) {
        pop.remove();
        if (_examplePopActive === pop) _examplePopActive = null;
        document.removeEventListener('click', onDocClick);
      }
    };
    document.addEventListener('click', onDocClick);
  }, 50);
}

async function handleFile(file) {
  const drop = $('#upload-drop');
  if (drop) drop.innerHTML = '<span class="hint">Uploading…</span>';
  const fd = new FormData();
  fd.append('file', file);
  const r = await fetch('/api/upload', { method: 'POST', body: fd });
  if (!r.ok) {
    // Surface the server's actual error message so the user can act on it
    // (e.g. "this is HEIC, export as JPEG") rather than just "Upload failed".
    let detail = `${r.status} ${r.statusText}`;
    try {
      const body = await r.json();
      if (body && body.detail) detail = body.detail;
    } catch (_) { /* response wasn't JSON; keep status text */ }
    console.error('[upload] failed:', detail);
    if (drop) {
      drop.innerHTML =
        `<span class="hint error">Upload failed 上传失败</span>` +
        `<div class="hint" style="margin-top:8px;max-width:560px;` +
        `font-size:0.85em;opacity:0.8">${detail}</div>` +
        `<button type="button" class="ghost" style="margin-top:8px"` +
        ` onclick="document.getElementById('file-input').click()">Try again 重试</button>`;
    }
    return;
  }
  const d = await r.json();
  state.imageId = d.image_id;
  state.imageWH = [d.w, d.h];
  // New image → reset transient UI flags so the lift-preview PIP can show
  // again (it was sticky-dismissed via × on the previous image).
  state._liftPreviewDismissed = false;
  // New image → drop any cached auto-detect gallery from a previous upload.
  state.autoObjects = null;
  state._autoDetectRunning = false;
  const ag = document.getElementById('auto-gallery');
  if (ag) ag.classList.add('hidden');

  const url = URL.createObjectURL(file);
  $('#upload-preview').src = url;
  $('#upload-preview').classList.remove('hidden');
  $('#depth-photo').src = url;
  $('#stylize-photo').src = url;

  $('#upload-drop').classList.add('hidden');
  $('#reupload-btn')?.classList.remove('hidden');
  $('#goto-2').disabled = false;
}


// Reset Step 1 to its empty state.  Used by "Choose a different photo".
// Does NOT touch state.imageId — that gets overwritten by the new upload's
// /api/upload response anyway.  We DO clear depth/stylize state so the next
// image starts fresh; keeping stale depth/cached results across image
// swaps is exactly what causes "wrong scene" bugs downstream.
function resetUploadState() {
  state.imageId        = null;
  state.imageWH        = null;
  state.depthLoaded    = false;
  state.depthSrcUrl    = null;
  state.workingImageSrc = null;
  state.styleResults   = {};
  state.selectedStyle  = null;
  state.confirmedStylized = null;
  depthLoaded = false;

  // Hide the preview, restore the dropzone + button.
  const preview = $('#upload-preview');
  if (preview) {
    preview.classList.add('hidden');
    preview.removeAttribute('src');
  }
  const drop = $('#upload-drop');
  if (drop) {
    drop.classList.remove('hidden');
    // Restore the original dropzone contents (Uploading… overwrites them).
    drop.innerHTML = '<button type="button" id="upload-btn">Choose image</button>'
                   + '<span class="hint">— or drop here</span>';
    // Re-bind the button handler since we just replaced its DOM node.
    const btn = $('#upload-btn');
    if (btn) btn.addEventListener('click', (ev) => {
      ev.preventDefault();
      $('#file-input').click();
    });
  }
  $('#reupload-btn')?.classList.add('hidden');
  $('#goto-2').disabled = true;
}


// ── Step 2 — depth ──────────────────────────────────────────────────
let depthLoaded = false;
async function loadDepth() {
  if (depthLoaded) return;

  // ── Loading UI: explicit phase messages so the user isn't staring at
  // a blank rectangle for 5-15 seconds wondering if anything's happening.
  // The two real phases are: (1) Depth Anything Large (first run includes
  // ~700 MB download), (2) BLIP captioner (first run ~440 MB).  Both run
  // server-side as part of the same /api/depth call; we can't poll for
  // exact progress without changing the backend, so we simulate phases
  // with timed messages that match what's actually happening.
  const depthImg = $('#depth-img');
  depthImg.alt = 'Generating depth map…';
  const stepHeader = document.querySelector('.wizard-step[data-step="2"] .step-header p');
  const originalHeader = stepHeader ? stepHeader.innerHTML : '';
  if (stepHeader) {
    stepHeader.innerHTML =
      `<span class="spinner" style="display:inline-block;vertical-align:-3px;width:14px;height:14px;margin-right:8px"></span>` +
      `<span id="depth-phase">Step 1/2: Generating depth map (Depth Anything V2)…</span>`;
  }
  // Phase advance for UX feel — the actual backend is doing both serially.
  const phaseTick = setTimeout(() => {
    const ph = $('#depth-phase');
    if (ph) ph.textContent = 'Step 2/2: Captioning the scene (BLIP)…';
  }, 6000);

  const t0 = Date.now();
  const r = await fetch('/api/depth', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({image_id: state.imageId}),
  });
  clearTimeout(phaseTick);

  if (!r.ok) {
    if (stepHeader) {
      stepHeader.innerHTML = `<span class="error">Depth step failed</span> — ` +
        `see server terminal. ${originalHeader}`;
    }
    $('#depth-img').alt = 'Depth failed';
    return;
  }
  // Restore original header text once we have results
  if (stepHeader) stepHeader.innerHTML = originalHeader;
  const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
  console.log(`[depth] completed in ${elapsed}s`);
  const d = await r.json();
  $('#depth-img').src = `data:image/png;base64,${d.depth_b64}`;
  if (d.warning) {
    // Surface the fallback warning so user can fix transformers/model
    const sec = document.querySelector('.wizard-step[data-step="2"] p');
    if (sec) sec.innerHTML =
      `<span class="error">⚠ ${d.warning}</span> ` +
      `<span class="hint">— results below are gradient-only, not real depth. ` +
      `Install <code>transformers</code> + first-time-download Depth Anything V2.</span>`;
  }
  // Populate the editable scene-caption input.  This text becomes the
  // anchor prefix for the diffusion prompt, so accuracy here is what
  // makes "cyberpunk" render as a cyberpunk *kitchen* instead of a
  // generic neon corridor when the input is a kitchen.
  const captionInput = $('#scene-caption');
  if (captionInput) {
    captionInput.value = d.caption || '';
    autoGrowCaption();
    if (!d.caption) {
      const hint = $('#caption-hint');
      if (hint) hint.textContent =
        'BLIP captioner unavailable — type the scene type yourself ' +
        '(e.g. "a kitchen counter with cabinets") for best results.';
    }
  }
  // Reveal the optional "Export as VFX Z-pass" button now that depth exists.
  const dlRow = document.getElementById('depth-download-row');
  if (dlRow) dlRow.classList.remove('hidden');
  depthLoaded = true;
}


// Optional: export the just-computed depth map as a 16-bit grayscale PNG —
// drop-in usable in Nuke / AE / Blender as a real Z-pass.  Triggers a
// browser download via the dedicated endpoint with Content-Disposition.
function downloadDepthVFX() {
  if (!state.imageId) return;
  const url = `/api/depth_download/${state.imageId}?fmt=gray16`;
  // Using a hidden anchor so the browser respects the server's
  // Content-Disposition filename instead of the URL path.
  const a = document.createElement('a');
  a.href = url;
  a.download = '';   // hint to trigger download flow
  document.body.appendChild(a);
  a.click();
  a.remove();
}

// Resize the scene-caption textarea to fit its content.  CSS caps it at
// max-height (320px) so very long captions still get a scrollbar; below
// that, the box grows so every line is visible without manual scrolling.
function autoGrowCaption() {
  const ta = document.getElementById('scene-caption');
  if (!ta || ta.tagName !== 'TEXTAREA') return;
  ta.style.height = 'auto';
  // +2 leaves a tiny breathing margin so the last line isn't clipped.
  ta.style.height = Math.min(ta.scrollHeight + 2, 320) + 'px';
}


// Save the (possibly edited) caption back to the server on blur.  Server
// stores it in the session and uses it in /api/stylize automatically.
async function saveCaption() {
  if (!state.imageId) return;
  const v = ($('#scene-caption')?.value || '').trim();
  try {
    await fetch('/api/caption', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({image_id: state.imageId, caption: v}),
    });
  } catch (e) { console.warn('Caption save failed:', e); }
}


// ✨ Enhance with Claude — calls the Anthropic vision API server-side
// and overwrites the caption input with a richer description.  Disables
// the button while in flight so users don't double-click and burn tokens.
async function enhanceCaption() {
  if (!state.imageId) return;
  const btn = document.getElementById('enhance-caption-btn');
  const input = document.getElementById('scene-caption');
  const hint = document.getElementById('caption-hint');
  if (!btn || !input) return;

  const origLabel = btn.textContent;
  btn.disabled = true;
  btn.textContent = '✨ Asking Claude…';
  if (hint) hint.textContent = 'Sending image to Claude vision (~2-3s)…';

  try {
    const r = await fetch('/api/enhance_caption', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({image_id: state.imageId}),
    });
    if (!r.ok) {
      const err = await r.json().catch(() => ({detail: r.statusText}));
      throw new Error(err.detail || `${r.status}`);
    }
    const d = await r.json();
    input.value = d.caption || '';
    autoGrowCaption();           // expand textarea so the full caption is visible
    // Server already saved it to sess["caption"] — no need to call
    // /api/caption again.
    if (hint) hint.textContent =
      '✨ Rewritten by Claude vision — colour-neutral so the style prompt has room to repaint. Edit if needed.';
  } catch (e) {
    console.warn('enhance_caption failed:', e);
    if (hint) hint.textContent =
      `⚠ Claude enhance failed: ${e.message}. Make sure ANTHROPIC_API_KEY is set in the shell that launched server.py.`;
  } finally {
    btn.disabled = false;
    btn.textContent = origLabel;
  }
}


// ── Step 3 — style picker ───────────────────────────────────────────
// Category render order — interior first (the default user expectation
// of "real renovation styles"), then cinematic moods, then ArchViz CGI,
// then photography genres, then mood/relighting, then non-photoreal art.
const STYLE_CATEGORY_ORDER = [
  'interior', 'cinematic', 'archviz',
  'photography', 'mood', 'illustration',
];

// Strip SD/CLIP weighting noise from a prompt string so it reads cleanly
// on the style-picker cards.  The raw prompts contain `(((triple)))` and
// `((double))` parens for token-emphasis weighting — meaningful to the
// diffusion model, ugly to humans.  We:
//   1. Drop ALL `(` and `)` characters.
//   2. Collapse multiple spaces.
//   3. Trim trailing punctuation noise.
//   4. Truncate to ~110 chars + ellipsis for grid card readability.
function prettifyPromptForDisplay(raw, maxLen = 110) {
  if (!raw) return '';
  let s = String(raw)
    .replace(/[()]/g, '')          // drop SD-weighting parens
    .replace(/\s+/g, ' ')          // collapse whitespace
    .replace(/\s+,/g, ',')         // tidy " ,"
    .trim();
  if (s.length > maxLen) {
    // Cut at the nearest word boundary so we don't slice a word in half.
    const cut = s.lastIndexOf(' ', maxLen);
    s = s.substring(0, cut > 60 ? cut : maxLen).trimEnd() + '…';
  }
  return s;
}

// English-only fallback if /api/styles doesn't include `categories`.
const STYLE_CATEGORY_FALLBACK = {
  interior:     { label: 'Interior Design',
                  blurb: 'Real renovation references.' },
  cinematic:    { label: 'Cinematic',
                  blurb: 'Film & game atmospheres.' },
  archviz:      { label: '3D Render',
                  blurb: 'Architectural visualization aesthetics.' },
  photography:  { label: 'Photography',
                  blurb: 'Distinct photography genre looks.' },
  mood:         { label: 'Mood & Lighting',
                  blurb: 'Same furniture, different atmosphere.' },
  illustration: { label: 'Hand-drawn',
                  blurb: 'Illustration & printmaking.' },
};

async function loadStyles() {
  try {
    const r = await fetch('/api/styles');
    const d = await r.json();
    const gal = $('#style-gallery');
    if (!gal) return;
    const cats = d.categories && Object.keys(d.categories).length
                  ? d.categories : STYLE_CATEGORY_FALLBACK;

    // Bucket styles by category, preserving the order they appear in the JSON
    const buckets = {};
    STYLE_CATEGORY_ORDER.forEach(c => buckets[c] = []);
    d.styles.forEach(s => {
      const c = s.category in buckets ? s.category : 'cinematic';
      buckets[c].push(s);
    });

    gal.innerHTML = '';

    // ── Filter tabs ─────────────────────────────────────────────────
    const tabs = document.createElement('div');
    tabs.className = 'style-tabs';
    tabs.innerHTML = `
      <button class="style-tab active" data-cat="all">
        All <span class="tab-count">${d.styles.length}</span>
      </button>
      ${STYLE_CATEGORY_ORDER.map(c => {
        const meta = cats[c] || STYLE_CATEGORY_FALLBACK[c];
        return `<button class="style-tab" data-cat="${c}">
          ${meta.label}
          <span class="tab-count">${buckets[c].length}</span>
        </button>`;
      }).join('')}`;
    gal.appendChild(tabs);

    // ── Category sections ───────────────────────────────────────────
    STYLE_CATEGORY_ORDER.forEach(c => {
      if (!buckets[c].length) return;
      const meta = cats[c] || STYLE_CATEGORY_FALLBACK[c];

      const section = document.createElement('section');
      section.className = 'style-section';
      section.dataset.cat = c;

      section.innerHTML = `
        <header class="style-section-head">
          <h3 class="style-section-title">${meta.label}</h3>
          <p class="style-section-blurb">${meta.blurb}</p>
        </header>
        <div class="style-section-grid"></div>
      `;
      const grid = section.querySelector('.style-section-grid');

      buckets[c].forEach(s => {
        const card = document.createElement('div');
        card.className = 'style-card';
        card.dataset.id = s.id;
        card.dataset.cat = c;
        // Strip SD weighting noise from the user-facing description.
        // The prompt strings contain (((triple))) and ((double)) parens
        // for CLIP token weighting — meaningful to SD, ugly to humans.
        // Cleanup: drop all parens, collapse whitespace, take the first
        // ~120 chars so the card doesn't bloat with long prompt details.
        card.innerHTML = `
          <div class="name">${s.name}</div>
          <div class="cat">${meta.label}</div>
          <div class="prompt">${prettifyPromptForDisplay(s.prompt)}</div>
        `;
        card.addEventListener('click', () => selectStyle(s, card));
        grid.appendChild(card);
      });

      gal.appendChild(section);
    });

    // ── Filter tab behaviour ────────────────────────────────────────
    gal.querySelectorAll('.style-tab').forEach(btn => {
      btn.addEventListener('click', () => {
        const target = btn.dataset.cat;
        gal.querySelectorAll('.style-tab').forEach(b =>
          b.classList.toggle('active', b === btn));
        gal.querySelectorAll('.style-section').forEach(sec => {
          sec.classList.toggle('hidden', target !== 'all' && sec.dataset.cat !== target);
        });
      });
    });

    // Reset counter
    const ctr = $('#style-counter');
    if (ctr) ctr.innerHTML = `<strong>0</strong> / ${MAX_STYLES} selected`;
  } catch (e) { console.error(e); }
}

function selectStyle(s, card) {
  // Multi-select: click toggles, max MAX_STYLES, oldest gets pushed out
  const idx = state.selectedStyles.findIndex(x => x.id === s.id);
  if (idx >= 0) {
    state.selectedStyles.splice(idx, 1);
    card.classList.remove('selected');
  } else {
    if (state.selectedStyles.length >= MAX_STYLES) {
      const oldest = state.selectedStyles.shift();
      const oldCard = document.querySelector(`.style-card[data-id="${oldest.id}"]`);
      if (oldCard) oldCard.classList.remove('selected');
    }
    state.selectedStyles.push(s);
    card.classList.add('selected');
  }
  state.selectedStyle = state.selectedStyles[0] || null;
  state.stylizedReady = false;
  state.stylizedResults = [];
  state.pickedResultIdx = null;

  const cnt = state.selectedStyles.length;
  const ctr = $('#style-counter');
  if (ctr) ctr.innerHTML = `<strong>${cnt}</strong> / ${MAX_STYLES} selected` +
            (cnt > 0 ? ` — <span class="hint">${state.selectedStyles.map(s => s.name).join(', ')}</span>` : '');
  $('#goto-4').disabled = cnt === 0;
}


// ── Step 4 — stylize ────────────────────────────────────────────────
async function runStylize() {
  if (state.selectedStyles.length === 0) return;
  const strength = parseFloat($('#structure-strength').value);
  const useCanny = $('#use-canny').checked;
  const upscaleFactor = parseInt($('#upscale-factor').value);

  // Multi-style mode: render each selected style sequentially
  const styles = state.selectedStyles;
  const isMulti = styles.length > 1;
  if (isMulti) {
    return await runMultiStylize(styles, strength, useCanny, upscaleFactor);
  }

  // Single-style: keep the existing single-pane progress UI
  state.selectedStyle = styles[0];

  // Estimate based on Mac M2 baseline
  const baseSec = 14 + (useCanny ? 6 : 0)
                + (upscaleFactor === 4 ? 30 : upscaleFactor === 2 ? 12 : 0);
  const isFirstCall = !state._stylizeWarmed;
  const expectedSec = isFirstCall ? baseSec + 90 : baseSec;

  // Real progress: phase + step counter via /api/stylize_progress polling
  const t0 = Date.now();
  $('#stylize-status').innerHTML =
    `Rendering <strong>${state.selectedStyle.name}</strong> ` +
    `<span class="hint">(img2img · strength=${strength}` +
    `${useCanny ? ' · canny' : ''}` +
    `${upscaleFactor > 1 ? ` · ${upscaleFactor}× upscale` : ''})</span>`;
  $('#stylize-pending').innerHTML = `<div class="spinner"></div>
    <div style="margin-top:14px"><strong id="stylize-phase">Starting…</strong></div>
    <div class="hint" id="stylize-elapsed" style="margin-top:6px">0s elapsed</div>` +
    (isFirstCall
      ? `<div class="hint" style="margin-top:8px;max-width:300px;text-align:center;line-height:1.5">First run loads models (~6 GB). The "loading_pipeline" phase can take 60-90 s; subsequent renders skip it entirely.</div>`
      : '');
  $('#stylize-out').classList.add('hidden');
  $('#stylize-pending').classList.remove('hidden');

  const phaseLabel = (phase, step, total) => {
    const dict = {
      starting:           'Starting…',
      loading_depth:      'Loading depth model…',
      loading_pipeline:   'Loading SD + ControlNet (≤90s on first run)…',
      denoising:          total > 0 ? `Denoising  ${step}/${total}` : 'Denoising…',
      denoising_done:     'Denoising complete · finalising…',
      upscaling:          'Upscaling (super-resolution)…',
      done:               'Done',
    };
    return dict[phase] || phase;
  };

  // Two separate timers so elapsed (cheap) doesn't share rate with phase poll (network).
  // 1) Elapsed counter: update once per second, only when the *integer* second changes.
  let lastSec = -1;
  const elapsedTick = setInterval(() => {
    const sec = Math.floor((Date.now() - t0) / 1000);
    if (sec === lastSec) return;
    lastSec = sec;
    const el = $('#stylize-elapsed');
    if (el) el.textContent = `${sec}s elapsed`;
  }, 250);

  // 2) Phase poll: every 800 ms, only update DOM when phase or step actually changed.
  let lastPhaseStr = null;
  const phaseTick = setInterval(async () => {
    try {
      const p = await fetch(`/api/stylize_progress/${state.imageId}`).then(r => r.json());
      const newStr = phaseLabel(p.phase, p.step, p.total);
      if (newStr === lastPhaseStr) return;
      lastPhaseStr = newStr;
      const el = $('#stylize-phase');
      if (el) el.textContent = newStr;
    } catch (_) { /* server may be busy */ }
  }, 800);

  const tick = { _stop: false };
  const _stopAll = () => { clearInterval(elapsedTick); clearInterval(phaseTick); };

  let r;
  try {
    r = await fetch('/api/stylize', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        image_id: state.imageId,
        style_id: state.selectedStyle.id,
        seed: 42,
        mode: 'img2img',
        structure_strength: strength,
        use_canny: useCanny,
        upscale_factor: upscaleFactor,
        base_size: 512,
      }),
    });
  } finally {
    _stopAll();
  }
  if (!r.ok) {
    let detail = `${r.status}`;
    try {
      const j = await r.json();
      detail = j.detail || JSON.stringify(j).slice(0, 200);
    } catch (_) {
      try { detail = (await r.text()).slice(0, 200); } catch (_) {}
    }
    $('#stylize-status').innerHTML =
      `<span class="error">Stylize failed</span> ` +
      `<span class="hint">— ${detail}. Check the terminal running server.py for full traceback.</span>`;
    $('#stylize-pending').classList.add('hidden');     // ★ hide the spinner!
    $('#stylize-out').classList.add('hidden');
    return;
  }
  const d = await r.json();
  state._stylizeWarmed = true;

  $('#stylize-out').src = `data:image/png;base64,${d.stylized_b64}`;
  $('#stylize-out').classList.remove('hidden');
  $('#stylize-pending').classList.add('hidden');
  const sizeStr = d.out_size ? ` @ ${d.out_size[0]}×${d.out_size[1]}` : '';
  $('#stylize-status').textContent =
    `${state.selectedStyle.name} done in ${d.elapsed_s.toFixed(1)}s${sizeStr}` +
    (d.fallback ? ' (SD not installed → original returned)' : '');
  state.stylizedReady = true;
  state.stylizedResults = [{style: state.selectedStyle, b64: d.stylized_b64}];
  $('#goto-5').disabled = false;
}


// Map the global slider to a relative offset that gets added to each
// style's `recommended_strength`.  Calibrated to user's actual click
// behaviour: previously Bold = +0.05 left users hitting "+bold" once
// per card to get into their preferred 0.78-0.85 range.  Bumped Bold
// to +0.10 so default Bold lands them where they actually want to be,
// without per-card manual nudging.
//   Subtle slider value (~0.58) → offset −0.08  (light overlay)
//   Balanced       (~0.70)      → offset  0    (each style's sweet spot)
//   Bold           (~0.75)      → offset +0.10 (push hard, near-max stylize)
function intensityOffset(globalStrength) {
  const v = parseFloat(globalStrength);
  if (v <= 0.63) return -0.08;
  if (v <= 0.72) return  0.00;
  if (v <= 0.78) return +0.10;
  return +0.13;   // user dragged slider above Bold (rare)
}

// Resolve the actual denoising strength for a given style + global chip.
// Each style's `recommended_strength` (from styles.json) defines its
// natural sweet spot; the chip nudges every style up or down equally.
function effectiveStrength(style, globalStrength) {
  const base = (typeof style.recommended_strength === 'number')
    ? style.recommended_strength
    : 0.65;     // safe fallback if a style preset is missing the field
  const off = intensityOffset(globalStrength);
  // Clamp: lower bound prevents "nothing happens" (≤0.40 is identity-ish);
  // upper bound was 0.85 historically, but this silently capped the heavy
  // painterly presets (watercolor 0.93, ghibli 0.92) and left their outputs
  // looking like photos with colour shifts. Raised to 0.95 to honour the
  // per-preset recommended_strength values from styles.json.
  return Math.max(0.40, Math.min(0.95, base + off));
}

// ── Multi-style render: queue all selected styles, show in a grid ───
async function runMultiStylize(styles, globalStrength, useCanny, upscaleFactor) {
  // Top "Stylized" pane stays visible as a CLICK-TO-COMPARE viewport:
  // when user clicks any card below, that result fills the top pane next
  // to the original.  Until then it shows a clear placeholder.
  $('#stylize-out').classList.add('hidden');
  const pending = $('#stylize-pending');
  pending.classList.remove('hidden');
  pending.innerHTML =
    '<div class="placeholder-icon">↓</div>' +
    '<div>Click any version below</div>' +
    '<div class="placeholder-sub">to compare it side-by-side with the original</div>';
  const grid = $('#multi-results');
  grid.classList.remove('hidden');
  grid.innerHTML = '';

  // Build placeholder cards.  Each card carries its OWN strength so the
  // user can re-render that one card at a different strength without
  // touching the others.
  styles.forEach((s, i) => {
    const initialStrength = effectiveStrength(s, globalStrength);
    const card = document.createElement('div');
    card.className = 'multi-card';
    card.dataset.idx = i;
    card.dataset.strength = initialStrength.toFixed(2);
    card.dataset.styleId = s.id;
    card.innerHTML = `
      <div class="multi-name">${s.name}
        <span class="strength-pill" data-role="strength-pill">${initialStrength.toFixed(2)}</span>
      </div>
      <div class="multi-pending" data-role="slot">
        <div class="spinner"></div>
        <span>Queued</span>
      </div>
      <div class="multi-status">Waiting…</div>
      <div class="multi-controls" data-role="controls" style="display:none">
        <div class="multi-chips">
          <button type="button" class="mini-chip" data-delta="-0.08">- subtle</button>
          <button type="button" class="mini-chip" data-delta="0">reset</button>
          <button type="button" class="mini-chip" data-delta="+0.05">+ bold</button>
        </div>
        <button type="button" class="download-btn" data-role="download" title="Download PNG">⬇</button>
        <button type="button" class="rerender-btn" data-role="rerender">↻ Re-render</button>
      </div>
    `;
    grid.appendChild(card);
  });

  $('#stylize-status').innerHTML =
    `Rendering ${styles.length} styles. Each starts at its own recommended strength; ` +
    `you can re-render any one card individually after they're done.`;
  state.stylizedResults = [];

  for (let i = 0; i < styles.length; i++) {
    await renderOneCard(grid.children[i], styles[i], useCanny, upscaleFactor);
  }

  state.stylizedReady = true;
  $('#stylize-status').innerHTML =
    `Rendered ${state.stylizedResults.length} versions. ` +
    `<strong>Continue →</strong> to pick one — or tweak any single card with its mini chips.`;
  $('#goto-5').disabled = false;

  // ── Click any card → fill the top "Stylized" pane for side-by-side
  // comparison with the original.  We add this handler at the CARD level
  // so users can click anywhere on the card except the inner chips.
  grid.querySelectorAll('.multi-card').forEach(card => {
    card.addEventListener('click', (ev) => {
      // Ignore clicks on the per-card mini-chip controls (re-render, delta,
      // download, strength chips) — those have their own behaviour.
      if (ev.target.closest('.mini-chip, .rerender-btn, .download-btn, ' +
                              '[data-role="rerender"], [data-role="download"]')) {
        return;
      }
      const b64 = card.dataset.b64;
      if (!b64) return;     // card hasn't finished rendering yet
      const out = document.getElementById('stylize-out');
      const pending = document.getElementById('stylize-pending');
      out.src = `data:image/png;base64,${b64}`;
      out.classList.remove('hidden');
      pending.classList.add('hidden');
      // Highlight which card is currently being compared.
      grid.querySelectorAll('.multi-card.compare-active')
          .forEach(c => c.classList.remove('compare-active'));
      card.classList.add('compare-active');
      // Update header status text so the user knows what's in the top pane.
      const styleName = card.querySelector('.multi-name')?.firstChild?.textContent?.trim()
                          || 'Selected version';
      const status = document.getElementById('stylize-status');
      if (status) status.innerHTML =
        `Comparing <strong>${styleName}</strong> with the original above. ` +
        `Click another card to switch — or <strong>Continue →</strong> to confirm.`;
    });
  });

  // Auto-select the first finished card so the top pane is never empty
  // once results land.
  const firstReady = grid.querySelector('.multi-card[data-b64]');
  if (firstReady) firstReady.click();

  // Wire the per-card re-render + delta chips now that all cards exist
  grid.querySelectorAll('.multi-card').forEach(card => {
    const idx = parseInt(card.dataset.idx, 10);
    const style = styles[idx];
    card.querySelectorAll('.mini-chip').forEach(chip => {
      chip.addEventListener('click', () => {
        const delta = parseFloat(chip.dataset.delta);
        // delta = 0 means "snap back to this style's default"
        const cur = parseFloat(card.dataset.strength);
        const baseline = (typeof style.recommended_strength === 'number')
                          ? style.recommended_strength : 0.65;
        const next = (delta === 0)
          ? baseline
          : Math.max(0.40, Math.min(0.85, cur + delta));
        card.dataset.strength = next.toFixed(2);
        const pill = card.querySelector('[data-role="strength-pill"]');
        if (pill) pill.textContent = next.toFixed(2);
      });
    });
    const reBtn = card.querySelector('[data-role="rerender"]');
    if (reBtn) reBtn.addEventListener('click', () =>
      renderOneCard(card, style, useCanny, upscaleFactor)
    );
    // Download the rendered PNG.  The b64 was stashed on the card
    // dataset by renderOneCard on success — if it's missing the card
    // hasn't finished rendering yet so the click is a no-op.
    const dlBtn = card.querySelector('[data-role="download"]');
    if (dlBtn) dlBtn.addEventListener('click', () => {
      const b64 = card.dataset.b64;
      if (!b64) return;
      const strength = card.dataset.strength || '';
      const safeName = (style.name || style.id).replace(/[^a-z0-9_-]+/gi, '_');
      const filename = `stylized_${safeName}_s${strength}.png`;
      const a = document.createElement('a');
      a.href = `data:image/png;base64,${b64}`;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
    });
  });
}

// Render a single card.  Used both for the initial batch run AND for
// the per-card "Re-render" button after the user tweaks that card's
// strength via mini-chips.  Self-contained: shows spinner, polls
// progress, replaces image on success, surfaces errors on failure.
async function renderOneCard(card, style, useCanny, upscaleFactor) {
  const idx = parseInt(card.dataset.idx, 10);
  const slotHost = card.querySelector('.multi-img') || card.querySelector('[data-role="slot"]');
  const stat = card.querySelector('.multi-status');
  const ctrls = card.querySelector('[data-role="controls"]');
  if (ctrls) ctrls.style.display = 'none';   // hide controls during render
  const strength = parseFloat(card.dataset.strength);

  // Replace whatever's in the slot with a fresh spinner
  const newSlot = document.createElement('div');
  newSlot.className = 'multi-pending';
  newSlot.setAttribute('data-role', 'slot');
  newSlot.innerHTML = `<div class="spinner"></div><span>Rendering @ ${strength.toFixed(2)}…</span>`;
  slotHost.replaceWith(newSlot);

  const t0 = Date.now();
  const pollTick = setInterval(async () => {
    try {
      const p = await fetch(`/api/stylize_progress/${state.imageId}`).then(r => r.json());
      const sec = Math.floor((Date.now() - t0) / 1000);
      stat.textContent = `${p.phase}` + (p.total > 0 ? ` ${p.step}/${p.total}` : '') + ` · ${sec}s`;
    } catch (_) {}
  }, 400);

  let r;
  try {
    r = await fetch('/api/stylize', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        image_id: state.imageId, style_id: style.id, seed: 42,
        mode: 'img2img', structure_strength: strength,
        use_canny: useCanny, upscale_factor: upscaleFactor, base_size: 512,
      }),
    });
  } finally { clearInterval(pollTick); }

  if (!r.ok) {
    let detail = `${r.status}`;
    try { const j = await r.json(); detail = j.detail || detail; } catch (_) {}
    newSlot.innerHTML =
      `<span class="error">Failed</span>` +
      `<span class="hint" style="max-width:200px;text-align:center">${detail.slice(0, 120)}</span>`;
    stat.innerHTML = `<span class="error">${detail.slice(0, 80)}</span>`;
    if (ctrls) ctrls.style.display = '';   // show controls again so user can retry
    return;
  }
  const d = await r.json();
  state._stylizeWarmed = true;

  // Update or insert the result in stylizedResults at the right index
  const existing = state.stylizedResults.findIndex(x => x.style.id === style.id);
  const entry = {style, b64: d.stylized_b64};
  if (existing >= 0) state.stylizedResults[existing] = entry;
  else                state.stylizedResults.push(entry);

  // Stash the b64 on the card so the download button can grab it
  // without a closure dance through outer scopes.
  card.dataset.b64 = d.stylized_b64;
  card.dataset.elapsedSec = d.elapsed_s.toFixed(1);
  // Stash the EXACT render params so confirmStylized() can re-run this
  // same style at high resolution (1536) without losing seed/strength.
  card.dataset.styleId = style.id;
  card.dataset.seed = '42';
  card.dataset.useCanny = String(useCanny);

  const img = new Image();
  img.className = 'multi-img';
  img.src = `data:image/png;base64,${d.stylized_b64}`;
  newSlot.replaceWith(img);

  if (d.fallback) {
    stat.innerHTML = `<span class="error">Fallback after ${d.elapsed_s.toFixed(1)}s</span>` +
                      (d.fallback_reason ? ` — ${d.fallback_reason}` : '');
  } else {
    stat.innerHTML = `${d.elapsed_s.toFixed(1)}s @ <strong>${strength.toFixed(2)}</strong>`;
  }
  if (ctrls) ctrls.style.display = '';   // reveal mini-chips + re-render
}

// Defensive: if the Quality dropdown value is empty (because the browser
// remembered a stale value from an older HTML — e.g. "full" or "high"
// that no longer exists in the new shortened options list), force it to
// "max".  Without this guard, clicks fall through to /api/lift with
// quality="" which the server treats as "fast" → v1 paper-sheet output,
// exactly the bug the user kept hitting.
document.addEventListener('DOMContentLoaded', () => {
  const q = document.getElementById('quality-select');
  if (q) {
    const validValues = Array.from(q.options).map(o => o.value);
    if (!q.value || !validValues.includes(q.value)) {
      q.value = 'max';
      console.log('[bootstrap] Quality dropdown was empty — forced to max');
    }
  }

  // Wire the lift-preview ✕ close button.  Sets a sticky dismissal flag
  // checked in renderLiftPreview so the PIP stays hidden until the next
  // fresh segmentation (cleared on new image upload / category change).
  const liftCloseBtn = document.getElementById('lift-preview-close');
  const liftWrap = document.getElementById('lift-preview');
  if (liftCloseBtn && liftWrap) {
    liftCloseBtn.addEventListener('click', (ev) => {
      ev.stopPropagation();
      ev.preventDefault();
      state._liftPreviewDismissed = true;
      liftWrap.classList.add('hidden');
    });
  }
});

// Live readout + intent label + preset chips for the structure strength slider
document.addEventListener('DOMContentLoaded', () => {
  const slider = $('#structure-strength');
  const out = $('#strength-readout');
  const hint = $('#strength-hint');
  if (!slider) return;

  const updateReadout = () => {
    const v = parseFloat(slider.value);
    if (out) out.textContent = v.toFixed(2);
    if (hint) {
      // Thresholds sit at the *midpoints* between chip values
      // (chips are at 0.58 / 0.70 / 0.75) so the chip's own value
      // lands inside its own label range, not the next one.
      let label;
      if      (v <= 0.63) label = 'Subtle — light style overlay, scene fully recognisable';
      else if (v <= 0.72) label = 'Balanced — visible style change while keeping structure';
      else if (v <= 0.78) label = 'Bold — replace materials, full mood shift';
      else                label = 'Aggressive — heavy reinterpretation, may distort geometry ⚠';
      hint.textContent = label;
    }
    // Sync chip active state — match the closest preset
    document.querySelectorAll('.preset-chip').forEach(c => {
      const cv = parseFloat(c.dataset.strength);
      c.classList.toggle('active', Math.abs(cv - v) < 0.04);
    });
  };

  slider.addEventListener('input', updateReadout);

  // Chip click → snap slider to preset value
  document.querySelectorAll('.preset-chip').forEach(c =>
    c.addEventListener('click', () => {
      slider.value = c.dataset.strength;
      updateReadout();
    })
  );
  updateReadout();
});


// ── Step 5 — show grid of rendered versions, user picks one ─────────
function showConfirmGrid() {
  const grid = $('#confirm-grid');
  if (!grid) return;
  grid.innerHTML = '';
  const results = state.stylizedResults;

  // If only one result, show big single image as before
  if (results.length <= 1) {
    grid.classList.add('hidden');
    const big = $('#confirm-img');
    big.classList.remove('hidden');
    big.src = results[0]
      ? `data:image/png;base64,${results[0].b64}`
      : $('#stylize-out').src;
    state.pickedResultIdx = 0;
    $('#goto-6').disabled = false;
    return;
  }

  $('#confirm-img').classList.add('hidden');
  grid.classList.remove('hidden');
  results.forEach((r, i) => {
    const card = document.createElement('div');
    card.className = 'multi-card selectable';
    card.dataset.idx = i;
    card.innerHTML = `
      <div class="multi-name">${r.style.name}</div>
      <img class="multi-img" src="data:image/png;base64,${r.b64}" alt="${r.style.name}">
      <div class="multi-status hint">${r.style.category}</div>
    `;
    card.addEventListener('click', () => {
      [...grid.children].forEach(c => c.classList.remove('selected'));
      card.classList.add('selected');
      state.pickedResultIdx = i;
      $('#goto-6').disabled = false;
    });
    grid.appendChild(card);
  });
  state.pickedResultIdx = null;
  $('#goto-6').disabled = true;
}

// Two-stage stylize confirmation:
//   1. Step 4 generated all candidates at 768px for FAST preview (~10s ea)
//   2. When the user picks one and presses "Continue →", we re-run that
//      single style at 1536px for high-resolution working scene (~25s)
//   3. The hi-res image is what flows into SAM2 mask + 3D lift, so masks
//      are tighter and Gaussian-splat textures are sharper.
//
// This is the Midjourney "U2 upscale" flow — preview cheap, refine on commit.
async function confirmStylized() {
  const idx = state.pickedResultIdx ?? 0;
  const picked = state.stylizedResults[idx];
  if (!picked) { console.error('no picked result'); return; }

  // Find the matching card in the multi-grid so we can replay its exact
  // render params (style_id, seed, strength, use_canny).  Falls back to
  // the picked.style if the card isn't in the DOM (single-style flow).
  const grid = document.getElementById('multi-results');
  let card = null;
  if (grid) {
    card = grid.querySelector(`.multi-card[data-style-id="${picked.style.id}"]`)
        || grid.querySelector('.multi-card.compare-active');
  }

  // Show the upscale overlay BEFORE firing the request so user sees feedback
  showUpscaleOverlay(picked.style);

  // Build the upscale request — same params as the preview render but with
  // base_size=1536 (true high-res generation, not post-upscaling).
  const strength = card
    ? parseFloat(card.dataset.strength)
    : (picked.style.recommended_strength || 0.72);
  const seed     = card ? parseInt(card.dataset.seed || '42', 10) : 42;
  const useCanny = card ? (card.dataset.useCanny === 'true') : false;

  let hiResB64 = picked.b64;     // fallback to preview if upscale fails
  let upscaleOk = false;
  // Poll progress while the server renders so the overlay shows steps.
  const pollTick = setInterval(async () => {
    try {
      const pr = await fetch(`/api/stylize_progress/${state.imageId}`);
      if (!pr.ok) return;
      const p = await pr.json();
      updateUpscaleOverlay(p.step, p.total, p.phase);
    } catch (_) { /* ignore */ }
  }, 600);

  try {
    const r = await fetch('/api/stylize', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        image_id: state.imageId, style_id: picked.style.id, seed: seed,
        mode: 'img2img', structure_strength: strength,
        use_canny: useCanny, upscale_factor: 1, base_size: 1536,
      }),
    });
    if (r.ok) {
      const d = await r.json();
      // CRITICAL: when /api/stylize internally falls back (OOM at 1536,
      // SD pipeline missing, etc.) the server returns the ORIGINAL photo
      // as `stylized_b64` plus `fallback: true`.  If we blindly use that
      // here, Step 6 ends up showing the un-stylised original instead of
      // the user's chosen style — exactly the "back to raw input rgb"
      // bug.  Detect the fallback and reuse the 768-preview b64 (which
      // already has the LUT post-processing applied and IS stylised).
      if (d.fallback) {
        console.warn('1536 upscale fell back to original — keeping 768 preview b64.',
                     d.fallback_reason);
        hiResB64 = picked.b64;     // already-stylised 768 from Step 4
      } else {
        hiResB64 = d.stylized_b64;
        upscaleOk = true;
      }
    } else {
      console.warn('Upscale request failed, falling back to preview b64');
    }
  } catch (e) {
    console.warn('Upscale crashed:', e);
  } finally {
    clearInterval(pollTick);
  }

  // Hand the (hopefully hi-res) b64 to the server as the working scene
  const r = await fetch('/api/use_stylized', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      image_id: state.imageId,
      stylized_b64: hiResB64,
    }),
  });
  if (!r.ok) {
    hideUpscaleOverlay();
    console.error('use_stylized failed');
    return;
  }
  const d = await r.json();
  state.imageWH = [d.w, d.h];
  state.workingImageSrc = `data:image/png;base64,${hiResB64}`;

  hideUpscaleOverlay();
  goStep(6);
}


// ── Upscale overlay (full-screen progress while we re-render at 1536px) ──
function showUpscaleOverlay(style) {
  let ov = document.getElementById('upscale-overlay');
  if (!ov) {
    ov = document.createElement('div');
    ov.id = 'upscale-overlay';
    ov.innerHTML = `
      <div class="upscale-card">
        <div class="upscale-spinner"></div>
        <div class="upscale-title">Enhancing detail at 1536&#x202F;px</div>
        <div class="upscale-style"></div>
        <div class="upscale-progress-row">
          <div class="upscale-progress-bar"><div class="upscale-progress-fill"></div></div>
          <div class="upscale-progress-pct">0%</div>
        </div>
        <div class="upscale-phase">Loading pipeline…</div>
        <div class="upscale-hint">
          Re-rendering your pick at high resolution so the click&#8209;to&#8209;mask
          and 3D&#8209;rotation steps have crisp detail to work with.
          Typically takes 20–35&#x202F;s.
        </div>
      </div>
    `;
    document.body.appendChild(ov);
  }
  ov.querySelector('.upscale-style').textContent = style.name || style.id;
  ov.querySelector('.upscale-progress-fill').style.width = '0%';
  ov.querySelector('.upscale-progress-pct').textContent = '0%';
  ov.querySelector('.upscale-phase').textContent = 'Loading pipeline…';
  ov.classList.add('visible');
}

function updateUpscaleOverlay(step, total, phase) {
  const ov = document.getElementById('upscale-overlay');
  if (!ov) return;
  const pct = (total > 0) ? Math.round(100 * step / total) : 0;
  ov.querySelector('.upscale-progress-fill').style.width = pct + '%';
  ov.querySelector('.upscale-progress-pct').textContent = pct + '%';
  const phaseLabels = {
    'idle': 'Queued…',
    'starting': 'Loading pipeline…',
    'denoising': `Diffusion step ${step} / ${total}`,
    'done': 'Finalising…',
    'error': 'Error — falling back to preview',
  };
  ov.querySelector('.upscale-phase').textContent =
    phaseLabels[phase] || phase || 'Working…';
}

function hideUpscaleOverlay() {
  const ov = document.getElementById('upscale-overlay');
  if (ov) ov.classList.remove('visible');
}


/* Click-flash diagnostic — a blue ring that pulses at the exact viewport
   coordinate where the user clicked.  Distinct colour from the orange
   brush hover cursor so the user can tell them apart at a glance.
   Self-cleans after ~800 ms.  Used to disambiguate "mask offset bug"
   reports — if the flash lands where you clicked but the mask appears
   elsewhere, the bug is downstream of clientToImage. */
function showClickFlash(clientX, clientY) {
  const flash = document.createElement('div');
  flash.style.cssText = `
    position: fixed;
    left: ${clientX - 12}px;
    top: ${clientY - 12}px;
    width: 24px;
    height: 24px;
    border-radius: 50%;
    border: 2px solid #4ea1ff;
    background: rgba(78, 161, 255, 0.30);
    box-shadow: 0 0 16px rgba(78, 161, 255, 0.60);
    pointer-events: none;
    z-index: 9999;
    animation: click-flash 0.8s cubic-bezier(.2,.8,.2,1) forwards;
  `;
  document.body.appendChild(flash);
  setTimeout(() => flash.remove(), 850);
}

// One-time injection of the flash keyframes.
(function injectClickFlashCSS() {
  if (document.getElementById('click-flash-keyframes')) return;
  const style = document.createElement('style');
  style.id = 'click-flash-keyframes';
  style.textContent = `
    @keyframes click-flash {
      0%   { transform: scale(0.4); opacity: 1; }
      40%  { transform: scale(1.6); opacity: 0.85; }
      100% { transform: scale(2.8); opacity: 0; }
    }
  `;
  document.head.appendChild(style);
})();

// ── Step 6 — click + interact ───────────────────────────────────────
function initSourceCanvas() {
  const img = new Image();
  img.crossOrigin = 'anonymous';
  img.onload = () => {
    const stage = $('#src-stage');
    const stageW = stage.clientWidth, stageH = stage.clientHeight;
    const k = Math.min(stageW / img.width, stageH / img.height);
    const w = Math.round(img.width * k), h = Math.round(img.height * k);
    for (const id of ['#src-canvas', '#overlay-canvas']) {
      const c = $(id);
      c.width = img.width; c.height = img.height;
      c.style.width = `${w}px`; c.style.height = `${h}px`;
    }
    $('#src-canvas').getContext('2d').drawImage(img, 0, 0);
    $('#overlay-canvas').getContext('2d').clearRect(0, 0, img.width, img.height);
    // Critical: imageWH must match the canvas backing buffer so click
    // coordinates land on the right pixel.
    state.imageWH = [img.width, img.height];
  };
  // Pick the source the server is actually using (otherwise click coords
  // would be against the original photo while the server segments the
  // stylized one — the chair-back drift bug).
  if (state.workingImageSrc) {
    img.src = state.workingImageSrc;
  } else if (!$('#stylize-out').classList.contains('hidden') && $('#stylize-out').src) {
    img.src = $('#stylize-out').src;
  } else {
    img.src = $('#upload-preview').src;
  }
}

async function onCanvasClick(ev) {
  if (!state.imageId) return;
  if (state._busy) return;     // ignore canvas clicks during in-flight ops
  const r = $('#overlay-canvas').getBoundingClientRect();
  const x = Math.round((ev.clientX - r.left) / r.width  * state.imageWH[0]);
  const y = Math.round((ev.clientY - r.top)  / r.height * state.imageWH[1]);

  // ── Click diagnostics (only logs when there's a real translation issue) ──
  // If the user reports "mask doesn't land where I clicked", this trace
  // tells us whether the coord-translation is wrong or the cursor is just
  // a misleading hover indicator.  Read it in DevTools → Console.
  console.debug(
    '[click→img] viewport (%d,%d) | overlay rect %dx%d at (%d,%d) | imageWH %dx%d | → image (%d,%d)',
    Math.round(ev.clientX), Math.round(ev.clientY),
    Math.round(r.width), Math.round(r.height),
    Math.round(r.left), Math.round(r.top),
    state.imageWH[0], state.imageWH[1],
    x, y
  );

  // Visible click-flash — a blue pulse at the EXACT image coord SAM is
  // about to receive.  If this lands somewhere different from where the
  // user thinks they clicked, that's the actual bug location.  If it
  // matches the click but the resulting mask is elsewhere, the bug is
  // in SAM 2 itself or the mask rendering, not coord translation.
  showClickFlash(ev.clientX, ev.clientY);

  // Modifier-key dispatch (Photoshop / Figma / Illustrator convention):
  //   Shift+click  → add point   (industry-standard "add to selection")
  //   Alt+click    → sub point   (industry-standard "subtract from selection")
  // Plain click → single-object flow with granularity slider.
  // NOTE: We deliberately do NOT use Cmd/Ctrl as a modifier — those are
  // OS-reserved (Cmd+click = "open in new tab" in browsers) and using
  // them for app-level editing breaks user muscle memory.  Alt/Option is
  // the universal "subtract" modifier across Photoshop, Figma, Sketch,
  // Illustrator, GIMP, and the official SAM demos.
  if (ev.shiftKey || ev.altKey) {
    return await onCanvasClickMulti(x, y, ev.shiftKey ? 'add' : 'sub');
  }

  // SAM2 segmentation can take 1-3s on first call (model warmup).  Show
  // a spinner inline so the user knows the click registered and the
  // browser isn't frozen.
  $('#status-bar').innerHTML =
    `<span class="spinner" style="display:inline-block;vertical-align:-3px;width:12px;height:12px;margin-right:8px"></span>` +
    `Segmenting at (${x}, ${y})… <span id="seg-elapsed" class="hint">0s</span>`;
  const segT0 = Date.now();
  const segTick = setInterval(() => {
    const el = $('#seg-elapsed');
    if (el) el.textContent = `${((Date.now() - segT0) / 1000).toFixed(1)}s`;
  }, 200);
  let resp;
  try {
    resp = await fetch('/api/click', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({image_id: state.imageId, x, y,
                             n_granularity_levels: 11}),
    });
  } finally { clearInterval(segTick); }
  if (!resp.ok) {
    let detail = `${resp.status}`;
    try { const j = await resp.json(); detail = j.detail || detail; } catch (_) {}
    $('#status-bar').innerHTML =
      `<span class="error">Segmentation failed</span> — ${detail.slice(0, 120)}`;
    return;
  }
  const d = await resp.json();

  // Cache all 11 SDF-interpolated levels for the slider
  state.granLevels = d.levels || [];
  // Default to object-level (mid-stack), not part-level.  Server returns
  // default_idx ≈ 5 now (paper §5.60); fallback to half the stack length
  // if the server response is older / missing the field.
  state.granIdx = d.default_idx ?? Math.floor(state.granLevels.length / 2);

  // Show the slider (was hidden until first click).  Also undo any
  // auto-tile-mode CSS that hid the slider — if the user previously
  // picked from the gallery and now switched to manual click, the
  // slider must be visible again for granularity adjustment.
  $('#gran-row').classList.remove('hidden');
  const _slider = $('#gran-slider'); if (_slider) _slider.style.display = '';
  const _readout = $('#gran-readout'); if (_readout) _readout.style.display = '';
  document.querySelectorAll('#gran-row .gran-anchor').forEach(el => {
    el.style.display = '';
  });
  const _confirm = $('#gran-confirm');
  if (_confirm) _confirm.textContent = 'Use this mask →';
  $('#gran-slider').max = state.granLevels.length - 1;
  $('#gran-slider').value = state.granIdx;
  updateGranReadout();

  // Render the default level
  setGranLevel(state.granIdx);

  $('#status-bar').textContent =
    `${state.granLevels.length} granularity levels ready — drag the slider, then "Use this mask".`;

  // Auto-classify the clicked object → routing recommendation
  await classifyAndRoute();
}

async function classifyAndRoute() {
  try {
    const r = await fetch('/api/classify', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({image_id: state.imageId}),
    });
    if (!r.ok) return;
    const d = await r.json();
    const banner = $('#classify-banner');
    $('#classify-label').textContent = d.label;
    $('#classify-cat').textContent =
      `· ${d.category}` + (d.confidence ? ` (${(d.confidence*100).toFixed(0)}%)` : '');

    let note = d.routing.note || '';
    if (d.routing.warning) {
      note += ' ⚠ ' + d.routing.warning;
      $('#classify-note').className = 'warn';
    } else {
      $('#classify-note').className = 'muted';
    }
    $('#classify-note').textContent = note;
    banner.classList.remove('hidden');

    // ── Quality recommendation hint ───────────────────────────────────
    // TripoSR's single-view triplane architecture has a known failure
    // mode on VOLUMETRIC SOFT objects: cushions, pillows, blankets
    // (textile), animals, plants, AND cushioned furniture (sofa, armchair).
    // The density-volume → marching-cubes step pulls iso-surface as a
    // thin shell, producing hollow doughnut/barrel geometry instead of
    // a solid soft-body.  Hard-edged objects (lamp, table, vase, book —
    // small_object / appliance) work fine because they have crisp surface
    // gradients.  Best Quality (InstantMesh + Zero123++) handles soft
    // bodies much better because it uses multi-view diffusion +
    // transformer reconstruction with proper volume modelling.
    const SOFT_CATS = ['textile', 'animal', 'plant', 'furniture'];
    const qSel = $('#quality-select');
    const currentQ = qSel ? qSel.value : '';
    const needPromote = SOFT_CATS.includes(d.category) &&
                         (currentQ === 'max' || currentQ === 'fast');
    let qHint = $('#quality-hint');
    if (!qHint) {
      qHint = document.createElement('div');
      qHint.id = 'quality-hint';
      qHint.className = 'quality-hint hidden';
      banner.parentNode.insertBefore(qHint, banner.nextSibling);
    }
    if (needPromote) {
      qHint.innerHTML =
        `<span class="qh-icon">⚠️</span>` +
        `<span class="qh-text"><strong>Soft object detected (${d.category}).</strong> ` +
        `TripoSR's single-view triplane produces hollow shells on cushions / blankets / sofas. ` +
        `Switch to <strong>Best Quality (InstantMesh)</strong> for proper volumetric reconstruction. ` +
        `<span style="opacity:.65">Auto-switched.</span></span>` +
        `<button type="button" class="qh-cta primary" id="quality-hint-switch">Use Best Quality</button>`;
      qHint.classList.remove('hidden');
      // Auto-promote: actually flip the dropdown for the user.  They can
      // still override afterwards by manually changing the select.  This
      // is friendlier than just SHOWING a banner that they ignore — by
      // the time they read the result they've already burned a lift run.
      if (qSel && qSel.value !== 'best-quality') {
        qSel.value = 'best-quality';
        try { qSel.dispatchEvent(new Event('change')); } catch (_) {}
      }
      bind('#quality-hint-switch', 'click', () => {
        // 1. Switch the quality dropdown to Best Quality (may already be
        // there from auto-promote — that's a no-op).
        if (qSel) {
          qSel.value = 'best-quality';
          qSel.dispatchEvent(new Event('change'));
        }
        qHint.classList.add('hidden');
        // 2. Auto-click "Use this mask →" so the user doesn't have to
        // hunt for the next button.  The button label "Use Best Quality"
        // implies a single-action flow; without this the button just
        // hides the banner with no visible effect when dropdown is
        // already on best-quality (the auto-switch path).  Triggering
        // gran-confirm here jumps the user straight to the confirm
        // panel → Run flow.
        const useBtn = document.getElementById('gran-confirm');
        if (useBtn && !useBtn.disabled) {
          // Tiny delay so the user sees the banner dismiss + dropdown
          // change visually before the next pane scrolls into view.
          setTimeout(() => useBtn.click(), 120);
        }
      });
    } else {
      qHint.classList.add('hidden');
    }

    // Reset manual override + populate the override dropdown so the
    // user can fix CLIP's prediction (especially needed when confidence
    // is low — < 30% basically means CLIP is guessing).
    state.manualCategory = null;
    state.manualLabel = null;
    const labelInput = $('#classify-override-label');
    if (labelInput) labelInput.value = '';
    state.classifyAvailable = Array.isArray(d.available_categories)
      ? d.available_categories : [];
    populateClassifyOverrideDropdown(d.category);
    // Hide the override panel by default; user clicks "✎ change" to open.
    $('#classify-override')?.classList.add('hidden');

    // Auto-apply routing recommendations (user can still override)
    if (typeof d.routing.flat === 'boolean') {
      $('#flat-toggle').checked = d.routing.flat;
    }
    if (d.routing.quality) {
      $('#quality-select').value = d.routing.quality;
    }
  } catch (e) { console.error(e); }
}

// Fill the override dropdown with all available categories.  Pre-select
// the auto-classified one so the user only has to deviate when CLIP
// got it wrong; an empty leading option lets them keep auto-routing.
function populateClassifyOverrideDropdown(currentCategory) {
  const sel = $('#classify-override-select');
  if (!sel) return;
  sel.innerHTML = '';
  // First option = "use auto-classification" (sends manual_category=null).
  const autoOpt = document.createElement('option');
  autoOpt.value = '';
  autoOpt.textContent = '— Auto (use CLIP) —';
  sel.appendChild(autoOpt);
  for (const item of state.classifyAvailable || []) {
    const opt = document.createElement('option');
    opt.value = item.category;
    opt.textContent =
      `${item.category}` +
      (item.flat ? '  · flat panel' : '  · 3D') +
      (item.note ? `  · ${item.note}` : '');
    if (item.category === currentCategory) opt.selected = true;
    sel.appendChild(opt);
  }
}

// User clicks "✎ change" → reveal the override row.
function onClassifyEditClick() {
  const panel = $('#classify-override');
  if (!panel) return;
  panel.classList.toggle('hidden');
}

// User picks a category from the dropdown.  Stash it so the next
// /api/lift call honours the override, and refresh the visible label /
// flat / quality so they see the consequences before clicking lift.
function onClassifyOverrideChange(ev) {
  const value = ev.target.value || null;
  state.manualCategory = value;

  // Update the displayed label + apply that category's routing locally
  // (so flat-toggle / quality-select reflect the user's choice).
  if (value) {
    const item = (state.classifyAvailable || []).find(c => c.category === value);
    if (item) {
      $('#classify-label').textContent = `${value} (manual)`;
      $('#classify-cat').textContent = `· user-picked`;
      $('#classify-note').textContent = item.note || '';
      $('#classify-note').className = 'muted';
      if (typeof item.flat === 'boolean') $('#flat-toggle').checked = item.flat;
      if (item.quality) $('#quality-select').value = item.quality;
    }
  } else {
    // Empty value = revert to auto.  Re-classify to refresh the banner
    // (cheap — embeddings are cached server-side).
    classifyAndRoute();
  }
}

function onClassifyOverrideCancel() {
  state.manualCategory = null;
  state.manualLabel = null;
  const labelInput = $('#classify-override-label');
  if (labelInput) labelInput.value = '';
  $('#classify-override')?.classList.add('hidden');
  // Re-run classify to restore the original auto-prediction display.
  classifyAndRoute();
}

// User clicked "Apply" after typing a specific object label and/or
// picking a category.  Stash both into state and update the banner
// label so they can see the consequences before lifting.
function onClassifyOverrideApply() {
  const labelInput = $('#classify-override-label');
  const labelVal = (labelInput?.value || '').trim();
  state.manualLabel = labelVal || null;

  // Update the banner display.  If a custom label was typed, show it
  // verbatim; otherwise fall back to the dropdown selection.
  if (state.manualLabel) {
    $('#classify-label').textContent = state.manualLabel;
    $('#classify-cat').textContent = state.manualCategory
      ? `· ${state.manualCategory} · user-typed`
      : '· user-typed';
  }

  // Collapse the override panel — the apply was successful.
  $('#classify-override')?.classList.add('hidden');
}

function setGranLevel(idx) {
  if (!state.granLevels.length) return;
  idx = Math.max(0, Math.min(idx, state.granLevels.length - 1));
  state.granIdx = idx;
  const lvl = state.granLevels[idx];
  state.lastMaskB64 = lvl.mask_b64;
  state.pasteBbox = lvl.bbox;
  drawMaskOverlay(lvl.mask_b64);
  updateGranReadout();
}

function onGranSliderChange(ev) {
  setGranLevel(parseInt(ev.target.value));
}

function updateGranReadout() {
  if (!state.granLevels.length) return;
  const lvl = state.granLevels[state.granIdx];
  const cov = lvl.coverage * 100;
  // Coverage tier styling — orange warning when too small for clean lift
  let warnClass = '';
  let warnNote = '';
  if (cov < 0.8) {
    warnClass = ' tiny-mask';
    warnNote = ' · ⚠ tiny — AI SR will run, but expect quality drop';
  } else if (cov < 1.5) {
    warnClass = ' small-mask';
    warnNote = ' · ⚠ small — SR will run';
  }
  const out = $('#gran-readout');
  if (out) {
    out.className = 'readout' + warnClass;
    out.textContent =
      `g=${lvl.g.toFixed(2)} · ${lvl.n_pixels.toLocaleString()}px · ${cov.toFixed(1)}%${warnNote}`;
  }
}

// Two-stage confirmation:
//   1. First click on "Use this mask →" opens a confirmation panel
//      summarising what's about to run (mode, quality, ETA, object label)
//      so the user can review the mask without triggering an expensive
//      generation by accident.
//   2. Clicking "Confirm" inside the panel actually starts the work.
//      "Back" closes the panel and lets the user keep adjusting.
async function onGranConfirm() {
  if (state._busy) return;       // ignore double-clicks
  // If the confirm panel is already showing, this click is the FINAL
  // confirmation — proceed to actual work.
  if ($('#confirm-panel')?.classList.contains('open')) {
    closeConfirmPanel();
    await _runMaskAction();
    return;
  }
  // Otherwise this is the first click — open the review panel.
  openConfirmPanel();
}

// Build (or rebuild) the inline confirmation summary above the controls.
function openConfirmPanel() {
  const mode = document.querySelector('input[name="action-mode"]:checked').value;
  const quality = $('#quality-select')?.value || 'fast';
  const eta = QUALITY_ETA_S[quality] || 30;
  const phaseHint = QUALITY_PHASE_HINT[quality] || '';
  const lvl = state.granLevels?.[state.granIdx];
  const objLabel = ($('#classify-label')?.textContent || '').trim() || 'object';

  // Panel pulls ETA from the same quality table the lift call uses, so
  // the number you see here is the same number the spinner counts up to.
  const modeBlurb = {
    rotate:  `<strong>3D rotate</strong> · Quality: <strong>${quality}</strong> · ETA ~${eta}s · ${phaseHint}`,
    erase:   `<strong>Erase + auto-fill</strong> · SD inpaint (~30-60 s, first run +60-90 s warmup)`,
    replace: `<strong>Replace</strong> via prompt · SD inpaint (~30-60 s, first run +60-90 s warmup)`,
  }[mode];

  let panel = $('#confirm-panel');
  if (!panel) {
    panel = document.createElement('div');
    panel.id = 'confirm-panel';
    panel.className = 'confirm-panel';
    // Insert directly above the gran-row so it pops up right where the
    // user is already looking (above the Use this mask button).
    $('#gran-row').parentNode.insertBefore(panel, $('#gran-row'));
  }
  // Use the manual_label if user already set one; otherwise the auto-detected label.
  const initialLabel = state.manualLabel || objLabel;

  panel.innerHTML =
    `<div class="confirm-title">Ready to apply this mask?</div>` +
    `<div class="confirm-row">${modeBlurb}</div>` +
    `<div class="confirm-row hint">` +
    `  <span class="confirm-obj-label">Object:</span>` +
    `  <input type="text" id="confirm-obj-input"` +
    `         class="confirm-obj-input" value="${initialLabel.replace(/"/g, '&quot;')}"` +
    `         placeholder="e.g. 台灯灯罩, chair backrest"` +
    `         autocomplete="off" spellcheck="false">` +
    (lvl ? `  <span class="confirm-obj-meta">${lvl.n_pixels.toLocaleString()} px · ${(lvl.coverage*100).toFixed(1)}%</span>` : '') +
    `</div>` +
    `<div class="confirm-row hint confirm-helper">✎ Edit above to rename the object before lift — sent to TripoSR/InstantMesh as semantic prompt.</div>` +
    `<div class="confirm-actions">` +
    `  <button type="button" class="ghost" id="confirm-back">← Adjust mask</button>` +
    `  <button type="button" class="primary" id="confirm-go">Confirm → Run</button>` +
    `</div>`;
  panel.classList.add('open');

  // Wire up inline label edit — write back to state.manualLabel on every change
  const labelInput = $('#confirm-obj-input');
  if (labelInput) {
    labelInput.addEventListener('input', () => {
      const v = labelInput.value.trim();
      state.manualLabel = v || null;
    });
    // Enter key = confirm (skip clicking the button)
    labelInput.addEventListener('keydown', (ev) => {
      if (ev.key === 'Enter') {
        ev.preventDefault();
        $('#confirm-go')?.click();
      }
    });
  }

  $('#confirm-back')?.addEventListener('click', closeConfirmPanel);
  $('#confirm-go')?.addEventListener('click', async () => {
    closeConfirmPanel();
    await _runMaskAction();
  });

  // Update Use this mask button label to hint two-step flow on the second
  // press the user already saw the panel — make the button reflect that.
  const btn = $('#gran-confirm');
  if (btn) btn.textContent = '✓ Confirm above';
}

function closeConfirmPanel() {
  const panel = $('#confirm-panel');
  if (panel) panel.classList.remove('open');
  const btn = $('#gran-confirm');
  if (btn) btn.textContent = 'Use this mask →';
}

async function _runMaskAction() {
  state._busy = true;
  $('#gran-confirm').disabled = true;
  $('#status-bar').textContent = 'Submitting mask…';

  try {
    // Sync server's "currently-selected" pointer
    try {
      await fetch('/api/granularity_select', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({image_id: state.imageId, level_idx: state.granIdx}),
      });
    } catch (e) { console.warn('granularity_select failed:', e); }

    const mode = document.querySelector('input[name="action-mode"]:checked').value;
    if (mode === 'erase') {
      await runErase();
    } else if (mode === 'replace') {
      await runReplace();
    } else {
      const g = state.granLevels[state.granIdx]?.g ?? 0;
      $('#status-bar').textContent = `Lifting at g=${g.toFixed(2)}…`;
      await onLift();
    }
  } finally {
    state._busy = false;
    $('#gran-confirm').disabled = false;
    closeConfirmPanel();   // restore button label even on error
  }
}

// Multi-mask: shift+click adds a new SAM2 mask (union),
// cmd+click subtracts it from the current cumulative mask.
async function onCanvasClickMulti(x, y, op) {
  $('#status-bar').textContent =
    `${op === 'add' ? 'Adding' : 'Removing'} at (${x}, ${y})…`;
  const resp = await fetch('/api/click_extend', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({image_id: state.imageId, x, y, op}),
  });
  if (!resp.ok) {
    $('#status-bar').textContent = `Multi-mask ${op} failed`;
    return;
  }
  const d = await resp.json();
  state.lastMaskB64 = d.mask_b64;
  state.pasteBbox = d.bbox;
  drawMaskOverlay(d.mask_b64);

  // Multi-mask selections invalidate the granularity slider (no longer
  // a clean SAM2 hierarchy) — hide it and surface a Use-this confirm.
  $('#gran-row').classList.add('hidden');
  state.granLevels = [];

  const opSym = op === 'add' ? '+' : '−';
  $('#status-bar').innerHTML =
    `<strong>${opSym}</strong> mask updated · ${d.n_pixels.toLocaleString()} px total · ` +
    `keep ${op === 'add' ? '⇧+clicking' : '⌘+clicking'} or pick an action below.`;

  // Trigger the active mode for the cumulative mask
  const mode = document.querySelector('input[name="action-mode"]:checked').value;
  if (mode === 'erase') return await runErase();
  if (mode === 'replace') {
    // Don't auto-fire — wait for user to press Generate.  Just refresh the
    // step hint so they see "Step 3 ready: press Generate" now that the
    // mask is in place.
    updateReplaceStatusHint();
    return;
  }
  // For 'rotate', wait for explicit Use-this — but the granularity row is
  // hidden, so we auto-fire onLift after a short debounce.
  clearTimeout(state._multiLiftTimer);
  state._multiLiftTimer = setTimeout(onLift, 600);
}


// Update the Replace mode step-by-step hint based on current state
// (whether prompt is typed, whether mask exists).  Called whenever the
// user types in the prompt or finishes a mask click.
function updateReplaceStatusHint() {
  const hint = $('#replace-status-hint');
  if (!hint) return;
  const prompt = ($('#replace-prompt')?.value || '').trim();
  const haveMask = !!state.lastMaskB64;
  if (!prompt && !haveMask) {
    hint.innerHTML = 'Type a prompt above, click the object on the image to mark it, then press <strong>Generate</strong>.';
  } else if (prompt && !haveMask) {
    hint.innerHTML = '<strong>Step 2:</strong> click the object you want to replace on the image.';
  } else if (!prompt && haveMask) {
    hint.innerHTML = '<strong>Step 1:</strong> type what should replace the masked area.';
  } else {
    hint.innerHTML = '<strong>Ready</strong> — press <strong>Generate</strong> to inpaint with SD.';
  }
}

// Prompt-driven replace mode
async function runReplace() {
  const prompt = $('#replace-prompt').value.trim();
  if (!prompt) {
    $('#status-bar').innerHTML =
      '<span class="error">No prompt</span> — type something like "a folded grey blanket" first.';
    return;
  }
  if (!state.lastMaskB64) {
    $('#status-bar').innerHTML =
      '<span class="error">No mask</span> — click an object first.';
    return;
  }
  const styleHint = $('#replace-style-hint').value.trim();

  const isFirstSd = !state._sdWarmed;
  $('#status-bar').innerHTML = isFirstSd
    ? `Generating <strong>"${prompt}"</strong> · loading SD inpaint pipeline (first run ~60-90s)…`
    : `Generating <strong>"${prompt}"</strong> via SD inpaint (~30 s)…`;
  const resp = await fetch('/api/replace', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      image_id: state.imageId,
      mask_b64: state.lastMaskB64,
      prompt,
      style_hint: styleHint,
      dilate_px: 6, feather_px: 4,
    }),
  });
  if (!resp.ok) {
    let detail = `${resp.status}`;
    try { const j = await resp.json(); detail = j.detail || detail; } catch (_) {}
    $('#status-bar').innerHTML =
      `<span class="error">Replace failed</span> — ${detail}. Check terminal.`;
    return;
  }
  state._sdWarmed = true;
  const d = await resp.json();

  $('#viewer-canvas').classList.add('hidden');
  $('#viewer-placeholder').style.display = 'none';
  $('#erase-result').src = `data:image/png;base64,${d.replaced_b64}`;
  $('#erase-result').classList.remove('hidden');
  $('#viewer-stats').textContent =
    `Replaced via ${d.method}${d.fallback ? ' (fallback — SD unavailable)' : ''} in ${d.elapsed_s.toFixed(1)}s`;
  $('#status-bar').textContent =
    `Done. Scene updated with "${d.prompt_used}" — click another object to continue editing.`;

  // Refresh source canvas with the new scene (chained editing)
  const img = new Image();
  img.onload = () => {
    $('#src-canvas').getContext('2d').drawImage(img, 0, 0);
    $('#overlay-canvas').getContext('2d').clearRect(0, 0, img.width, img.height);
    state.imageWH = [img.width, img.height];
  };
  img.src = $('#erase-result').src;

  // Hide the granularity slider — needs a fresh click to repopulate
  $('#gran-row').classList.add('hidden');
  state.granLevels = [];
  refreshUndoButton();
}

function drawMaskOverlay(b64) {
  const img = new Image();
  img.onload = () => {
    const c = $('#overlay-canvas');
    const ctx = c.getContext('2d');
    ctx.clearRect(0, 0, c.width, c.height);
    const off = document.createElement('canvas');
    off.width = img.width; off.height = img.height;
    off.getContext('2d').drawImage(img, 0, 0);
    const data = off.getContext('2d').getImageData(0, 0, img.width, img.height);
    // Mask overlay colour: v6 signal orange #ff6a3d at 50% alpha.
    // Was previously rgb(78, 161, 255) blue, but blue overlays became
    // invisible on top of blue objects (e.g. blue lampshades, sofas).
    // Orange is the v6 brand colour AND is rare enough in indoor scenes
    // (very few pure-orange objects in residential interiors) that it
    // reliably contrasts against the underlying photo regardless of its
    // colour palette.
    const W = img.width;
    const N = data.data.length;
    for (let i = 0; i < N; i += 4) {
      if (data.data[i] > 127) {
        // Solid orange interior fill at 0.50 alpha
        data.data[i]   = 255;   // R
        data.data[i+1] = 106;   // G
        data.data[i+2] = 61;    // B
        data.data[i+3] = 128;   // A (50%)
      } else {
        data.data[i+3] = 0;
      }
    }
    // Edge enhancement pass — find boundary pixels (mask pixel adjacent
    // to a non-mask pixel) and boost their alpha + saturation so the
    // mask outline reads clearly even on similar-coloured objects.
    const refImg = off.getContext('2d').getImageData(0, 0, img.width, img.height);
    for (let y = 1; y < img.height - 1; y++) {
      for (let x = 1; x < W - 1; x++) {
        const idx = (y * W + x) * 4;
        if (refImg.data[idx] <= 127) continue;
        // 4-neighbour check: any neighbour outside mask → this is an edge
        const left   = refImg.data[idx - 4]       <= 127;
        const right  = refImg.data[idx + 4]       <= 127;
        const up     = refImg.data[idx - W*4]     <= 127;
        const down   = refImg.data[idx + W*4]     <= 127;
        if (left || right || up || down) {
          // Bright orange edge ring
          data.data[idx]   = 255;
          data.data[idx+1] = 138;
          data.data[idx+2] = 87;
          data.data[idx+3] = 235;
        }
      }
    }
    c.getContext('2d').putImageData(data, 0, 0);
    // Update lift preview thumbnail whenever the overlay mask changes
    try { renderLiftPreview(); } catch (_) {}
  };
  img.src = `data:image/png;base64,${b64}`;
}

// Quality presets carry rough wall-clock ETAs so the loading UI can
// reassure users instead of showing a frozen page for 60 seconds.
const QUALITY_ETA_S = {
  fast:   3,
  full:   60,
  medium: 180,
  high:   300,
  max:    90,    // TripoSR after first-run weight download
};
const QUALITY_PHASE_HINT = {
  fast:   'Single-view back-projection (depth + colour).',
  full:   'Single-view + alpha matting refine.',
  medium: 'ImageDream multi-view + Gaussian fit.',
  high:   'ImageDream + DUSt3R prior + SDS refine.',
  max:    'TripoSR transformer → mesh + Gaussian splat.',
};

// Lift to splat (rotate mode).
// `forceQuality` overrides the dropdown — used by the "Try again at lower
// quality" retry button so a TripoSR failure can fall back to Fast.
async function onLift(forceQuality = null) {
  // Last-line defence: if the dropdown value is empty / unknown, force
  // max.  Without this, an empty value falls through to /api/lift with
  // quality="" which the server treats as fast (v1 paper-sheet output).
  let quality = forceQuality || $('#quality-select').value;
  if (!quality || !['best-quality','max','fast','full','medium','high'].includes(quality)) {
    console.warn(`[onLift] empty/unknown quality "${quality}", forcing max`);
    quality = 'max';
    if ($('#quality-select')) $('#quality-select').value = 'max';
  }
  const flat = $('#flat-toggle').checked;
  const eta = QUALITY_ETA_S[quality] || 30;
  const phaseHint = QUALITY_PHASE_HINT[quality] || '';

  // While a lift is in flight, mark the page as busy so the user
  // doesn't accidentally trigger another GPU-heavy job in parallel
  // (re-uploading, re-stylizing, or another lift).  MPS can't
  // gracefully share a 3 GB SD pipeline with a 700 MB Zero123 + a
  // 1.7 GB ImageDream — concurrent loads cause OOM-style slowdowns
  // where every job creeps to a halt.
  state._busy = true;
  document.body.classList.add('lift-busy');

  // ── Loading UI: spinner + elapsed timer + ETA + phase hint ────────
  // The viewer pane shows a loading placeholder so users know the
  // (still-blank) result panel will eventually fill in.
  $('#viewer-canvas').classList.add('hidden');
  $('#erase-result').classList.add('hidden');
  $('#viewer-placeholder').style.display = '';
  $('#viewer-placeholder').innerHTML =
    `<div class="spinner" style="margin:0 auto 12px"></div>` +
    `<div><strong>Lifting in ${quality} mode…</strong></div>` +
    `<div class="hint" id="lift-elapsed">elapsed 0s · ETA ~${eta}s</div>` +
    `<div class="hint" style="max-width:280px;margin:6px auto 0">${phaseHint}</div>` +
    (quality === 'max'
      ? `<div class="hint" style="max-width:280px;margin:8px auto 0;color:var(--accent)">` +
        `First Max run downloads TripoSR weights (~500 MB). Subsequent calls are ${eta}s.</div>`
      : '');

  $('#status-bar').innerHTML =
    `<strong>Lifting</strong> · ${quality} · <span id="lift-status-elapsed">0s</span>`;

  const t0 = Date.now();
  // 100 ms tick + one decimal makes the counter feel continuous instead
  // of jumping every half-second.  Also, once we exceed the ETA we stop
  // showing the (now-wrong) ETA and switch to a "still working" message
  // so the user doesn't think the page is broken when actual time
  // overshoots — especially common on first-run weight downloads.
  const elapsedTick = setInterval(() => {
    const ms = Date.now() - t0;
    const sec = ms / 1000;
    const el  = $('#lift-elapsed');
    const sb  = $('#lift-status-elapsed');
    let mainText;
    if (sec <= eta) {
      mainText = `elapsed ${sec.toFixed(1)}s · ETA ~${eta}s`;
    } else if (sec <= eta * 2) {
      // Slightly over — common on Mac MPS where first iter is slow
      mainText = `elapsed ${sec.toFixed(1)}s · still working (over ETA)`;
    } else {
      // Way over — likely first-run model download or genuine hang
      mainText = `elapsed ${sec.toFixed(1)}s · still working — first run downloads model weights`;
    }
    if (el) el.textContent = mainText;
    if (sb) sb.textContent = `${sec.toFixed(1)}s`;
  }, 100);

  let resp;
  try {
    resp = await fetch('/api/lift', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        image_id: state.imageId,
        mask_b64: state.lastMaskB64,
        quality, flat,
        // Pass the user's manual category override (if any).  When set,
        // server skips CLIP and reads ROUTING_TABLE[manual_category]
        // directly, fixing things like "lampshade classified as notebook".
        manual_category: state.manualCategory || null,
        // Free-text object name typed by user (e.g. "台灯灯罩").  Server
        // forwards it to TripoSR / InstantMesh as the lift caption when
        // present — more accurate than the whole-scene caption for a
        // single-object lift.
        manual_label: state.manualLabel || null,
      }),
    });
  } catch (e) {
    clearInterval(elapsedTick);
    state._busy = false;
    document.body.classList.remove('lift-busy');
    showLiftError(`Network error: ${e.message}`, quality);
    return;
  }
  clearInterval(elapsedTick);
  state._busy = false;
  document.body.classList.remove('lift-busy');

  if (!resp.ok) {
    let detail = `${resp.status}`;
    try {
      const j = await resp.json();
      detail = j.detail || JSON.stringify(j).slice(0, 200);
    } catch (_) {
      try { detail = (await resp.text()).slice(0, 200); } catch (_) {}
    }
    showLiftError(detail, quality);
    return;
  }
  const d = await resp.json();
  state.pasteBbox = d.paste_bbox;
  // Cache-buster: server overwrites the same {image_id}.splat file on
  // every lift, but browsers cache by URL → without this, the second
  // lift call still loads the FIRST splat from HTTP cache, masking any
  // backend fix that would have produced clean data this time around.
  // Append a timestamp to force a fresh fetch every call.
  const splatUrl = d.splat_url + (d.splat_url.includes('?') ? '&' : '?') + 't=' + Date.now();
  const buf = await fetch(splatUrl, {cache: 'no-store'}).then(r => r.arrayBuffer());
  if (!viewer) {
    showLiftError('3D viewer offline (Three.js failed to initialise).', quality);
    return;
  }
  $('#viewer-placeholder').style.display = 'none';
  $('#erase-result').classList.add('hidden');
  $('#viewer-canvas').classList.remove('hidden');
  const info = viewer.loadSplat(buf);
  state.splatLoaded = true;
  $('#commit-btn').disabled = false;
  const totalSec = ((Date.now() - t0) / 1000).toFixed(1);
  const methodTag = d.method ? ` via ${d.method}` : '';
  $('#viewer-stats').textContent =
    `${info.n_points.toLocaleString()} points${methodTag} in ${totalSec}s · drag to rotate`;
  $('#status-bar').textContent = 'Drag in viewer. Hit Commit when satisfied.';

  // ── Silent-fallback detection ───────────────────────────────────────
  // User picked Best Quality (InstantMesh) but the remote GPU server
  // wasn't reachable, so server fell back to local TripoSR.  The user
  // sees TripoSR's output but the dropdown still says "Best Quality" —
  // they cannot tell from the UI that fallback happened.  Surface this
  // explicitly with a banner so the user (a) knows they got a different
  // backend, (b) knows what to do about it (start the SSH tunnel +
  // remote server), and (c) doesn't blame the model for fallback'd
  // output that wasn't its fault.
  const requestedQ = $('#quality-select')?.value;
  const actualMethod = (d.method || '').toLowerCase();
  let fbBanner = $('#fallback-banner');
  if (!fbBanner) {
    fbBanner = document.createElement('div');
    fbBanner.id = 'fallback-banner';
    fbBanner.className = 'fallback-banner hidden';
    const stats = $('#viewer-stats');
    if (stats && stats.parentNode) {
      stats.parentNode.insertBefore(fbBanner, stats.nextSibling);
    }
  }
  if (requestedQ === 'best-quality' && actualMethod && !actualMethod.includes('instantmesh')) {
    fbBanner.innerHTML =
      `<span class="fb-icon">⚠</span>` +
      `<span class="fb-text"><strong>Best Quality fell back to ${d.method}.</strong> ` +
      `The remote InstantMesh server isn't reachable. ` +
      `Start it with <code>ssh -L 8001:localhost:8001 user@school</code> ` +
      `+ <code>python remote/instantmesh_server.py</code> on the GPU box, then re-render.</span>`;
    fbBanner.classList.remove('hidden');
  } else {
    fbBanner.classList.add('hidden');
  }

  // Show stretch sliders + reset to 1.0× for fresh splat
  const stretchRow = $('#stretch-row');
  if (stretchRow) {
    stretchRow.classList.remove('hidden');
    ['#stretch-x', '#stretch-y', '#stretch-z'].forEach(s => {
      const el = $(s);
      if (el) el.value = '1.0';
    });
    if ($('#stretch-x-val')) $('#stretch-x-val').textContent = '1.00×';
    if ($('#stretch-y-val')) $('#stretch-y-val').textContent = '1.00×';
    if ($('#stretch-z-val')) $('#stretch-z-val').textContent = '1.00×';
  }

  // Populate TripoSR multi-view debug grid.  These are 256×256 PNGs
  // rendered DIRECTLY from the triplane (before marching cubes / point
  // sampling), so they show what TripoSR actually thinks the object
  // looks like.  When the splat looks bad, this grid tells us whether
  // the model itself failed (all 8 views look gray/blobby) or whether
  // post-processing destroyed something the model got right.
  const debugWrap = $('#triposr-views');
  const debugGrid = $('#triposr-views-grid');
  if (debugWrap && debugGrid) {
    debugGrid.innerHTML = '';
    const urls = Array.isArray(d.view_urls) ? d.view_urls : [];
    if (urls.length > 0) {
      // Cache-bust so a re-lift on the same image_id doesn't show stale views.
      const ts = Date.now();
      for (const u of urls) {
        const img = document.createElement('img');
        img.src = u + (u.includes('?') ? '&' : '?') + 't=' + ts;
        img.alt = 'TripoSR debug view';
        img.loading = 'lazy';
        debugGrid.appendChild(img);
      }
      debugWrap.classList.remove('hidden');
    } else {
      // Empty case — instead of hiding silently, show a diagnostic so the
      // user knows WHY the 8-view grid is missing.  Common causes:
      //   • Lift went via InstantMesh remote (no triplane → no debug views)
      //   • TripoSR's model.render() crashed (logged in server stderr)
      //   • Quality was "fast" (flat-panel mode skips multi-view)
      const method = (d.method || '').toLowerCase();
      let reason;
      if (method.includes('instantmesh')) {
        reason = `InstantMesh path doesn't produce a triplane — multi-view debug grid only available on TripoSR (Max).`;
      } else if (d.auto_flat) {
        reason = `Flat-panel mode skips multi-view — flip "Flat panel" off and re-lift to see debug views.`;
      } else {
        reason = `Multi-view render failed at runtime (model.render crashed). Check Mac server.py log for the warning.`;
      }
      debugGrid.innerHTML =
        `<div style="grid-column:1/-1;padding:14px 16px;` +
        `background:rgba(255,159,10,0.08);` +
        `border:1px dashed rgba(255,159,10,0.40);` +
        `border-radius:8px;color:#ffb672;font-size:12px;line-height:1.5">` +
        `<strong>8-view debug grid unavailable.</strong> ${reason}</div>`;
      debugWrap.classList.remove('hidden');
    }
  }
}

// Surface lift failures with a Try-Again button.  Auto-suggest dropping
// to a lower quality so a TripoSR weight-download glitch doesn't strand
// the user — clicking Fast is one click away.
function showLiftError(detail, attemptedQuality) {
  const fallback =
    attemptedQuality === 'max'    ? 'fast'  :
    attemptedQuality === 'high'   ? 'full'  :
    attemptedQuality === 'medium' ? 'fast'  :
    attemptedQuality === 'full'   ? 'fast'  : null;

  $('#viewer-placeholder').style.display = '';
  $('#viewer-placeholder').innerHTML =
    `<div style="max-width:340px;margin:0 auto;text-align:center">` +
    `<div style="font-size:32px;margin-bottom:8px">⚠️</div>` +
    `<div><strong>Lift failed</strong> in <code>${attemptedQuality}</code> mode</div>` +
    `<div class="hint" style="margin:8px 0 14px;word-break:break-word">${detail}</div>` +
    `<button type="button" class="primary" id="lift-retry-same" style="margin-right:8px">↻ Try again</button>` +
    (fallback
      ? `<button type="button" id="lift-retry-fallback">↓ Try at <strong>${fallback}</strong></button>`
      : '') +
    `<div class="hint" style="margin-top:10px">Full traceback in the server terminal.</div>` +
    `</div>`;

  $('#status-bar').innerHTML =
    `<span class="error">Lift failed</span> — ${detail.slice(0, 120)} ` +
    `<span class="hint">(see viewer pane for retry buttons)</span>`;

  $('#lift-retry-same')?.addEventListener('click', () => onLift(attemptedQuality));
  $('#lift-retry-fallback')?.addEventListener('click', () => {
    if (!fallback) return;
    $('#quality-select').value = fallback;
    onLift(fallback);
  });
}

// Erase mode
async function runErase() {
  if (!state.lastMaskB64) {
    $('#status-bar').innerHTML =
      '<span class="error">No mask to erase</span> — click an object first.';
    return;
  }
  const isFirstSd = !state._sdWarmed;
  $('#status-bar').innerHTML = isFirstSd
    ? '<strong>Erasing</strong> · loading SD inpaint pipeline (first run ~60-90s, then ~30s/erase)…'
    : '<strong>Erasing</strong> · auto-filling the masked region…';
  const resp = await fetch('/api/erase', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({image_id: state.imageId, mask_b64: state.lastMaskB64,
                           dilate_px: 8, feather_px: 4}),
  });
  if (!resp.ok) {
    let detail = `${resp.status}`;
    try { const j = await resp.json(); detail = j.detail || detail; } catch (_) {}
    $('#status-bar').innerHTML =
      `<span class="error">Erase failed</span> — ${detail}. Check terminal for traceback.`;
    return;
  }
  state._sdWarmed = true;
  const d = await resp.json();
  $('#viewer-canvas').classList.add('hidden');
  $('#viewer-placeholder').style.display = 'none';
  $('#erase-result').src = `data:image/png;base64,${d.erased_b64}`;
  $('#erase-result').classList.remove('hidden');
  $('#viewer-stats').textContent =
    `Erased via ${d.method}${d.fallback ? ' (fallback)' : ''} in ${d.elapsed_s.toFixed(1)}s`;
  $('#status-bar').textContent = 'Erased. The scene is updated — click another object to continue.';

  // Refresh source canvas with the erased image
  const img = new Image();
  img.onload = () => {
    $('#src-canvas').getContext('2d').drawImage(img, 0, 0);
    $('#overlay-canvas').getContext('2d').clearRect(0, 0, img.width, img.height);
  };
  img.src = $('#erase-result').src;
  refreshUndoButton();
}

// ── Undo ────────────────────────────────────────────────────────────
// Pops the last destructive op (erase / replace / use_stylized) from
// the server's history stack and restores the previous working scene.
async function onUndo() {
  if (!state.imageId) return;
  const btn = $('#undo-btn');
  if (btn) btn.disabled = true;    // prevent double-click while in flight
  try {
    const r = await fetch('/api/undo', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({image_id: state.imageId}),
    });
    if (!r.ok) {
      const detail = await r.text();
      console.warn('[undo] server returned', r.status, detail);
      const hint = $('#undo-hint');
      if (hint) hint.textContent = 'Nothing to undo.';
      return;
    }
    const d = await r.json();
    // Refresh source canvas with the restored image
    const img = new Image();
    img.onload = () => {
      $('#src-canvas').getContext('2d').drawImage(img, 0, 0);
      $('#overlay-canvas').getContext('2d').clearRect(0, 0, img.width, img.height);
      state.imageWH = [img.width, img.height];
    };
    img.src = `data:image/png;base64,${d.rgb_b64}`;

    // Hide whatever was in the result panel, since it's now stale
    $('#erase-result')?.classList.add('hidden');
    $('#viewer-canvas')?.classList.add('hidden');
    const ph = $('#viewer-placeholder');
    if (ph) {
      ph.style.display = '';
      ph.textContent = 'Undone. Click an object to continue.';
    }
    state.splatLoaded = false;
    $('#commit-btn')?.setAttribute('disabled', 'true');
    // Hide multi-view debug grid too
    $('#triposr-views')?.classList.add('hidden');
    // Reset granularity slider — needs a fresh click
    $('#gran-row')?.classList.add('hidden');
    state.granLevels = [];

    $('#viewer-stats').textContent = '';
    $('#status-bar').textContent =
      `Undone. ${d.remaining_undos} more undo${d.remaining_undos === 1 ? '' : 's'} available.`;
    refreshUndoButton(d.remaining_undos);
  } catch (e) {
    console.error('[undo] error', e);
    refreshUndoButton();
  }
}

// Sync the Undo button + hint with current server-side history depth.
// Pass `knownDepth` when you already have it (e.g. from /api/undo reply)
// to skip the round-trip; otherwise we fetch /api/history_depth.
async function refreshUndoButton(knownDepth) {
  const btn = $('#undo-btn');
  const hint = $('#undo-hint');
  if (!btn || !state.imageId) return;
  let depth = knownDepth;
  if (depth === undefined) {
    try {
      const r = await fetch(`/api/history_depth/${state.imageId}`);
      if (r.ok) depth = (await r.json()).depth;
    } catch (_) { depth = 0; }
  }
  depth = depth ?? 0;
  btn.disabled = depth === 0;
  if (hint) {
    hint.textContent = depth === 0
      ? 'No edits to undo yet.'
      : `${depth} edit${depth === 1 ? '' : 's'} can be undone.`;
  }
}

async function onCommit() {
  if (!state.splatLoaded || !viewer) return;
  $('#status-bar').textContent = 'Capturing rotated view + harmonizing…';
  const dataURL = viewer.captureFrame();
  const b64 = dataURL.split(',', 2)[1];
  const resp = await fetch('/api/harmonize', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({image_id: state.imageId, rendered_b64: b64,
                           paste_bbox: state.pasteBbox, use_diffusion: false}),
  });
  if (!resp.ok) { $('#status-bar').textContent = 'Harmonize failed'; return; }
  const d = await resp.json();
  $('#composite-img').src = `data:image/png;base64,${d.composite_b64}`;
  $('#composite-pane').classList.remove('hidden');
  $('#status-bar').textContent = 'Composite ready.';
}

function downloadComposite() {
  const a = document.createElement('a');
  a.href = $('#composite-img').src;
  a.download = 'click_to_rotate_composite.png';
  a.click();
}

/* ════════════════════════════════════════════════════════════════════════
 * VERCEL / LINEAR UPGRADE LAYER · v5  (interactions)
 * ──────────────────────────────────────────────────────────────────────
 * Self-contained IIFE — no globals, no edits to existing app.js code.
 *   1. Typewriter animation on [data-typewriter]
 *   2. Stat counter on [data-counter-to]  (eased ease-out cubic)
 *   3. Scroll-reveal IntersectionObserver for .reveal → .is-visible
 *   4. Mouse-follow 3D tilt + cursor halo for .style-card / .multi-cell
 * Honours prefers-reduced-motion (skips animations, just reveals).
 * ════════════════════════════════════════════════════════════════════════ */
(function v5UpgradeLayer() {
  const reduce = window.matchMedia &&
                 window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* ── 1. Typewriter ─────────────────────────────────────────────────── */
  function runTypewriter(el) {
    const full = el.dataset.typewriter || el.textContent;
    if (reduce) {
      el.textContent = full;
      el.classList.add('typewriter-done');
      return;
    }
    el.textContent = '';
    let i = 0;
    const total = full.length;
    const speed = Math.max(8, Math.min(28, 1400 / total)); // ms per char
    function tick() {
      el.textContent = full.slice(0, ++i);
      if (i < total) setTimeout(tick, speed);
      else el.classList.add('typewriter-done');
    }
    tick();
  }

  /* ── 2. Counter (ease-out cubic) ───────────────────────────────────── */
  function runCounter(el) {
    const target = parseFloat(el.dataset.counterTo || '0');
    if (reduce || !isFinite(target)) {
      el.textContent = String(target | 0);
      return;
    }
    const dur = 1400; // ms
    const start = performance.now();
    function frame(now) {
      const t = Math.min(1, (now - start) / dur);
      const eased = 1 - Math.pow(1 - t, 3); // ease-out cubic
      const v = Math.round(target * eased);
      el.textContent = String(v);
      if (t < 1) requestAnimationFrame(frame);
      else el.textContent = String(target | 0);
    }
    requestAnimationFrame(frame);
  }

  /* ── 3. Scroll-reveal observer ─────────────────────────────────────── */
  const revealObs = new IntersectionObserver((entries) => {
    for (const ent of entries) {
      if (!ent.isIntersecting) continue;
      const el = ent.target;
      el.classList.add('is-visible');
      // Trigger any one-shot animations attached to this element
      if (el.dataset.typewriter && !el.classList.contains('typewriter-done')) {
        // Wait for the reveal transition (~700ms) before typing, but only
        // if no inline --d delay; otherwise fire after that delay.
        const delay = parseFloat(getComputedStyle(el).transitionDelay) * 1000 || 0;
        setTimeout(() => runTypewriter(el), 200 + delay);
      }
      if (el.matches('[data-counter-to]')) runCounter(el);
      // Counters inside this element
      el.querySelectorAll('[data-counter-to]').forEach(runCounter);
      revealObs.unobserve(el);
    }
  }, { threshold: 0.15, rootMargin: '0px 0px -8% 0px' });

  function bootstrapReveal() {
    document.querySelectorAll('.reveal').forEach((el) => revealObs.observe(el));
  }
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', bootstrapReveal);
  } else {
    bootstrapReveal();
  }

  /* Re-scan when new .reveal nodes are inserted (e.g. style cards rendered
     dynamically into #style-gallery). Throttled MutationObserver. */
  let scanQueued = false;
  const mo = new MutationObserver(() => {
    if (scanQueued) return;
    scanQueued = true;
    requestAnimationFrame(() => {
      scanQueued = false;
      document.querySelectorAll('.reveal:not(.is-visible)').forEach((el) => {
        revealObs.observe(el);
      });
    });
  });
  mo.observe(document.body, { childList: true, subtree: true });

  /* ── 4. 3D tilt + cursor halo ──────────────────────────────────────── */
  const TILT_MAX = 7;        // degrees
  const TILT_SCALE = 1.015;
  const tiltSelector = '.style-card, .multi-cell, #confirm-grid > *';

  function onTiltMove(e) {
    const card = e.currentTarget;
    const rect = card.getBoundingClientRect();
    const x = (e.clientX - rect.left) / rect.width;   // 0..1
    const y = (e.clientY - rect.top) / rect.height;   // 0..1
    const rx = (0.5 - y) * TILT_MAX * 2;              // tilt up/down
    const ry = (x - 0.5) * TILT_MAX * 2;              // tilt left/right
    card.style.transform =
      `perspective(1000px) rotateX(${rx.toFixed(2)}deg) rotateY(${ry.toFixed(2)}deg) scale(${TILT_SCALE})`;
    card.style.setProperty('--mx', `${(x * 100).toFixed(1)}%`);
    card.style.setProperty('--my', `${(y * 100).toFixed(1)}%`);
  }
  function onTiltLeave(e) {
    const card = e.currentTarget;
    card.style.transform = '';
    card.style.removeProperty('--mx');
    card.style.removeProperty('--my');
  }

  function bindTilt(root) {
    if (reduce) return;
    (root || document).querySelectorAll(tiltSelector).forEach((card) => {
      if (card.dataset.v5Tilt) return;
      card.dataset.v5Tilt = '1';
      card.addEventListener('mousemove', onTiltMove);
      card.addEventListener('mouseleave', onTiltLeave);
    });
  }
  bindTilt(document);
  // Re-bind whenever new cards render (style gallery / multi-grid)
  const tiltMo = new MutationObserver(() => bindTilt(document));
  tiltMo.observe(document.body, { childList: true, subtree: true });
})();

/* ════════════════════════════════════════════════════════════════════════
 * BRUSH MASK REFINEMENT
 * ──────────────────────────────────────────────────────────────────────
 * Adds drag-paint capability on top of the existing click-to-segment SAM 2
 * flow.  Single click is preserved (goes to SAM); shift/cmd + DRAG (>4 px
 * movement) enters brush mode and paints into the mask:
 *   shift+drag  → add  (orange brush, fills orange into overlay-canvas)
 *   cmd+drag    → erase (clears those pixels from overlay)
 * On mouseup, the painted mask is rasterised back into a binary PNG and
 * stored in state.lastMaskB64 so downstream lift/erase/replace use the
 * brush-edited mask.  Re-classify fires automatically.
 *
 * Cursor visualisation: a circular dashed outline follows the mouse with
 * radius = brushSize/2 in image coords (mapped to display coords via the
 * current canvas scale).  Visible whenever shift OR cmd is held while the
 * mouse is over the canvas; hidden otherwise.
 * ════════════════════════════════════════════════════════════════════════ */

/**
 * Render the lift preview thumbnail — what TripoSR/InstantMesh will see
 * after isolate_object runs server-side.  Implemented entirely client-side
 * by reading the current overlay-canvas (mask) + src-canvas (RGB) and
 * compositing the masked, padded, square crop onto a 200×200 thumbnail.
 *
 * Approximates server-side behaviour:
 *   1. Compute mask bbox from overlay alpha
 *   2. Centre-square + 10% pad
 *   3. Crop + cut by mask + composite onto checkerboard background
 *   4. Resize to 200 × 200
 *
 * Triggered after every mask change (SAM segment, brush paint).  Server-side
 * matte-refine + AI SR are NOT applied here (those are slow); this is just a
 * "is the silhouette right?" check.
 */
function renderLiftPreview() {
  const src = $('#src-canvas');
  const overlay = $('#overlay-canvas');
  const wrap = $('#lift-preview');
  const target = $('#lift-preview-canvas');
  const meta = $('#lift-preview-meta');
  if (!src || !overlay || !wrap || !target || !state.imageWH) return;

  // Respect user dismissal: if they clicked ✕, keep it hidden until the
  // next fresh segmentation (cleared in onCanvasClick / new image upload).
  if (state._liftPreviewDismissed) return;
  const W = state.imageWH[0], H = state.imageWH[1];

  // Read overlay alpha to find mask bbox
  const oCtx = overlay.getContext('2d');
  let imgData;
  try { imgData = oCtx.getImageData(0, 0, W, H); }
  catch (_) { return; }
  let xMin = W, yMin = H, xMax = -1, yMax = -1, painted = 0;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = (y * W + x) * 4 + 3;
      if (imgData.data[i] > 24) {
        if (x < xMin) xMin = x;
        if (y < yMin) yMin = y;
        if (x > xMax) xMax = x;
        if (y > yMax) yMax = y;
        painted++;
      }
    }
  }
  if (xMax < 0 || painted < 50) {
    wrap.classList.add('hidden');
    return;
  }
  const bw = xMax - xMin + 1;
  const bh = yMax - yMin + 1;
  const side = Math.max(bw, bh);
  const pad = Math.round(side * 0.10);
  const cx = (xMin + xMax) >> 1;
  const cy = (yMin + yMax) >> 1;
  const half = (side >> 1) + pad;
  const sx0 = Math.max(0, cx - half);
  const sy0 = Math.max(0, cy - half);
  const sx1 = Math.min(W, cx + half);
  const sy1 = Math.min(H, cy + half);
  const cropW = sx1 - sx0;
  const cropH = sy1 - sy0;
  if (cropW < 8 || cropH < 8) return;

  // Composite: copy src crop, multiply alpha by mask alpha, into target
  const tmp = document.createElement('canvas');
  tmp.width = cropW; tmp.height = cropH;
  const tctx = tmp.getContext('2d');
  // 1. Draw the source RGB crop
  tctx.drawImage(src, sx0, sy0, cropW, cropH, 0, 0, cropW, cropH);
  // 2. Use destination-in to keep only pixels where overlay alpha > 0
  tctx.globalCompositeOperation = 'destination-in';
  tctx.drawImage(overlay, sx0, sy0, cropW, cropH, 0, 0, cropW, cropH);
  tctx.globalCompositeOperation = 'source-over';

  // 3. Render to 200×200 target preserving aspect ratio
  const outSize = target.width;
  const ctx = target.getContext('2d');
  ctx.clearRect(0, 0, outSize, outSize);
  // Centre fit-square: crop is non-square if mask is at edge of image
  const scale = outSize / Math.max(cropW, cropH);
  const dispW = cropW * scale;
  const dispH = cropH * scale;
  const dx = (outSize - dispW) / 2;
  const dy = (outSize - dispH) / 2;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(tmp, dx, dy, dispW, dispH);

  // Update meta (mask coverage + crop size)
  if (meta) {
    const cov = (painted / (W * H) * 100).toFixed(1);
    meta.textContent = `${painted.toLocaleString()} px · ${cov}% · ${cropW}×${cropH} crop`;
  }
  wrap.classList.remove('hidden');
}

function syncBrushCursorSize() {
  const c = $('#brush-cursor');
  const overlay = $('#overlay-canvas');
  if (!c || !overlay || !state.imageWH) return;
  // Brush size in image coords → translate to display px via canvas scale
  const r = overlay.getBoundingClientRect();
  const scale = r.width / state.imageWH[0];
  const dispDiameter = Math.max(8, state.brushSize * scale);
  c.style.width = `${dispDiameter}px`;
  c.style.height = `${dispDiameter}px`;
}

function bindBrushCanvas() {
  const overlay = $('#overlay-canvas');
  const stage = $('#src-stage');
  const cursor = $('#brush-cursor');
  if (!overlay || !stage || !cursor) return;

  const MOVE_THRESHOLD_PX = 4;   // below this, treat as click
  const local = {
    down: false,        // mouse currently pressed on canvas
    started: false,     // moved past threshold → painting
    mode: null,         // 'add' | 'remove'
    startX: 0, startY: 0,   // image-coord click origin
    lastX: 0, lastY: 0,     // last paint position
  };

  // Convert client-space mouse to image-space (x,y in [0..imageW),[0..imageH))
  function clientToImage(ev) {
    const r = overlay.getBoundingClientRect();
    const x = (ev.clientX - r.left) / r.width  * state.imageWH[0];
    const y = (ev.clientY - r.top)  / r.height * state.imageWH[1];
    return { x, y, rect: r };
  }

  function showCursor(ev, mode) {
    const r = overlay.getBoundingClientRect();
    cursor.style.left = `${ev.clientX - stage.getBoundingClientRect().left}px`;
    cursor.style.top  = `${ev.clientY - stage.getBoundingClientRect().top}px`;
    cursor.dataset.mode = mode;
    cursor.classList.remove('hidden');
    syncBrushCursorSize();
  }
  function hideCursor() {
    cursor.classList.add('hidden');
  }

  // Paint a stroke between (x0,y0) and (x1,y1) onto the overlay canvas.
  // For 'add', uses the same orange colour as the SAM mask renderer
  // so repaints look continuous.  For 'remove', clears those pixels.
  function paintStroke(x0, y0, x1, y1, mode) {
    const ctx = overlay.getContext('2d');
    const r = state.brushSize / 2;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.lineWidth = state.brushSize;
    if (mode === 'add') {
      ctx.globalCompositeOperation = 'source-over';
      ctx.strokeStyle = 'rgba(255, 106, 61, 0.50)';
    } else {
      // 'remove' — clear pixels via destination-out
      ctx.globalCompositeOperation = 'destination-out';
      ctx.strokeStyle = 'rgba(0, 0, 0, 1.0)';
    }
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo(x1, y1);
    ctx.stroke();
    ctx.globalCompositeOperation = 'source-over';
  }

  // After paint commit: convert overlay canvas → binary mask PNG → b64
  // and store in state.lastMaskB64 so /api/lift, /api/erase, /api/replace
  // pick up the brush-edited mask.
  function commitMaskFromOverlay() {
    // Rasterise: any non-zero alpha → mask=255; zero → mask=0
    const W = state.imageWH[0], H = state.imageWH[1];
    const ctx = overlay.getContext('2d');
    const data = ctx.getImageData(0, 0, W, H).data;
    // Build a 1-channel grayscale buffer
    const tmp = document.createElement('canvas');
    tmp.width = W; tmp.height = H;
    const tctx = tmp.getContext('2d');
    const out = tctx.createImageData(W, H);
    let painted = 0;
    for (let i = 0; i < data.length; i += 4) {
      if (data[i + 3] > 24) {  // any visible alpha = mask
        out.data[i] = 255; out.data[i+1] = 255; out.data[i+2] = 255;
        out.data[i+3] = 255;
        painted++;
      } else {
        out.data[i] = 0; out.data[i+1] = 0; out.data[i+2] = 0;
        out.data[i+3] = 255;  // black opaque (for the binary png the server expects)
      }
    }
    tctx.putImageData(out, 0, 0);
    const dataUrl = tmp.toDataURL('image/png');
    state.lastMaskB64 = dataUrl.split(',', 2)[1];
    // Coverage stat for UI
    const cov = painted / (W * H);
    const lvl = { mask_b64: state.lastMaskB64,
                   bbox: null, n_pixels: painted, coverage: cov, g: 0 };
    state.granLevels = [lvl];
    state.granIdx = 0;
    updateGranReadout();
    // Status banner update + classify if available
    $('#status-bar').textContent =
      `Brush-edited mask: ${painted.toLocaleString()} px · ${(cov * 100).toFixed(1)}%. ` +
      `Hit "Use this mask →" to proceed.`;
    if (typeof classifyAndRoute === 'function') {
      classifyAndRoute().catch(() => {});
    }
    // Brush-edited mask preview updates immediately
    try { renderLiftPreview(); } catch (_) {}
  }

  // ── Pointer / mouse handlers ────────────────────────────────────────
  overlay.addEventListener('mousedown', (ev) => {
    if (!state.imageId || state._busy) return;
    // Shift+drag = brush add, Alt+drag = brush erase. (Cmd/Ctrl removed —
    // those are OS-reserved and conflict with browser shortcuts.)
    if (!(ev.shiftKey || ev.altKey)) return;  // plain click → handled elsewhere
    ev.preventDefault();
    local.down = true;
    local.started = false;
    local.mode = ev.shiftKey ? 'add' : 'remove';
    const { x, y } = clientToImage(ev);
    local.startX = x; local.startY = y;
    local.lastX = x;  local.lastY = y;
    showCursor(ev, local.mode);
  });

  overlay.addEventListener('mousemove', (ev) => {
    // Cursor visualisation: shows whenever shift/alt is held over canvas
    if (ev.shiftKey || ev.altKey) {
      const mode = ev.shiftKey ? 'add' : 'remove';
      showCursor(ev, mode);
    } else {
      hideCursor();
    }

    if (!local.down) return;
    const { x, y } = clientToImage(ev);
    if (!local.started) {
      const dx = x - local.startX;
      const dy = y - local.startY;
      if (dx*dx + dy*dy < MOVE_THRESHOLD_PX * MOVE_THRESHOLD_PX) return;
      local.started = true;   // crossed threshold → enter brush mode
    }
    paintStroke(local.lastX, local.lastY, x, y, local.mode);
    local.lastX = x; local.lastY = y;
  });

  function endPaint(ev) {
    if (!local.down) { hideCursor(); return; }
    local.down = false;
    if (local.started) {
      // Was a drag → commit brush-edited mask, suppress the click handler
      ev.preventDefault();
      ev.stopPropagation();
      commitMaskFromOverlay();
      // Mark canvas to swallow the upcoming click event
      overlay.dataset._suppressNextClick = '1';
    }
    local.started = false;
  }
  overlay.addEventListener('mouseup', endPaint);
  overlay.addEventListener('mouseleave', () => hideCursor());

  // Suppress the click event that fires after a drag
  overlay.addEventListener('click', (ev) => {
    if (overlay.dataset._suppressNextClick === '1') {
      delete overlay.dataset._suppressNextClick;
      ev.stopPropagation();
      ev.preventDefault();
    }
  }, true);  // capture so we beat the existing onCanvasClick handler
}

/* ════════════════════════════════════════════════════════════════════════
 * UNIFIED POPOVER · v2 (stack-pill papers + hero-stat info)
 * ──────────────────────────────────────────────────────────────────────
 * Two trigger types share one popover system:
 *
 *  A. .stack-pill[data-papers] (CAPTION/DEPTH/STYLIZE/...)
 *     → list models with Paper + GitHub links
 *
 *  B. .hero-stat[data-stat-key] (53 STYLES / 6 CATEGORIES / 9 MODELS / 6 STEPS)
 *     → list breakdown of what the headline number represents
 *
 * v2 polish over v1:
 *   - Toggle: click same trigger again → close (was: re-open).
 *   - Active state: open trigger gets `.is-popover-open` class.
 *   - Arrow pointer: CSS triangle from popover → trigger.
 *   - 200ms scale+fade in/out, transform-origin near the trigger anchor.
 *   - Keyboard nav: Tab focuses links, Esc closes, Enter activates focused link.
 *   - Click outside / resize / scroll-past closes.  Bottom-edge flip-up.
 * ════════════════════════════════════════════════════════════════════════ */
(function v6UnifiedPopover() {
  let activePop = null;
  let activeTrigger = null;

  const ICON_PAPER = '<svg width="14" height="14" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M3 1.5A1.5 1.5 0 0 1 4.5 0h6.586a1.5 1.5 0 0 1 1.06.44l2.415 2.414a1.5 1.5 0 0 1 .439 1.06V14.5A1.5 1.5 0 0 1 13.5 16h-9A1.5 1.5 0 0 1 3 14.5v-13zM4.5 1a.5.5 0 0 0-.5.5v13a.5.5 0 0 0 .5.5h9a.5.5 0 0 0 .5-.5V5h-3A1.5 1.5 0 0 1 9.5 3.5V1h-5zm6 .293V3.5a.5.5 0 0 0 .5.5h2.207L10.5 1.293zM5 8.5a.5.5 0 0 1 .5-.5h7a.5.5 0 0 1 0 1h-7a.5.5 0 0 1-.5-.5zm0 2.5a.5.5 0 0 1 .5-.5h7a.5.5 0 0 1 0 1h-7a.5.5 0 0 1-.5-.5z"/></svg>';

  const ICON_GITHUB = '<svg width="14" height="14" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8z"/></svg>';

  // ── Hero stat content definitions ────────────────────────────────────
  const STAT_CONTENT = {
    styles: {
      title: '53 photoreal styles · 6 categories',
      rows: [
        { label: 'Interior Design',  detail: '11 styles — Wabi-Sabi, Japandi, Industrial Loft, Scandi, Mid-Century, etc.' },
        { label: 'Cinematic',         detail: '12 styles — Wes Anderson, Wong Kar-wai, Vaporwave, Drive (Refn)…' },
        { label: 'ArchViz',           detail: '8 styles — Corona, V-Ray, Lumion, Twinmotion presets' },
        { label: 'Photography',       detail: '7 styles — Magazine Editorial, Real Estate, Architectural Digest' },
        { label: 'Mood',              detail: '6 styles — Candlelit, Moonlit, Blue Hour, Rainy Day…' },
        { label: 'Illustration',      detail: '9 styles — Watercolor, Ink Wash, Manga, Risograph, Pencil Sketch' },
      ],
    },
    categories: {
      title: 'Six themed clusters',
      rows: [
        { label: 'Interior Design',  detail: 'Real, deployable design language for actual rooms' },
        { label: 'Cinematic',        detail: 'Famous director / genre / film visual signatures' },
        { label: 'ArchViz',          detail: 'Renderer-look fakes (Corona / V-Ray / Lumion)' },
        { label: 'Photography',      detail: 'Specific publication / camera-system aesthetics' },
        { label: 'Mood',             detail: 'Lighting + colour-grade only, geometry preserved' },
        { label: 'Illustration',     detail: 'Painterly / drawn-medium presets (non-photoreal)' },
      ],
    },
    models: {
      title: 'Nine SOTA models, hand-glued',
      rows: [
        { label: 'BLIP-Large + Claude Sonnet 4.5',  detail: 'Image captioning · sets scene-anchor prompt' },
        { label: 'Depth Anything V2 (Large)',       detail: 'Monocular depth → ControlNet conditioning' },
        { label: 'Realistic Vision V5.1 + ControlNet', detail: 'SD-1.5 fine-tune + Depth × Canny img2img' },
        { label: 'SAM 2 (Hiera-Large)',             detail: 'Click-driven instance segmentation' },
        { label: 'CLIP ViT-B/32',                   detail: 'Zero-shot object classification (routing)' },
        { label: 'TripoSR · InstantMesh',           detail: 'Single-view → 3D triplane / multi-view diffusion' },
        { label: 'Marching Cubes (scikit-image)',   detail: 'Iso-surface mesh extraction (Lorensen 1987)' },
        { label: 'rembg / U²-Net',                  detail: 'Background removal for clean lift input' },
        { label: 'LaMa (Big-LaMa)',                 detail: 'Inpainting for erase + replace pipelines' },
      ],
    },
    steps: {
      title: 'Six wizard stations',
      rows: [
        { label: '① Upload',    detail: 'Indoor scene photo → BLIP captioning auto-fires' },
        { label: '② Depth',     detail: 'Depth Anything V2 → 16-bit VFX export available' },
        { label: '③ Style',     detail: 'Pick up to 3 of 53 styles (multi-render compare)' },
        { label: '④ Generate',  detail: 'SD-1.5 + ControlNet 768→1536 two-stage upscale' },
        { label: '⑤ Confirm',   detail: 'Choose one rendered version as working scene' },
        { label: '⑥ Interact',  detail: 'Click any object → 3D rotate · erase · replace' },
      ],
    },
  };

  // ── Build content for either trigger type ───────────────────────────
  function buildPaperRows(data) {
    return data.map((m) => {
      const links = [];
      if (m.paper)  links.push(`<a class="popover-link" href="${m.paper}"  target="_blank" rel="noopener noreferrer" tabindex="0">${ICON_PAPER}<span>Paper</span></a>`);
      if (m.github) links.push(`<a class="popover-link" href="${m.github}" target="_blank" rel="noopener noreferrer" tabindex="0">${ICON_GITHUB}<span>GitHub</span></a>`);
      if (!links.length) links.push('<span class="popover-link disabled">No public source</span>');
      return `<div class="popover-row" role="none"><div class="popover-row-name">${m.name}</div><div class="popover-row-links">${links.join('')}</div></div>`;
    }).join('');
  }
  function buildStatRows(content) {
    const header = content.title ? `<div class="popover-header">${content.title}</div>` : '';
    const rows = content.rows.map((r) =>
      `<div class="popover-stat-row"><div class="popover-stat-name">${r.label}</div><div class="popover-stat-detail">${r.detail}</div></div>`
    ).join('');
    return header + rows;
  }

  function buildPopover(trigger) {
    const pop = document.createElement('div');
    pop.className = 'stack-pill-popover';
    pop.setAttribute('role', 'menu');

    if (trigger.matches('.stack-pill') && trigger.dataset.papers) {
      let data;
      try { data = JSON.parse(trigger.dataset.papers); } catch (_) { return null; }
      if (!Array.isArray(data) || !data.length) return null;
      pop.innerHTML = buildPaperRows(data);
    } else if (trigger.matches('.hero-stat') && trigger.dataset.statKey) {
      const content = STAT_CONTENT[trigger.dataset.statKey];
      if (!content) return null;
      pop.classList.add('stat-popover');
      pop.innerHTML = buildStatRows(content);
    } else {
      return null;
    }

    // Arrow pointer (CSS triangle)
    const arrow = document.createElement('div');
    arrow.className = 'popover-arrow';
    pop.appendChild(arrow);
    return pop;
  }

  function position(pop, trigger) {
    const rect = trigger.getBoundingClientRect();
    const popH = pop.offsetHeight;
    const popW = pop.offsetWidth;
    const gap = 10;
    // Vertical placement
    let top = rect.bottom + window.scrollY + gap;
    let placement = 'below';
    if (rect.bottom + popH + gap > window.innerHeight && rect.top - popH - gap > 0) {
      top = rect.top + window.scrollY - popH - gap;
      placement = 'above';
    }
    // Horizontal placement — align centre of popover to centre of trigger,
    // clamp to viewport with 8 px margin
    const triggerCx = rect.left + rect.width / 2;
    let left = window.scrollX + triggerCx - popW / 2;
    const minLeft = window.scrollX + 8;
    const maxLeft = window.scrollX + window.innerWidth - popW - 8;
    if (left < minLeft) left = minLeft;
    if (left > maxLeft) left = maxLeft;
    pop.style.top  = `${top}px`;
    pop.style.left = `${left}px`;
    pop.style.minWidth = `${Math.max(rect.width, 280)}px`;
    pop.dataset.placement = placement;
    // Position the arrow horizontally to point at the trigger centre
    const arrow = pop.querySelector('.popover-arrow');
    if (arrow) {
      const arrowLeft = (window.scrollX + triggerCx) - left;
      arrow.style.left = `${arrowLeft}px`;
    }
  }

  function closePopover() {
    if (!activePop) return;
    activePop.classList.remove('is-open');
    if (activeTrigger) activeTrigger.classList.remove('is-popover-open');
    const p = activePop;
    activePop = null;
    activeTrigger = null;
    setTimeout(() => p && p.remove(), 200);
  }

  function openPopover(trigger) {
    // Toggle: clicking the active trigger closes it
    if (activeTrigger === trigger) {
      closePopover();
      return;
    }
    closePopover();
    const pop = buildPopover(trigger);
    if (!pop) return;
    document.body.appendChild(pop);
    position(pop, trigger);
    activePop = pop;
    activeTrigger = trigger;
    trigger.classList.add('is-popover-open');
    requestAnimationFrame(() => pop.classList.add('is-open'));
  }

  // Click on a trigger → toggle.  Click inside popover → let links handle it.
  document.addEventListener('click', (e) => {
    const trigger = e.target.closest('.stack-pill[data-papers], .hero-stat[data-stat-key]');
    if (trigger) {
      e.preventDefault();
      e.stopPropagation();
      openPopover(trigger);
      return;
    }
    // Click anywhere outside the active popover closes it
    if (activePop && !activePop.contains(e.target)) closePopover();
  });

  // Escape closes
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') closePopover();
  });

  window.addEventListener('resize', closePopover);
  let lastScroll = window.scrollY;
  window.addEventListener('scroll', () => {
    if (Math.abs(window.scrollY - lastScroll) > 80) {
      closePopover();
      lastScroll = window.scrollY;
    }
  }, { passive: true });
})();

