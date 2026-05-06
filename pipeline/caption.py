"""
pipeline/caption.py
===================
Stage ✦  — image → scene caption (vision-language).

Used to anchor the diffusion prompt so the model knows *what* it's
restyling, not just the geometric layout from ControlNet-Depth.

    "Cyberpunk neon"           → may render a cyberpunk *corridor*
    "kitchen counter with sink and cabinets, Cyberpunk neon"
                               → renders a cyberpunk *kitchen*

Why BLIP-large
--------------
* Single-task, well-tested through HF `transformers` pipeline
* ~990 MB on disk, runs in fp32 on Mac MPS in ~1.5 s per image
* Outputs a clean ~10-token caption directly usable as prompt prefix

Graceful degradation
--------------------
If transformers / blip aren't installed, or the model fails to load,
``caption_image`` returns an empty string.  Callers should treat the
absence of a caption as a no-op (prompt stays as-is, no exception).

This module is a *quality lever* — turning it off should not break
anything, just make the diffusion prompt blind to scene content.
"""

from __future__ import annotations

import logging

import numpy as np

from .common import CACHE_DIR, auto_device

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Lazy loader  (manual cache that ONLY caches success)
# --------------------------------------------------------------------------- #

# We deliberately do NOT use @lru_cache here.  If the first load attempt
# fails (model still downloading, network blip, transient HF Hub 503,
# etc.), lru_cache would pin `None` forever and the captioner would stay
# silently disabled even after the network came back.  Instead, only
# cache successful loads.
#
# We also deliberately AVOID transformers' high-level `pipeline()` wrapper
# here — its task names changed in newer versions ("image-to-text" was
# renamed/removed in favour of "image-text-to-text").  Using BlipProcessor
# + BlipForConditionalGeneration directly gives the same result with no
# task-name compatibility risk across transformers versions.
_CACHED = {"processor": None, "model": None, "device": None, "model_id": None}


def _get_caption_model():
    """Lazy-load BLIP captioning model directly (processor + model).

    Returns (processor, model, device) tuple, or (None, None, None) on failure.
    Only caches successful loads — retries on next call after a failure.
    """
    if _CACHED["model"] is not None:
        return _CACHED["processor"], _CACHED["model"], _CACHED["device"]

    try:
        import torch
        from transformers import BlipProcessor, BlipForConditionalGeneration
    except ImportError as e:
        logger.warning("transformers / torch missing (%s) — captioning disabled. "
                        "Run: pip install transformers torch", e)
        return None, None, None

    # Priority: large first (richer captions = better prompt anchoring
    # for stylize, lets users push strength up to 0.85 without scene drift).
    # Falls back to base if large fails / can't download.
    candidates = [
        "Salesforce/blip-image-captioning-large",  # ~990 MB, ~15-20 token captions
        "Salesforce/blip-image-captioning-base",   # ~440 MB, ~7-10 token captions
    ]
    device = auto_device()
    cache_dir = str(CACHE_DIR / "hf")
    for repo in candidates:
        try:
            logger.info("Loading BLIP %s on %s … "
                        "(first run downloads weights, please wait)", repo, device)
            processor = BlipProcessor.from_pretrained(repo, cache_dir=cache_dir)
            model = BlipForConditionalGeneration.from_pretrained(
                repo, cache_dir=cache_dir, low_cpu_mem_usage=False,
            ).to(device).eval()
            _CACHED.update(processor=processor, model=model,
                            device=device, model_id=repo)
            logger.info("BLIP captioner loaded: %s on %s ✓", repo, device)
            return processor, model, device
        except Exception as e:    # noqa: BLE001
            logger.warning("BLIP %s load failed (%s) — trying next.", repo, e)
            continue
    logger.error("All BLIP captioner sizes failed.  Will retry on next request. "
                  "If this persists: check internet, verify huggingface.co is "
                  "reachable, and check that ~/.cache/huggingface has space.")
    return None, None, None


# Back-compat shim — health endpoint in server.py still calls the old name.
def _get_caption_pipe():
    """Compatibility wrapper — returns a truthy object iff the captioner loaded."""
    processor, model, _ = _get_caption_model()
    if processor is None or model is None:
        return None
    # Return a tiny shim object that exposes `.model.name_or_path` so the
    # /api/health endpoint can read it without changes.
    class _Shim:
        def __init__(self, m): self.model = m
    return _Shim(model)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def caption_image(rgb: np.ndarray, max_new_tokens: int = 30) -> str:
    """Return a scene caption for an RGB image, or '' if unavailable.

    Parameters
    ----------
    rgb : (H, W, 3) uint8
    max_new_tokens : int
        Cap caption length.  20-30 is a good range — long enough for
        "a kitchen counter with sink, cabinets, and paper towels" but
        short enough to not bloat the SD prompt.

    Returns
    -------
    str — typically lowercase, no trailing period.
    Examples (real BLIP-large output on indoor scenes):
        "a small kitchen with wooden cabinets and a sink"
        "a living room with a red couch and a coffee table"
        "a bathroom with a toilet and a shower curtain"
    """
    processor, model, device = _get_caption_model()
    if processor is None or model is None:
        return ""

    from PIL import Image as PILImage
    try:
        import torch
        inputs = processor(images=PILImage.fromarray(rgb),
                            return_tensors="pt").to(device)
        with torch.no_grad():
            out_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
        text = processor.decode(out_ids[0], skip_special_tokens=True)
        text = text.strip().rstrip(".").lower()
        # BLIP often prepends "a photo of"; strip that — noise in SD prompts.
        for prefix in ("a photo of ", "a picture of ", "an image of ",
                        "a photograph of "):
            if text.startswith(prefix):
                text = text[len(prefix):]
                break
        logger.info("Caption: %r", text)
        return text
    except Exception as e:    # noqa: BLE001
        logger.warning("Caption generation failed (%s) — returning empty.", e)
        return ""


# --------------------------------------------------------------------------- #
# Smoke test
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import sys
    from PIL import Image as PILImage
    if len(sys.argv) < 2:
        print("usage: python -m pipeline.caption <image_path>")
        sys.exit(1)
    img = np.array(PILImage.open(sys.argv[1]).convert("RGB"))
    print(caption_image(img))
