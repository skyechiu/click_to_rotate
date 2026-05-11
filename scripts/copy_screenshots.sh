#!/bin/bash
# copy_screenshots.sh — copy 6 most recent Desktop screenshots into
# static/paper-figures/ with the canonical figure names, then re-render docx.

cd "$(dirname "$0")/.."
mkdir -p static/paper-figures

# 6 most recent ~/Desktop/截屏*.png in chronological order (oldest first)
mapfile -t SHOTS < <(ls -tr ~/Desktop/截屏*.png 2>/dev/null | tail -6)

NAMES=(
  "figure_multistyle_gallery"
  "figure_hero_examples"
  "figure_auto_gallery"
  "figure_lampshade_mask_input"
  "figure_triposr_8view_lampshade_failure"
  "figure_oom_banner"
)

if [ "${#SHOTS[@]}" -eq 0 ]; then
  echo "✗ No 截屏*.png found on Desktop in the last hour."
  echo "   Either screenshots were saved elsewhere, or the filename pattern differs."
  exit 1
fi

echo "Found ${#SHOTS[@]} Desktop screenshots — copying in chronological order:"
echo

for i in 0 1 2 3 4 5; do
  if [ -n "${SHOTS[$i]:-}" ] && [ -n "${NAMES[$i]:-}" ]; then
    cp "${SHOTS[$i]}" "static/paper-figures/${NAMES[$i]}.png"
    echo "  ✓ $(basename "${SHOTS[$i]}")  →  ${NAMES[$i]}.png"
  fi
done

echo
echo "─── Regenerating docx ───"
pandoc critical_reflective_paper_draft.md \
  -o critical_reflective_paper_draft.docx \
  --standalone --toc --toc-depth=3 2>&1 | grep -v "Could not fetch resource" || true

echo
echo "─── paper-figures/ ───"
ls -la static/paper-figures/*.png 2>/dev/null

echo
echo "✓ docx updated: ~/Desktop/click_to_rotate/critical_reflective_paper_draft.docx"
echo
echo "⚠️  Open the docx and verify Figure 1-6 captions match the images."
echo "   If a figure is wrong, drag the correct one from Desktop into"
echo "   ~/Desktop/click_to_rotate/static/paper-figures/ and overwrite + re-run pandoc."
