#!/usr/bin/env bash
# run all 4 hero photos through every style.
# 4 hero images * ~59 styles * ~30s = roughly 2h on my M4 16GB.
# restart server.py before running so the VAE tiling fix in stylize.py
# is loaded. produces 4 mosaic pngs in static/paper-figures/.

set -e
cd "$(dirname "$0")/.."

HEROS=(
  "static/hero/kitchen_forest_green.webp"
  "static/hero/living_room_beige.webp"
  "static/hero/living_room_celadon_sofa.jpg"
  "static/hero/bedroom_canopy_maximalist.webp"
)

for INPUT in "${HEROS[@]}"; do
  STEM=$(basename "$INPUT" | sed 's/\.[^.]*$//')
  OUT="static/paper-figures/figure_all_styles_${STEM}.png"
  echo
  echo ">>> $STEM -> $OUT"
  python scripts/render_all_styles.py \
      --input  "$INPUT" \
      --output "$OUT" \
      --cols   8 \
      --cell   320 \
      --base-size 768
done

echo
echo "done. 4 mosaics in static/paper-figures/."
