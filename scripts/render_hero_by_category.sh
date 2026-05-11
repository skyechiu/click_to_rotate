#!/usr/bin/env bash
# 4 hero photos -> 4 mosaics, each one grouped by category.
# server.py has to be running (no LIGHTWEIGHT). about 2h end to end.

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
  OUT="static/paper-figures/figure_all_styles_by_cat_${STEM}.png"
  echo
  echo ">>> $STEM -> $OUT"
  python scripts/render_all_styles_by_category.py \
      --input  "$INPUT" \
      --output "$OUT" \
      --cols 6 --cell 320 --base-size 512
done

echo
echo "done. 4 categorised mosaics in static/paper-figures/."
