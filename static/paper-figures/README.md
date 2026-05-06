# Paper Figures

Save your screenshots to this directory with the EXACT filenames below
so the markdown references in `critical_reflective_paper_draft.md` resolve.

## Required figures

| Path | Source | Used in |
|------|--------|---------|
| `lampshade_mask_input.png` | The "lampshade with orange mask drawn on it" screenshot you took | §5.35 (Pre-Lift AI SR for Tiny Crops) |
| `triposr_8view_lampshade_failure.png` | The "8 dark cube debug views" screenshot | §5.35 (Pre-Lift AI SR for Tiny Crops) |

## How to add more figures later

1. Save the PNG/JPG into this folder.
2. Reference it in the paper markdown as:
   ```markdown
   ![Caption text](static/paper-figures/your_filename.png)
   ```
3. Re-run the pandoc command to regenerate the `.docx`:
   ```bash
   pandoc critical_reflective_paper_draft.md -o critical_reflective_paper_draft.docx
   ```
