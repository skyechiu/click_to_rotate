#!/bin/bash
# grab_paper_figures.sh — interactive screenshot capture for paper figures
# Run from project root: bash scripts/grab_paper_figures.sh

# NOTE: no `set -e` — screencapture returns non-zero when user presses Esc
# to skip a screenshot, which would otherwise abort the whole script.
cd "$(dirname "$0")/.."
mkdir -p static/paper-figures

clear
echo
echo "╔══════════════════════════════════════════════════════════════════╗"
echo "║  PAPER FIGURE CAPTURE — 6 SCREENSHOTS                            ║"
echo "║                                                                  ║"
echo "║  每张图我会先告诉你：                                                  "
echo "║   1) 切到哪个屏幕 / 进哪一步                                          "
echo "║   2) 准备好之后按 Enter                                              "
echo "║   3) 鼠标变十字，拖矩形选区截图（跟 Cmd+Shift+4 一样）                    "
echo "║                                                                  ║"
echo "║  想跳过某张：选区时按 Esc                                              "
echo "╚══════════════════════════════════════════════════════════════════╝"
echo
read -p "准备好开始？按 Enter 继续… "

shoot() {
  local name="$1"
  local title="$2"
  shift 2
  echo
  echo "▶ $title"
  echo
  for line in "$@"; do
    echo "    $line"
  done
  echo
  read -p "  准备好按 Enter 触发截图… "
  screencapture -i "static/paper-figures/${name}.png" 2>/dev/null || true
  if [ -f "static/paper-figures/${name}.png" ]; then
    echo "  ✓ 已存为 ${name}.png"
  else
    echo "  ✗ 跳过（按 Esc 取消或选区失败）"
  fi
}

shoot "figure_multistyle_gallery" \
  "FIGURE 1 / 6 — Multi-style 对比卡片（Step 4）" \
  "切到浏览器 → 走完 Step 1-3 → Step 4 看到 3 张并排的 stylize 卡片" \
  "（Watercolor / Ghibli / Van Gogh，每张写着 'done 18/18 · X s'）" \
  "" \
  "截整行 3 张卡片。"

shoot "figure_hero_examples" \
  "FIGURE 2 / 6 — Hero examples 缩略图行（首页）" \
  "滚到首页顶部 → 4 张正方形 example tiles 整齐排一行" \
  "" \
  "截这 4 张缩略图整行。"

shoot "figure_auto_gallery" \
  "FIGURE 3 / 6 — Auto-detect gallery（Step 6 顶部）" \
  "进 Step 6 → source pane 顶部 '🤖 Auto-detected objects (12)'" \
  "下面是 4×3 物体缩略图 grid（透明背景 + label + 百分比）" \
  "" \
  "截整个 12 格 grid（含标题行）。"

shoot "figure_lampshade_mask_input" \
  "FIGURE 4 / 6 — 小 mask + PIP preview（Step 6 source pane）" \
  "Step 6 → 点一个小物体（台灯灯罩 / 抱枕角落）" \
  "→ source pane 显示橙色 mask + 右上角 PIP 浮窗" \
  "→ 下面 confirm 区域显示 'X% of image' 警告" \
  "" \
  "截 source 面板含 mask + PIP + 覆盖率提示这一整块。"

shoot "figure_triposr_8view_lampshade_failure" \
  "FIGURE 5 / 6 — TripoSR 8 视图失败（viewer 下方）" \
  "跑完 lift（任何 lift 都行）→ viewer 滑到下面" \
  "→ 看到 'TripoSR multi-view debug renders' 标题" \
  "→ 下面 4×2 = 8 张灰黑色方块图" \
  "" \
  "截 8 张方块的 grid（含上面的说明文字）。"

shoot "figure_oom_banner" \
  "FIGURE 6 / 6 — OOM fallback 琥珀 banner（viewer 顶部）" \
  "选 Best Quality 跑一次 lift → 远端 OOM 触发 fallback" \
  "→ viewer 上方出现琥珀色 banner" \
  "  '⚠️ Best Quality fell back to triposr...'" \
  "→ 下面状态行 'XX,XXX points via triposr in XX.Xs'" \
  "" \
  "截 banner + 状态行这两块。"

echo
echo "╔══════════════════════════════════════════════════════════════════╗"
echo "║  截图阶段结束。重新生成 docx…                                          "
echo "╚══════════════════════════════════════════════════════════════════╝"
echo

pandoc critical_reflective_paper_draft.md \
  -o critical_reflective_paper_draft.docx \
  --standalone --toc --toc-depth=3

echo
echo "═══ 结果 ═══"
ls -la static/paper-figures/
echo
echo "✓ docx 更新完成: ~/Desktop/click_to_rotate/critical_reflective_paper_draft.docx"
