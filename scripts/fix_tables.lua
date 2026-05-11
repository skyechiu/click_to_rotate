-- Convert pandoc Tables to RawBlock LaTeX tabular with auto-sized columns.
-- Single-column compatible (no table*).

local function escape_tex(s)
  s = s:gsub("\\", "\\textbackslash{}")
  s = s:gsub("&", "\\&"); s = s:gsub("%%", "\\%%"); s = s:gsub("%$", "\\$")
  s = s:gsub("#", "\\#"); s = s:gsub("_", "\\_"); s = s:gsub("{", "\\{")
  s = s:gsub("}", "\\}"); s = s:gsub("~", "\\textasciitilde{}")
  s = s:gsub("%^", "\\textasciicircum{}")
  return s
end

local function inlines_to_tex(inlines)
  local out = {}
  for _, el in ipairs(inlines) do
    if el.t == "Str" then table.insert(out, escape_tex(el.text))
    elseif el.t == "Space" or el.t == "SoftBreak" or el.t == "LineBreak" then table.insert(out, " ")
    elseif el.t == "Strong" then table.insert(out, "\\textbf{" .. inlines_to_tex(el.content) .. "}")
    elseif el.t == "Emph" then table.insert(out, "\\emph{" .. inlines_to_tex(el.content) .. "}")
    elseif el.t == "Code" then table.insert(out, "\\texttt{\\small " .. escape_tex(el.text) .. "}")
    else table.insert(out, escape_tex(pandoc.utils.stringify(el))) end
  end
  return table.concat(out)
end

local function blocks_to_tex(blocks)
  local out = {}
  for _, blk in ipairs(blocks) do
    if blk.t == "Plain" or blk.t == "Para" then
      table.insert(out, inlines_to_tex(blk.content))
    end
  end
  return table.concat(out, " ")
end

function Table(t)
  local headers = {}
  local rows = {}
  -- pandoc 2.9 SimpleTable
  if t.headers and t.rows then
    headers = t.headers
    rows = t.rows
  elseif t.head and t.bodies then
    if t.head.rows and #t.head.rows > 0 then
      for _, c in ipairs(t.head.rows[1].cells) do
        table.insert(headers, c.contents or c.content or {})
      end
    end
    for _, body in ipairs(t.bodies) do
      for _, r in ipairs(body.body) do
        local rc = {}
        for _, c in ipairs(r.cells) do
          table.insert(rc, c.contents or c.content or {})
        end
        table.insert(rows, rc)
      end
    end
  else
    return nil
  end
  local ncol = #headers
  if ncol == 0 then return nil end

  -- Decide column widths from text length
  local widths = {}
  for i = 1, ncol do
    local maxlen = #blocks_to_tex(headers[i])
    for _, r in ipairs(rows) do
      local cell_len = #blocks_to_tex(r[i] or {})
      if cell_len > maxlen then maxlen = cell_len end
    end
    table.insert(widths, maxlen)
  end
  local total = 0
  for _, w in ipairs(widths) do total = total + w end
  local colspec = ""
  local left_pad = 0.96
  for i = 1, ncol do
    local frac = (widths[i] / total) * left_pad
    -- enforce min/max
    if frac < 0.10 then frac = 0.10 end
    if frac > 0.55 then frac = 0.55 end
    colspec = colspec .. string.format("p{%.4f\\linewidth}", frac)
  end

  local lines = {
    "\\begin{table}[H]",
    "\\centering\\small",
    "\\begin{tabular}{" .. colspec .. "}",
    "\\toprule",
  }
  local hcells = {}
  for _, c in ipairs(headers) do
    table.insert(hcells, "\\textbf{" .. blocks_to_tex(c) .. "}")
  end
  table.insert(lines, table.concat(hcells, " & ") .. " \\\\")
  table.insert(lines, "\\midrule")
  for _, row in ipairs(rows) do
    local rcells = {}
    for _, c in ipairs(row) do
      table.insert(rcells, blocks_to_tex(c))
    end
    table.insert(lines, table.concat(rcells, " & ") .. " \\\\")
  end
  table.insert(lines, "\\bottomrule")
  table.insert(lines, "\\end{tabular}")
  if t.caption and #t.caption > 0 then
    table.insert(lines, "\\caption{" .. inlines_to_tex(t.caption) .. "}")
  end
  table.insert(lines, "\\end{table}")
  return pandoc.RawBlock("latex", table.concat(lines, "\n"))
end
