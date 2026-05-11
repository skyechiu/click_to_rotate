-- Convert pandoc Tables to RawBlock LaTeX using tabular wrapped in table*
-- so they span both columns instead of breaking longtable.

local function escape_tex(s)
  s = s:gsub("\\", "\\textbackslash{}")
  s = s:gsub("&", "\\&")
  s = s:gsub("%%", "\\%%")
  s = s:gsub("%$", "\\$")
  s = s:gsub("#", "\\#")
  s = s:gsub("_", "\\_")
  s = s:gsub("{", "\\{")
  s = s:gsub("}", "\\}")
  s = s:gsub("~", "\\textasciitilde{}")
  s = s:gsub("%^", "\\textasciicircum{}")
  return s
end

local function inlines_to_tex(inlines)
  local out = {}
  for _, el in ipairs(inlines) do
    if el.t == "Str" then
      table.insert(out, escape_tex(el.text))
    elseif el.t == "Space" then
      table.insert(out, " ")
    elseif el.t == "SoftBreak" or el.t == "LineBreak" then
      table.insert(out, " ")
    elseif el.t == "Strong" then
      table.insert(out, "\\textbf{" .. inlines_to_tex(el.content) .. "}")
    elseif el.t == "Emph" then
      table.insert(out, "\\emph{" .. inlines_to_tex(el.content) .. "}")
    elseif el.t == "Code" then
      table.insert(out, "\\texttt{" .. escape_tex(el.text) .. "}")
    else
      table.insert(out, escape_tex(pandoc.utils.stringify(el)))
    end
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
  -- t.headers : list of cells (each cell is list of blocks)
  -- t.rows    : list of rows (each row is list of cells)
  -- pandoc 2.9 has slightly different shape — use compatibility access
  local headers = t.headers or t.head
  local rows = t.rows or t.bodies
  if t.head and t.bodies then
    -- pandoc >=2.10 Table type: extract from head + bodies
    headers = {}
    if t.head and t.head.rows and #t.head.rows > 0 then
      for _, c in ipairs(t.head.rows[1].cells) do
        table.insert(headers, c.contents)
      end
    end
    rows = {}
    for _, body in ipairs(t.bodies) do
      for _, r in ipairs(body.body) do
        local row_cells = {}
        for _, c in ipairs(r.cells) do
          table.insert(row_cells, c.contents)
        end
        table.insert(rows, row_cells)
      end
    end
  end
  local ncol = #headers
  if ncol == 0 then return nil end
  local colspec = string.rep("p{0.30\\textwidth}", ncol)
  -- distribute equally across full text width:
  colspec = ""
  for i = 1, ncol do
    colspec = colspec .. string.format("p{%.4f\\textwidth}", 0.96 / ncol)
  end
  local lines = {
    "\\begin{table*}[!t]",
    "\\centering\\small",
    "\\begin{tabular}{" .. colspec .. "}",
    "\\toprule",
  }
  -- header row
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
  -- caption
  if t.caption and #t.caption > 0 then
    table.insert(lines, "\\caption{" .. inlines_to_tex(t.caption) .. "}")
  end
  table.insert(lines, "\\end{table*}")
  return pandoc.RawBlock("latex", table.concat(lines, "\n"))
end
