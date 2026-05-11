-- Convert standalone images to figure* for twocolumn span.
-- pandoc 2.9 compatible: no pandoc.write call.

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

-- Render inlines-with-bold-italic as LaTeX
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
    elseif el.t == "Link" then
      table.insert(out, inlines_to_tex(el.content))
    else
      table.insert(out, escape_tex(pandoc.utils.stringify(el)))
    end
  end
  return table.concat(out)
end

function Para(p)
  local imgs = {}
  for _, el in ipairs(p.content) do
    if el.t == "Image" then table.insert(imgs, el) end
  end
  if #imgs ~= 1 then return nil end
  local img = imgs[1]
  local cap_tex = inlines_to_tex(img.caption)
  local src = img.src
  local body = string.format(
[[\begin{figure*}[!t]
\centering
\includegraphics[width=0.95\textwidth,keepaspectratio]{%s}
\caption{%s}
\end{figure*}]],
    src, cap_tex)
  return pandoc.RawBlock("latex", body)
end
