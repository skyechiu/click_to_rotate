-- CV-journal figure placement: [!htb] keeps figure near its text but allows
-- LaTeX to push it to top/bottom of current page when no inline space.
local function escape_tex(s)
  s=s:gsub("\\","\\textbackslash{}");s=s:gsub("&","\\&");s=s:gsub("%%","\\%%")
  s=s:gsub("%$","\\$");s=s:gsub("#","\\#");s=s:gsub("_","\\_")
  s=s:gsub("{","\\{");s=s:gsub("}","\\}")
  s=s:gsub("~","\\textasciitilde{}");s=s:gsub("%^","\\textasciicircum{}")
  return s
end
local function inlines_to_tex(inlines)
  local out={}
  for _,el in ipairs(inlines) do
    if el.t=="Str" then table.insert(out,escape_tex(el.text))
    elseif el.t=="Space" or el.t=="SoftBreak" or el.t=="LineBreak" then table.insert(out," ")
    elseif el.t=="Strong" then table.insert(out,"\\textbf{"..inlines_to_tex(el.content).."}")
    elseif el.t=="Emph" then table.insert(out,"\\emph{"..inlines_to_tex(el.content).."}")
    elseif el.t=="Code" then table.insert(out,"\\texttt{"..escape_tex(el.text).."}")
    elseif el.t=="Link" then table.insert(out,inlines_to_tex(el.content))
    else table.insert(out,escape_tex(pandoc.utils.stringify(el))) end
  end
  return table.concat(out)
end
function Para(p)
  local imgs={}
  for _,el in ipairs(p.content) do
    if el.t=="Image" then table.insert(imgs,el) end
  end
  if #imgs~=1 then return nil end
  local img=imgs[1]
  local cap_tex=inlines_to_tex(img.caption)
  -- Force [H] (HERE) placement so figures stay near their text and don't pile
  -- up at the back of the document.  The float package provides H.
  -- Default 0.85\linewidth, overridden by markdown attribute  {width=N%}
  local width = "0.85"
  if img.attributes and img.attributes.width then
    local w = img.attributes.width
    local pct = w:match("^(%d+%.?%d*)%%$")
    if pct then width = tostring(tonumber(pct) / 100) end
  end
  -- !htbp lets LaTeX pack pages (try here, then top, bottom, then float-page)
  -- This avoids the whitespace problem H produces.
  local body=string.format(
[[\begin{figure}[!htbp]
\centering
\includegraphics[width=%s\linewidth,keepaspectratio]{%s}
\caption{%s}
\end{figure}]],width,img.src,cap_tex)
  return pandoc.RawBlock("latex",body)
end
