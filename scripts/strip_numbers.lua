-- Strip leading "N." or "N.N" or "C.N" numbering from headings,
-- since LaTeX \section auto-numbers and would otherwise show "1 1. Foo".

function Header(h)
  if not h.content or #h.content == 0 then return nil end
  local first = h.content[1]
  if first.t ~= "Str" then return nil end
  -- Match "1." "1.1" "C.1" "5.18" "C" patterns followed by space
  -- We strip them only if next item is Space and rest looks like a heading
  local m = first.text:match("^([0-9]+%.?[0-9]*%.?[0-9]*)$")
        or first.text:match("^([A-D]%.?[0-9]*)$")
  if not m then return nil end
  -- Drop the first Str + the following Space if any
  table.remove(h.content, 1)
  if h.content[1] and (h.content[1].t == "Space" or h.content[1].t == "SoftBreak") then
    table.remove(h.content, 1)
  end
  return h
end
