// Helpers for the report: number formatting, figure panels, tables.

#let accent = rgb("#2a78d6")
#let muted = rgb("#52514e")
#let rule = rgb("#c3c2b7")

// Round `x` to `d` decimals and always print exactly `d` decimals.
#let num(x, d: 1) = {
  let r = calc.round(float(x), digits: d)
  let s = str(r)
  if d == 0 {
    return str(int(r))
  }
  let parts = s.split(".")
  let frac = if parts.len() > 1 { parts.at(1) } else { "" }
  parts.at(0) + "." + frac + "0" * calc.max(d - frac.len(), 0)
}

// Integer with thousands separators.
#let sep(n) = {
  let s = str(int(n))
  let out = ""
  let k = s.len()
  for (i, c) in s.clusters().enumerate() {
    out += c
    let left = k - i - 1
    if left > 0 and calc.rem(left, 3) == 0 { out += "," }
  }
  out
}

// Milliseconds from seconds.
#let ms(seconds, d: 1) = num(seconds * 1000, d: d) + " ms"

// One image panel with a small caption underneath.
#let panel(path, label, width: 100%) = block(width: width, breakable: false)[
  #image(path, width: 100%)
  #v(-0.45em)
  #align(center, text(size: 8.5pt, fill: muted, label))
]

// A row of panels.
// `columns` is a count or an array of fractions (use the panels' aspect ratios so that
// images of different shapes get the same height).
#let panels(..items, columns: none, gutter: 6pt) = {
  let items = items.pos()
  let cols = if type(columns) == array { columns } else {
    let n = if columns == none { items.len() } else { columns }
    (1fr,) * n
  }
  grid(columns: cols, column-gutter: gutter, row-gutter: 8pt, ..items)
}

// Table style shared by all tables.
#let datatable(columns: (), align: auto, header: (), ..rows) = table(
  columns: columns,
  align: align,
  stroke: (x, y) => (
    top: if y == 0 { 0.8pt + rule } else if y == 1 { 0.6pt + rule } else { 0pt },
    bottom: 0.8pt + rule,
  ),
  inset: (x: 5pt, y: 4pt),
  table.header(..header.map(h => text(weight: "semibold", h))),
  ..rows.pos(),
)

#let note(body) = block(
  fill: rgb("#f4f6fb"),
  inset: 9pt,
  radius: 3pt,
  width: 100%,
  stroke: (left: 2.5pt + accent),
  body,
)
