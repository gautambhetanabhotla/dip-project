// Slides for the Poisson image editing project, built from ../report/main.typ (~10 min).
// Compile from the repository root (figures and data live in report/):
//   typst compile --root . slides/main.typ
#import "@preview/typslides:1.4.0": *

#let fig(p) = "../report/figures/" + p
#let data(p) = json("../report/data/" + p)
#let bench = data("benchmark.json")
#let video = data("video.json")
#let mvc = data("mvc.json")
#let quality = data("cloning_quality.json")
#let soft = data("soft_mixing.json")

#let r(x, d: 1) = str(calc.round(float(x), digits: d))
#let sep(n) = {
  let s = str(int(n))
  s.clusters().enumerate().map(((i, c)) =>
    if i > 0 and calc.rem(s.len() - i, 3) == 0 { "," + c } else { c }).join()
}
#let ms(s, d: 0) = r(s * 1000, d: d) + " ms"
#let pct(x) = r(x * 100, d: 0) + "%"
#let note(body) = text(size: 13pt, fill: luma(90), body)

// One image with a small label underneath.
#let panel(path, label) = block(breakable: false)[
  #image(fig(path), width: 100%)
  #v(-0.6em)
  #align(center, note(label))
]
#let panels(columns: none, ..items) = {
  let items = items.pos()
  let cols = if type(columns) == array { columns } else if type(columns) == int { (1fr,) * columns } else { (1fr,) * items.len() }
  grid(columns: cols, column-gutter: 10pt, row-gutter: 8pt, ..items)
}
#let stable(columns: (), align: auto, header: (), ..rows) = table(
  columns: columns, align: align, stroke: none, inset: (x: 5pt, y: 3pt),
  table.hline(),
  table.header(..header.map(h => strong(h))),
  table.hline(stroke: 0.5pt),
  ..rows.pos(),
  table.hline(),
)

#show: typslides.with(
  ratio: "16-9",
  theme: "bluey",
  font: "Google Sans",
  font-size: 19pt,
  link-style: "color",
  show-progress: true,
)

#front-slide(
  title: "Poisson Image Editing",
  subtitle: [Implementation, analysis and extensions],
  authors: "Gautam Bhetanabhotla (2023101032) · Bhuvi (2023112015)",
  info: [Digital Image Processing: course project],
)

// 1 ---------------------------------------------------------------------------
#slide(title: "The problem")[
  #panels(
    panel("teaser/source.jpg", [source $g$ and selection $Omega$]),
    panel("teaser/naive.jpg", [cut and paste]),
    panel("teaser/poisson.jpg", [seamless cloning (ours)]),
  )
  - Pasting pixels leaves a #stress[seam]: illumination and colour differ between images.
  - Pérez et al. (2003): the eye is sensitive to #stress[gradients], not to slow offsets,
    so rebuild the region from the *source's gradients* and the *destination's boundary*.
]

// 2 ---------------------------------------------------------------------------
#slide(title: "Guided interpolation")[
  #cols(columns: (1.45fr, 1fr), gutter: 1.2em)[
    Find $f$ on $Omega$ whose gradient is closest to a guidance field $bold(v)$:
    #grayed[$ min_f integral.double_Omega |nabla f - bold(v)|^2
      quad "s.t." quad f|_(partial Omega) = f^*|_(partial Omega) $]
    Its Euler–Lagrange equation is a Poisson equation with Dirichlet conditions:
    #grayed[$ Delta f = nabla dot bold(v) "over" Omega, quad
      f|_(partial Omega) = f^*|_(partial Omega) $]
  ][
    #set text(size: 17pt)
    #framed(title: "Correction function")[
      With $bold(v) = nabla g$, write $f = g + tilde(f)$:
      $ Delta tilde(f) = 0, quad tilde(f)|_(partial Omega) = (f^* - g)|_(partial Omega) $
      Cloning *adds a smooth membrane* of the boundary mismatch: it shifts colours but cannot
      create edges.
    ]
  ]
]

// 3 ---------------------------------------------------------------------------
#slide(title: "Discretisation and solvers")[
  For every pixel $p in Omega$ (4-neighbours $N_p$):
  #grayed[$ |N_p| f_p - sum_(q in N_p inter Omega) f_q
    = sum_(q in N_p inter partial Omega) f^*_q + sum_(q in N_p) v_(p q) $]
  #cols(columns: (1fr, 1fr), gutter: 1.5em)[
    - $A bold(f) = bold(b)$: sparse, #stress[symmetric positive definite].
    - $A$ depends only on the *shape* of $Omega$: shared by the 3 channels and every
      placement, so it can be cached.
    - Every tool is just a different guidance field $bold(v)$.
  ][
    #set text(size: 16pt)
    #let e = data("derived.json").exponents
    #stable(
      columns: (auto, auto, auto),
      align: (left, center, center),
      header: ([Solver], [Theory], [Measured]),
      [Jacobi], [$O(n^2)$], r(e.jacobi, d: 2),
      [Red-black SOR #super[P]], [$O(n^(1.5))$], r(e.sor, d: 2),
      [Conjugate gradients], [$O(n^(1.5))$], r(e.cg, d: 2),
      [Sparse LU], [—], r(e.direct, d: 2),
      [Multigrid V(2,2) #super[P]], [$O(n)$], r(e.multigrid, d: 2),
      [MG-preconditioned CG], [$O(n)$], r(e.mgcg, d: 2),
      [DST (rectangles)], [$O(n log n)$], r(e.dst, d: 2),
    )
    #note[Exponent of time vs. $n$. #super[P] used in the paper.]
  ]
]

// 4 ---------------------------------------------------------------------------
#slide(title: "Seamless and mixed cloning")[
  #panels(columns: (1.5fr, 1.5fr, 2.12fr, 2.12fr, 2.12fr),
    panel("concealment/naive.jpg", [paste]),
    panel("concealment/poisson.jpg", [seamless]),
    panel("wall/seamless.jpg", [wall: seamless]),
    panel("wall/averaged.jpg", [averaged]),
    panel("wall/mixed.jpg", [mixed]),
  )
  - *Seamless* ($bold(v) = nabla g$): inserts or conceals; the darker sky patch fits once
    only its gradients are imported.
  - *Mixed*: per edge, keep the #stress[stronger] of $nabla f^*$ and $nabla g$, which keeps
    the ink *and* the bricks. Averaging washes both out.
]

// 5 ---------------------------------------------------------------------------
#slide(title: "Extension: soft mixed cloning")[
  #let wall = soft.find(x => x.key == "wall_writing")
  #let tower = soft.find(x => x.key == "galaxy_tower")
  #let keep(x, n) = pct(x.variants.at(n).detail / x.variants.hard.detail)
  The hard choice switches abruptly when both gradients are similar. Weight them instead:
  #grayed[$ bold(v) = w nabla g + (1 - w) nabla f^*, quad
    w = (|nabla g|^k) / (|nabla g|^k + |nabla f^*|^k) quad "(per edge)" $]
  #cols(columns: (1.1fr, 1fr), gutter: 1.2em)[
    #set text(size: 17pt)
    - $k = 0$: averaging; $k -> infinity$: the paper's hard choice.
    - $k = 1$ keeps #keep(wall, "k1") / #keep(tower, "k1") of the detail (averaging:
      #keep(wall, "k0") / #keep(tower, "k0")) and removes switching artefacts.
  ][
    #panels(
      panel("wall/zoom_hard.png", [hard: mortar notches the ink]),
      panel("wall/zoom_k1.png", [soft, $k = 1$]),
    )
  ]
]

// 6 ---------------------------------------------------------------------------
#slide(title: "More tools: same machinery, different guidance")[
  #panels(columns: (1.2fr, 1.2fr, 1fr, 1fr, 1fr, 1fr, 0.6fr, 0.6fr),
    panel("monochrome/colour.jpg", [colour transfer]),
    panel("monochrome/mono.jpg", [monochrome]),
    panel("flatten/input.jpg", [face]),
    panel("flatten/poisson.jpg", [flattened]),
    panel("illumination/helmet_glare_input.jpg", [glare]),
    panel("illumination/helmet_glare_poisson.jpg", [reduced]),
    panel("color/input.jpg", [rocket]),
    panel("color/red.jpg", [recoloured]),
  )
  #v(0.3em)
  #panels(columns: (1.5fr, 1.5fr, 1.58fr, 1fr),
    panel("decolorize/coffee_cup_naive.jpg", [hard mask]),
    panel("decolorize/coffee_cup.jpg", [Poisson decolourisation]),
    panel("tiling/tile_fur_poisson.jpg", [seamless tiling (fur)]),
    panel("tiling/tile_wood_poisson.jpg", [(wood)]),
  )
]

// 7 ---------------------------------------------------------------------------
#slide(title: "Evaluation: quality and speed")[
  #let s = quality.at(0)
  #cols(columns: (1fr, 1.1fr), gutter: 1.2em)[
    #set text(size: 16pt)
    #stable(
      columns: (auto, auto, auto, auto),
      align: (left, right, right, right),
      header: ([Method], [Seam], [Outside Ω], [ms]),
      ..s.rows.filter(x => x.method != "Laplacian pyramid").map(x => (
        x.method.replace(" seamlessClone", ""), r(x.seam), r(x.exterior, d: 2), r(x.ms, d: 0))).flatten(),
    )
    #note[#s.title, |Ω| = #sep(s.unknowns); RMS gradient error, lower is better.]
    #set text(size: 17pt)
    - Lowest seam error among methods that #stress[leave the destination untouched].
    - Paper's example (60,000 px): 0.4 s/channel on a Pentium 4 →
      #ms(bench.paper.mgcg.solve_per_channel) with MG-CG.
  ][
    #image(fig("plots/scaling.svg"), width: 100%)
  ]
]

// 8 ---------------------------------------------------------------------------
#slide(title: "Extension: mean-value coordinates")[
  #let t = mvc.timing.last()
  #let w = mvc.mixed.find(x => x.key == "wall_writing")
  #set text(size: 17pt)
  - Farbman et al. (2009): replace the harmonic membrane by a #stress[closed-form]
    interpolant of the boundary mismatch, so no linear solve.
  - ≈ 2 grey levels RMS from Poisson; at #sep(t.n) px a placement takes
    #ms(t.mvc.first) vs #ms(t.direct.first) (LU), then #ms(t.mvc.cached) per update.
  - *Mixed cloning* has no potential; we clone a two-band blend $g'$ (base colour +
    detail): RMS to Poisson #r(w.seamless.rms) → #r(w.two_band.rms) grey levels.
  #align(center, block(width: 80%, panels(
    panel("mvc/mixed_wall_writing_poisson.jpg", [Poisson mixed cloning]),
    panel("mvc/mixed_wall_writing_two_band.jpg", [MVC, two-band potential]),
  )))
]

// 9 ---------------------------------------------------------------------------
#slide(title: "Extension: seamless cloning in video")[
  #let fr(name, i, label) = panel("video/" + name + "_" + str(i) + ".jpg", label)
  #let last = video.times.last() + 1
  #cols(columns: (1.15fr, 1fr), gutter: 1.2em)[
    #panels(columns: 2,
      fr("naive", 0, [cut and paste, frame 1]), fr("naive", 3, [frame #last]),
      fr("result", 0, [Poisson + averaging, frame 1]), fr("result", 3, [frame #last]),
    )
  ][
    #set text(size: 17pt)
    + *Track* a loose key-frame selection through the source clip.
    + *Clone* every frame into the destination ($f_t = g_t + c_t$).
    + *Smooth* the corrections $c_t$ along the tracked motion.
    #v(0.2em)
    #set text(size: 14pt)
    #stable(
      columns: (auto, auto, auto),
      align: (left, right, right),
      header: ([Tracker], [ms], [Error (px)]),
      ..video.tracking.map(x => (x.label.split(" (").first(), r(x.ms), r(x.mean, d: 2))).flatten(),
    )
    #note[#video.frames synthetic frames with known motion; zoom, fading light.]
  ]
]

// 10 --------------------------------------------------------------------------
#slide(title: "Video: why cloning flickers, and four fixes")[
  #let get(b, t) = video.runs.find(x => x.blend == b and x.temporal == t)
  #let base = get("poisson", "none")
  #let red(t) = pct(1 - get("poisson", t).flicker / base.flicker)
  #cols(columns: (1fr, 1fr), gutter: 1.2em)[
    #set text(size: 15pt)
    $c_t$ depends only on the mismatch along $partial Omega_t$: noise, light and structure
    crossing the boundary move the #stress[whole membrane] each frame.
    - *Membrane averaging* (Farbman et al.): past membranes, warped and faded at
      $partial Omega$.
    - *Temporal prior* (causal): screened solve towards the warped previous correction, \
      $(A + lambda I) bold(f) = bold(b) + lambda (bold(g) + W bold(c)_(t-1))$.
    - *Space-time Poisson* (Wang et al., offline): 3D problem with motion-compensated
      temporal edges.
    - *Blind consistency* (Bonneel et al.): post-process for any method.
  ][
    #image(fig("video/flicker.svg"), width: 100%)
    #set text(size: 14pt)
    #let names = (("none", [frame by frame]), ("average", [averaging]),
      ("regularized", [temporal prior]), ("spatiotemporal", [space-time]), ("blind", [blind]))
    #stable(
      columns: (1fr, auto, auto, auto, auto),
      align: (left, right, right, right, right),
      header: ([Poisson], [ms], [Flicker], [Warp], [Seam]),
      ..names.map(((k, n)) => {
        let x = get("poisson", k)
        (n, r(x.ms), r(x.flicker, d: 2), r(x.warp, d: 2), r(x.seam, d: 2))
      }).flatten(),
    )
  ]
  #v(-0.4em)
  #align(center, text(size: 17pt)[Flicker #stress[−#red("average") / −#red("regularized") /
    −#red("spatiotemporal")] (averaging / prior / space-time); the seam is unchanged.])
]

// 11 --------------------------------------------------------------------------
#slide(title: "Video: mixed cloning on a moving wall")[
  #let wr = video.wall_runs
  #let wget(t, s) = wr.find(x => x.blend == "poisson" and x.temporal == t and x.soft == s)
  #let mget(t) = wr.find(x => x.blend == "mvc" and x.temporal == t)
  #let less(a, b, key) = pct(1 - b.at(key) / a.at(key))
  #let w(x) = r(x.warp)
  #cols(columns: (1.2fr, 1fr), gutter: 1.2em)[
    #panels(columns: 2,
      panel("video/wall_1.jpg", [Poisson, frame 37]),
      panel("video/wall_2.jpg", [Poisson, frame 72]),
      panel("video/wall_mvc_1.jpg", [MVC, frame 37]),
      panel("video/wall_mvc_2.jpg", [MVC, frame 72]),
    )
  ][
    #set text(size: 15pt)
    - Panning camera, moving light; the #stress[destination is tracked] so the ink stays on
      the bricks.
    - *Poisson* mixed cloning leaves dark smudges that grow as the light moves.
      #stress[MVC] with the two-band potential stays clean.
    - Warping error, frame by frame: MVC #w(mget("none")) vs Poisson #w(wget("none", false))
      (hard) / #w(wget("none", true)) (soft). With smoothing, Poisson + prior reaches
      #w(wget("regularized", true)) vs MVC + averaging #w(mget("average")).
    - *Soft mixing* fixes edges that flip between frames:
      #less(wget("none", false), wget("none", true), "flicker") less Poisson flicker.
  ]
]

// 12 --------------------------------------------------------------------------
#slide(title: "Limitations and conclusion")[
  #cols(columns: (1fr, 2.2fr), gutter: 1.2em)[
    #panels(
      panel("limitation/naive.jpg", [paste]),
      panel("limitation/seamless.jpg", [seamless]),
    )
  ][
    #set text(size: 17pt)
    - *Limits:* a large boundary mismatch recolours the whole object; clipping; colour
      edits are relative to the boundary.
    - Full implementation of Pérez et al.: 7 solvers, every tool, image and video editors,
      128 tests.
    - Seams removed #stress[without touching pixels outside Ω] — multigrid makes the cost
      linear, caching makes editing interactive.
    - Extensions: soft mixing, MVC (incl. mixed cloning) and temporally coherent video.
  ]
]

#focus-slide[Thank you!]
