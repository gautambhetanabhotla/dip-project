#import "template.typ": *

// ------------------------------------------------------------------ data
#let bench = json("data/benchmark.json")
#let quality = json("data/cloning_quality.json")
#let info = json("data/figures_info.json")
#let derived = json("data/derived.json")
#let corr = json("data/correction.json")
#let machine = bench.machine

// ------------------------------------------------------------------ style
#set document(title: "Poisson Image Editing: Implementation and Analysis",
  author: ("Gautam Bhetanabhotla", "Bhuvi"))
#set page(paper: "a4", margin: (x: 2.1cm, y: 2.2cm), numbering: "1",
  header: context {
    if counter(page).get().first() > 1 [
      #set text(size: 8.5pt, fill: muted)
      Poisson Image Editing: Implementation and Analysis #h(1fr) Digital Image Processing
    ]
  })
#set text(font: "Google Sans", size: 10.5pt, lang: "en")
#set par(justify: true, leading: 0.62em, spacing: 0.95em)
#show raw: set text(font: "JetBrainsMono Nerd Font", size: 8.5pt)
#show link: it => underline(text(fill: accent, it))
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => { v(0.6em); text(size: 15pt, it); v(0.2em) }
#show heading.where(level: 2): it => { v(0.3em); text(size: 12pt, it) }
#set math.equation(numbering: "(1)")
#show figure.caption: set text(size: 9pt)
#show figure: set block(spacing: 1.4em)
#set figure(gap: 0.8em)

// ------------------------------------------------------------------ title
#align(center)[
  #text(size: 22pt, weight: "semibold")[Poisson Image Editing]
  #v(-0.4em)
  #text(size: 13pt, fill: muted)[Course project report: Digital image processing]

  #text(size: 11.5pt)[Gautam Bhetanabhotla (2023101032) · Bhuvi (2023112015)]
]
#v(0.8em)

#block(inset: (x: 1.2cm))[
  #set par(justify: true)
  #text(weight: "semibold")[Abstract:]
  Poisson image editing reconstructs a region of an image from a prescribed gradient field
  and the colours on the region's boundary by solving a Poisson equation with Dirichlet
  boundary conditions. We implement the complete method in Python: the discretisation of
  the paper (a sparse, symmetric positive-definite system), seven solvers including the two
  used by the authors,
  and every editing tool of the paper: seamless and mixed cloning, monochrome transfer,
  texture flattening, local illumination and colour changes, background decolourisation
  and seamless tiling. A photo and video editor GUI exposes all tools interactively. We extend it with mean-value-coordinates cloning, which replaces the solve by a
  closed-form interpolant, and with seamless cloning of tracked subjects into video, comparing
  four strategies for temporal coherence. We derive the method from first principles, compare
  it with cut-and-paste, feathering and OpenCV, and analyse
  the run time of every stage of the pipeline. A 60,000-pixel region (the paper's timing
  example, 0.4 s per colour channel on a Pentium 4) takes
  #ms(bench.paper.mgcg.solve_per_channel) per channel with our multigrid solver.
]

#v(0.5em)
#outline(depth: 1)
#pagebreak()

= Introduction

A frequent image-editing task is to take an object from one photograph and place it in
another. Copying the pixels directly almost never works: the two images differ in
illumination, colour balance and texture, so the pasted region is surrounded by a visible
seam (@fig:teaser, second panel). Feathering hides the seam
only by smearing both images across a band, and it does not adapt the colours of the inserted
object to its new surroundings.

Pérez, Gangnet and Blake @perez2003 observed that the human visual system is far more
sensitive to second-order variations of intensity (edges, texture) than to slowly varying
offsets @land1971. They therefore reconstruct the edited region from its *gradients* rather
than its intensities: inside the region the result should have the gradients of the source,
while on the boundary it must agree with the destination. This is a Poisson equation with
Dirichlet boundary conditions, and its solution blends the two images without a seam, as the
last panel of @fig:teaser shows. The same machinery, with other choices of the gradient
field, gives a whole family of local editing tools.

#figure(
  panels(
    panel("figures/teaser/source.jpg", [source $g$ and selection $Omega$]),
    panel("figures/teaser/naive.jpg", [cut and paste]),
    panel("figures/teaser/poisson.jpg", [seamless cloning (ours)]),
    columns: 3,
  ),
  caption: [Inserting a cat's face into a cup of espresso. Cut and paste leaves a hard-edged
  disc; seamless cloning keeps the features of the face and takes the colours at the border of
  the selection from the crema, like latte art.],
) <fig:teaser>

This report documents a complete implementation of the paper along with extensions from a few other papers, including seamless cloning in video and mean-value coordinates.

= Mathematical formalization and discretization <sec:gradient-domain>

Classical image editing operates on pixel values directly. Gradient-domain methods operate on
the derivatives of the image instead: they compute or modify a vector field that describes how
the intensity should *change* from pixel to pixel and then integrate that field to recover an
image. Three properties make this attractive for editing:

+ *Perceptual relevance.* Following Land and McCann's retinex theory @land1971, slowly varying
  intensity offsets are barely noticed, whereas edges and texture — which live in the gradient
  and are amplified by the Laplacian — carry most of the perceived content. A reconstruction
  that preserves gradients but adds a smooth correction looks unchanged.
+ *Locality of differences.* A seam is nothing but a large gradient along a curve. If the
  gradient field we integrate contains no such jump, the result cannot contain a seam.
+ *Well-posedness.* A function on a bounded domain is uniquely determined by its Laplacian
  inside the domain and its values on the boundary. Prescribing the gradient field (and hence
  its divergence) together with boundary values therefore defines a unique image.

A general gradient field is not the gradient of any image (it may have non-zero curl, e.g.
after mixing two fields or rescaling magnitudes non-linearly). Integration must then be
understood in a least-squares sense: we look for the image whose gradient is *closest* to the
prescribed field. This is exactly the variational problem studied next. The same idea underlies
gradient-domain HDR compression @fattal2002, which works on the whole image with Neumann
conditions; Poisson editing applies it to an arbitrary region with Dirichlet conditions.

== Guided interpolation

Let $S subset RR^2$ be the image domain and $Omega subset S$ a closed region with boundary
$partial Omega$ (@fig:notation). The destination image $f^*$ is known on $S$ minus the interior
of $Omega$; the unknown $f$ is defined on the interior of $Omega$. A *guidance field*
$bold(v) = (u, v)$, defined on $Omega$, describes the structure we want inside the region; in
the simplest case it is the gradient of a source image $g$. All equations are scalar: a colour
image is processed one channel at a time with the same $Omega$.

#figure(
  {
    set text(size: 9pt)
    box(width: 70%, height: 4.2cm, {
      place(top + left, rect(width: 100%, height: 100%, fill: rgb("#fdeee9"),
        stroke: 0.8pt + rule, radius: 3pt))
      place(top + left, dx: 6pt, dy: 4pt)[$S$ — destination $f^*$ known]
      place(center + horizon, dx: -0.8cm, ellipse(width: 4.6cm, height: 2.7cm,
        fill: rgb("#f7c7b8"), stroke: 1.6pt + rgb("#e34948")))
      place(center + horizon, dx: -0.8cm)[$Omega$: unknown $f$]
      place(center + horizon, dx: 1.9cm, dy: -1.05cm)[$partial Omega$: $f = f^*$]
      place(right + horizon, dx: -0.4cm)[$bold(v)$ given on $Omega$]
    })
  },
  caption: [Notation (after Fig. 1 of the paper). The unknown function $f$ interpolates the
  destination $f^*$ from the boundary $partial Omega$ inwards under the guidance of
  $bold(v)$.],
) <fig:notation>

The simplest interpolant of $f^*$ over $Omega$ is the *membrane* that minimises the gradient
energy,
$ min_f integral.double_Omega |nabla f|^2 dif x quad "subject to" quad
  f|_(partial Omega) = f^*|_(partial Omega), $ <eq:membrane>
whose minimiser satisfies the Laplace equation
$ Delta f = 0 "over" Omega, quad f|_(partial Omega) = f^*|_(partial Omega). $ <eq:laplace>
The membrane is smooth and featureless — a blurred fill (@fig:membrane, second panel). The
guidance field adds the missing structure by changing the energy to
$ min_f integral.double_Omega |nabla f - bold(v)|^2 dif x quad "subject to" quad
  f|_(partial Omega) = f^*|_(partial Omega). $ <eq:energy>

== Derivation of the Poisson equation <sec:derivation>

Write $E[f] = integral.double_Omega |nabla f - bold(v)|^2 dif x$ and let $f$ be a minimiser
satisfying the boundary condition. Any admissible competitor is $f + epsilon eta$ where $eta$
is smooth and *vanishes on* $partial Omega$ (otherwise the boundary condition would be
violated). The first variation must vanish:
$ 0 = lr(dif / (dif epsilon) E[f + epsilon eta] |)_(epsilon = 0)
    = 2 integral.double_Omega (nabla f - bold(v)) dot nabla eta dif x. $
Using the product rule $div(eta bold(w)) = nabla eta dot bold(w) + eta div bold(w)$ with
$bold(w) = nabla f - bold(v)$ and the divergence theorem,
$ integral.double_Omega (nabla f - bold(v)) dot nabla eta dif x
  = integral_(partial Omega) eta thin (nabla f - bold(v)) dot bold(n) dif s
  - integral.double_Omega eta thin div(nabla f - bold(v)) dif x . $
The boundary integral is zero because $eta = 0$ on $partial Omega$. Hence
$integral.double_Omega eta thin (Delta f - div bold(v)) dif x = 0$ for every admissible
$eta$, and by the fundamental lemma of the calculus of variations
$ Delta f = div bold(v) "over" Omega, quad "with" quad
  f|_(partial Omega) = f^*|_(partial Omega), $ <eq:poisson>
where $Delta = partial^2 / (partial x^2) + partial^2 / (partial y^2)$ and
$div bold(v) = partial u / (partial x) + partial v / (partial y)$. This is a Poisson equation
with Dirichlet boundary conditions — the "fundamental machinery" of the paper. With
$bold(v) = 0$ it reduces to @eq:laplace.

*Uniqueness.* If $f_1$ and $f_2$ both solve @eq:poisson, their difference $w$ is harmonic in
$Omega$ and vanishes on $partial Omega$. Then
$integral.double_Omega |nabla w|^2 = - integral.double_Omega w Delta w = 0$ (integration by
parts, boundary term zero), so $w$ is constant and, being zero on the boundary, $w equiv 0$.
The energy @eq:energy is convex, so this unique stationary point is the global minimiser.

== Boundary conditions <sec:bc>

Three kinds of boundary conditions appear in this project.

- *Dirichlet* conditions $f = f^*$ on $partial Omega$ make the result continuous with the
  destination — this is what removes the seam. They are imposed on an *arbitrary* outline,
  which is what distinguishes Poisson editing from earlier gradient-domain methods.
- *Neumann* conditions $partial f \/ partial bold(n) = bold(v) dot bold(n)$ are the natural
  boundary conditions of @eq:energy where the boundary is free. They arise when $Omega$
  touches the border of the image: pixels there simply have fewer neighbours (below), and the
  boundary term in the derivation vanishes because $nabla f - bold(v)$ is orthogonal to the
  normal. Fattal et al. @fattal2002 use them on the full image rectangle.
- *Periodic* Dirichlet conditions, $f^*_"north" = f^*_"south"$ and
  $f^*_"east" = f^*_"west"$, make a rectangle tileable (@sec:tiling).

== The correction function <sec:correction>

When $bold(v) = nabla g$ is a true gradient, write $f = g + tilde(f)$. Since
$Delta f = Delta g$, the correction satisfies the Laplace equation
$ Delta tilde(f) = 0 "over" Omega, quad
  tilde(f)|_(partial Omega) = (f^* - g)|_(partial Omega). $ <eq:correction>
Seamless cloning therefore *adds to the source a membrane interpolant of the mismatch*
between destination and source along the boundary. Two consequences follow. First, the
correction is harmonic and hence very smooth: it shifts colours and brightness gradually but
cannot create edges, which is why the result looks natural. Second, by the maximum principle
the correction is bounded by the extreme values of the mismatch on $partial Omega$; a large
mismatch (for instance a bright object pasted on a dark background) changes the colours of the
whole object (@sec:limitations). @fig:correction shows the luminance of $tilde(f)$ when a
galaxy from the Hubble deep field is cloned into the night sky over a launch pad: it varies smoothly between #num(corr.min, d: 0) and #num(corr.max, d: 0)
grey levels.

#figure(
  panels(
    panel("figures/insertion/g_roi.jpg", [source $g$ on the region]),
    panel("figures/insertion/f_roi.jpg", [result $f$]),
    panel("figures/insertion/correction.svg", [correction $tilde(f) = f - g$]),
    columns: (1.104fr, 1.104fr, 1.154fr),
  ),
  caption: [The correction function of @eq:correction for the galaxy insertion (luminance).
  It is a smooth membrane that raises the black background of the source to the blue of the
  sky; the structure of the galaxy is carried unchanged by $g$.],
) <fig:correction>

== Discrete domain

On the pixel grid, $S$ and $Omega$ become finite sets of pixels. For a pixel $p$, let $N_p$ be
the set of its 4-connected neighbours that lie in $S$ ($|N_p| = 4$ in the interior of the
image, fewer on its border) and let $chevron.l p, q chevron.r$ denote a pair of neighbours. The
discrete boundary is the set of pixels outside $Omega$ that touch it,
$ partial Omega = { p in S without Omega : N_p inter Omega != emptyset }. $

== Discrete energy and normal equations

As the paper recommends for arbitrary boundaries, we discretise the *energy* @eq:energy rather
than the differential equation. With finite differences along the edges of the grid,
$ min_(f|_Omega) sum_(chevron.l p, q chevron.r inter Omega != emptyset)
  (f_p - f_q - v_(p q))^2, quad f_p = f^*_p "for all" p in partial Omega, $ <eq:discrete-energy>
where $v_(p q)$ approximates the projection of $bold(v)$ at the midpoint of the edge
$[p, q]$ and $v_(q p) = -v_(p q)$. The energy is a convex quadratic in the unknowns
${f_p, p in Omega}$. Differentiating with respect to $f_p$, each edge
$chevron.l p, q chevron.r$ contributes $2 (f_p - f_q - v_(p q))$, so setting the derivative to
zero gives, for every $p in Omega$,
$ |N_p| f_p - sum_(q in N_p inter Omega) f_q
  = sum_(q in N_p inter partial Omega) f^*_q + sum_(q in N_p) v_(p q). $ <eq:linear>
Neighbours in $partial Omega$ have known values and move to the right-hand side; that is how
the Dirichlet conditions enter. For pixels deep inside $Omega$ the equation is the 5-point
discrete Poisson equation $4 f_p - sum f_q = sum v_(p q)$. Pixels of $Omega$ on the border of
the image have $|N_p| < 4$: the missing edges simply do not appear in the energy, which is the
discrete form of the natural (Neumann) condition.

== The linear system

Collecting @eq:linear for all $n = |Omega|$ pixels gives $A bold(f) = bold(b)$ with
$ A_(p p) = |N_p|, quad A_(p q) = -1 "if" q in N_p inter Omega, quad A_(p q) = 0
  "otherwise". $
$A$ has at most five non-zeros per row. It is *symmetric*, and *positive definite*: for any
$bold(x) != 0$,
$ bold(x)^T A bold(x) = sum_(chevron.l p, q chevron.r subset Omega) (x_p - x_q)^2
  + sum_(p in Omega, q in N_p inter partial Omega) x_p^2 > 0, $
because a non-zero $bold(x)$ that is constant on a connected component of $Omega$ is
penalised by the second sum (every component touches $partial Omega$ unless $Omega$ is the whole
image, which we forbid). $A$ is also weakly diagonally dominant and irreducibly so on each
component — an M-matrix. These properties justify every solver of @sec:solvers. Importantly,
*$A$ depends only on the shape of $Omega$*: the three colour channels share it, and so does
every placement of the same selection.

== Discrete guidance fields <sec:discrete-guidance>

We store a guidance field on the edges of the grid: `vx[y, x]` is the desired value of
$f(y, x+1) - f(y, x)$ and `vy[y, x]` that of $f(y+1, x) - f(y, x)$. Then
$v_(p q) = -"vx"[p]$ when $q$ is the right neighbour of $p$, $v_(p q) = "vx"[q]$ when it is the
left neighbour, and similarly for `vy`; summing over the neighbours gives
$sum_(q in N_p) v_(p q) = -(div bold(v))(p)$ with the divergence computed by backward
differences. This identity lets us assemble $bold(b)$ for a whole image with array operations.
@tab:guidance lists the guidance fields of all tools.

#figure(
  datatable(
    columns: (auto, 1fr, auto),
    align: (left, left, center),
    header: ([Tool], [Discrete guidance $v_(p q)$], [Paper]),
    [Membrane], [$0$], [eq. 1-2],
    [Seamless cloning], [$g_p - g_q$], [eq. 9-11],
    [Monochrome transfer], [$g_p - g_q$ with $g$ the luminance of the source], [Fig. 5],
    [Averaged gradients], [$w (g_p - g_q) + (1 - w)(f^*_p - f^*_q)$], [Fig. 6c],
    [Mixed cloning], [$f^*_p - f^*_q$ if $|f^*_p - f^*_q| > |g_p - g_q|$, else $g_p - g_q$], [eq. 12-13],
    [Soft mixed cloning], [$w_(p q)(g_p - g_q) + (1 - w_(p q))(f^*_p - f^*_q)$, $w_(p q)$ from @eq:soft-weight], [ours],
    [Texture flattening], [$f^*_p - f^*_q$ if an edge lies between $p$ and $q$, else 0], [eq. 14-15],
    [Illumination change], [$alpha^beta |nabla f^*|^(-beta) (f^*_p - f^*_q)$ on $log f^*$], [eq. 16],
    [Colour change], [$g_p - g_q$ with $g = f^* dot.op (k_R, k_G, k_B)$], [Fig. 11],
    [Decolourisation], [$g_p - g_q$ with $g$ = colour image, $f^*$ = its luminance], [Fig. 11],
    [Seamless tiling], [$g_p - g_q$, periodic boundary values], [Fig. 12],
  ),
  caption: [Guidance fields of the implemented tools ($g$: source, $f^*$: destination).],
) <tab:guidance>

*Cropping.* @eq:linear involves only pixels of $Omega$ and their neighbours, so we crop every
array to the bounding box of $Omega$ grown by one pixel (clipped to the image) before
assembling. This changes nothing in the system but makes the cost independent of the image
size.

= Numerical solution <sec:solvers>

The system has one unknown per selected pixel — from a few thousand to millions — and three
right-hand sides (the colour channels). We implemented seven solvers; all solve the three
channels together. Six of them handle any shape of $Omega$; the seventh, a fast sine-transform
solver (@sec:dst), is restricted to rectangles but solves those exactly and fastest.

== Sparse direct solution

A sparse LU factorisation (SuperLU @superlu through SciPy) with a minimum-degree ordering of
$A + A^T$ and symmetric pivoting — appropriate for an SPD matrix — limits the fill-in to about
#num(bench.scaling.at(4).solvers.direct.fill_in, d: 0)$times$ the non-zeros of $A$ for
$10^5$ unknowns. The factorisation is computed once and reused for the three channels.
Because $A$ only depends on $Omega$, the editor also caches it: dragging the source over the
destination changes $bold(b)$ but not $A$, so each update costs two triangular solves
(@sec:interactive).

== Stationary iterations: Jacobi, Gauss-Seidel and SOR

Splitting $A = D - L - U$, Jacobi iterates $bold(x) <- bold(x) + D^(-1)(bold(b) - A bold(x))$
and Gauss-Seidel uses updated values immediately. Successive over-relaxation (SOR), one of the
two solvers used in the paper, extrapolates each Gauss-Seidel update by a factor
$omega in (1, 2)$. On an $m times m$ grid the Jacobi iteration matrix has spectral radius
$rho_J = cos(pi \/ (m + 1)) approx 1 - pi^2 \/ (2 m^2)$, so Jacobi and Gauss-Seidel need
$O(m^2) = O(n)$ iterations, whereas SOR with Young's optimal factor
$omega^* = 2 \/ (1 + sqrt(1 - rho_J^2))$ needs only $O(m)$. We estimate $rho_J$ from the
bounding box of $Omega$.

Gauss-Seidel is inherently sequential, which is slow in Python. With the 5-point stencil,
pixels with $x + y$ even only couple to pixels with $x + y$ odd, so in *red-black ordering*
all pixels of one colour can be updated simultaneously; one SOR sweep becomes two vectorised
half-sweeps $x_i <- x_i + omega (b_i - (A bold(x))_i) \/ A_(i i)$.

== Conjugate gradients

Because $A$ is SPD, conjugate gradients (CG) minimises the $A$-norm of the error over growing
Krylov subspaces. Its convergence depends on $sqrt(kappa(A))$ and $kappa(A) = O(m^2)$ for the
Laplacian, so CG needs $O(m)$ iterations — like optimal SOR, but without a parameter to tune.

== Multigrid <sec:multigrid>

The paper's second solver is V-cycle multigrid, which achieves a convergence rate independent
of the grid size. Stationary iterations remove high-frequency error components quickly but
low-frequency ones slowly; multigrid represents the smooth remaining error on a coarser grid,
where it is relatively higher-frequency, and recurses. Our geometric multigrid handles
arbitrary masks:

- *Coarse grid*: the unknowns with both coordinates even; *prolongation* $P$: bilinear
  interpolation from the coarse unknowns (weights of coarse nodes outside $Omega$ are dropped,
  i.e. the correction vanishes outside $Omega$ like the error); *restriction* $P^T$.
- *Coarse operators*: Galerkin products $A_(k+1) = P^T A_k P$. Because $P$ contains an identity
  block it has full column rank, so every $A_k$ stays SPD (9-point stencils).
- *Smoother*: Gauss-Seidel in four-colour ordering by $(x mod 2, y mod 2)$, valid for 9-point
  stencils; two sweeps before and after the coarse-grid correction, the post-smoother running
  the colours in reverse so that the V-cycle is symmetric.
- *Coarsest level* (at most 400 unknowns): sparse LU.

The symmetric V-cycle is also an excellent preconditioner for CG (*MG-CG*), which we include.
A test verifies that the preconditioner is symmetric and that one V-cycle reduces the residual
by a factor of about ten (@tab:solvers).

== Fast Poisson solver for rectangles <sec:dst>

The solvers above treat $A$ as a general sparse matrix. When $Omega$ is a rectangle of
$h times w$ pixels away from the image border, $A$ has much more structure, and the system
can be solved *exactly* with two fast transforms. Such rectangles are common: seamless tiling
always uses one, and a rectangle is the natural loose selection for mixed cloning, as in the
two handwriting scenes of @tab:dst, one of which uses the inputs of the paper's Fig. 6.

*Structure.* Every pixel of such an $Omega$ has $|N_p| = 4$, and the Dirichlet values of
$partial Omega$ have already moved to $bold(b)$ (@eq:linear). Numbering the unknowns row by
row, the matrix is the Kronecker sum of two 1D second-difference matrices,
$ A = T_h times.o I_w + I_h times.o T_w, quad
  T_m = "tridiag"(-1, 2, -1) in RR^(m times m), $
with homogeneous Dirichlet conditions at both ends of every row and column.

*Diagonalisation.* $T_m$ is diagonalised by the type-I discrete sine transform (DST-I). With
$theta_k = pi k \/ (m + 1)$, the vectors
$ (bold(s)_k)_j = sqrt(2 / (m + 1)) sin(j theta_k), quad j, k = 1, dots, m, $
satisfy $T_m bold(s)_k = lambda_k bold(s)_k$ with
$ lambda_k = 2 - 2 cos theta_k = 4 sin^2(theta_k \/ 2) > 0. $
In the interior this follows from $sin((j - 1) theta) + sin((j + 1) theta) = 2 sin(j theta) cos theta$.
At the two ends the missing neighbours would be $sin(0) = 0$ and
$sin((m + 1) theta_k) = sin(pi k) = 0$, so the sine basis satisfies exactly the zero
boundary condition of the system. The matrix $S_m = [bold(s)_1, dots, bold(s)_m]$ is
symmetric and orthogonal, so it is its own inverse. For the Kronecker sum,
$S = S_h times.o S_w$ gives $A = S Lambda S$ with the diagonal entries
$Lambda_((k, l)) = lambda_k^((h)) + lambda_l^((w))$. Writing one channel of $bold(b)$ as an
$h times w$ array $B$, the solution is
$ hat(B) = S_h B S_w, quad
  hat(X)_(k l) = hat(B)_(k l) / (lambda_k^((h)) + lambda_l^((w))), quad
  X = S_h hat(X) S_w. $ <eq:dst>

*Algorithm and cost.* The solver performs a forward 2D DST-I, one division per coefficient
and an inverse 2D DST-I, about ten lines with `scipy.fft.dstn` in orthonormal scaling. A DST-I
of length $m$ is computed by an FFT of length $2 (m + 1)$, so the whole solve costs
$O(n log n)$ with a small constant. Unlike the other solvers it has no iterations, no
tolerance, no set-up phase and no factorisation to store; the memory is $O(n)$, and the three
colour channels are transformed together. The result is exact up to round-off: the relative
residual stays below $10^(-14)$ at every size of @fig:scaling.

*Screened variant.* The same diagonalisation solves $(A + mu I) bold(x) = bold(b)$ for any
$mu >= 0$: only the divisor in @eq:dst changes, to $lambda_k + lambda_l + mu$. We use this
for the blind temporal-consistency post-process of @sec:video.

*When it applies.* $Omega$ must be a rectangle in which every pixel has four neighbours in
$S$. The check is cheap ($|Omega| = h w$ and every diagonal entry of $A$ equals 4). The
*auto* solver uses the DST whenever the check passes and sparse LU otherwise. For other
shapes one could embed $Omega$ in its bounding box. OpenCV takes this route
(@sec:implementations): it solves on the bounding rectangle, with the destination's gradients
outside the mask. This is fast, but it changes pixels outside $Omega$ (@tab:quality), which
the paper's formulation does not.

#figure(
  {
    let e = derived.exponents
    let conv = bench.convergence
    datatable(
      columns: (1.5fr, 1.5fr, 1fr, 1fr, 0.6fr),
      align: (left, center, center, center, center),
      header: ([Solver], [Theory (cost)], [Measured exponent], [Iterations#super[†]], [Paper]),
      [Jacobi], [$O(n^2)$], [#num(e.jacobi, d: 2)], [> #conv.jacobi.iterations], [],
      [Red-black SOR], [$O(n^(1.5))$], [#num(e.sor, d: 2)], [#conv.sor.iterations], [✓],
      [Conjugate gradients], [$O(n^(1.5))$], [#num(e.cg, d: 2)], [#conv.cg.iterations], [],
      [Sparse LU], [$O(n^(1.5))$#super[‡]], [#num(e.direct, d: 2)], [direct], [],
      [Multigrid V(2,2)], [$O(n)$], [#num(e.multigrid, d: 2)], [#conv.multigrid.iterations], [✓],
      [MG-preconditioned CG], [$O(n)$], [#num(e.mgcg, d: 2)], [#conv.mgcg.iterations], [],
      [DST (rectangles)], [$O(n log n)$], [#num(e.dst, d: 2)], [direct], [],
    )
  },
  caption: [Solvers. The measured exponent is the slope of $log("time")$ against $log n$ over
  the three largest sizes of @fig:scaling. #super[†]Iterations to a relative residual of
  $10^(-10)$ on a disk of $10^5$ pixels. #super[‡]With a nested-dissection ordering. "Paper"
  marks the two solvers used by the authors.],
) <tab:solvers>

= The editing tools <sec:tools>

This section describes each tool of the paper together with our results. The inputs are
freely licensed images bundled with scikit-image and one CC0 photograph of a glass of water,
plus the two input images of the paper's Fig. 6 for a direct comparison (see
#link(<sec:data>)[_Data and code_]). For our own version of Fig. 6, the grey brick wall and
handwriting were tinted to obtain colour images like the paper's. The selections are loose — a lasso,
an ellipse or a rectangle — as the method intends.

== Seamless cloning and concealment

With $bold(v) = nabla g$ (@eq:poisson becomes $Delta f = Delta g$) the tool inserts the
selected part of a source image. @fig:teaser shows an insertion; @fig:concealment shows the
same tool used *within* one image to hide objects, as in the paper's Fig. 2. A strip of sky is
taken from higher up, where it is darker: cut-and-paste leaves a dark rectangle, while seamless
cloning absorbs the difference through the correction function and removes the launch tower.

#figure(
  panels(
    panel("figures/concealment/input.jpg", [source strip (cyan) and its destination (red)]),
    panel("figures/concealment/naive.jpg", [cut and paste]),
    panel("figures/concealment/poisson.jpg", [seamless cloning]),
    columns: 3,
  ),
  caption: [Concealment. The darker sky patch fits seamlessly once its gradients rather than
  its colours are imported.],
) <fig:concealment>

@fig:membrane hides an emblem with fabric copied from the sleeve and contrasts guided
interpolation with the membrane of @eq:laplace: without guidance the region is filled with a
smooth, textureless blob — "an unsatisfactory, blurred interpolant" in the words of the paper.

#figure(
  panels(
    panel("figures/membrane/input.jpg", [region (red), fabric (cyan)]),
    panel("figures/membrane/membrane.jpg", [membrane, $bold(v) = 0$]),
    panel("figures/membrane/naive.jpg", [cut and paste]),
    panel("figures/membrane/poisson.jpg", [seamless, $bold(v) = nabla g$]),
    columns: 4,
  ),
  caption: [Membrane interpolation (@eq:laplace) versus guided interpolation (@eq:poisson).],
) <fig:membrane>

== Mixed seamless cloning

Seamless cloning replaces everything inside $Omega$, so structure of the destination that
crosses the selection is lost. The mixed guidance keeps, edge by edge, whichever of the
destination and source differences is stronger — a non-conservative field, which the
least-squares formulation handles without change. @fig:wall reproduces the paper's Fig. 6:
handwriting selected with a loose rectangle is written on a brick wall. Seamless cloning brings
the blank paper with it, averaging the gradients washes both textures out, and only mixed
cloning keeps the ink *and* the bricks. @fig:tower reproduces Fig. 8: an object placed next to
another bleeds into it with seamless cloning, while mixed gradients preserve the tower.

#figure(
  panels(
    panel("figures/wall/naive.jpg", [cut and paste]),
    panel("figures/wall/seamless.jpg", [seamless cloning]),
    panel("figures/wall/averaged.jpg", [averaged gradients, $w = 0.5$]),
    panel("figures/wall/mixed.jpg", [mixed cloning]),
    columns: 4,
  ),
  caption: [Inserting an object with holes (the paper's Fig. 6). The source was selected with
  a loose rectangle around the handwriting.],
) <fig:wall>

#figure(
  panels(
    panel("figures/tower/naive.jpg", [cut and paste]),
    panel("figures/tower/seamless.jpg", [seamless cloning]),
    panel("figures/tower/mixed.jpg", [mixed cloning]),
    columns: 3,
  ),
  caption: [Inserting an object close to another (the paper's Fig. 8). Seamless cloning
  erases the top of the launch tower inside $Omega$; mixed gradients keep it because its
  edges are stronger than the dark background of the galaxy.],
) <fig:tower>

*Soft mixing.* The hard choice of eq. 13 switches abruptly from one image to the other when
the two differences have similar magnitudes, so neighbouring edges can take their gradients
from different images. As an extension we replace the choice by a weighted combination,
$ v_(p q) = w_(p q)(g_p - g_q) + (1 - w_(p q))(f^*_p - f^*_q), quad
  w_(p q) = (|g_p - g_q|^k) / (|g_p - g_q|^k + |f^*_p - f^*_q|^k). $ <eq:soft-weight>
For $k = 1$ the weights are proportional to the magnitudes. $k = 0$ gives the averaged
gradients of @fig:wall, and $k -> infinity$ gives the hard choice back. Like the hard
choice, the field is not a gradient, and the least-squares formulation solves it unchanged.
Only the right-hand side differs, so the cost is that of mixed cloning plus a few
milliseconds to compute the weights.

#{
  let rows = json("data/soft_mixing.json")
  let wall = rows.find(r => r.key == "wall_writing")
  let tower = rows.find(r => r.key == "galaxy_tower")
  let keep(r, n) = num(r.variants.at(n).detail / r.variants.hard.detail * 100, d: 0) + "%"
  [@tab:soft-mixing measures the effect. Only #num(wall.close_calls * 100, d: 0)% (wall)
  and #num(tower.close_calls * 100, d: 0)% (galaxy) of the strong edges in $Omega$ are close
  calls, with magnitudes within a factor of two, so the soft results stay near the hard ones
  (RMS #num(wall.variants.k1.rms, d: 1) and #num(tower.variants.k1.rms, d: 1) grey levels
  for $k = 1$). They keep #keep(wall, "k1") and #keep(tower, "k1") of the detail, against
  #keep(wall, "k0") and #keep(tower, "k0") for averaging: weighting by magnitude avoids the
  wash-out that the paper attributes to linear mixing. The difference shows where the hard
  choice is a close call (@fig:soft-zoom). Where an ink stroke crosses the mortar, the
  stronger mortar edges win the hard choice and notch the stroke. The soft field keeps both,
  so the stroke continues faintly over the mortar, and switching artefacts disappear. The
  price is a little less contrast where both images have structure.]
}

#figure(
  {
    let rows = json("data/soft_mixing.json")
    let wall = rows.find(r => r.key == "wall_writing")
    let tower = rows.find(r => r.key == "galaxy_tower")
    let names = (hard: [Hard choice (eq. 13)], k4: [Soft, $k = 4$], k2: [Soft, $k = 2$],
      k1: [Soft, $k = 1$], k0: [Averaged, $k = 0$])
    let cells = ()
    for n in ("hard", "k4", "k2", "k1", "k0") {
      let a = wall.variants.at(n)
      let b = tower.variants.at(n)
      cells += (names.at(n), num(a.rms, d: 2), num(a.detail, d: 2), num(a.ms, d: 0),
        num(b.rms, d: 2), num(b.detail, d: 2), num(b.ms, d: 0))
    }
    datatable(
      columns: (1fr, auto, auto, auto, auto, auto, auto),
      align: (left,) + (right,) * 6,
      header: ([Guidance], [Wall RMS], [Detail], [ms], [Galaxy RMS], [Detail], [ms]),
      ..cells,
    )
  },
  caption: [Hard and soft mixed cloning with the sparse direct solver on @fig:wall and
  @fig:tower. RMS: difference to the hard choice inside $Omega$ (grey levels). Detail: mean
  absolute Laplacian of the luminance inside $Omega$, a measure of the texture kept.],
) <tab:soft-mixing>

#figure(
  panels(
    panel("figures/wall/zoom_hard.png", [hard choice]),
    panel("figures/wall/zoom_k1.png", [soft, $k = 1$]),
    columns: 2,
  ),
  caption: [Detail of @fig:wall (enlarged four times) where the hard and the soft results
  differ most. With the hard choice the mortar wins over the ink and notches the strokes;
  the soft field lets the strokes continue over the mortar.],
) <fig:soft-zoom>

*Transparent objects.* The paper names transparent objects as a use of mixed cloning, and a
glass of water is a demanding case: most of what one sees *through* a glass is the background
behind it, and only the rim, the flutes and the highlights belong to the glass. In
@fig:glass a glass is taken from a café photograph, selected with a loose lasso, and placed
on gravel. Cut and paste and seamless cloning both carry the blurred café inside the glass
along, so the glass looks like a sticker. All three mixed variants instead let the stones
show through the glass, where the café background is blurred and weak, while the glass's
edges are strong enough to survive. Soft mixing draws the flutes more continuously across
the stones than the hard choice. MVC with the two-band potential of @sec:mvc gives the same
see-through effect with lower contrast. The example also shows the limits of gradient
mixing. First, the warm band around the top of the glass is café light refracted by the
water. It has strong edges, so every mixed method keeps it, although a real glass would
refract the gravel instead. Second, the effect depends on the destination: on the brick
wall the regular mortar lines cross the glass cleanly, but grass has stronger gradients than
most of the glass, and the glass almost disappears. Third, nothing ties the glass to the
surface, since no shadow or contact is synthesised. A photograph against a plain backdrop,
such as a green screen, would avoid the first problem, because a flat backdrop has almost no
gradients to carry along.

#figure(
  panels(
    panel("figures/glass/source.jpg", [source and selection]),
    panel("figures/glass/naive.jpg", [cut and paste]),
    panel("figures/glass/seamless.jpg", [seamless cloning]),
    panel("figures/glass/mixed.jpg", [mixed, hard choice]),
    panel("figures/glass/soft.jpg", [mixed, soft ($k = 1$)]),
    panel("figures/glass/mvc.jpg", [MVC, two-band potential]),
    panel("figures/glass/soft_brick.jpg", [soft, on bricks]),
    panel("figures/glass/soft_grass.jpg", [soft, on grass]),
    columns: 4,
  ),
  caption: [A glass of water from a café photograph cloned onto gravel (first six panels) and,
  with soft mixing, onto a brick wall and grass. With mixed gradients the gravel shows
  through the glass while its rim, flutes and highlights are kept. The refracted café light
  (the warm band) comes along, and on grass the destination dominates.],
) <fig:glass>

== Monochrome transfer

Seamless cloning retains the full content of the source up to the smooth correction,
including its colour variations. To transfer only the intensity pattern, the source is turned
monochrome beforehand (the paper's Fig. 5). In @fig:monochrome the mission patch is copied onto
the shoulder: colour transfer reproduces the blue emblem, monochrome transfer produces a
tone-on-tone version in the suit's own orange. Measured in CIELAB, the mean chromatic change
inside $Omega$ drops from
#num(info.monochrome_chroma_shift.emblem_shoulder.colour) to
#num(info.monochrome_chroma_shift.emblem_shoulder.monochrome) $Delta E_(a b)$.

#figure(
  panels(
    panel("figures/monochrome/naive.jpg", [cut and paste]),
    panel("figures/monochrome/colour.jpg", [colour transfer]),
    panel("figures/monochrome/mono.jpg", [monochrome transfer]),
    columns: 3,
  ),
  caption: [Monochrome transfer (the paper's Fig. 5).],
) <fig:monochrome>

== Texture flattening

Passing $nabla f^*$ through a sparse sieve that keeps only gradients at edges (eq. 14-15)
washes out fine texture while the main structure survives. We use a Canny detector on the
luminance; an edge "lies between" $p$ and $q$ if either pixel is an edge pixel. @fig:flatten
shows the paper's Fig. 9 effect on a face: skin texture disappears, eyes, mouth and hair
remain. Raising the Canny thresholds makes the sieve sparser and the effect stronger, exactly
as the paper predicts. The edge map keeps
#num(info.flatten_edge_fraction * 100)% of the pixels of $Omega$ with the default thresholds
(30, 90).

#figure(
  panels(
    panel("figures/flatten/input.jpg", [original and $Omega$]),
    panel("figures/flatten/edges.png", [edge sieve $M$]),
    panel("figures/flatten/poisson.jpg", [ours, thresholds 30/90]),
    panel("figures/flatten/strong.jpg", [ours, thresholds 60/150]),
    panel("figures/flatten/opencv.jpg", [OpenCV textureFlattening]),
    columns: 5,
  ),
  caption: [Texture flattening (the paper's Fig. 9).],
) <fig:flatten>

== Local illumination changes

Following a simplified version of Fattal et al. @fattal2002, the guidance in the log domain is
$bold(v) = alpha^beta |nabla f^*|^(-beta) nabla f^*$ with $alpha$ equal to 0.2 times the
average gradient norm over $Omega$ and $beta = 0.2$. Gradients weaker than $alpha$ are
amplified and stronger ones attenuated; the result is exponentiated back. On a staggered grid
the norm on a horizontal edge combines the edge's own difference with the average of the four
surrounding vertical differences. @fig:illumination shows the effect described for the
paper's Fig. 10: specular reflections are subdued while the boundary stays untouched. OpenCV's
version applies the formula to the raw intensities with a fixed $alpha$.

#figure(
  panels(
    panel("figures/illumination/helmet_glare_input.jpg", [helmet]),
    panel("figures/illumination/helmet_glare_poisson.jpg", [ours]),
    panel("figures/illumination/helmet_glare_opencv.jpg", [OpenCV]),
    panel("figures/illumination/spoon_glare_input.jpg", [spoon]),
    panel("figures/illumination/spoon_glare_poisson.jpg", [ours]),
    panel("figures/illumination/spoon_glare_opencv.jpg", [OpenCV]),
    columns: 6,
  ),
  caption: [Local illumination change (eq. 16) reducing specular highlights.],
) <fig:illumination>

== Local colour changes and decolourisation

Two differently coloured versions of an image are mixed seamlessly: one supplies $f^*$ outside
$Omega$, the other the guidance $g$ inside. Multiplying the RGB channels by the paper's
factors (1.5, 0.5, 0.5) repaints the rocket of @fig:color; a loose selection suffices.
Setting $f^*$ to the luminance and $g$ to the colour image instead keeps a loosely selected
object in colour and turns the rest grey (@fig:decolor). As the paper remarks, this is not a
segmentation: the region between the object and the selection boundary keeps a trace of
colour, but far less than a hard mask would show at the same selection.

#figure(
  panels(
    panel("figures/color/input.jpg", [selection]),
    panel("figures/color/red.jpg", [$k = (1.5, 0.5, 0.5)$]),
    panel("figures/color/blue.jpg", [$k = (0.5, 0.9, 1.7)$]),
    panel("figures/color/opencv.jpg", [OpenCV colorChange]),
    columns: 4,
  ),
  caption: [Local colour change (the paper's Fig. 11, right).],
) <fig:color>

#figure(
  panels(
    panel("figures/decolorize/cat_eyes_input.jpg", [selection]),
    panel("figures/decolorize/cat_eyes.jpg", [Poisson decolourisation]),
    panel("figures/decolorize/coffee_cup_naive.jpg", [hard mask (loose selection)]),
    panel("figures/decolorize/coffee_cup.jpg", [Poisson decolourisation]),
    columns: 4,
  ),
  caption: [Background decolourisation (the paper's Fig. 11, centre).],
) <fig:decolor>

== Seamless tiling <sec:tiling>

To make a rectangle tileable, the boundary values are made periodic,
$f^*_"north" = f^*_"south" = (g_"north" + g_"south") \/ 2$ and likewise east/west, and
$Delta f = Delta g$ is solved inside. Since the first and last rows (and columns) of the
solution coincide, the periodic tile is the solution without its last row and column. Ω is an
interior rectangle, so the DST solver of @sec:dst applies. @fig:tiling repeats a swatch of
fur and of wood three times in each direction.

#figure(
  panels(
    panel("figures/tiling/tile_fur_naive.jpg", [fur, repeated as is]),
    panel("figures/tiling/tile_fur_poisson.jpg", [fur, Poisson tile]),
    panel("figures/tiling/tile_wood_naive.jpg", [wood, repeated as is]),
    panel("figures/tiling/tile_wood_poisson.jpg", [wood, Poisson tile]),
    columns: (1.571fr, 1.571fr, 1.04fr, 1.04fr),
  ),
  caption: [Seamless tiling (the paper's Fig. 12): 3 × 3 repetitions.],
) <fig:tiling>

= Software implementation <sec:software>

#figure(
  image("figures/gui/clone.png", width: 100%),
  caption: [The editor during seamless cloning: the selected galaxy (left) is dragged as a
  dashed patch over the destination (right), which shows the live Poisson result; the panel
  lists the time of each pipeline stage.],
) <fig:gui>

#figure(
  image("figures/gui/compare.png", width: 92%),
  caption: [The comparison dialog for the edit of @fig:gui: baselines and Poisson
  modes with their run times.],
) <fig:gui-compare>

= Experimental evaluation <sec:evaluation>

All timings were measured on an #machine.cpu with Python #machine.python, NumPy #machine.numpy,
SciPy #machine.scipy and OpenCV #machine.opencv, as the median of five runs (one run for the
largest problems) and with a relative-residual tolerance of $10^(-6)$ for iterative solvers.

== Comparison with cut-and-paste and other blending methods

@fig:baselines compares seamless cloning with cut-and-paste, feathering (a Gaussian-blurred
mask, $sigma = 6$ px) and OpenCV's
`seamlessClone`. To quantify seams we compare each result with the structure an ideal
composite should have — the source gradients on edges touching $Omega$ and the destination
gradients elsewhere — in a band of 12 pixels around $Omega$, separately for edges crossing the
seam, edges inside $Omega$ and edges outside it (RMS, grey levels per pixel). @tab:quality
reports the results for three scenes.

#figure(
  panels(
    panel("figures/insertion/naive.jpg", [cut and paste]),
    panel("figures/insertion/feathered.jpg", [feathering]),
    panel("figures/insertion/opencv.jpg", [OpenCV]),
    panel("figures/insertion/poisson.jpg", [Poisson (ours)]),
    columns: 4,
  ),
  caption: [Baselines on the galaxy insertion of @fig:correction (crops). Feathering
  leaves a dark halo of the source background around the galaxy.],
) <fig:baselines>

#figure(
  {
    let rows = ()
    for scene in quality {
      rows.push(table.cell(colspan: 7, align: left, inset: (top: 6pt),
        text(weight: "semibold")[#scene.title (|Ω| = #sep(scene.unknowns))]))
      for r in scene.rows.filter(r => r.method != "Laplacian pyramid") {
        let ours = r.method == "Poisson (ours)"
        let w = if ours { "semibold" } else { "regular" }
        rows += (
          text(weight: w, r.method),
          num(r.seam), num(r.interior, d: 2), num(r.exterior, d: 2),
          num(r.laplacian.inside, d: 2),
          if r.psnr_vs_ours == none { [—] } else { num(r.psnr_vs_ours) },
          num(r.ms),
        )
      }
    }
    datatable(
      columns: (auto, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr),
      align: (left, right, right, right, right, right, right),
      header: ([Method], [Seam], [Inside Ω], [Outside Ω], [Δ inside Ω], [PSNR vs ours (dB)], [Time (ms)]),
      ..rows,
    )
  },
  caption: [Deviation from the ideal composite structure (RMS of gradient residuals on seam,
  inside and outside edges; Δ: RMS of the Laplacian residual inside Ω). Lower is better.],
) <tab:quality>

The numbers make the trade-offs explicit. *Cut-and-paste* is exact inside and outside but
concentrates the whole mismatch on the seam (21-56 grey levels per edge). *Feathering*
lowers the seam error by spreading the mismatch across both sides of the
boundary: it modifies the destination *outside* the selection (the "long-range mixing" that the
paper criticises), which shows up as halos in @fig:baselines. *Poisson editing* leaves every
pixel outside $Omega$ untouched (outside error 0), has the lowest seam error of all methods that
do so, and places the remaining error in the low-frequency correction inside $Omega$, where it
is least visible. In floating point its Laplacian residual inside $Omega$ is
$10^(-13)$ — @eq:linear holds exactly; the values in the table come entirely from rounding to 8
bits and from clipping, which affects about 11% of the pixels of $Omega$ in the first and third
scenes (@sec:limitations). OpenCV solves a slightly different problem — the whole bounding
rectangle with the destination gradients outside the mask — so it alters a few pixels outside
$Omega$; its results agree with ours to 38-46 dB PSNR.

== Comparison between the Poisson editing modes

The cloning modes differ only in the guidance field, and the figures of @sec:tools show where
each one is appropriate:

- *Seamless cloning* (@fig:teaser, @fig:concealment) is right for opaque objects and for
  concealment; it discards the destination inside $Omega$, so destination structure crossing the
  selection is lost (@fig:tower, centre) and the source's background comes along (@fig:wall).
- *Mixed cloning* keeps the stronger structure of either image, which handles holes,
  transparency and nearby objects (@fig:wall, @fig:tower). Because the choice is made per edge
  and per channel, the result can mix textures where both are weak (paper texture shows through
  between the bricks in @fig:wall).
- *Averaged gradients* never pick a winner and wash out both textures (@fig:wall, third panel),
  confirming the paper's argument for the non-linear mixing.
- *Soft mixed cloning* (@eq:soft-weight) sits between the two: weighting by magnitude keeps
  almost all of the detail of the hard choice but removes its switching artefacts
  (@tab:soft-mixing, @fig:soft-zoom).
- *Monochrome transfer* imports structure but no colour (@fig:monochrome).

The cost of all modes is identical: they share $A$ and differ only in the right-hand side
(@fig:stages).

== Runtime analysis of each stage <sec:stages>

@fig:stages breaks the run time of each tool into the six stages, using the
sparse direct solver on the scenes of @sec:tools. The
solve dominates every operation (75-94% of the time). Assembly is the second largest stage;
building the guidance field matters only for the illumination change (log transform and
gradient norms) and, slightly, for texture flattening (Canny). Preparation, numbering of the
domain and composition are negligible because all arrays are cropped to the region of interest.

#figure(
  image("figures/plots/stages.svg", width: 100%),
  caption: [Share of each pipeline stage per tool (sparse LU, factorisation included); the
  total time and the number of unknowns are printed on the right.],
) <fig:stages>

How the stages scale with the size of the selection is shown in @fig:stages-size for seamless
cloning of disks of $10^3$ to $3 times 10^5$ pixels: everything except the solve is linear in
$|Omega|$, while the factorisation grows faster, so the solve takes an increasing share.

#figure(
  image("figures/plots/stages_vs_size.svg", width: 100%),
  caption: [Stage shares for seamless cloning as |Ω| grows (sparse LU).],
) <fig:stages-size>

== Solvers <sec:solver-eval>

@fig:scaling shows the total time of seamless cloning for disk-shaped selections of growing
size with each solver, and @tab:solvers the empirical complexity exponents, which match the
theory: multigrid and MG-CG scale linearly (exponent #num(derived.exponents.multigrid, d: 2)),
CG and SOR like $n^(1.5)$, Jacobi worse still. Sparse LU is the fastest up to about
$10^4$ unknowns; beyond that multigrid wins (#ms(bench.scaling.at(5).solvers.mgcg.total, d: 0)
for MG-CG against #ms(bench.scaling.at(5).solvers.direct.total, d: 0) for LU at
$3 times 10^5$ unknowns).

#{
  let top = bench.scaling.at(5).solvers
  let d = top.dst
  [*The DST solver* is measured on squares with the same number of unknowns, since it does
  not apply to disks. It is the fastest of our solvers at every size and scales as
  $n^(#num(derived.exponents.dst, d: 2))$, as expected for $O(n log n)$. At
  $3 times 10^5$ unknowns its solve stage takes #ms(d.stages.solve, d: 0), against
  #ms(top.mgcg.stages.solve, d: 0) for MG-CG and #ms(top.direct.stages.solve, d: 0) for
  sparse LU, and a complete clone takes #ms(d.total, d: 0). That is about the cost of a
  _cached_ LU update of the same size (#ms(bench.interactive.at(5).direct.cached, d: 0),
  @sec:interactive), with nothing to cache. At this point the solve is no longer the
  bottleneck: assembling $A$ (#ms(d.stages.assemble, d: 0)) costs almost as much. The DST
  needs only $bold(b)$, so assembly could be skipped for rectangles, which we have not
  done.]
}

#{
  let rows = json("data/dst.json")
  let speed = rows.map(r => r.solvers.direct.solve_ms / r.solvers.dst.solve_ms)
  let worst(m) = calc.max(..rows.map(r => r.solvers.at(m).max_abs_diff_vs_direct))
  [@tab:dst repeats the comparison on real selections, the two rectangular handwriting
  scenes. #if worst("dst") == 0 [The DST result is identical to the sparse LU result in every
  8-bit pixel value] else [The DST result differs from the sparse LU result by at most
  #worst("dst") grey levels], while MG-CG, which stops at a tolerance, differs by up to
  #worst("mgcg"). The DST solve is
  #num(calc.min(..speed), d: 0) to #num(calc.max(..speed), d: 0) times faster than LU's.]
}

#figure(
  {
    let names = (direct: "Sparse LU", mgcg: "MG-CG", dst: "DST")
    let rows = ()
    for r in json("data/dst.json") {
      for (m, x) in r.solvers {
        rows += (if m == "direct" { [#r.title (#sep(r.unknowns))] } else { [] }, names.at(m),
          num(x.solve_ms, d: 1), num(x.total_ms, d: 1), str(x.max_abs_diff_vs_direct))
      }
    }
    datatable(
      columns: (1fr, auto, auto, auto, auto),
      align: (left, left, right, right, right),
      header: ([Scene (|Ω|)], [Solver], [Solve (ms)], [Total (ms)], [Max. diff.]),
      ..rows,
    )
  },
  caption: [Mixed cloning of the two rectangular selections with three solvers. Max. diff.:
  largest difference from the sparse LU result over all pixels and channels (8-bit grey
  levels).],
) <tab:dst>

#figure(
  image("figures/plots/scaling.svg", width: 100%),
  caption: [Run time of seamless cloning (all stages) against the number of unknowns.
  Slow solvers were stopped at the sizes where they become impractical.],
) <fig:scaling>

The convergence histories on a disk of $10^5$ pixels (@fig:convergence) explain the
difference: one multigrid V-cycle reduces the residual by about an order of magnitude
regardless of the grid size, whereas CG and SOR spend hundreds of iterations before the
asymptotic rate sets in, and Jacobi barely progresses.

#figure(
  panels(
    image("figures/plots/convergence_iter.svg", width: 100%),
    image("figures/plots/convergence_time.svg", width: 100%),
    columns: 2,
  ),
  caption: [Relative residual against iteration (left) and wall time (right) for
  |Ω| = #sep(bench.convergence.n) unknowns. The dotted line marks the default tolerance.],
) <fig:convergence>

== Interactive editing <sec:interactive>

While the user drags the source patch, only $bold(b)$ changes. @fig:interactive compares a
first solve with the following ones when the LU factorisation (or the multigrid hierarchy) is
cached. With the cached factorisation an update stays within the 33 ms budget of 30 frames per
second up to about $10^5$ unknowns, which is what makes the live preview of the editor smooth.

#figure(
  image("figures/plots/interactive.svg", width: 55%),
  caption: [Time per update while dragging a selection of |Ω| pixels.],
) <fig:interactive>

== Comparison with other implementations <sec:implementations>

*The paper.* Pérez et al. report 0.4 s per system (per colour channel) for a disk of 60,000
pixels on a Pentium 4 with Gauss-Seidel/SOR or multigrid. For the same problem our solve takes
#ms(bench.paper.sor.solve_per_channel, d: 0) per channel with red-black SOR,
#ms(bench.paper.multigrid.solve_per_channel, d: 0) with multigrid and
#ms(bench.paper.mgcg.solve_per_channel, d: 0) with MG-CG; the complete pipeline for all three
channels takes #ms(bench.paper.mgcg.total, d: 0).

*OpenCV.* `cv2.seamlessClone` (C++) solves the Poisson equation on the bounding rectangle of the
mask with a sine transform. @fig:implementations shows a cost of about 20 ms even for tiny
selections, after which it grows as $O(n log n)$; our Python implementation is faster below
about $10^4$ unknowns and within a factor of #num(bench.implementations.rows.at(5).ours_multigrid / bench.implementations.rows.at(5).opencv, d: 0)
(multigrid) at $3 times 10^5$.

#{
  let impl = bench.implementations
  if impl.cheind_available [
    *cheind/poisson-image-editing.* This C++ library @cheind assembles the same system and
    solves it with Eigen's sparse LU in single precision; its timings are included in
    @fig:implementations.
  ] else [
    *cheind/poisson-image-editing.* Our proposal also planned a comparison with this C++
    library @cheind, which solves the system with Eigen's sparse LU in single precision. The
    repository contains a timing harness that uses it as a black box
    (`experiments/cheind/`); running `experiments/cheind/build.sh` and then the benchmark with
    `CHEIND_BENCH` set adds it to @fig:implementations. These timings are not part of this
    version of the report.
  ]
}

#figure(
  image("figures/plots/implementations.svg", width: 100%),
  caption: [Seamless cloning: our implementation against OpenCV's C++ implementation.],
) <fig:implementations>

= Extensions: mean-value coordinates and video <sec:extensions>

This section extends the implementation in two directions: a solver-free alternative to the
Poisson solve, and cloning a moving subject from one video into another.

== Mean-value coordinates <sec:mvc>

For seamless cloning the Poisson solution is $f = g + tilde(f)$, where the correction
$tilde(f)$ is the *harmonic* membrane interpolating the mismatch $f^* - g$ along
$partial Omega$ (@eq:correction). Farbman et al. @farbman2009 observed that any smooth
membrane with the same boundary values yields a visually similar seamless result, and proposed
the mean-value interpolant @floater2003, which has a closed form. For boundary pixels
$p_0, dots, p_(m-1)$ forming a closed polygon,
$ r(bold(x)) = sum_(i=0)^(m-1) lambda_i (bold(x)) (f^* - g)(p_i), quad
  lambda_i = w_i / (sum_j w_j), quad
  w_i = (tan(alpha_(i-1) \/ 2) + tan(alpha_i \/ 2)) / (|| p_i - bold(x) ||), $ <eq:mvc>
where $alpha_i$ is the angle $p_i, bold(x), p_(i+1)$, and $f = g + r$. The coordinates form a
partition of unity and reproduce affine functions exactly (*linear precision*), so, like the
harmonic membrane, they absorb any affine mismatch. They depend only on the shape of
$Omega$: computed once per selection, every new placement costs one matrix-vector product
instead of a solve. They are *not* harmonic, however: each pixel "sees" every boundary point
along a straight line, even through concavities, so the two membranes differ where the
boundary data vary sharply or the region is strongly concave.

*Implementation.* The boundary loops are the pixels of $partial Omega$, traced as closed
polygons per connected component; outer loops are oriented counter-clockwise and holes
clockwise, which with signed angles gives coordinates for polygons with holes
@hormann2006. We implement both accelerations of the paper. First, an *adaptive mesh*: grid
points of spacing $h = 2, 4, 8, dots$ are placed where the distance to the boundary lies in
$[1.5 h, 3 h)$, and together with the boundary pixels they are Delaunay-triangulated
(@fig:mvc-mesh). Coordinates are computed only at the mesh vertices, and every pixel
interpolates the vertex membrane linearly within its triangle. Second, *hierarchical boundary
sampling*: the boundary is halved level by level until fewer than 16 points remain. For each
vertex the hierarchy is descended from the coarsest level, and a sample $p_i^k$ is refined
unless $||bold(x) - p_i^k|| > epsilon_"dist"$ and both angles to its neighbours at that level
are below $epsilon_"ang"$, with the paper's thresholds
$epsilon_"dist" = m \/ (16 dot 2.5^k)$ and $epsilon_"ang" = 0.75 dot 0.8^k$. The boundary
values are low-pass filtered for each level to avoid aliasing. We also implement *selective
boundary suppression* (the paper's section 5.3): boundary points whose mismatch is a robust
outlier are given zero weight and the rest renormalised, which removes smudging where the
selection cuts through an object. In the pipeline, building the coordinates replaces the
assembly stage and evaluating the membrane replaces the solve. MVC is selectable wherever the
guidance is the gradient of an image (seamless cloning, monochrome transfer, averaged
gradients, colour change, decolourisation and tiling), and approximately for mixed cloning
(below), but not for texture flattening or illumination changes.

#figure(
  panels(
    image("figures/mvc/mesh.svg", width: 100%),
    image("figures/mvc/membranes.svg", width: 100%),
    columns: (1fr, 2fr),
  ),
  caption: [Left: adaptive mesh over the galaxy selection of @fig:correction and the hierarchical
  boundary samples (red) used by one mesh vertex (blue), as in Fig. 3 of Farbman et al.
  Right: the harmonic (Laplace) and mean-value membranes for that insertion and their
  difference (luminance, grey levels).],
) <fig:mvc-mesh>

*Accuracy.* The tests confirm partition of unity and linear precision to $10^(-12)$, with
holes and several components, both at every pixel and on the mesh. Hierarchical sampling adds
an error of a fraction of a grey level. @tab:mvc compares MVC with the Poisson solution on
the cloning scenes of @sec:tools. The RMS difference is about two grey levels, concentrated
where the selection cuts through bright stars or folds of the fabric, where $f^* - g$ has
spikes (@fig:mvc-mesh, right); the composites are visually indistinguishable, as the paper
reports.

#figure(
  {
    let data = json("data/mvc.json")
    let rows = ()
    for r in data.accuracy {
      let m = r.mvc
      let e = r.at("mvc-exact")
      rows += (r.title, sep(r.unknowns), sep(m.boundary_points), sep(m.mesh_vertices),
        num(m.samples_per_vertex, d: 0), num(m.rms, d: 2), num(m.p99, d: 1), num(e.rms, d: 2))
    }
    datatable(
      columns: (1fr, auto, auto, auto, auto, auto, auto, auto),
      align: (left,) + (right,) * 7,
      header: ([Scene], [|Ω|], [$m$], [$V$], [$k$], [RMS], [P99], [Exact]),
      ..rows,
    )
  },
  caption: [Mean-value cloning against the Poisson solution: RMS and 99th percentile of the
  difference inside Ω (grey levels), and the RMS when the coordinates are evaluated exactly at
  every pixel instead of on the mesh. $m$: boundary points, $V$: mesh vertices, $k$: boundary
  samples per vertex; a vertex uses a few dozen samples instead of the whole boundary.],
) <tab:mvc>

*Cost.* @fig:mvc-timing compares MVC with the sparse direct solver on the disks of
@fig:scaling, distinguishing the first placement of a selection (building the coordinates or
factorising $A$) from the following placements (re-using them while dragging). Because the
mesh grows with the boundary length rather than the area, building the coordinates scales far
better than factorising.
#{
  let t = json("data/mvc.json").timing.last()
  [At #sep(t.n) unknowns the first placement takes #ms(t.mvc.first, d: 0) with MVC against
  #ms(t.direct.first, d: 0) with LU, and each further placement #ms(t.mvc.cached, d: 0)
  against #ms(t.direct.cached, d: 0); the mesh has #sep(t.mesh_vertices) vertices.]
} For comparison, the paper reports 0.3 s of preprocessing and 92 updates per second for
133,000 pixels on a 2009 CPU.

#figure(
  image("figures/mvc/timing.svg", width: 55%),
  caption: [Seamless cloning of a disk with MVC and with sparse LU: first placement of a
  selection and following placements (cached coordinates or factorisation).],
) <fig:mvc-timing>

*Mixed cloning.* MVC relies on $f = g + r$, which requires the guidance to be the gradient
of an image $g$. The mixed field of @sec:discrete-guidance generally has non-zero curl, so no
such image exists. We approximate it instead: MVC clones a *potential* $g'$ whose gradient
is close to the mixed field. The simplest choice is a soft per-pixel blend
$ g' = alpha g + (1 - alpha) f^*, quad
  alpha = m_g^k / (m_g^k + m_(f^*)^k), $
where $m_g$ and $m_(f^*)$ are the gradient magnitudes of the source and destination averaged
by a Gaussian ($sigma = 2$ px), $k = 2$, and $alpha$ is smoothed again so that it adds no edges
of its own. This is the weight of soft mixing (@eq:soft-weight), computed per pixel from
smoothed magnitudes rather than per edge, and as $k -> infinity$ it becomes the hard rule of
the paper's eq. 13. But
$ nabla g' = alpha nabla g + (1 - alpha) nabla f^* + (g - f^*) nabla alpha, $
and the last term is large wherever the two images differ in base colour: in
@fig:mvc-mixed the white of the paper leaks onto the bricks wherever $alpha > 0$, and the
result is further from Poisson mixed cloning than plain seamless cloning is (@tab:mvc-mixed).
We therefore blend in two bands, split by a Gaussian $G$ of width $sigma_d = 8$ px, each with
its own choice:
$ g' = [beta G * g + (1 - beta) G * f^*]
  + [alpha (g - G * g) + (1 - alpha)(f^* - G * f^*)]. $
$alpha$ compares the gradients of the detail layers, and $beta$ compares the gradients of
$G * g$ and $G * f^*$, averaged over $4 sigma_d$. A flat region surrounded by strong source
structure (the core of a galaxy) keeps the source's base colour; a flat region crossed only
by thin strokes (a sheet of paper) takes the destination's, and its strokes are kept as
detail. This is a heuristic, not a minimiser of @eq:discrete-energy for the mixed field, and the width $4 sigma_d$
was chosen on the two scenes below. Blurs wider than 8 px are computed on a reduced copy of
the image, which makes building $g'$ about five times faster without changing the result. The
potential is computed in the guidance stage, after which MVC proceeds unchanged, and
placements with cached coordinates stay fast.

#{
  let rows = json("data/mvc.json").mixed
  let wall = rows.find(r => r.key == "wall_writing")
  [On the handwriting scene the two-band potential reduces the difference to Poisson mixed
  cloning from #num(wall.seamless.rms, d: 1) (plain MVC seamless cloning) to
  #num(wall.two_band.rms, d: 1) grey levels RMS, and the bricks show through the paper as
  with the Poisson solution (@fig:mvc-mixed). Building $g'$ costs
  #num(wall.two_band.blend_ms, d: 0) ms, so a single placement is no faster than the
  Poisson solve, but each further placement takes #num(wall.two_band.cached_ms, d: 0) ms
  against #num(wall.poisson_ms, d: 0) ms.]
}

#figure(
  {
    let rows = ()
    for r in json("data/mvc.json").mixed {
      rows += (r.title, sep(r.unknowns), num(r.seamless.rms, d: 2), num(r.single.rms, d: 2),
        num(r.two_band.rms, d: 2), num(r.poisson_ms, d: 0), num(r.two_band.first_ms, d: 0),
        num(r.two_band.cached_ms, d: 0))
    }
    datatable(
      columns: (1fr, auto, auto, auto, auto, auto, auto, auto),
      align: (left,) + (right,) * 7,
      header: ([Scene], [|Ω|], [Seamless], [One band], [Two bands], [Poisson], [MVC first],
        [MVC cached]),
      ..rows,
    )
  },
  caption: [Mixed cloning with MVC. Left: RMS difference to Poisson mixed cloning inside Ω
  (grey levels) for plain MVC seamless cloning and for the one- and two-band potentials.
  Right: time in ms of Poisson mixed cloning (sparse LU) and of MVC with the two-band
  potential, for the first placement and with cached coordinates.],
) <tab:mvc-mixed>

#figure(
  panels(
    panel("figures/mvc/mixed_wall_writing_poisson.jpg", [Poisson mixed cloning]),
    panel("figures/mvc/mixed_wall_writing_seamless.jpg", [MVC seamless cloning]),
    panel("figures/mvc/mixed_wall_writing_single.jpg", [MVC, one-band potential]),
    panel("figures/mvc/mixed_wall_writing_two_band.jpg", [MVC, two-band potential]),
    columns: 2,
  ),
  caption: [Mixed cloning of the handwriting of @fig:wall with mean-value coordinates. The
  one-band blend carries the paper's colour onto the bricks; splitting base colour from detail
  keeps the strokes and the bricks, as the Poisson solution does.],
) <fig:mvc-mixed>

== Seamless cloning in video <sec:video>

*Problem.* Given a source clip containing a moving subject, a loose selection of the subject on
one *key frame*, and a destination clip, we want to clone the subject into every destination
frame so that each frame is seamless and the result is coherent over time. Either input may
also be a still image. The pipeline has three steps: track the selection through the source,
clone each frame, and make the per-frame corrections temporally coherent.

*Tracking.* Since Poisson cloning needs only a loose selection, it suffices to move the
key-frame selection with the subject. The motion between consecutive frames is estimated in
the core of the selection (eroded, to reduce the influence of the background) by one of three
methods. *Template matching* uses normalised cross-correlation with sub-pixel refinement and
gives a translation. *KLT* tracks Shi–Tomasi corners @shi1994 with pyramidal Lucas–Kanade
@lucas1981, keeps those that pass a forward–backward check, and fits a similarity
(translation, rotation, scale) with RANSAC. *Dense optical flow* @farneback2003 warps the
selection with the flow, so it may deform, and fits a robust similarity for the motion.
Motions are accumulated forwards and backwards from the key frame, and for the rigid trackers
they can be smoothed over time. The demo clip of @fig:video was synthesised from the Hubble
image with a known motion, which gives the tracking errors of @tab:tracking. The subject is
then placed in the destination either following its own motion, held in place, or attached to
the destination, whose motion is tracked too (as for the handwriting of @fig:video-wall).

#figure(
  {
    let rows = ()
    for r in json("data/video.json").tracking {
      rows += (r.label, num(r.ms, d: 1), num(r.mean, d: 2), num(r.max, d: 2))
    }
    datatable(
      columns: (1fr, auto, auto, auto),
      align: (left, right, right, right),
      header: ([Tracker], [ms / frame], [Mean error (px)], [Max. error (px)]),
      ..rows,
    )
  },
  caption: [Error of the tracked centre of the galaxy against its known motion (72 frames;
  the galaxy also turns by 6°, which template matching cannot represent).],
) <tab:tracking>

*Why per-frame cloning flickers.* Each frame $t$ is cloned as $f_t = g_t + c_t$, where the
correction $c_t$ depends only on the mismatch along $partial Omega_t$. Camera noise, lighting
changes, jitter of the selection and destination structure crossing the boundary all change
that mismatch from frame to frame, and the membrane spreads every change over the whole
subject, which then appears to flicker. Even a change of one pixel on the boundary moves the
whole membrane. All temporal strategies below therefore act on the correction $c_t$, and they
compare corrections along the motion of the subject: a point of the destination at frame $t$
corresponds at frame $s$ to
$ W_(t arrow s) = T(o_s) thin M_s thin M_t^(-1) thin T(-o_t), $
where $M_t$ is the tracked motion of the subject (key frame to frame $t$) and $T(o_t)$ the
translation by the placement offset.

*Temporal coherence.* We implement four strategies.

+ *Membrane averaging* (Farbman et al. @farbman2009, section 5.1). The correction is a weighted
  average of the current and the last $K = 8$ raw membranes, warped to the current frame,
  with weights $Delta t^(-0.75)$. Older membranes are faded out towards the boundary, so that
  the result still meets the destination there. The paper describes this reduction as "a
  factor $2^(-d)$" with $d$ the normalised distance to the boundary; read literally this would
  give older frames *more* weight at the boundary, so we use $1 - 2^(-8 d)$, which is 0 on
  the boundary and approaches 1 inside.
+ *Temporal prior on the correction* (causal). Each frame minimises
  $ sum_(chevron.l p, q chevron.r inter Omega_t != emptyset) (f_p - f_q - v_(p q))^2
    + lambda sum_(p in Omega_t) (c_t (p) - (W c_(t-1))(p))^2 $
  with the usual Dirichlet condition, i.e. the screened system
  $(A + lambda I) bold(f) = bold(b) + lambda (bold(g) + W bold(c)_(t-1))$. The seam remains
  exact; only the interior is pulled towards the previous correction.
+ *Space-time Poisson* (Wang et al. @wang2007, offline). The same energy is summed over the whole
  clip, with temporal links to both neighbours, which is the 3D Poisson problem of video
  gradient-domain editing with motion-compensated temporal edges. We solve it by block
  Gauss–Seidel sweeps over time: each block is an exact 2D screened solve, so the energy
  decreases monotonically.
+ *Blind temporal consistency* (Bonneel et al. @bonneel2015), a post-process for *any*
  per-frame method $P_t$. In a rectangle around the subject the output minimises
  $|nabla O - nabla P_t|^2 + w |O - W O_(t-1)|^2$, where $W$ now warps with the optical flow
  of the cut-and-paste video and occluded pixels (failing a forward–backward check) are left
  free. Writing $O = P_t + e$ gives $(-Delta + w) e = w (W O_(t-1) - P_t)$ with $e = 0$ on the
  rectangle, which we solve exactly with the screened DST solver of @sec:dst.

Membrane averaging works with both Poisson and MVC membranes; the prior and the space-time
problem need a linear solve; the blind post-process applies to every method, including
OpenCV and feathering.

*Measures.* We report three quantities. *Correction flicker* is the RMS change of the
correction $f_t - g_t$ between consecutive frames, followed along the subject's motion: it
measures exactly what the strategies smooth. The *temporal warping error* of Lai et al.
@lai2018 is the RMS difference between a frame and the previous output warped by optical flow,
around the subject. The *seam error* is the RMS gradient mismatch across $partial Omega_t$, as
in @tab:quality.

#figure(
  grid(
    columns: (1fr,) * 4, column-gutter: 5pt, row-gutter: 5pt,
    ..range(4).map(i => image("figures/video/source_" + str(i) + ".jpg", width: 100%)),
    ..range(4).map(i => image("figures/video/naive_" + str(i) + ".jpg", width: 100%)),
    ..range(4).map(i => image("figures/video/result_" + str(i) + ".jpg", width: 100%)),
  ),
  caption: [Frames #json("data/video.json").times.map(t => str(t + 1)).join(", ") of the demo.
  Top: the source clip with the selection tracked by KLT. Middle: cut and paste. Bottom:
  Poisson cloning with membrane averaging; the camera zooms and the light fades while the
  galaxy drifts over the rocket and a tower.],
) <fig:video>

#figure(
  {
    let v = json("data/video.json")
    let names = (poisson: "Poisson", mvc: "MVC", opencv: "OpenCV",
      feather: "Feathering", naive: "Cut and paste")
    let temporal = ("none": "frame by frame", average: "membrane averaging",
      regularized: "temporal prior", spatiotemporal: "space-time (offline)",
      blind: "blind consistency")
    let rows = ()
    for r in v.runs.filter(r => r.blend != "pyramid") {
      rows += (names.at(r.blend), temporal.at(r.temporal), num(r.ms, d: 1), num(r.flicker, d: 2),
        num(r.warp, d: 2), num(r.seam, d: 2))
    }
    datatable(
      columns: (auto, 1fr, auto, auto, auto, auto),
      align: (left, left, right, right, right, right),
      header: ([Blending], [Temporal strategy], [ms / frame], [Flicker], [Warping error],
        [Seam error]),
      ..rows,
    )
  },
  caption: [Video cloning on the demo of @fig:video (#json("data/video.json").frames frames,
  about #sep(json("data/video.json").unknowns) unknowns per frame, KLT tracking). Times
  exclude tracking and the quality measures. Flicker is only comparable between the Poisson
  and MVC rows: for the other methods $f_t - g_t$ is not a membrane.],
) <tab:video>

#{
  let r = json("data/video.json").runs
  let get(b, t) = r.find(x => x.blend == b and x.temporal == t)
  let base = get("poisson", "none")
  let pct(x) = num((1 - x.flicker / base.flicker) * 100, d: 0) + "%"
  [*Results.* @tab:video and @fig:flicker show that all three correction-based strategies
  reduce the flicker of per-frame Poisson cloning, by #pct(get("poisson", "average")) with
  membrane averaging, #pct(get("poisson", "regularized")) with the temporal prior and
  #pct(get("poisson", "spatiotemporal")) with the space-time problem, which sees both past
  and future frames. They cost little: averaging and the prior add a few milliseconds per
  frame, and the space-time problem roughly triples the time. The seam error rises only
  slightly (from #num(base.seam, d: 2) to at most
  #num(calc.max(..("average", "regularized", "spatiotemporal").map(t => get("poisson", t).seam)), d: 2)),
  because only the interior is smoothed. The blind post-process instead gives the lowest
  temporal warping error (#num(get("poisson", "blind").warp, d: 2) against
  #num(base.warp, d: 2)): it makes the *output* follow the optical flow, which also suppresses
  the frame-to-frame noise of the destination around the subject, but it does not reduce the
  correction flicker as measured along the subject. MVC behaves like Poisson
  (#num(get("mvc", "none").flicker, d: 2) without and #num(get("mvc", "average").flicker, d: 2)
  with averaging). Cut and paste is fast and temporally stable but has a seam error more than
  ten times larger.]
}

#figure(
  image("figures/video/flicker.svg", width: 100%),
  caption: [Correction flicker per frame for Poisson cloning with each strategy. The peaks of
  per-frame cloning occur when the galaxy's boundary crosses the rocket and the tower.],
) <fig:flicker>

#figure(
  panels(
    panel("figures/video/wall_0.jpg", [Poisson, frame 1]),
    panel("figures/video/wall_1.jpg", [Poisson, frame 37]),
    panel("figures/video/wall_2.jpg", [Poisson, frame 72]),
    panel("figures/video/wall_mvc_0.jpg", [MVC, frame 1]),
    panel("figures/video/wall_mvc_1.jpg", [MVC, frame 37]),
    panel("figures/video/wall_mvc_2.jpg", [MVC, frame 72]),
    columns: 3,
  ),
  caption: [A still image mixed-cloned onto a wall filmed by a panning camera under a moving
  light. The destination is tracked, so the handwriting stays attached to the bricks. Top:
  Poisson mixed cloning with the temporal prior. Bottom: MVC with the two-band potential of
  @sec:mvc and membrane averaging.],
) <fig:video-wall>

#{
  let r = json("data/video.json").wall_runs
  let get(b, t, soft) = r.find(x => x.blend == b and x.temporal == t and x.soft == soft)
  let hn = get("poisson", "none", false)
  let sn = get("poisson", "none", true)
  let hr = get("poisson", "regularized", false)
  let sr = get("poisson", "regularized", true)
  let mn = get("mvc", "none", false)
  let ma = get("mvc", "average", false)
  let less(a, b, key) = num((1 - b.at(key) / a.at(key)) * 100, d: 0) + "%"
  [*Mixed cloning in video.* @tab:video-wall compares the ways of mixed-cloning the
  handwriting of @fig:video-wall. *Soft mixing* (@eq:soft-weight) improves every temporal
  measure of Poisson mixed cloning. Frame by frame it lowers the correction flicker by
  #less(hn, sn, "flicker") and the warping error by #less(hn, sn, "warp"), and with the
  temporal prior by #less(hr, sr, "flicker") and #less(hr, sr, "warp"). The seam error also
  drops slightly. The reason is that the hard choice is unstable over time. As the light
  moves across the wall, edges where the ink and the mortar have similar strength flip from
  one image to the other between frames, which changes the correction abruptly. The soft
  weights follow the magnitudes continuously (@fig:video-soft-zoom). The cost is about
  #num(sr.ms - hr.ms, d: 0) ms per frame for computing the weights. With the potential of
  @sec:mvc, *MVC* also handles mixed cloning. Each frame's potential $g'_t$ takes the place
  of $g_t$, so membrane averaging and the blind post-process apply to $f_t - g'_t$
  unchanged. Visually, MVC gives the cleaner result on this clip: Poisson mixed cloning (hard
  choice, temporal prior) leaves dark smudges around the strokes that grow as the light
  moves across the wall, while the MVC frames of @fig:video-wall stay free of them. The
  warping error agrees frame by frame, where MVC reaches #num(mn.warp, d: 2) against
  #num(hn.warp, d: 2) (hard) and #num(sn.warp, d: 2) (soft) for Poisson. With temporal
  smoothing the order reverses: Poisson with the temporal prior and soft mixing reaches
  #num(sr.warp, d: 2), against #num(ma.warp, d: 2) for MVC with membrane averaging. MVC's
  flicker and seam error are measured against $g'_t$ rather than $g_t$, so they cannot be
  compared with the Poisson rows.]
}

#figure(
  {
    let names = (poisson: "Poisson", mvc: "MVC")
    let temporal = ("none": "frame by frame", average: "membrane averaging",
      regularized: "temporal prior")
    let rows = ()
    for x in json("data/video.json").wall_runs {
      let mixing = if x.blend == "mvc" { [potential $g'$] } else if x.soft { [soft, $k = 1$] } else { [hard] }
      let comparable = x.blend == "poisson"
      rows += (names.at(x.blend), mixing, temporal.at(x.temporal), num(x.ms, d: 1),
        if comparable { num(x.flicker, d: 2) } else { [—] }, num(x.warp, d: 2),
        if comparable { num(x.seam, d: 2) } else { [—] })
    }
    datatable(
      columns: (auto, auto, 1fr, auto, auto, auto, auto),
      align: (left, left, left, right, right, right, right),
      header: ([Blending], [Mixing], [Temporal strategy], [ms / \ frame], [Flicker],
        [Warping \ error], [Seam \ error]),
      ..rows,
    )
  },
  caption: [Mixed cloning of the handwriting onto the panning wall of @fig:video-wall
  (#json("data/video.json").frames frames). Measures as in @tab:video. Flicker and seam error
  are omitted for MVC, whose correction is relative to the potential $g'$.],
) <tab:video-wall>

#figure(
  panels(
    panel("figures/video/wall_zoom_hard.png", [hard choice]),
    panel("figures/video/wall_zoom_soft.png", [soft, $k = 1$]),
    columns: 2,
  ),
  caption: [Frame #(calc.floor(json("data/video.json").frames / 2) + 1) of the wall video
  (Poisson with the temporal prior, enlarged four times) where hard and soft mixing differ
  most. As in @fig:soft-zoom, the hard choice notches the strokes where they cross the
  mortar.],
) <fig:video-soft-zoom>

*The video editor.* `python -m gui --video` (or the *Video editor* button of the image editor,
@fig:gui-video) loads two clips or images. The user draws the selection on any source frame,
drags the patch on the destination, chooses the tracker, the placement, the blending method
with its solver (and, for mixed cloning, hard or soft mixing), and the temporal strategy with
its parameters, and processes the clip in the
background with a progress bar and cancellation. While editing, the current frame is
previewed live with the cached factorisation or coordinates. The result can be played and
compared with the destination and with cut and paste, and the statistics panel reports the
measures above.

#figure(
  image("figures/gui/video.png", width: 100%),
  caption: [The video editor on frame 41 of the demo: the tracked selection on the source
  (left), the result with the dashed patch (right), and the settings for tracking, placement,
  blending and temporal coherence.],
) <fig:gui-video>

*Limitations of the video extension.* The demo clips are synthesised from still photographs
by a virtual camera, so their motion is known exactly but simpler than real footage. Tracking
assumes the subject stays visible and moves rigidly (or smoothly, for the flow tracker).
Temporal smoothing of the correction trades flicker against lag: when the light changes
quickly, a smoothed membrane follows it late. We also do not optimise the blending boundary
over time as Chen et al. @chen2013 do, which would remove the cause of many corrections
rather than smoothing them.

= Limitations <sec:limitations>

*Colour shifts from large boundary mismatches.* The correction of @eq:correction spreads the
boundary mismatch over the whole region. When source and destination differ strongly along
$partial Omega$ the inserted object changes colour: a white rocket pasted with its blue sky
into deep space turns dim and golden (@fig:limitation). Mixed gradients help only partly and
let destination structure show through. Selecting tightly around the object, or blending the
correction, mitigates the effect.

*Clipping.* Adding the correction can push values outside [0, 255]. About 11% of the pixels of
$Omega$ saturate when the bright galaxy is inserted into the sky; clipping breaks
$Delta f = Delta g$ there (@tab:quality).

*Relative colour changes.* The colour-change tool imports *scaled gradients*, i.e. colour
*differences* with respect to the boundary. It works when the object differs strongly from its
surroundings in the modified channels (the paper's bright flower on dark leaves, our white
rocket on the night sky). If the boundary of $Omega$ lies on the object itself, as when the
whole space suit is selected, the boundary condition restores the original colour and almost
nothing changes (@fig:limitation, right).

*Edge-based tools.* Texture flattening is only as good as the edge detector; Canny thresholds
must be adapted to the image, and the per-channel choice of mixed cloning can produce slight
hue changes (an option chooses by colour magnitude instead).

#figure(
  panels(
    panel("figures/limitation/naive.jpg", [cut and paste]),
    panel("figures/limitation/seamless.jpg", [seamless]),
    panel("figures/limitation/mixed.jpg", [mixed]),
    panel("figures/color/suit_input.jpg", [suit selection]),
    panel("figures/color/suit_poisson.jpg", [Poisson recolouring]),
    panel("figures/color/suit_direct.jpg", [direct multiplication]),
    columns: (0.667fr,) * 3 + (1fr,) * 3,
  ),
  caption: [Limitations. Left: a large colour mismatch along $partial Omega$ changes the colour
  of the whole inserted object. Right: recolouring fails when $partial Omega$ lies on the object
  itself.],
) <fig:limitation>

= Conclusion

We implemented Poisson image editing as described by Pérez, Gangnet and Blake: the guided
interpolation framework, its discretisation into a sparse SPD system, the solvers used in the
paper and five others, and all editing tools of the paper, available both as a Python library
and as an interactive Qt editor. The derivations of @sec:gradient-domain
are confirmed by tests that check the exact consequences of the theory, and the experiments
show what the paper argues: Poisson editing removes seams without touching the destination
outside the selection, mixed gradients handle holes and nearby structure, and the same
machinery performs texture, illumination, colour and tiling edits. With multigrid the cost is
linear in the size of the region, and caching the factorisation makes interactive cloning
possible even in Python. For the rectangular regions of tiling and loose rectangular
selections, the sine-transform solver is exact and faster still, taking a fraction of the
time of any other solver. Mean-value coordinates reach visually identical results with no solve
at all and scale with the boundary length; in video, smoothing the correction along the
tracked motion reduces the flicker of per-frame cloning by about a quarter. The main limitations (colour shifts under large boundary mismatches
and the relative nature of gradient-domain colour edits) are inherent to the formulation.

#heading(numbering: none)[Data and code] <sec:data>

Apart from the glass of water, all images come from the scikit-image data set and are public
domain or CC0: the astronaut
and Hubble deep field (NASA), the rocket (SpaceX), the coffee cup and cat (CC0, R. Michetti and
S. van der Walt), and the brick, grass and gravel textures (CC0). The glass of water of
@fig:glass is "coffee-cup-water-glass" by Pixel.la Free Stock Photos (CC0, via Wikimedia
Commons), reduced to a quarter of its size. The handwriting and the orange wall used in
@tab:dst are the input images of Fig. 6 of Pérez et al. @perez2003, extracted from the
published paper for a direct comparison with its results; they are not freely licensed.

Repository link: https://github.com/gautambhetanabhotla/dip-project

#heading(numbering: none)[Individual contributions]

This was a pair programming and brainstorming effort, as a result of which the individual contributions
are not very well-defined. Overall, we have put in equal amounts of effort in.

There are some sections that we individually put more effort in:

== Bhuvi (2023112015)

- Implementing the different linear system solvers, and the Poisson solution
- Comparing their performances
- Implementing all the other tools in the paper (illumination changes, seamless tiling, etc.)

== Gautam (2023101032)

- Implementing mean value cloning
- Extending all the previous cloning techniques to video (including implementing object tracking)
- Building the photo and video editor GUIs

#bibliography("refs.bib", title: "References", style: "ieee")
