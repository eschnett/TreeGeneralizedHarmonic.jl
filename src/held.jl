# A held interior (step I2; `CODE.md`, "A held interior").
#
# Erik's question of 2026-10-30, whether the singularity can be subtracted,
# tested in the version that drives nothing: a **regular** reference hole — the
# smoothed Kerr-Schild state `u_s` ([`SmoothedKerrSchild`](@ref)) — held in place
# by its own residual as a **fixed source** confined inside the horizon,
#
#     ∂_t u = F_h(u) − S(x),      S = F(u_s) − ∂_t u_s ,
#
# with nothing clamped, relaxed or pasted. `S` vanishes where `u_s` is
# Kerr-Schild with its own source, so outside the ball the equations are vacuum
# GH with no target. What this file holds:
#
#   * `HeldInterior`, the `isbits` object a case carries in place of a layer:
#     the ball (its radius `ε`, its center's line), the kind of `S`, whether the
#     frozen gauge correction `ΔH` is on, and the rules its radii obey on a mesh.
#     Its kernel variant is `:none` — there is no core, no `r_1`, every mask is
#     `AllPoints` and the finder is unguarded.
#   * `HeldSource`, the case's algebraic source beside the **fixed field**: `ΔH_a`,
#     `∂_c ΔH_a` and `S`, 40 variables on a `G = 0` field set, read behind the
#     gauge-source kind `Val(:held)` only inside the ball — `H = H^{KS}(h) + ΔH`
#     in every kernel that reads `H`, and `−S` in the right-hand side.
#   * the sample (host-side, per block the ball meets), the discrete kind's one
#     evaluation, the refill of a moving ball, and the per-shell diagnostics the
#     screen's record reads (`held_diagnostics!`).
#
# The smoothed hole and the frozen correction are step I1's (its branch, which
# has not landed); `SmoothedKerrSchild` is in `initialdata.jl`, ported verbatim,
# and `ΔH` is I1's `frozen_correction_tuple` with the fixed source beside it.

# --- the interior ---------------------------------------------------------------

"""
    HeldInterior(T = Float64; ε = nothing, kind = :continuum, correction = true,
                 center = nothing, velocity = (0, 0, 0), window = 4, margin = 8,
                 ε_cells = 8)

The held interior of step I2 (`CODE.md`, "A held interior"): what a case carries
where a hole's layer would be, `GHCase(…; interior)` or
[`hole_case`](@ref)`(…; interior)`, which take no `r_0` and no `r_1` beside it.
The case's background must be a [`SmoothedKerrSchild`](@ref): it is the data, the
error reference and the Dirichlet data, and the reference the ball holds is the
same hole translated to the ball's center.

- `ε` is the ball's radius, the background's smoothing radius (`nothing`: read
  from it; a value must agree).
- `kind` is the fixed source `S`: `:continuum` (`S = F(u_s)` from the reference's
  exact derivatives, zero for `r ≥ ε`), `:discrete` (`S = χ F_h(u_s)`, the grid's
  own right-hand side of the reference, `χ = 1` inside `ε` falling `C²` to `0` at
  `ε + window·h`), or `:none` (no `S`: the smoothed data and `ΔH`, vacuum
  inside — the screen's H2).
- `correction` is the frozen gauge correction `ΔH = −Γ[g_s] − H^{KS}(h_s)`
  (step I1's item 2), zero for `r ≥ ε`.
- `center` and `velocity` are the ball's line `c(t) = c₀ + v t` (`nothing`: the
  hole's center). The fixed field is the reference's about `c`, re-sampled per
  piece of `h/(4|v|)` when it moves.
- `margin` and `ε_cells` are the rules' cells: `|c − c_hole| + r_S ≤ r_h,min −
  margin·h` and `ε ≥ ε_cells·h` ([`check_interior_radii`](@ref)), with `r_S` the
  radius the kernel reads the field inside: `ε`, or `ε + window·h` for the
  discrete kind.

`isbits`: a kernel argument (the `:none` kernel ignores it).
"""
struct HeldInterior{T,K}
    center::HoleCenter{T}    # the ball's line
    hole::HoleCenter{T}      # the hole's, the case's center (set by GHCase)
    ε::T                     # the ball's radius, the reference's smoothing radius
    correction::Bool         # ΔH on
    window::Int              # the discrete kind's window, in cells at the ball
    margin::Int
    ε_cells::Int
    r_h::T                   # the horizon's least radius (0: not a case's)
    M::T                     # the hole's mass (0: not a case's)
    given::Bool              # whether the ball's center was given (or is the hole's)
end

const HELD_KINDS = (:continuum, :discrete, :none)

function HeldInterior(::Type{T}=Float64; ε=nothing, kind::Symbol=:continuum,
                      correction::Bool=true, center=nothing,
                      velocity=(zero(T), zero(T), zero(T)), window::Integer=4,
                      margin::Integer=8, ε_cells::Integer=8) where {T}
    kind in HELD_KINDS || throw(ArgumentError(
        "the held interior's fixed source is :continuum (S = F(u_s), exact), " *
        ":discrete (S = χ F_h(u_s), the grid's own) or :none (no S), got :$kind."))
    ε === nothing || T(ε) > 0 || throw(ArgumentError(
        "the ball's radius ε is the smoothing radius and must be positive, got $ε."))
    window ≥ 1 && margin ≥ 1 && ε_cells ≥ 1 || throw(ArgumentError(
        "the held interior's cells are positive, got window = $window, margin = " *
        "$margin, ε_cells = $ε_cells."))
    c = center === nothing ? HoleCenter(T, (zero(T), zero(T), zero(T)), velocity) :
        HoleCenter(T, center, velocity)
    return HeldInterior{T,kind}(c, HoleCenter(T, (zero(T), zero(T), zero(T))),
                                ε === nothing ? zero(T) : T(ε), correction, Int(window),
                                Int(margin), Int(ε_cells), zero(T), zero(T),
                                center !== nothing)
end

held_kind(::HeldInterior{T,K}) where {T,K} = K

# What `GHCase` makes of the interior it is given: the ball about the case's own
# center unless one was given, with the background's smoothing radius, mass and
# horizon, and the refusals that need the case.
function held_case_interior(int::HeldInterior, c::HoleCenter, ::Type{T}; target,
                            refinement, background) where {T}
    int isa HeldInterior{T} || throw(ArgumentError(
        "a case's HeldInterior is stated in the case's own type $T, got a " *
        "$(typeof(int))."))
    target === nothing || throw(ArgumentError(
        "a held interior has no layer, so no layer target: leave `target = nothing`. " *
        "The ball holds the smoothed hole about its center by its residual."))
    refinement === nothing || throw(ArgumentError(
        "a held interior has no level floor for a refinement to keep, and none is " *
        "built (step I2 runs on frozen nested cubes): leave `refinement = nothing`."))
    background isa SmoothedKerrSchild || throw(ArgumentError(
        "a held interior holds the smoothed Kerr-Schild hole (step I2), and this " *
        "case's background is a $(typeof(background)): build it with " *
        "kerr_schild_case(; smoothing = ε), the data the ball's reference is."))
    ε = T(background.ε)
    (iszero(int.ε) || int.ε == ε) || throw(ArgumentError(
        "the held interior's ball has ε = $(int.ε) and the smoothed hole ε = $ε: the " *
        "ball is the smoothing radius, its reference the same hole about the ball's " *
        "center. Leave ε unset, or pass the background's."))
    K = held_kind(int)
    ball = int.given ? int.center : HoleCenter{T}(c.c0, int.center.v)
    return HeldInterior{T,K}(ball, c, ε, int.correction, int.window, int.margin,
                             int.ε_cells, T(horizon_min_radius(background)),
                             T(hole_mass(background)), true)
end

interior_variant(::HeldInterior) = :none

# The radius about the **ball's** center: the range projection's gate (H10) and
# the drift band are about it.
@inline function interior_radius(int::HeldInterior, t, x)
    c = center_at(int.center, t)
    d1 = x[1] - c[1]
    d2 = x[2] - c[2]
    d3 = x[3] - c[3]
    return sqrt(d1 * d1 + d2 * d2 + d3 * d3)
end

# No layer, no core: every point is evolved and nothing is pasted. "In the
# layer" is the ball, so that the record's `residual` — the error kernel's L∞
# where `in_layer` holds — is `‖δ‖_∞ = ‖u − u_s‖_∞` in the ball (proposed in
# step I2).
@inline in_layer(int::HeldInterior, t, x) = interior_radius(int, t, x) < int.ε
interior_mask(::HeldInterior, t) = AllPoints()
@inline core_position(::HeldInterior, t, x) = x
@inline outside_all(::HeldInterior, t, x) = true
layer_mask(int::HeldInterior{T}, t) where {T} =
    ShellMask{T}(center_at(int.center, t), zero(T), int.ε)
shell_mask(int::HeldInterior{T}, t, width) where {T} =
    ShellMask{T}(center_at(int.center, t), int.ε, int.ε + T(width))

# There is no layer rate; `chunk_interior` leaves the interior as it is.
with_ρ_max(int::HeldInterior, ρ) = int
interior_ρ_max(::HeldInterior) = 0

# The drift shell: from the horizon's least radius to its largest plus `M/4`
# (the first shell outside the horizon at `a = 0`), about the ball's center.
function horizon_shell(case::GHCase{T}, int::HeldInterior) where {T}
    lo = T(horizon_min_radius(case.background))
    hi = T(horizon_max_radius(case.background)) + int.M / 4
    return (lo, hi)
end

# The coarsest spacing of the blocks meeting the ball `|x − c| ≤ R`.
function _ball_spacing(forest::Forest{3}, c, R, ::Type{T}) where {T}
    h = zero(T)
    n = 0
    for k in forest.leaves
        _box_meets_ball(block_extent(T, forest, k), c, R) || continue
        h = max(h, spacing(T, forest, k))
        n += 1
    end
    return h, n
end

"""
    held_radius(forest, interior; t = 0) -> (r_S, h)

The radius the kernel reads the fixed field inside, `r_S`, and the spacing `h`
it is stated in — the coarsest of the blocks meeting the ball `ε` about the
ball's center at `t`: `r_S = ε` for the continuum kind and the one without `S`,
`ε + window·h` for the discrete kind, whose window falls from `1` at `ε` to `0`
at `r_S` (step I2).
"""
function held_radius(forest::Forest{3}, int::HeldInterior{T,K}; t=zero(T)) where {T,K}
    h, n = _ball_spacing(forest, center_at(int.center, T(t)), int.ε, T)
    n > 0 || throw(ArgumentError(
        "no block of this forest meets the held interior's ball ε = $(int.ε) about " *
        "$(center_at(int.center, T(t)))."))
    r_S = K === :discrete ? int.ε + int.window * h : int.ε
    return (r_S=r_S, h=h)
end

"""
    check_interior_radii(forest, interior::HeldInterior, background, G; t = 0)

Step I2's two rules, in place of the layer's (`CODE.md`, "A held interior"):

    |c − c_hole| + r_S ≤ r_h,min − margin · h     (margin = 8)
    ε                  ≥ ε_cells · h_ε            (ε_cells = 8)

`h` is the coarsest spacing of the blocks meeting the horizon's ball `r_h,min`
about the hole, `h_ε` that of the blocks meeting the ball `ε`. The first keeps
everything the fixed field does eight cells inside the horizon — `e^{−3.2}` to
`e^{−4.1}` at step 8a's leak per cell, before the ball's own depth is counted —
and with it the discrete kind's window, which must not reach the horizon (where
`F_h` of Kerr-Schild is the grid's truncation error, and subtracting it would
make the exterior exact by construction). The second is the ring rule's eight
cells across the reference's own scale. It throws, as the layer's checks do.
"""
function check_interior_radii(forest::Forest{3}, int::HeldInterior{T}, background,
                              G::Integer; t=zero(T), center=nothing) where {T}
    int.margin ≥ G + 1 || throw(ArgumentError(
        "the held interior's margin is $(int.margin) cells but the ghost width is " *
        "G = $G: the ball has to be a whole stencil inside the horizon, margin ≥ " *
        "G + 1 = $(G + 1)."))
    int.r_h > 0 || throw(ArgumentError(
        "this held interior was not built by a case, so it has no horizon to hold " *
        "its ball against: pass it to GHCase or hole_case, which read r_h,min from " *
        "the background."))
    c = center_at(int.center, T(t))
    ch = center_at(int.hole, T(t))
    off = sqrt(sum(abs2, c - ch))
    rs = held_radius(forest, int; t=t)
    h, nb = _ball_spacing(forest, ch, int.r_h, T)
    nb > 0 || throw(ArgumentError(
        "no block of this forest meets the horizon's ball r_h,min = $(int.r_h) about " *
        "$ch."))
    allowed = int.r_h - int.margin * h
    off + rs.r_S ≤ allowed || throw(ArgumentError(
        "the held interior's ball is not far enough inside the horizon: its center " *
        "is $off from the hole's and it reads the fixed field to r_S = $(rs.r_S), " *
        "but the horizon's least radius is r_h,min = $(int.r_h) and the blocks there " *
        "have h = $h, so step I2's |c − c_hole| + r_S ≤ r_h,min − $(int.margin) h " *
        "allows at most $allowed. Refine around the hole, shrink the smoothing " *
        "radius or move the ball toward the hole."))
    int.ε ≥ int.ε_cells * rs.h || throw(ArgumentError(
        "the held interior's ball is not resolved: ε = $(int.ε) at h = $(rs.h), and " *
        "step I2's rule is ε ≥ $(int.ε_cells) h = $(int.ε_cells * rs.h) — eight " *
        "cells across the reference's own scale. Refine around the hole or smooth " *
        "over a larger ε."))
    return (h=h, h_ε=rs.h, r_S=rs.r_S, offset=off, allowed=allowed)
end

"""
    check_bounds_gate(forest, interior::HeldInterior, bounds, q; t = 0)

The held interior's gate rule (step I2, for the screen's H10, I1's guard): the
gate is a radius about the ball's center, and `|c − c_hole| + r_gate ≤ r_h,min −
margin·h`, as the ball's own rule.
"""
function check_bounds_gate(forest::Forest{3}, int::HeldInterior{T},
                           bounds::StateBounds{T}, q::Integer; t=zero(T)) where {T}
    c = center_at(int.center, T(t))
    ch = center_at(int.hole, T(t))
    off = sqrt(sum(abs2, c - ch))
    h, nb = _ball_spacing(forest, ch, int.r_h, T)
    nb > 0 || throw(ArgumentError(
        "no block of this forest meets the horizon's ball r_h,min = $(int.r_h)."))
    allowed = int.r_h - int.margin * h
    off + bounds.r_gate ≤ allowed || throw(ArgumentError(
        "the range projection's gate is too close to the horizon: r_gate = " *
        "$(bounds.r_gate) about the ball's center, $off from the hole's, with the " *
        "horizon's least radius r_h,min = $(int.r_h) at h = $h, and step I2's rule is " *
        "|c − c_hole| + r_gate ≤ r_h,min − $(int.margin) h = $allowed."))
    return (h=h, allowed=allowed)
end

check_case_bounds(::Nothing, ::HeldInterior, ::Type) = nothing
function check_case_bounds(bd::StateBounds, ::HeldInterior, ::Type{T}) where {T}
    bd isa StateBounds{T} || throw(ArgumentError(
        "a case's bounds are a StateBounds{$T} or `nothing`, got a $(typeof(bd))."))
    return nothing
end

_apply_bounds!(bd::StateBounds, int::HeldInterior, p, u, t) =
    _apply_bounds_kernel!(bd, int, p, u, t)

"""
    held_bounds(T = Float64; r_gate, M = 1)

Step I1's guard for the held interior's H10: `α ∈ [10⁻³, 2]`, `λ(γ) ∈ [10⁻³,
10³]`, `|β| ≤ 3`, `max |(α/√γ)Π| ≤ 100/M`, gated at `r_gate` about the ball's
center — I1's `layerfree_bounds`, which catch a state about to stop being a metric
or to break the step, and never shape a healthy one.
"""
held_bounds(::Type{T}=Float64; r_gate, M=1) where {T} =
    StateBounds{T}(T(1 // 1000), T(2), T(1 // 1000), T(1000), T(3), T(100) / T(M),
                   T(r_gate))

# --- the ball's γ0 (the screen's H7, H8) ------------------------------------------

"""
    BallDamping(base; center, r_in, r_out, factor)

A constraint-damping profile that is `base` outside `r_out` and `factor` times
`base` inside `r_in` about `center`, blended `C²` by the quintic
[`smoothstep`](@ref) between (added in step I2, for the screen's H7 and H8: `γ0`
in the ball `4×` the Gaussian's, and `0`). Exactly `base` for `r ≥ r_out`,
through a branch. `isbits`.
"""
struct BallDamping{B,T}
    base::B
    center::HoleCenter{T}
    r_in::T
    r_out::T
    factor::T
end

function BallDamping(base; center, r_in, r_out, factor)
    T = typeof(first(damping_bounds(base)))
    T(factor) ≥ 0 || throw(ArgumentError("the ball's γ0 factor is ≥ 0, got $factor."))
    0 < T(r_in) < T(r_out) || throw(ArgumentError(
        "the ball's γ0 blends from r_in to r_out, 0 < r_in < r_out, got $r_in, $r_out."))
    c = center isa HoleCenter ? center : HoleCenter(T, center)
    return BallDamping{typeof(base),T}(base, c, T(r_in), T(r_out), T(factor))
end

@inline function damping_rate(d::BallDamping{B,T}, t, x) where {B,T}
    g = damping_rate(d.base, t, x)
    c = center_at(d.center, t)
    d1 = x[1] - c[1]
    d2 = x[2] - c[2]
    d3 = x[3] - c[3]
    r = sqrt(d1 * d1 + d2 * d2 + d3 * d3)
    r ≥ d.r_out && return g
    χ = one(T) - smoothstep((r - d.r_in) / (d.r_out - d.r_in))
    return g * (one(T) + (d.factor - one(T)) * χ)
end

function damping_bounds(d::BallDamping)
    lo, hi = damping_bounds(d.base)
    return (min(lo, d.factor * lo), max(hi, d.factor * hi))
end

# --- the fixed field ------------------------------------------------------------

"""
    held_reference(background, c) -> metric

The reference the ball holds: the smoothed hole translated to the ball's center
`c` — the background itself where `c` is the origin, bit for bit.
"""
held_reference(bg::SmoothedKerrSchild{T}, c) where {T} =
    all(iszero, c) ? bg :
    SpacetimeMetrics.translate(bg, SVector{4,T}(zero(T), T(c[1]), T(c[2]), T(c[3])))

"""
    held_state_derivatives(metric, t, x) -> (; h, Π, ∂h, ∂Π, ∂∂h, ∂ₜh)

The packed state of `metric` at `(t, x)` and every spatial derivative the
expanded right-hand side reads, exactly (step I2): `h`, `Π` as
[`background_state`](@ref) forms them, `∂_i h`, `∂_i Π`, the six `∂_i∂_j h`
(`xx, xy, xz, yy, yz, zz`) and `∂_t h`, from one `ddmetric` pass. `∂_j Π` is the
chain rule of `Π_ab = V^μ ∂_μ g_ab` with `V^μ = √γ n^μ = −√(−g) g^{tμ}`:

    ∂_j V^μ = −√(−g) (½ tr(g⁻¹∂_j g) g^{tμ} − (g⁻¹ ∂_j g g⁻¹)^{tμ}) ,
    ∂_j Π_ab = ∂_j V^μ ∂_μ g_ab + V^μ ∂_j∂_μ g_ab .
"""
function held_state_derivatives(bg, t, x)
    D = typeof(x[1])
    p = SVector{4,D}(D(t), x[1], x[2], x[3])
    g, dg, ddg = SpacetimeMetrics.ddmetric(bg, p)
    h = pack_g(g)
    sl(c) = pack_sym(SMatrix{4,4,D}(dg[a, b, c] for a in 1:4, b in 1:4))
    ∂ₜh = sl(1)
    ∂h = (sl(2), sl(3), sl(4))
    sl2(c, d) = pack_sym(SMatrix{4,4,D}(ddg[a, b, c, d] for a in 1:4, b in 1:4))
    ∂∂h = (sl2(2, 2), sl2(2, 3), sl2(2, 4), sl2(3, 3), sl2(3, 4), sl2(4, 4))
    _, _, α, β, _, sqrtγ = metric_quantities(_sym4(h))
    Π = (sqrtγ / α) * (∂ₜh - β[1] * ∂h[1] - β[2] * ∂h[2] - β[3] * ∂h[3])
    gu = inv(g)
    sg = sqrt(-det(g))
    V = SVector{4,D}(-sg * gu[1, 1], -sg * gu[1, 2], -sg * gu[1, 3], -sg * gu[1, 4])
    ∂Π = ntuple(Val(3)) do j
        dgj = SMatrix{4,4,D}(dg[a, b, j + 1] for a in 1:4, b in 1:4)
        A = gu * dgj * gu
        trj = sum(gu .* dgj)
        dV = SVector{4,D}(ntuple(μ -> -sg * (trj / 2 * gu[1, μ] - A[1, μ]), Val(4)))
        M = SMatrix{4,4,D}(sum(dV[μ] * dg[a, b, μ] + V[μ] * ddg[a, b, j + 1, μ]
                               for μ in 1:4) for a in 1:4, b in 1:4)
        pack_sym(M)
    end
    return (; h, Π, ∂h, ∂Π, ∂∂h, ∂ₜh)
end

"""
    held_tuple(reference, src, damping, γ2, t, x, c, ε, r_S, ::Val{kind}, correction)
        -> NTuple{40}

The fixed field at `x` (step I2): `ΔH_b` (1:4), `∂_a ΔH_b` (5:20, the sampled
source's packing, [`gauge_tuple`](@ref)) and `S` (21:40, the `h` rows then the
`Π` rows), the reference's about the ball's center `c`:

- `ΔH = −Γ[g_s] − H(h_s)` with `H` the case's algebraic source `src` at `t`
  (step I1's frozen correction) where `correction`, **exactly zero for
  `|x − c| ≥ ε` through a branch**;
- the continuum `S = F(u_s)`, the expanded right-hand side
  ([`gh_node_rhs_expanded`](@ref)) of the reference's exact state and derivatives
  ([`held_state_derivatives`](@ref)) under `H = H(h_s) + ΔH` and the case's
  damping, **exactly zero for `|x − c| ≥ ε`** — its `h` rows are `∂_t h_s`, zero
  to roundoff;
- zero for the discrete kind (filled afterwards from one evaluation,
  [`held_discrete!`](@ref)) and for `:none`.

Everything is zero for `|x − c| ≥ r_S` without a pass.
"""
function held_tuple(bg, src, damping, γ2, t, x, c, ε, r_S, ::Val{K},
                    correction::Bool) where {K}
    D = typeof(x[1])
    d1 = x[1] - c[1]
    d2 = x[2] - c[2]
    d3 = x[3] - c[3]
    r2 = d1 * d1 + d2 * d2 + d3 * d3
    z40 = @ntuple 40 k -> zero(D)
    r2 < r_S * r_S || return z40
    inball = r2 < ε * ε
    inball || return z40
    s = held_state_derivatives(bg, t, x)
    Hk, dHk = algebraic_gauge_source(effective_source(src, t), (x[1], x[2], x[3]), t,
                                     s.h, s.∂ₜh, s.∂h)
    ΔH, dΔH = if correction
        p = SVector{4,D}(D(t), x[1], x[2], x[3])
        Hs, dHs = gauge_source_grad(bg, p)
        Hs - Hk, dHs - dHk
    else
        zero(SVector{4,D}), zero(SMatrix{4,4,D})
    end
    Sh, SΠ = if K === :continuum
        gh_node_rhs_expanded(s.h, s.Π, s.∂h, s.∂Π, s.∂∂h, Hk + ΔH, dHk + dΔH,
                             D(damping_rate(damping, t, x)), D(γ2))
    else
        zero(SVector{NC,D}), zero(SVector{NC,D})
    end
    return (Tuple(ΔH)..., Tuple(dΔH)..., Tuple(Sh)..., Tuple(SΠ)...)
end

"""
    HeldSource(src, fs, ball)

What a held problem's `Hsrc` holds (step I2): the case's algebraic source `src`
beside the fixed field `fs` — a `G = 0` field set of 40 variables, `ΔH`, `∂ΔH`
and `S` — and `ball = (c₁, c₂, c₃, r_S)`, the ball the kernels read it inside.
A launch is handed `(effective_source(src, t), fs.work, ball)`
([`gauge_work`](@ref)); `Val(:held)` adds `ΔH` to the closed form in every kernel
that reads `H` and subtracts `S` in the right-hand side, only inside the ball,
through a branch. Mutable so that a moving ball's refill ([`held_refill!`](@ref))
changes the ball in the problem the integrator holds.

**Why the gauge-source `Val`, not a seventh** (proposed in step I2): `ΔH` is part
of `H`, and every kernel that reads `H` — the right-hand side, the gauge
constraint, the ADM monitor — must read it, which the gauge-source kind already
reaches; I1's `Val(:corrected)` is the same choice for `ΔH` alone. Inside the
right-hand side `S` is subtracted after the source is formed
([`held_source_term`](@ref)), so a point outside the ball is the `:algebraic`
kernel's arithmetic, value for value.
"""
mutable struct HeldSource{S,F,T}
    src::S
    fs::F
    ball::SVector{4,T}
    refills::Int
    refill_seconds::Float64
end

HeldSource(src, fs, ball) = HeldSource(src, fs, ball, 0, 0.0)

gauge_work(h::HeldSource, t) = (effective_source(h.src, t), h.fs.work, h.ball)

# The lanes read the field `W` points at a time and the closed form as it is.
@inline lanes(::Val{W}, c::Tuple{AlgebraicGaugeSource,Any,SVector{4}}) where {W} =
    (c[1], lanes(Val(W), c[2]), c[3])

@inline _any_lane(c::Bool) = c
@inline _any_lane(c::Vec{W,Bool}) where {W} = any(c)

@inline function _in_held_ball(::Type{T}, s, x) where {T}
    d1 = x[1] - T(s[1])
    d2 = x[2] - T(s[2])
    d3 = x[3] - T(s[3])
    return _any_lane(d1 * d1 + d2 * d2 + d3 * d3 < T(s[4] * s[4]))
end

@inline function gauge_source(::Type{T}, Hwork::Tuple, idx, b, ::Val{:held}, x, t, h,
                              ∂ₜh, ∂h) where {T}
    H, dH = algebraic_gauge_source(Hwork[1], x, t, h, ∂ₜh, ∂h)
    inside = _in_held_ball(T, Hwork[3], x)
    # `ΔH` only inside the ball, through a branch: outside it the closed form as
    # it is, bit for bit. On lanes a group with any lane inside reads it for all
    # of them; the field is zero outside.
    return if inside
        ΔH, dΔH = gauge_at(T, Hwork[2], idx, b, Val(true))
        (H + ΔH, dH + dΔH)
    else
        (H, dH)
    end
end

"""
    held_source_term(T, Hwork, idx, b, ::Val{kind}, x, ∂ₜh, msrc) -> (∂ₜh, msrc)

The fixed source's term in the right-hand side (step I2): for `Val(:held)`,
inside the ball, `∂ₜh − S_h` and `msrc − S_Π` — `msrc` is the source term each
`∂ₜΠ` component adds — read from the field's slots 21:40; outside the ball, and
for every other kind, the two as they came, the same objects. Called once per
point by [`gh_rhs_head`](@ref) after the source is formed, so the source sees the
unmodified `∂ₜh`, as the reference's `F` was formed.
"""
@inline held_source_term(::Type{T}, Hwork, idx, b, ::Val{K}, x, ∂ₜh,
                         msrc) where {T,K} = (∂ₜh, msrc)

@inline function held_source_term(::Type{T}, Hwork::Tuple, idx, b, ::Val{:held}, x, ∂ₜh,
                                  msrc) where {T}
    inside = _in_held_ball(T, Hwork[3], x)
    return if inside
        F = Hwork[2]
        Sh = SVector{NC,T}(@ntuple 10 v -> F[idx..., 20 + v, b])
        SΠ = SVector{NC,T}(@ntuple 10 v -> F[idx..., 30 + v, b])
        (∂ₜh - Sh, msrc - SΠ)
    else
        (∂ₜh, msrc)
    end
end

"""
    held_source(case, interior, U, t) -> HeldSource

The fixed field of a held problem at `t`, on `U`'s forest and backend (step I2):
a 40-variable `G = 0` field set, zero everywhere, filled on the host per block the
ball meets ([`fill_held!`](@ref)) and copied block by block to the backend. The
discrete kind's `S` is filled afterwards from one evaluation, once the problem
exists ([`held_discrete!`](@ref)).
"""
function held_source(case::GHCase{T}, int::HeldInterior, U::FieldSet, t) where {T}
    case.gauge isa AlgebraicGaugeSource || throw(ArgumentError(
        "a held interior's exterior gauge is the case's algebraic Kerr-Schild source " *
        "(step I2), and this case has $(case.gauge === nothing ? "the sampled source" :
                                         typeof(case.gauge)): build it with " *
        "gauge_source = :algebraic."))
    fs = FieldSet{T}(U.forest, 4NC; G=0, centering=U.centering,
                     parity=even_parity(U.forest, 4NC),
                     rotation=identity_rotation(U.forest, 4NC),
                     backend=get_backend(U.work))
    hs = HeldSource(case.gauge, fs, SVector{4,T}(0, 0, 0, 0))
    fill_held!(hs, case, int, T(t))
    return hs
end

"""
    fill_held!(hs::HeldSource, case, interior, t) -> hs

Sample the fixed field about the ball's center `c(t)` (step I2): zero everywhere,
then [`held_tuple`](@ref) at every owned point of each block that meets the ball
`r_S`, on the host, copied to the field set's backend one block's slab at a time —
the field is nonzero on a few blocks, and the nested dual pass of `ddmetric` and
`gauge_source_grad` is host work. Sets `hs.ball` to `(c, r_S)` and counts the
refill and its wall time.
"""
function fill_held!(hs::HeldSource, case::GHCase{T}, int::HeldInterior{T,K},
                    t) where {T,K}
    t0 = time()
    fs = hs.fs
    forest = fs.forest
    c = SVector{3,T}(center_at(int.center, T(t)))
    rs = held_radius(forest, int; t=t)
    ref = held_reference(case.background, c)
    fill!(fs.work, zero(T))
    origins = block_origins(forest, T)
    spacings = block_spacings(forest, T)
    sz = size(fs.work)
    slab = prod(sz[1:4])
    N = forest.N
    buf = zeros(T, sz[1:4]...)
    for b in 1:nblocks(fs)
        o, hb = origins[b], spacings[b]
        gap = zero(T)
        for d in 1:3
            g = c[d] < o[d] ? o[d] - c[d] : c[d] > o[d] + N * hb ? c[d] - o[d] - N * hb :
                zero(T)
            gap += g * g
        end
        gap < rs.r_S * rs.r_S || continue
        fill!(buf, zero(T))
        for k in 1:N, j in 1:N, i in 1:N
            x = point_position(origins, spacings, b, (i, j, k))
            vals = held_tuple(ref, hs.src, case.γ0, case.γ2, T(t), x, c, int.ε, rs.r_S,
                              Val(K), int.correction)
            for v in 1:(4NC)
                buf[i, j, k, v] = vals[v]
            end
        end
        copyto!(fs.work, (b - 1) * slab + 1, vec(buf), 1, slab)
    end
    hs.ball = SVector{4,T}(c[1], c[2], c[3], rs.r_S)
    hs.refills += 1
    hs.refill_seconds += time() - t0
    return hs
end

@kernel function held_window_kernel!(F, @Const(du), @Const(origins), @Const(spacings),
                                     ball, ε)
    I = @index(Global, NTuple)
    b = I[4]
    inner = (I[1], I[2], I[3])
    T = eltype(F)
    x = point_position(origins, spacings, b, I)
    d1 = x[1] - ball[1]
    d2 = x[2] - ball[2]
    d3 = x[3] - ball[3]
    r = sqrt(d1 * d1 + d2 * d2 + d3 * d3)
    χ = r ≤ ε ? one(T) : r ≥ ball[4] ? zero(T) :
        one(T) - smoothstep((r - ε) / (ball[4] - ε))
    for v in 1:(2NC)
        F[inner..., 2NC + v, b] = iszero(χ) ? zero(T) : χ * du[inner..., v, b]
    end
end

"""
    held_discrete!(p::GHProblem, interior, t) -> p

The discrete kind's `S = χ(r) F_h(u_s)` (step I2): the reference's state about the
ball's center written into the working array, gathered, one right-hand side with
the field's `S` slots zero, and `χ` times it into them — `χ = 1` for `r ≤ ε`,
falling `C²` to `0` at `r_S = ε + window·h`. `u_s` is then a fixed point of the
discrete system inside `ε` to roundoff. **The working array is overwritten and
restored**: a problem is built after a regrid before the state is gathered.
"""
function held_discrete!(p, int::HeldInterior, t)
    T = eltype(p.U.work)
    hs = p.Hsrc
    U = p.U
    c = SVector{3,T}(hs.ball[1], hs.ball[2], hs.ball[3])
    ref = held_reference(p.case.background, c)
    w0 = copy(U.work)
    # The time as a value: a callback that captured `T` would not be a kernel
    # argument on a device (`CLAUDE.md`, "A callback must capture no `Type`").
    tt = T(t)
    fill_by_coordinates!(AllVariables(x -> state_tuple(ref, tt, x)), U)
    us = statevector(U)
    gather!(us, U)
    du = similar(us)
    gh_rhs!(du, us, p, T(t))
    map_blocks!(held_window_kernel!, hs.fs, hs.fs.work, statearray(du, U), p.origins,
                p.spacings, hs.ball, int.ε)
    copyto!(U.work, w0)
    return p
end

"""
    held_refill!(p::GHProblem, t) -> p

A moving ball's refill at `t` (step I2, the screen's Q7): the fixed field sampled
again about `c(t)` into the problem's own field set, the ball moved with it. The
driver calls it at each piece's midpoint, pieces of `h/(4|ċ|)`, as a moving
`:fitted` target's cache is refilled.
"""
function held_refill!(p, t)
    int = p.interior
    held_kind(int) === :discrete && throw(ArgumentError(
        "a moving held ball refills its fixed field per piece, and the discrete " *
        "kind's S is one right-hand side of the reference, which a refill would " *
        "repeat every piece: move the continuum kind."))
    fill_held!(p.Hsrc, p.case, int, eltype(p.U.work)(t))
    return p
end

"""
    held_moving(interior) -> Bool

Whether a held ball moves (`velocity ≠ 0`), so that the driver refills its field
per piece.
"""
held_moving(int::HeldInterior) = any(!iszero, int.center.v)
held_moving(int) = false

# --- the screen's per-shell diagnostics (step I1's, without the volume) ----------

const HD_ROUGH = 1        # the largest undivided sixth difference of any variable
const HD_STAT = 2         # |∂_t h|, the `h` part of the right-hand side
const HD_ALPHA = 3        # the lapse
const HD_LAMBDA = 4       # the largest eigenvalue of γ_ij
const HD_NAUX = 4

"""
    held_aux(p) -> FieldSet

The `G = 0` field set of `HD_NAUX` variables [`held_diagnostics!`](@ref) writes
into, on `p`'s forest and backend (step I2). A caller makes one per mesh.
"""
held_aux(p) = FieldSet{eltype(p.U.work)}(p.U.forest, HD_NAUX; G=0,
                                         centering=p.U.centering,
                                         parity=even_parity(p.U.forest, HD_NAUX),
                                         rotation=identity_rotation(p.U.forest,
                                                                    HD_NAUX),
                                         backend=get_backend(p.U.work))

@kernel function held_diag_kernel!(aux, @Const(work), @Const(du), ::Val{G},
                                   ::Val{q}) where {G,q}
    I = @index(Global, NTuple)
    b = I[4]
    inner = (I[1], I[2], I[3])
    T = eltype(aux)
    st, sv, sb = work_strides(work)
    var = 1 + (b - 1) * sb +
          (I[1] + G[1] - 1) * st[1] + (I[2] + G[2] - 1) * st[2] +
          (I[3] + G[3] - 1) * st[3]
    wD = dissipation_weights(T, dissipation_rank(Val(q)))
    rough = zero(T)
    for v in 1:(2 * NC)
        bv = var + (v - 1) * sv
        rough = max(rough, abs(axis_stencil(wD, work, bv, st[1])),
                    abs(axis_stencil(wD, work, bv, st[2])),
                    abs(axis_stencil(wD, work, bv, st[3])))
    end
    stat2 = zero(T)
    for v in 1:NC
        stat2 += du[inner..., v, b] * du[inner..., v, b]
    end
    hv = SVector{NC,T}(@ntuple 10 v -> (@inbounds work[var + (v - 1) * sv]))
    s = _adm_split(_sym4(hv))
    α = !(s.detγ > zero(T)) ? floatmax(T) :
        s.α² ≥ zero(T) ? sqrt(s.α²) : -sqrt(-s.α²)
    γ11, γ12, γ13, γ22, γ23, γ33 = s.γ
    λ, _ = sym_eigen3(SMatrix{3,3,T}(γ11, γ12, γ13, γ12, γ22, γ23, γ13, γ23, γ33))
    aux[inner..., HD_ROUGH, b] = rough
    aux[inner..., HD_STAT, b] = sqrt(stat2)
    aux[inner..., HD_ALPHA, b] = α
    aux[inner..., HD_LAMBDA, b] = max(λ[1], λ[2], λ[3])
end

struct HeldShellFold{T,NS}
    center::SVector{3,T}
    edges::NTuple{NS,Tuple{T,T}}
end

@inline _hd_bin(::Type{T}) where {T} =
    (n=Sum(zero(T)), stat2=Sum(zero(T)), stat=Max(zero(T)), α=Min(floatmax(T)),
     λ=Max(zero(T)), rough=Max(zero(T)))

@inline function (f::HeldShellFold{T,NS})(acc, p) where {T,NS}
    u = p.u
    q = (n=Sum(one(T)), stat2=Sum(u[HD_STAT] * u[HD_STAT]), stat=Max(u[HD_STAT]),
         α=Min(u[HD_ALPHA]), λ=Max(u[HD_LAMBDA]), rough=Max(u[HD_ROUGH]))
    k = sum(ntuple(i -> is_evolved(ShellMask(f.center, f.edges[i]...), p.x) ? i : 0,
                   Val(NS)); init=0)
    return addto(acc, k, q)
end

"""
    held_diagnostics!(aux, du, p, u, t; edges, center) -> Vector{NamedTuple}

The held screen's per-shell rows (step I2, from step I1's
`layerfree_diagnostics!`): the right-hand side of `u` into `du` (which fills the
ghosts), one kernel into `aux` and one fold, binned into the shells `edges[k] ≤ r
< edges[k + 1]` about `center`. Each shell's row holds its point count, the L2 and
L∞ of `|∂_t h|` (the `h` part of the right-hand side: stationarity), the least
lapse, the largest eigenvalue of `γ_ij` and the largest undivided sixth difference
of any variable along any axis — TreeBSSN's roughness, the Kreiss–Oliger operator
of `q = 4` without its `ε/h`: `O(h⁶)` on smooth data, so the grid-scale part.
"""
function held_diagnostics!(aux, du, p, u, t; edges, center)
    T = eltype(p.U.work)
    gh_rhs!(du, u, p, T(t))
    map_blocks!(held_diag_kernel!, aux, aux.work, p.U.work, statearray(du, p.U),
                p.valG, p.valq)
    e = [T(x) for x in edges]
    NS = length(e) - 1
    bands = ntuple(i -> (e[i], e[i + 1]), NS)
    f = HeldShellFold{T,NS}(SVector{3,T}(center), bands)
    r = mesh_fold(f, TreeAMR.combine, ntuple(_ -> _hd_bin(T), NS), aux;
                  vars=1:HD_NAUX)
    return [let b = r[i], n = b.n.value
                (points=n, stat_l2=n > 0 ? sqrt(b.stat2.value / n) : zero(T),
                 stat_linf=b.stat.value, α_min=b.α.value, λ_max=b.λ.value,
                 rough=b.rough.value)
            end for i in 1:NS]
end

# The record's rows of a held problem (step I2): the ball's center and radius at
# the row, and the field's refills so far and their wall time — what a moving
# ball's refill costs (the screen's Q7). Nothing for any other problem.
held_rows(p) = p.Hsrc isa HeldSource ?
               (held_center=(tofloat64(p.Hsrc.ball[1]), tofloat64(p.Hsrc.ball[2]),
                             tofloat64(p.Hsrc.ball[3])),
                held_r_S=tofloat64(p.Hsrc.ball[4]), held_refills=p.Hsrc.refills,
                held_refill_seconds=p.Hsrc.refill_seconds) : (;)
