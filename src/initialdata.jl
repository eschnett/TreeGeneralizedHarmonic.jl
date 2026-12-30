# The backgrounds, the case they are wrapped in, and the one place where
# `SpacetimeMetrics`' derivative index convention is converted into
# GHSO2's.
#
# `CODE.md`, "Initial data and backgrounds": every case is a **background
# plus parameters**, and the same object supplies the initial data, the
# Dirichlet data, the error reference, the gauge source where there is
# one, and — from step 5 — the interior's `u_exact` and the hole's
# analytic trajectory. There is no separate "initial data" object and
# never a stored copy of the exact solution: it is a function of `(t, x)`
# and is evaluated where it is needed.
#
# **The conversion.** `SpacetimeMetrics.dmetric` returns
# `dg[a, b, c] = ∂_c g_ab`, the derivative axis *last*; GHSO2's pointwise
# algebra, which `pointwise.jl` ports, uses `dg[a, b, c] = ∂_a g_bc`, the
# derivative axis *first*. `CLAUDE.md` says what mixing them costs: a
# solution that looks right in Minkowski and is wrong everywhere else.
# [`background_state`](@ref) is the one function that converts, and
# `test/initialdata_tests.jl` checks it against an independent spelling
# rather than against itself.
#
# **`Π` is not `∂_t h`.** The evolved momentum is the densitised,
# Lie-advected derivative along the normal,
# `Π_ab = (√γ/α)(∂_t − β^i ∂_i) g_ab`. The first evolution equation,
# `∂_t h_ab = β^i ∂_i h_ab + (α/√γ) Π_ab`, is what a state built from
# `∂_t g` alone would silently be; the two agree only where the shift
# vanishes and `α = √γ`.

"""
    GHCase(T = Float64, background; box, periodic, reflecting = none,
           rotating = nothing,
           ε_KO, γ0, γ2, center = (0, 0, 0), velocity = the background's,
           interior = nothing,
           r_0 = 0, r_1 = 0, margin = 8, w_ramp = 1//2, ρ_ramp = 1//2,
           target = nothing, refinement = nothing, horizon = nothing,
           bounds = nothing, chunk = 0, gauge_source = nothing, holes = nothing,
           momentum = :superposition)

A case: the background, the box it is evolved in, the hole's analytic
trajectory and its damping layer, and the parameters of the scheme that
are properties of the physics rather than of the mesh.

`CODE.md`'s table under "Initial data and backgrounds" is the list of
backgrounds; `box` is the domain's `(lo, hi)` per dimension and `periodic`
says which dimensions close on themselves (the others take the Dirichlet
hook of [`dirichlet`](@ref)). `reflecting` is one `(lo, hi)` pair of
`Bool`s per dimension, TreeAMR's M10 faces: a face across which the solution
is its own mirror image, a symmetry plane (added 2026-10-02). A reflecting
face needs no hook — the ghost schedule mirrors the interior, each variable
with the parity [`state_parity`](@ref) gives it — and a dimension cannot be
periodic and reflecting at once. `rotating` is `nothing` or a pair `(d1, d2)`,
TreeAMR's M12 seam (added 2026-10-04): only the quadrant of the `(d1, d2)`
plane is evolved, and the others are its images under quarter turns about the
line where the two low faces meet — the symmetry of a hole spinning about that
line, which no mirror in `d1` or `d2` has. The ghosts across the seam are
turned with the signed map [`state_rotation`](@ref) gives; the two dimensions
can be neither periodic nor reflecting, their widths must agree, and the third
may reflect at its low face, which makes the rotating octant.
`ε_KO` is the Kreiss–Oliger amplitude and
`γ2 > −1` the Gundlach–Pretorius trace parameter. Neither has a default:
each is a number a run is judged by, and `CODE.md` records `ε_KO ≈ 0.5`
and `γ0 ≈ 1/M` as GHSO2's *recipe near a hole*, not as something a
flat-space test should inherit silently.

**`γ0` is a profile, not a number (added in step 5).** `CODE.md`, "Gauge
and constraint damping", makes the constraint-damping rate a function of
position — a Gaussian around the hole's center, tapered in the wave zone
— so this keyword takes a [`ConstantDamping`](@ref) or a
[`GaussianDamping`](@ref); a bare number is wrapped in the first, which is
what every case without a hole passes and what steps 3 and 4 already do.

**The gauge source.** `gauge_source` is `nothing` — the background's own, sampled,
or none on a harmonic one — or an [`AlgebraicGaugeSource`](@ref), which must make the
background stationary. `momentum = :gauge` lifts that condition: the data and the
outer boundary's hook then take `Π` from `C_a = 0` under `gauge_source`
([`data_background`](@ref); `CODE.md`, "A gauge the background is not stationary in"),
as `GHCase(T, star; …, gauge_source = ZeroGaugeSource(T), momentum = :gauge)` does
for `H ≡ 0`.

**The interior (added in step 5).** `interior` is `nothing` — no hole,
which is every case up to step 4 — or one of `CODE.md`'s three variants
`:damped`, `:pasted`, `:frozen`, in which case `r_0` and `r_1` are the
frozen core's and the layer's radii and an [`Interior`](@ref) is built
around this case's `center` and `velocity`. The layer's `ρ_max` is left at
zero here and set by the driver once per chunk — by default to `4/M`, read
from the background's mass (`CODE.md`, "The profiles and their
parameters"; decided 2026-09-23, step 8c′), or to the grid rate `1/dt` or a
fixed rate when [`evolve!`](@ref) is asked for one — because which rate a
run relaxes at is a choice about the run, and the case is the hole.

**Or a tracked layer (added in step 8d).** `interior` may instead be a
[`FittedSpec`](@ref): the rule a layer is built by, once per chunk, from the
horizon that was found — `evolve!` seeds a [`HorizonTrack`](@ref) from this
case's analytic answer, updates it from each find, and runs each chunk on
the [`FittedInterior`](@ref) [`fitted_interior`](@ref) builds from it. Such a
case takes no `r_0`, `r_1` or `target` of its own (the spec carries its
target) and needs a [`Horizon`](@ref) to be tracked with.

`center` and `velocity` are the hole's analytic trajectory `c(t) = c₀ + v
t` — the thing the interior, the damping profile and the refinement
centroid all measure a distance from. **The velocity is the background's
(amended in step 8e):** left unset it is [`hole_velocity`](@ref)`(background)`
— zero for a static hole, `−u` for `boost(m, u)`, which `SpacetimeMetrics`
evaluates at `Λᵀx` so that its hole moves the other way — and zero for a
background with no hole; given, it must agree with the background's, and an
`ArgumentError` stating both and the convention refuses one that does not.
Step 8d found the sign; before step 8e a boosted case carried `v = +u` unless
told otherwise, and nothing in G4 moves. `chunk` is the regrid
cadence [`evolve!`](@ref) runs at; zero means "not a case that is
evolved in chunks", and the driver says so rather than assuming one.

**The refinement (added in step 6).** `refinement` is `nothing` — a case
that is run on a mesh somebody else chose, which is every case up to step 5
and every frozen-hierarchy convergence study — or a [`Refinement`](@ref)
carrying the two thresholds, the level cap and the two geometric
corrections. `CODE.md` lists those as fields of the case; they are one
struct, so that a case without refinement carries one `nothing` rather than
five placeholders. [`evolve!`](@ref) refuses `regrid = true` and
`adapt = true` on a case without one, because this package has exactly one
refinement mechanism.

**The horizon (added in step 7).** `horizon` is `nothing` — a case whose
record carries no horizon rows, which is every case with no hole — or a
[`Horizon`](@ref) carrying the cadence `k`, the finder's resolution and its
seed. `CODE.md`'s analysis table puts the horizon rows "every `k`-th chunk,
`k` a case parameter", so it is a field of the case for the same reason
`refinement` is: a driver keyword would make the cadence a property of the
run rather than of the study.

**The range bounds (added in step 8b).** `bounds` is `nothing` — no range
projection, which is every case before step 8b and the default — or a
[`StateBounds`](@ref): the ranges of `α`, of `γ`'s spectrum, of `|β|` and of
`Π`'s scale that the stage limiter holds the state inside at `r < r_gate`.
A field of the case like `horizon`, for the same reason. It needs an
interior, because its gate is a radius about the hole's center, and the gate
must lie inside `r_1`; both are refused here by name, and the mesh-dependent
half of the gate's placement is asserted where the interior's radii are.

**The layer's target and the dissipation profile (added in step 8c).**
`target` is passed to the [`Interior`](@ref): `nothing`, the case's own
background, or another metric the layer relaxes toward instead — and only
the layer; every other path that evaluates the analytic solution stays on
`background`. `ε_KO` is a number, as it always was, or a
[`HorizonDissipation`](@ref) about this case's center; a number stays a
number, and the kernel's arithmetic on it is what it was
([`dissipation_rate`](@ref) is the identity on it).

**A moving non-harmonic background is refused here**, with the message
`CODE.md` asks for under "Gauge and constraint damping": such a background
has a gauge source `H_a(x − vt)` that a per-chunk sample cannot represent,
and evaluating it in the kernel would cost about one right-hand side. The
proof-of-concept case, `boost(Harmonic(M, a), v)`, is harmonic — a boost
preserves `□x^a = 0` — which is why it is the case.

The struct is `isbits` whenever the background is, because the whole case
travels into kernels: the Dirichlet hook closes over it at every ghost
fill, and the interior's `u_exact` does at every evaluation. That is why
the absent interior is a field of concrete type `Nothing` behind a type
parameter rather than a `Union`, and why the variant is a `Val`.

**(Amended in step 3.)** `CODE.md`'s file table put `GHCase` in
`driver.jl`. It is here instead, with the backgrounds it is made of: the
right-hand side needs a case two steps before there is a driver, and a
struct cannot be defined twice. `driver.jl` adds `evolve!` and the
refinement fields step 6 needs.
"""
struct GHCase{T,B,D,I,R,H,X,E,S,Q,P}
    background::B
    box::NTuple{3,Tuple{T,T}}
    periodic::NTuple{3,Bool}
    reflecting::NTuple{3,Tuple{Bool,Bool}}   # (lo, hi) per dimension (2026-10-02)
    rotating::NTuple{2,Int}      # the seam's (d1, d2), (0, 0) for none (2026-10-04)
    ε_KO::E                      # a number, or a `HorizonDissipation` (step 8c)
    γ0::D                        # a damping profile, not a number
    γ2::T
    center::HoleCenter{T}
    interior::I                  # an `Interior`, or `nothing`
    refinement::R                # a `Refinement`, or `nothing`
    horizon::H                   # a `Horizon`, or `nothing`
    bounds::X                    # a `StateBounds`, or `nothing`
    chunk::T
    gauge::S                     # an `AlgebraicGaugeSource`, or `nothing` (2026-10-02)
    holes::Q                     # an `NTuple` of `HoleSpec`s, or `nothing` (step B3)
    gauge_momentum::P            # `Val(true)`: one background's `momentum = :gauge`
end

"""
    with_background(case, background) -> GHCase

The case with `background` in place of its own and nothing else changed (added
in step S1): what [`evolve!`](@ref)'s `initial_data` evaluates the data of
`t = 0` from — the cycle, the fills and the fits — while the case keeps its own
background for the boundary and for every target after `t = 0`. No check is
repeated: the case's were made on its own background, and `initial_data` is data,
not a gauge or a boundary the case's numbers were chosen for.
"""
with_background(c::GHCase{T,B,D,I,R,H,X,E,S,Q,P}, bg) where {T,B,D,I,R,H,X,E,S,Q,P} =
    GHCase{T,typeof(bg),D,I,R,H,X,E,S,Q,P}(bg, c.box, c.periodic, c.reflecting, c.rotating,
                                         c.ε_KO, c.γ0, c.γ2, c.center, c.interior,
                                         c.refinement, c.horizon, c.bounds, c.chunk,
                                         c.gauge, c.holes, c.gauge_momentum)

function GHCase(::Type{T}, background; box, periodic,
                reflecting=ntuple(_ -> (false, false), Val(3)), rotating=nothing,
                ε_KO, γ0, γ2, center=(zero(T), zero(T), zero(T)), velocity=nothing,
                interior=nothing, r_0=zero(T), r_1=zero(T), margin::Integer=8,
                w_ramp=T(1 // 2), ρ_ramp=T(1 // 2), target=nothing,
                refinement=nothing, horizon=nothing, bounds=nothing,
                chunk=zero(T), gauge_source=nothing, holes=nothing,
                hole_target::Symbol=:superposed, source_feed::Symbol=:tracks,
                momentum::Symbol=:superposition) where {T}
    # The holes (step B3): every hole's numbers are its `HoleSpec`'s, and the
    # case's center, interior and source follow from them (`case_holes`).
    if holes !== nothing
        hk = case_holes(T, background, holes; interior, r_0, r_1, target, center,
                        velocity, gauge_source, hole_target, source_feed, momentum)
        holes, interior, center, velocity = hk.holes, hk.interior, hk.center, hk.velocity
    end
    # One background's data made consistent with the case's own source: `Π` from
    # `C_a = 0` under it, as the holes' `:gauge` is, so that a source the background
    # is not stationary in — `H ≡ 0` on a star in isotropic coordinates — starts with
    # no gauge-constraint violation.
    momentum in (:superposition, :gauge) || throw(ArgumentError(
        "momentum is :superposition (the data's own ∂_t g) or :gauge (∂_t g_tb from " *
        "C_a = 0 under the case's gauge source), got :$momentum."))
    gauge_momentum = holes === nothing && momentum === :gauge
    gauge_momentum && gauge_source === nothing && throw(ArgumentError(
        "momentum = :gauge makes the data consistent with the case's algebraic gauge " *
        "source — ZeroGaugeSource(T) for H ≡ 0 — but this case has none: the " *
        "sampled source is the background's own, in which its data are already " *
        "consistent."))
    gauge_momentum && interior !== nothing && throw(ArgumentError(
        "momentum = :gauge on one background is built for a case without an " *
        "interior, and this one's is $(repr(interior)): a layer relaxes toward the " *
        "background's own momentum, which violates C_a = 0 under the case's source."))
    gauge_source === nothing || gauge_source isa AlgebraicGaugeSource{T} ||
        throw(ArgumentError(
            "gauge_source is nothing (the sampled H_a(x), or none on a harmonic " *
            "background) or an algebraic source in the case's type $T (a " *
            "KerrSchildSource{$T}, a CompositeKerrSchildSource{$T}, a " *
            "DampedHarmonicSource{$T} or a RolledGaugeSource{$T}), got a " *
            "$(typeof(gauge_source))."))
    gauge_source !== nothing || isharmonic(background) || isstatic(background) ||
        throw(ArgumentError(
        "this background is neither harmonic nor static, so its prescribed " *
        "gauge source H_a(x − vt) depends on time, and CODE.md's Hsrc field " *
        "set — sampled once per chunk as a function of position — cannot " *
        "represent it; evaluating H_a in the kernel would cost about one " *
        "right-hand side and is listed as an extension, not built. A boosted " *
        "Kerr-Schild is exactly this case. Use boost(Harmonic(M, a), v) " *
        "instead: a boost preserves the harmonic condition □x^a = 0, so the " *
        "boosted hole in harmonic coordinates has H ≡ 0 and needs no source " *
        "at all. That is why it is the proof-of-concept case. Or give a " *
        "Kerr-Schild hole the algebraic source, gauge_source = " *
        "KerrSchildSource(T; M, spin, velocity), which moves with the hole."))
    damping = γ0 isa Real ? ConstantDamping(T, γ0) : γ0
    first(damping_bounds(damping)) ≥ 0 || throw(ArgumentError(
        "the constraint-damping rate must satisfy γ0 ≥ 0 everywhere — the " *
        "term enters ∂_tΠ with a factor −α√γ, so a negative γ0 drives the " *
        "constraint violation it is there to damp — but this profile falls " *
        "to $(first(damping_bounds(damping)))"))
    γ2 > -1 || throw(ArgumentError(
        "the Gundlach–Pretorius trace parameter must satisfy γ2 > −1 at the " *
        "continuum level for the damped system to stay well posed, but " *
        "γ2 = $γ2"))
    all(d -> box[d][2] > box[d][1], 1:3) || throw(ArgumentError(
        "every dimension of the box needs hi > lo, but box = $box"))
    refl = ntuple(d -> (Bool(reflecting[d][1]), Bool(reflecting[d][2])), Val(3))
    for d in 1:3
        periodic[d] && any(refl[d]) && throw(ArgumentError(
            "dimension $d is both periodic and reflecting, got reflecting[$d] " *
            "= $(refl[d]): a periodic dimension has no faces, so there is " *
            "nothing to mirror across. Use one or the other."))
    end
    rot = case_rotating(rotating, box, periodic, refl)
    T(chunk) ≥ 0 || throw(ArgumentError(
        "the chunk length is a regrid cadence and cannot be negative, got " *
        "$chunk; zero means the case states none and evolve! must be told."))
    c = HoleCenter(T, center, case_velocity(T, background, velocity))
    interior === nothing && target !== nothing && throw(ArgumentError(
        "this case has a layer target but no interior: the target is what " *
        "the damping layer relaxes toward, and a case with no hole has no " *
        "layer. Give the case an interior, or leave `target = nothing`."))
    int = if interior === nothing
        nothing
    elseif interior isa FittedSpec
        # The tracked geometry (step 8d): the case holds the rule, and the
        # layer is built from the found horizon once per chunk. Its target
        # travels in the spec, and it has no radii of its own.
        interior isa FittedSpec{T} || throw(ArgumentError(
            "a case's FittedSpec is stated in the case's own type $T, got a " *
            "$(typeof(interior))."))
        target === nothing || throw(ArgumentError(
            "a tracked case's layer target is the FittedSpec's own `target`; " *
            "the case's `target` keyword is for step 5's sphere."))
        interior
    elseif interior isa TrackedSpec
        # The tracked analytic target (step B2): the case holds the rule, and
        # the sphere and its target are built from the track once per piece.
        # The target is a hole with this background's mass and spin, so the
        # background must be a Kerr-Schild hole or (step H4) a harmonic one.
        interior isa TrackedSpec{T} || throw(ArgumentError(
            "a case's TrackedSpec is stated in the case's own type $T, got a " *
            "$(typeof(interior))."))
        target === nothing || throw(ArgumentError(
            "a tracked analytic target is the Kerr-Schild hole on the track's " *
            "line, built every piece (tracked_interior); the case's `target` " *
            "keyword is for step 5's sphere."))
        _hole_parameters(background)
        interior
    elseif interior isa HolesSpec
        # A case of several holes (step B3): the rule the composite is built by
        # per piece from the tracks; `case_holes` made it from the holes.
        interior
    else
        Interior(T; center=c, r_0=r_0, r_1=r_1, variant=Symbol(interior),
                 margin=margin, w_ramp=w_ramp, ρ_ramp=ρ_ramp, target=target)
    end
    check_case_bounds(bounds, int, T)
    ε = int isa HolesSpec ? holes_dissipation(ε_KO, holes, T) :
        case_dissipation(ε_KO, c, T)
    # The algebraic source must make this background exact, or the run starts
    # with a gauge transient (added 2026-10-02). A case of several holes has no
    # analytic background to be exact on: its source is checked hole by hole
    # (`check_holes_source`, step B3).
    if int isa HolesSpec
        check_holes_source(holes, gauge_source, T)
    elseif gauge_momentum
        # The data are made consistent with the source, not stationary in it: the
        # gauge transient is what such a case is run for.
    elseif gauge_source !== nothing
        check_gauge_source(background, gauge_source, T; center=center_at(c, zero(T)),
                           scale=gauge_scale(gauge_source))
    end
    return GHCase{T,typeof(background),typeof(damping),typeof(int),
                  typeof(refinement),typeof(horizon),typeof(bounds),
                  typeof(ε),typeof(gauge_source),typeof(holes),Val{gauge_momentum}}(
        background, ntuple(d -> (T(box[d][1]), T(box[d][2])), Val(3)),
        ntuple(d -> Bool(periodic[d]), Val(3)), refl, rot, ε, damping, T(γ2), c,
        int, refinement, horizon, bounds, T(chunk), gauge_source, holes,
        Val(gauge_momentum))
end

"""
    case_holes(T, background, holes; …) -> (; holes, interior, center, velocity)

What a case's `holes` decide (added in step B3; `CODE.md`, "A case without a
background"): the [`HoleSpec`](@ref)s as an `NTuple` in the case's type, and the
case's interior, center and velocity, which are the holes' and are refused beside
them.

- **One hole** is the case it was (decided by Erik 2026-10-26: the single hole
  is a binary with one hole): its background is its own Kerr-Schild hole, whose
  mass, spin and velocity must be the spec's; its interior is the spec's
  `TrackedSpec`, and its center the spec's line. `evolve!` runs it as it runs a
  case built with `interior = TrackedSpec(…)`, bit for bit.
- **Several holes**: the background is the data (a [`SuperposedMetric`](@ref),
  say), the interior the [`HolesSpec`](@ref) of the holes' rules, the center the
  center of mass ([`holes_center`](@ref)), and the gauge source a
  [`CompositeKerrSchildSource`](@ref) of the holes (pairing (α), decided by Erik
  2026-10-26), which the driver feeds from the tracks.
"""
function case_holes(::Type{T}, background, holes; interior, r_0, r_1, target, center,
                    velocity, gauge_source, hole_target, source_feed=:tracks,
                    momentum=:superposition) where {T}
    holes isa Tuple && !isempty(holes) && all(h -> h isa HoleSpec{T}, holes) ||
        throw(ArgumentError(
            "holes is a tuple of at least one HoleSpec{$T} — (spec,) for one hole — " *
            "got $(typeof(holes))."))
    refused = Pair{String,Bool}["interior" => interior !== nothing,
                                "r_0" => !iszero(r_0), "r_1" => !iszero(r_1),
                                "target" => target !== nothing,
                                "center" => any(!iszero, center),
                                "velocity" => velocity !== nothing]
    bad = [k for (k, b) in refused if b]
    isempty(bad) || throw(ArgumentError(
        "a case with `holes` takes its interior, center and velocity from them, so " *
        "it refuses $(join(bad, ", ")) beside them: each hole's are its HoleSpec's."))
    hole_target in (:superposed, :own) || throw(ArgumentError(
        "hole_target is :superposed (each layer relaxes toward the superposition of " *
        "all the holes on their tracks) or :own (toward its own hole's), got " *
        ":$hole_target."))
    source_feed in (:tracks, :seed) || throw(ArgumentError(
        "source_feed is :tracks (the composite source's holes follow the tracks, " *
        "pairing (α)) or :seed (they follow their HoleSpecs' quadratics), got " *
        ":$source_feed."))
    momentum in (:superposition, :gauge) || throw(ArgumentError(
        "momentum is :superposition (the data's own ∂_t g) or :gauge (∂_t g_tb from " *
        "C_a = 0 at t = 0), got :$momentum."))
    K = length(holes)
    allequal(map(h -> h.harmonic, holes)) || throw(ArgumentError(
        "every hole of a case is in one chart, got $(map(hole_chart, holes)): the " *
        "data are one superposition, and the gauge is the chart's."))
    if K == 1
        (source_feed === :tracks && momentum === :superposition) || throw(ArgumentError(
            "source_feed and momentum are several holes' switches; a case of one hole " *
            "is the case it was built from, and takes neither: its source is its " *
            "own."))
        h = holes[1]
        M, a, v, harm = _hole_parameters(background)
        (T(M) == h.mass && T(a) == h.spin[3] && harm == h.harmonic &&
         SVector{3,T}(T(v[1]), T(v[2]), T(v[3])) == h.velocity) || throw(ArgumentError(
            "a case of one hole is built from its own background, and the hole's " *
            "HoleSpec must be that background's: chart :$(hole_chart(h)), mass " *
            "$(h.mass), spin $(h.spin[3]) and velocity $(Tuple(h.velocity)) against " *
            "the background's $(harm ? ":harmonic" : ":kerr_schild"), $M, $a and $v."))
        hole_target === :superposed || throw(ArgumentError(
            "hole_target chooses between the superposition and a hole's own target, " *
            "which for one hole are one metric; leave it unset."))
        return (holes=holes, interior=h.interior, center=h.center, velocity=h.velocity)
    end
    hs = ntuple(A -> holes[A], Val(K))
    c = holes_center(hs)
    return (holes=hs,
            interior=HolesSpec{K,typeof(hs[1].interior)}(ntuple(A -> hs[A].interior,
                                                                Val(K)),
                                                         hole_target === :superposed,
                                                         feed_code(source_feed),
                                                         momentum === :gauge),
            center=c.c0, velocity=c.v)
end

# A case of several holes is not a hole the background classifies, so its
# velocity is the holes' center of mass's, given (step B3).
case_velocity(::Type{T}, background::SuperposedMetric, velocity) where {T} =
    velocity === nothing ? zero(SVector{3,T}) : SVector{3,T}(velocity...)

# `ε_KO` of a case of several holes (step B3): a number, or one
# `HorizonDissipation` per hole about its initial line, as `HolesDissipation`.
holes_dissipation(ε::Real, holes, ::Type{T}) where {T} = T(ε)
holes_dissipation(ε, holes, ::Type{T}) where {T} = throw(ArgumentError(
    "a case of $(length(holes)) holes takes ε_KO as a number or a HolesDissipation, " *
    "one HorizonDissipation per hole, got a $(typeof(ε))."))

function holes_dissipation(ε::HolesDissipation, holes::NTuple{K}, ::Type{T}) where {K,T}
    ε isa HolesDissipation{T,K} || throw(ArgumentError(
        "a case of $K holes takes ε_KO as a HolesDissipation{$T,$K}, one " *
        "HorizonDissipation per hole, got a $(typeof(ε))."))
    all(A -> ε.profiles[A].center == initial_line(holes[A]), 1:K) || throw(ArgumentError(
        "the dissipation profiles are centered on $(map(p -> p.center, ε.profiles)) " *
        "and the holes start on $(map(initial_line, holes)): each profile rises from " *
        "its own hole's horizon, about that hole's line."))
    return ε
end

"""
    check_holes_source(holes, src, T)

The `t = 0` check of a case of several holes' gauge source (proposed in step B3,
replacing [`check_gauge_source`](@ref)'s for it): a superposition has no analytic
`−Γ_a` to be exact on, so the source must be the holes' own — a
[`CompositeKerrSchildSource`](@ref) whose `K` holes carry each `HoleSpec`'s mass,
spin, center, velocity and acceleration at `t = 0` — and each hole's own
Kerr-Schild source must make that hole's own metric exact, which is what the
composite is near the hole, `w_A = 1 − O((r_A/d)⁴)`. What the superposition
leaves, `H + Γ ≠ 0` where the fields overlap, is the data's constraint violation
and the record's first `C_a`.
"""
function check_holes_source(holes::NTuple{K}, src, ::Type{T}) where {K,T}
    # Harmonic holes (step H4) run with no source, or with a roll-on from none.
    if holes[1].harmonic
        (src === nothing || (src isa RolledGaugeSource{T} && src.from isa ZeroGaugeSource)) ||
            throw(ArgumentError(
            "a case of $K harmonic holes runs in harmonic gauge, H ≡ 0 — gauge_source " *
            "= nothing — or rolls a source on from zero, RolledGaugeSource(" *
            "ZeroGaugeSource(T), to; σ_g, t_0) (CODE.md, \"Harmonic gauge for the " *
            "inspiral\"); got a $(typeof(src))."))
        return nothing
    end
    src isa CompositeKerrSchildSource{T,K} || throw(ArgumentError(
        "a case of $K holes runs on the composite tracked Kerr-Schild source of its " *
        "holes (pairing (α), decided by Erik 2026-10-26), a " *
        "CompositeKerrSchildSource{$T,$K}; got a $(typeof(src)). binary_case builds " *
        "it from the holes, and the driver feeds it from the tracks."))
    for A in 1:K
        h, th = holes[A], src.holes[A]
        ks = KerrSchildSource(T; M=h.mass, spin=h.spin, velocity=h.velocity)
        (th.ks == ks && th.c0 == h.center && th.v0 == h.velocity &&
         th.acc == h.acceleration && iszero(th.t_p)) || throw(ArgumentError(
            "hole $A of the composite source is not the case's hole $A at t = 0: the " *
            "source holds M = $(th.ks.M), center $(Tuple(th.c0)), velocity " *
            "$(Tuple(th.v0)), acceleration $(Tuple(th.acc)) at t_p = $(th.t_p), and " *
            "the HoleSpec $(h.mass), $(Tuple(h.center)), $(Tuple(h.velocity)), " *
            "$(Tuple(h.acceleration)). Build it with holes_source(holes)."))
        check_gauge_source(hole_metric(h), ks, T; center=h.center, scale=h.mass)
    end
    return nothing
end

"""
    holes_source(T, holes) -> CompositeKerrSchildSource

The composite tracked Kerr-Schild source of the holes at `t = 0` (added in step
B3): each hole a [`TrackedHole`](@ref) of its mass and spin on its initial
center, velocity and acceleration, `t_p = 0` — the source the first piece runs
on before the tracks feed it.
"""
holes_source(::Type{T}, holes::NTuple{K,HoleSpec{T}}) where {T,K} =
    holes[1].harmonic ? throw(ArgumentError(
        "harmonic holes have no source of their own: they run at H ≡ 0 (step H4).")) :
    CompositeKerrSchildSource(ntuple(A -> TrackedHole(T; M=holes[A].mass,
                                                      spin=holes[A].spin,
                                                      center=holes[A].center,
                                                      velocity=holes[A].velocity,
                                                      acceleration=holes[A].acceleration),
                                     Val(K))...)

"""
    binary_case(T = Float64; holes, halfwidth, chunk, horizon, ε_KO = 1//2,
                γ0 = holes_damping(…), γ2 = 0, refinement = nothing,
                bounds = nothing, attenuation = nothing, companion = 4,
                hole_target = :superposed, source_feed = :tracks,
                momentum = :superposition)

A case of several holes on the full box `[−halfwidth, halfwidth]³`, Dirichlet at
every face (added in step B3; `CODE.md`, "Binary black holes"): the data the
superposed boosted Kerr-Schild holes ([`superposed_kerr_schild`](@ref)) with each
hole's companions turned off within `companion · M_B` of hole `B` — `4` by default
**(proposed in step B3)**: the plain superposition is not a 3+1 metric inside the
horizons, see `SuperposedMetric` — and XCTS's optional attenuation, the composite tracked Kerr-Schild source of the holes
([`holes_source`](@ref), pairing (α)), `γ0` the three Gaussians
([`holes_damping`](@ref)), each hole's interior its `HoleSpec`'s tracked target,
and a [`Horizon`](@ref) to track the holes with, which has no default.

`hole_target`, `source_feed` and `momentum` are [`HolesSpec`](@ref)'s switches.

**Harmonic holes (added in step H4).** Holes of chart `:harmonic` are
superposed in that chart ([`superposed_holes`](@ref)) and run in harmonic gauge
with no source — `gauge_source = nothing`, the default for them — or with a
roll-on from zero, `gauge_source = RolledGaugeSource(ZeroGaugeSource(T), to;
σ_g, t_0)`, whose `t_0 = Inf` leaves the start to `evolve!`'s
`rollon_separation`. Their `momentum` defaults to `:gauge`: `Π` from `C_a = 0`
at `H = 0` ([`gauge_consistent_state`](@ref)), so that the data satisfy the
gauge constraint ([`holes_data_source`](@ref)). `source_feed` does not apply.

The Dirichlet hook writes the data at `t = 0` — frozen — whatever the time
([`dirichlet`](@ref); `CODE.md`, "The outer boundary", option 1): a superposition
has no solution to write at a later time. For holes at rest that is the data at
every time anyway.
"""
function binary_case(::Type{T}=Float64; holes, halfwidth, chunk, horizon,
                     ε_KO=T(1 // 2), γ0=nothing, γ2=zero(T), refinement=nothing,
                     bounds=nothing, attenuation=nothing, companion=4,
                     hole_target::Symbol=:superposed, source_feed::Symbol=:tracks,
                     momentum=nothing, gauge_source=:holes, symmetry::Symbol=:none) where {T}
    holes isa Tuple && length(holes) ≥ 2 || throw(ArgumentError(
        "binary_case takes at least two HoleSpecs; a single hole is " *
        "kerr_schild_case's (or GHCase(…; holes = (spec,)))."))
    hs = ntuple(A -> holes[A], Val(length(holes)))
    # The reduction the pair is run on (step B4, added 2026-12-08): refused here,
    # by name, if its group does not hold the pair; `evolve!` checks the layout's
    # again.
    symmetry === :none || holes_symmetry(hs, symmetry)
    harmonic = hs[1].harmonic
    src = gauge_source === :holes ? (harmonic ? nothing : holes_source(T, hs)) :
          gauge_source
    mom = momentum === nothing ? (harmonic ? :gauge : :superposition) : Symbol(momentum)
    # Harmonic holes' data carry the gauge's momentum in the metric itself, so
    # that every layer target built from it does too (step H4).
    data = superposed_holes(T, hs; attenuation=attenuation, companion=companion,
                            gauge_momentum=harmonic && mom === :gauge)
    L = T(halfwidth)
    return GHCase(T, data; box=ntuple(_ -> (-L, L), Val(3)), periodic=(false, false, false),
                  ε_KO=ε_KO, γ0=γ0 === nothing ? holes_damping(T, hs) : γ0, γ2=γ2,
                  refinement=refinement, horizon=horizon, bounds=bounds, chunk=chunk,
                  gauge_source=src, holes=hs, hole_target=hole_target,
                  source_feed=source_feed, momentum=mom)
end

"""
    orbit_frequency(T = Float64; d, masses = (1//2, 1//2), pn = 2) -> T

The angular frequency of a circular orbit of two point masses at coordinate
separation `d` in harmonic coordinates, to post-Newtonian order `pn` (0, 1 or 2;
added 2026-12-13 for step H5):

    Ω² = (M/d³) [1 + (η − 3) γ + (6 + 41η/4 + η²) γ²],   γ = M/d,   η = M_1 M_2/M²

(Blanchet, Living Rev. Relativ. 17 (2014) 2, the circular orbit in harmonic
coordinates). At `d = 10`, `M = 1`, `η = 1/4` it is `0.02848`, against Kepler's
`0.03162`: each hole's speed `0.1424` against `0.1581`. It is the data's choice, not
a result: the data's eccentricity is measured (`PLAN.md`, step H5).
"""
function orbit_frequency(::Type{T}=Float64; d, masses=(1 // 2, 1 // 2),
                         pn::Integer=2) where {T}
    pn in 0:2 || throw(ArgumentError("the post-Newtonian order is 0, 1 or 2, got $pn."))
    M1, M2 = T(masses[1]), T(masses[2])
    M = M1 + M2
    D = T(d)
    γ = M / D
    η = M1 * M2 / M^2
    c1 = pn ≥ 1 ? (η - 3) * γ : zero(T)
    c2 = pn ≥ 2 ? (6 + T(41) * η / 4 + η^2) * γ^2 : zero(T)
    return sqrt(M / D^3 * (1 + c1 + c2))
end

"""
    orbiting_holes(T = Float64; d, masses = (1//2, 1//2), interior, omega = nothing,
                   pn = 2, chart = :harmonic, centripetal = true) -> NTuple{2,HoleSpec}

A pair on a circular orbit in the `xy` plane about its center of mass at the origin
(added 2026-12-13 for step H5): hole 1 at `x = −d M_2/M` moving along `−y`, hole 2
at `x = +d M_1/M` moving along `+y`, each at `Ω` times its distance from the origin,
so that the orbital angular momentum is along `+z` — XCTS's convention
(`examples/harmonic_holes.jl v=`, the hole at `+x` moving along `+y`), so that the
case's superposition, whose lapse and shift the solved data take, is the data's own.
`Ω` is `omega`, or [`orbit_frequency`](@ref) at order `pn`. Each seed knows its
centripetal acceleration `−Ω² c_A` (`centripetal = false`: none), as a head-on
pair's knows its fall ([`head_on_holes`](@ref)). `interior` is stated for a hole of
mass one, as there.
"""
function orbiting_holes(::Type{T}=Float64; d, masses=(1 // 2, 1 // 2), interior,
                        omega=nothing, pn::Integer=2, chart::Symbol=:harmonic,
                        centripetal::Bool=true) where {T}
    M1, M2 = T(masses[1]), T(masses[2])
    M = M1 + M2
    D = T(d)
    D > 0 || throw(ArgumentError("the separation must be positive, got $d."))
    Ω = omega === nothing ? orbit_frequency(T; d=D, masses=(M1, M2), pn=pn) : T(omega)
    c1 = SVector{3,T}(-D * M2 / M, 0, 0)
    c2 = SVector{3,T}(D * M1 / M, 0, 0)
    v1 = SVector{3,T}(0, -Ω * D * M2 / M, 0)
    v2 = SVector{3,T}(0, Ω * D * M1 / M, 0)
    a1, a2 = centripetal ? (-Ω^2 * c1, -Ω^2 * c2) : (zero(c1), zero(c2))
    return (HoleSpec(T; mass=M1, center=c1, velocity=v1, acceleration=a1,
                     interior=scaled_spec(interior, M1), chart=chart),
            HoleSpec(T; mass=M2, center=c2, velocity=v2, acceleration=a2,
                     interior=scaled_spec(interior, M2), chart=chart))
end

"""
    head_on_holes(T = Float64; d, masses = (1//2, 1//2), axis = 1, interior,
                  spins = (0, 0)) -> NTuple{2,HoleSpec}

A pair at rest at separation `d` on the coordinate axis `axis`, the center of mass
at the origin — hole 1 at `−d M_2/M`, hole 2 at `+d M_1/M` — each with the
Newtonian acceleration toward the other, `M_B/d²`, as its seed knows it (step B2's
hand-over), and each spinning `spins[A]` (a length) about `z` (added in step B3).
`interior` is a [`TrackedSpec`](@ref) stated for a hole of mass one, which each
hole takes times its own mass ([`scaled_spec`](@ref); `CODE.md`'s units: every
single-hole setting scales by `M_A`). `chart = :harmonic` makes them harmonic Kerr
holes (step H4), whose radii are about half Kerr-Schild's.

`newtonian = false` (added in step H4) seeds them at rest without the Newtonian
acceleration, for a pair whose coordinates do not fall at first: on the harmonic
pair with no source at `1/96` the found holes moved `0.0003 M` each in `2 M`
where free fall moves them `0.016 M`, and a track that predicted the free fall
was `0.75` cells off its finds at `2 M`, half the center-jump check's bound. The
tracks then learn the acceleration from their own finds.
"""
function head_on_holes(::Type{T}=Float64; d, masses=(1 // 2, 1 // 2), axis::Integer=1,
                       interior, spins=(0, 0), chart::Symbol=:kerr_schild,
                       newtonian::Bool=true) where {T}
    axis in 1:3 || throw(ArgumentError("axis is 1, 2 or 3, got $axis."))
    M1, M2 = T(masses[1]), T(masses[2])
    M = M1 + M2
    D = T(d)
    D > 0 || throw(ArgumentError("the separation must be positive, got $d."))
    e = SVector{3,T}(ntuple(k -> k == axis ? one(T) : zero(T), Val(3)))
    c1, c2 = (-D * M2 / M) * e, (D * M1 / M) * e
    a1, a2 = newtonian ? ((M2 / (D * D)) * e, (-M1 / (D * D)) * e) :
             (zero(e), zero(e))
    return (HoleSpec(T; mass=M1, spin=(0, 0, spins[1]), center=c1, acceleration=a1,
                     interior=scaled_spec(interior, M1), chart=chart),
            HoleSpec(T; mass=M2, spin=(0, 0, spins[2]), center=c2, acceleration=a2,
                     interior=scaled_spec(interior, M2), chart=chart))
end

# The `rotating` keyword as the case stores it (added 2026-10-04): `(0, 0)` for
# none, so that the case stays a plain `isbits` kernel argument, and otherwise
# the seam's `(d1, d2)` after the refusals TreeAMR's forest would make later —
# made here, where the message can name the case's own box.
function case_rotating(rotating, box, periodic, refl)
    rotating === nothing && return (0, 0)
    (length(rotating) == 2 && all(d -> d isa Integer && 1 ≤ d ≤ 3, rotating) &&
     rotating[1] != rotating[2]) || throw(ArgumentError(
        "rotating is nothing or a pair (d1, d2) of two different dimensions in " *
        "1:3, the plane of the quarter turn, got $(repr(rotating))."))
    d1, d2 = Int(rotating[1]), Int(rotating[2])
    for d in (d1, d2)
        (periodic[d] || any(refl[d])) && throw(ArgumentError(
            "rotating = $((d1, d2)), but dimension $d is " *
            (periodic[d] ? "periodic" : "reflecting at $(refl[d])") * ": its low " *
            "face is the rotating seam, glued to the other dimension's low face, " *
            "and its high face is an outer one. Mirror the third dimension " *
            "instead, as a rotating octant does."))
    end
    w1, w2 = box[d1][2] - box[d1][1], box[d2][2] - box[d2][1]
    w1 == w2 || throw(ArgumentError(
        "rotating = $((d1, d2)) turns the box's dimension $d1 into its dimension " *
        "$d2 about the line where their low faces meet, so the two need one " *
        "width, but they are $w1 and $w2."))
    return (d1, d2)
end

# The seam as TreeAMR's `Forest` keyword takes it, `nothing` for none, from a
# case or from a forest (which holds it as `Int8`s, `(0, 0)` for none).
seam_dims(case::GHCase) = case.rotating[1] == 0 ? nothing : case.rotating
seam_dims(forest::Forest) =
    forest.rotating[1] == 0 ? nothing : (Int(forest.rotating[1]), Int(forest.rotating[2]))

"""
    case_velocity(T, background, velocity) -> SVector{3,T}

The velocity a case's [`HoleCenter`](@ref) carries (added in step 8e): the
background's own, [`hole_velocity`](@ref), when `velocity` is `nothing`;
zero when it is `nothing` and the background has no hole this package can
classify (flat space in any chart); and `velocity` itself when it is given —
after checking it against the background's where there is one, to `8 eps`,
and refusing it with both vectors and the convention when it disagrees. A
keyword that disagrees with the background is a case whose layer, damping
profile and tracked seed move one way while its hole moves the other, which
is what step 8d found `boost`'s sign would do to a case built with `+u`.
"""
function case_velocity(::Type{T}, background, velocity) where {T}
    known = has_hole_velocity(background)
    if velocity === nothing
        known || return zero(SVector{3,T})
        vb = hole_velocity(background)
        return SVector{3,T}(T(vb[1]), T(vb[2]), T(vb[3]))
    end
    v = SVector{3,T}(T(velocity[1]), T(velocity[2]), T(velocity[3]))
    known || return v
    vb = hole_velocity(background)
    vbt = SVector{3,T}(T(vb[1]), T(vb[2]), T(vb[3]))
    δ = sqrt(sum(abs2, v - vbt))
    δ ≤ 8 * eps(T) || throw(ArgumentError(
        "the case's velocity = $(Tuple(v)) disagrees with its background's " *
        "hole, which moves at hole_velocity(background) = $(Tuple(vbt)) " *
        "(a difference of $δ): SpacetimeMetrics' boost(m, u) evaluates m at " *
        "Λᵀx, so the boosted hole's rest-frame origin is the lab's x = −u t " *
        "and its velocity is −u, not u (found in step 8d, fixed in step 8e). " *
        "A case whose trajectory disagrees with its hole puts the layer, the " *
        "damping profile and the tracked seed where the hole is not. Leave " *
        "`velocity` unset to take the background's."))
    return vbt
end

# The Kreiss–Oliger amplitude a case carries (added in step 8c): a number in
# the case's type, as before, or a profile in it about the case's own hole.
case_dissipation(ε::Real, c, ::Type{T}) where {T} = T(ε)

function case_dissipation(ε, c, ::Type{T}) where {T}
    ε isa HorizonDissipation{T} || throw(ArgumentError(
        "a case's ε_KO is a number or a HorizonDissipation{$T}, got a " *
        "$(typeof(ε)): it is a kernel argument in the case's own working " *
        "type, like every other number the case carries."))
    ε.center == c || throw(ArgumentError(
        "the dissipation profile is centered on $(ε.center) but the case's " *
        "hole is at $c: the profile rises from the horizon of *this* hole " *
        "inward, and a profile about another point would raise the " *
        "dissipation outside the horizon. horizon_dissipation(case; ε_in) " *
        "builds it from the case."))
    return ε
end

# The two refusals of a case's bounds that need no mesh (added in step 8b):
# the working type, and an interior for the gate to be a radius about, with
# the gate inside the layer's outer radius. The rest of the gate's placement
# — deeper than every point an evolved stencil reads — depends on the
# spacing, and is `check_bounds_gate`'s, at every regrid.
check_case_bounds(::Nothing, int, ::Type) = nothing

# A tracked case has no radius to hold the gate against until its geometry is
# built; `check_bounds_gate` asserts it against each one (step 8d).
check_case_bounds(::Nothing, ::FittedSpec, ::Type) = nothing
check_case_bounds(::Nothing, ::TrackedSpec, ::Type) = nothing
check_case_bounds(::Nothing, ::HolesSpec, ::Type) = nothing

# Several holes (step B3): the gate inside every hole's `r_1`.
function check_case_bounds(bd, spec::HolesSpec, ::Type{T}) where {T}
    for s in spec.specs
        check_case_bounds(bd, s, T)
    end
    return nothing
end

# The tracked analytic target's sphere has its radii (step B2): the gate
# inside `r_1`, as for step 5's.
function check_case_bounds(bd, spec::TrackedSpec, ::Type{T}) where {T}
    bd isa StateBounds{T} || throw(ArgumentError(
        "a case's bounds are a StateBounds{$T} or `nothing`, got a " *
        "$(typeof(bd))."))
    bd.r_gate ≤ spec.r_1 || throw(ArgumentError(
        "the range projection's gate r_gate = $(bd.r_gate) lies outside the " *
        "layer's outer radius r_1 = $(spec.r_1): it would project evolved " *
        "points."))
    return nothing
end

function check_case_bounds(bd, ::FittedSpec, ::Type{T}) where {T}
    bd isa StateBounds{T} || throw(ArgumentError(
        "a case's bounds are a StateBounds{$T} or `nothing`, got a " *
        "$(typeof(bd))."))
    return nothing
end

function check_case_bounds(bd, int, ::Type{T}) where {T}
    bd isa StateBounds{T} || throw(ArgumentError(
        "a case's bounds are a StateBounds{$T} or `nothing`, got a " *
        "$(typeof(bd)): the ranges are kernel arguments in the case's own " *
        "working type, like every other number the case carries."))
    int === nothing && throw(ArgumentError(
        "this case has range bounds but no interior: the projection is gated " *
        "on r < r_gate from the hole's analytic center, and a case with no " *
        "hole has no center — and nothing that is not a numerical solution " *
        "for the projection to guard. Give the case an interior, or leave " *
        "`bounds = nothing`."))
    bd.r_gate ≤ int.r_1 || throw(ArgumentError(
        "the range projection's gate r_gate = $(bd.r_gate) is outside the " *
        "layer's outer radius r_1 = $(int.r_1): the projection would clamp " *
        "evolved points, which are the Einstein equations and nothing else. " *
        "The gate has to lie deeper than every point an evolved stencil " *
        "reads; default_gate proposes r_1 − 2Gh."))
    return nothing
end

GHCase(background; kwargs...) = GHCase(Float64, background; kwargs...)

"""
    with_interior(case::GHCase, interior) -> GHCase

The same case carrying a different [`Interior`](@ref) — what the driver
builds once per chunk when it replaces the layer's `ρ_max` with that
chunk's rate, and what a test that compares `CODE.md`'s three variants
changes between runs.

A reconstruction and not a mutation, for the reason
[`with_ρ_max`](@ref) is: the case is a kernel argument at every ghost fill
and every evaluation.
"""
with_interior(case::GHCase{T}, interior) where {T} =
    GHCase{T,typeof(case.background),typeof(case.γ0),typeof(interior),
           typeof(case.refinement),typeof(case.horizon),typeof(case.bounds),
           typeof(case.ε_KO),typeof(case.gauge),typeof(case.holes),
           typeof(case.gauge_momentum)}(
        case.background, case.box, case.periodic, case.reflecting, case.rotating,
        case.ε_KO, case.γ0, case.γ2,
        case.center, interior, case.refinement, case.horizon, case.bounds,
        case.chunk, case.gauge, case.holes, case.gauge_momentum)

"""
    with_refinement(case::GHCase, refinement) -> GHCase

The same case carrying different refinement parameters — what a test that
loosens `refine_tol` to watch the level floor bind changes between two
flagging passes, and what a study that sweeps the thresholds varies.

A reconstruction and not a mutation, for the reason
[`with_interior`](@ref) is.
"""
with_refinement(case::GHCase{T}, refinement) where {T} =
    GHCase{T,typeof(case.background),typeof(case.γ0),typeof(case.interior),
           typeof(refinement),typeof(case.horizon),typeof(case.bounds),
           typeof(case.ε_KO),typeof(case.gauge),typeof(case.holes),
           typeof(case.gauge_momentum)}(
        case.background, case.box, case.periodic, case.reflecting, case.rotating,
        case.ε_KO, case.γ0, case.γ2,
        case.center, case.interior, refinement, case.horizon, case.bounds,
        case.chunk, case.gauge, case.holes, case.gauge_momentum)

"""
    with_horizon(case::GHCase, horizon) -> GHCase

The same case carrying different horizon-analysis parameters — what a test
that wants the horizon rows of an otherwise ordinary fixture changes, and
what a run that wants them at a different cadence or resolution varies.

A reconstruction and not a mutation, for the reason
[`with_interior`](@ref) is (added in step 7).
"""
with_horizon(case::GHCase{T}, horizon) where {T} =
    GHCase{T,typeof(case.background),typeof(case.γ0),typeof(case.interior),
           typeof(case.refinement),typeof(horizon),typeof(case.bounds),
           typeof(case.ε_KO),typeof(case.gauge),typeof(case.holes),
           typeof(case.gauge_momentum)}(
        case.background, case.box, case.periodic, case.reflecting, case.rotating,
        case.ε_KO, case.γ0, case.γ2,
        case.center, case.interior, case.refinement, horizon, case.bounds,
        case.chunk, case.gauge, case.holes, case.gauge_momentum)

"""
    with_bounds(case::GHCase, bounds) -> GHCase

The same case carrying different range bounds — `nothing` to switch the
projection off, or a [`StateBounds`](@ref) — which is how a study compares a
run with the projection against the same run without it, and how the gate
is set once the mesh, and with it [`default_gate`](@ref), is known.

A reconstruction and not a mutation, for the reason
[`with_interior`](@ref) is (added in step 8b); the refusals of the
constructor apply.
"""
function with_bounds(case::GHCase{T}, bounds) where {T}
    check_case_bounds(bounds, case.interior, T)
    return GHCase{T,typeof(case.background),typeof(case.γ0),
                  typeof(case.interior),typeof(case.refinement),
                  typeof(case.horizon),typeof(bounds),typeof(case.ε_KO),
                  typeof(case.gauge),typeof(case.holes),
                  typeof(case.gauge_momentum)}(
        case.background, case.box, case.periodic, case.reflecting, case.rotating,
        case.ε_KO, case.γ0, case.γ2,
        case.center, case.interior, case.refinement, case.horizon, bounds,
        case.chunk, case.gauge, case.holes, case.gauge_momentum)
end

"""
    with_dissipation(case::GHCase, ε_KO) -> GHCase

The same case with a different Kreiss–Oliger amplitude — a number, or a
[`HorizonDissipation`](@ref) about the case's hole — which is how step 8c's
calibration puts the `ε_KO(r)` profile on a case built with the exterior's
number. A reconstruction and not a mutation, for the reason
[`with_interior`](@ref) is (added in step 8c); the constructor's refusals
apply.
"""
function with_dissipation(case::GHCase{T}, ε_KO) where {T}
    ε = case_dissipation(ε_KO, case.center, T)
    return GHCase{T,typeof(case.background),typeof(case.γ0),
                  typeof(case.interior),typeof(case.refinement),
                  typeof(case.horizon),typeof(case.bounds),typeof(ε),
                  typeof(case.gauge),typeof(case.holes),
                  typeof(case.gauge_momentum)}(
        case.background, case.box, case.periodic, case.reflecting, case.rotating,
        ε, case.γ0, case.γ2,
        case.center, case.interior, case.refinement, case.horizon,
        case.bounds, case.chunk, case.gauge, case.holes, case.gauge_momentum)
end

"""
    horizon_dissipation(case::GHCase; ε_in, ε_out = case.ε_KO) -> HorizonDissipation

`CODE.md`'s `ε_KO(r)` profile for this case's hole (added in step 8c):
`ε_out` — by default the case's own number — at and outside the horizon's
smallest coordinate radius ([`horizon_min_radius`](@ref) of the background,
boost-contracted), rising to `ε_in` at the layer's outer radius `r_1` and
held inside it, about the case's own center.
"""
function horizon_dissipation(case::GHCase{T}; ε_in, ε_out=case.ε_KO) where {T}
    case.interior === nothing && throw(ArgumentError(
        "the dissipation profile rises from the horizon to the layer's outer " *
        "radius r_1, and this case has no interior, so no r_1."))
    case.interior isa HolesSpec && throw(ArgumentError(
        "a case of several holes takes ε_KO per hole as a HolesDissipation of one " *
        "HorizonDissipation about each hole's line (step B3); horizon_dissipation " *
        "builds one hole's."))
    case.interior isa Union{FittedSpec,TrackedSpec} && throw(ArgumentError(
        "the dissipation profile is a function of the radius about the " *
        "analytic center, and a tracked case's layer follows a surface: step " *
        "8c measured the profile off for a smooth target, and a tracked one " *
        "would have to be stated in the depth (not built in step 8d)."))
    ε_out isa Real || throw(ArgumentError(
        "the profile's exterior amplitude is a number, got a " *
        "$(typeof(ε_out)): pass `ε_out` explicitly for a case whose ε_KO is " *
        "already a profile."))
    return HorizonDissipation(T; ε_out=ε_out, ε_in=ε_in,
                              r_1=case.interior.r_1,
                              r_h=horizon_min_radius(case.background),
                              center=case.center)
end

"""
    minkowski_case(T = Float64; L, ε_KO, γ0, γ2)

Flat space on a periodic box of side `L` — `CODE.md`'s first row, the
robust-stability case. Its exact solution is `h = Π = 0`, so the
right-hand side is *exactly* zero on it, which is the sharpest statement
any test in this package makes about the kernel.
"""
minkowski_case(::Type{T}=Float64; L, ε_KO, γ0, γ2) where {T} =
    GHCase(T, Minkowski(); box=ntuple(_ -> (zero(T), T(L)), Val(3)),
           periodic=(true, true, true), ε_KO=ε_KO, γ0=γ0, γ2=γ2)

"""
    minkowski_octant_case(T = Float64; L, ε_KO, γ0, γ2, chunk = 0, rotating = false)

Flat space on the octant `[0, L]³` of the box `[−L, L]³`: reflecting at the
three faces through the origin and Dirichlet — Minkowski's `h = Π = 0`,
constant in time — at the three outer ones (added 2026-10-02). It is the
robust-stability case on the mesh a single black hole at the origin will run
on: a symmetry plane in every dimension, the nested cubes of
[`hole_forest`](@ref)`(; shape = :cube)` about the corner, and an outer
boundary that is not periodic. `rotating = true` (added 2026-10-04) is the
rotating octant a spinning hole runs on instead: the seam `(1, 2)` glues
`x = 0` to `y = 0` by a quarter turn about `z`, and only `z = 0` reflects.
"""
minkowski_octant_case(::Type{T}=Float64; L, ε_KO, γ0, γ2, chunk=zero(T),
                      rotating::Bool=false) where {T} =
    GHCase(T, Minkowski(); box=ntuple(_ -> (zero(T), T(L)), Val(3)),
           periodic=(false, false, false),
           reflecting=ntuple(d -> (!rotating || d == 3, false), Val(3)),
           rotating=rotating ? (1, 2) : nothing, ε_KO=ε_KO, γ0=γ0, γ2=γ2,
           chunk=chunk)

"""
    gauge_wave_case(T = Float64; A = 1//20, d = 1, ε_KO, γ0, γ2)

The Apples-with-Apples gauge wave, `ds² = −H dt² + H dx² + dy² + dz²` with
`H = 1 − A sin(2π(x − t)/d)` — flat spacetime in an oscillating chart,
travelling along `x` at coordinate speed 1, `CODE.md`'s second row and the
case that measures the scheme's order.

The box is one wavelength cubed and periodic in every dimension, so the
solution is exactly periodic and the mesh needs no boundary at all; one
crossing is `t = d`. `A = 1//20` is `PLAN.md`'s amplitude, written as a
rational so that the `Float32` and `Float64` runs are the same number
rounded once.
"""
gauge_wave_case(::Type{T}=Float64; A=T(1//20), d=one(T), ε_KO, γ0,
                γ2) where {T} =
    GHCase(T, GaugeWave(T(A), T(d)); box=ntuple(_ -> (zero(T), T(d)), Val(3)),
           periodic=(true, true, true), ε_KO=ε_KO, γ0=γ0, γ2=γ2)

"""
    shifted_minkowski_case(T = Float64; A = 1//2, w = 2, halfwidth = 2,
                           ε_KO, γ0, γ2)

Flat space in time-skewed coordinates `t̂ = t + A w tanh(x/w)` — static,
with a space-varying subluminal shift and, being non-harmonic, a
**sampled gauge source**. `CODE.md`'s third row, and the case that
exercises the `Hsrc` path and a nonzero `β^i`.

The profile `ψ′(x) = A sech²(x/w)` is a function of `x` alone and is not
periodic, so the box is Dirichlet in `x` and periodic in `y` and `z`
**(amended in step 3**; `CODE.md`'s "Boundaries: Periodic" had listed this
case as periodic in every dimension, which the profile is not: it is
*even* in `x`, so closing the box would join two equal values with
opposite gradients — a kink, which no stencil resolves and which every
error norm would then report as truncation error**)**. Being exactly
independent of `y` and `z`, the other two dimensions are periodic without
any mismatch at all. The Dirichlet data is the analytic solution, so the
boundary is exact; this is the case that puts [`dirichlet`](@ref) under
test.

`w = 2` on a box of half-width `2` **(proposed in step 3)**: what a
convergence study needs is the profile *resolved* at the coarsest
resolution it uses, and `w = 1` is not, at the three the suite can
afford. Measured at `q = 4`, `N = 8`, `roots = 2 … 4`: `w = 1` converges
at **3.6** and `w = 2` at **3.93**, with the same code — the shortfall is
the sech² profile against `h = L/16`, not the scheme. The Dirichlet
boundary is exact, so a profile that is still `0.42 A` at the face costs
nothing.
"""
shifted_minkowski_case(::Type{T}=Float64; A=T(1//2), w=T(2), halfwidth=T(2),
                       ε_KO, γ0, γ2) where {T} =
    GHCase(T, ShiftedMinkowski(T(A), T(w));
           box=ntuple(_ -> (-T(halfwidth), T(halfwidth)), Val(3)),
           periodic=(false, true, true), ε_KO=ε_KO, γ0=γ0, γ2=γ2)

"""
    hole_case(T = Float64, background; halfwidth, r_0, r_1, chunk,
              M = 1, center = (0,0,0), velocity = the background's,
              interior = :damped, margin = 8, ε_KO = 1//2,
              γ0 = GHSO2's recipe, γ2 = 0, w_ramp, ρ_ramp, target = nothing,
              refinement = nothing, horizon = nothing, bounds = nothing,
              octant = false, gauge_source = nothing)

A black hole in a **Dirichlet** box, with the damping layer of
`CODE.md`'s "The interior" and GHSO2's recipe near a hole — the shape both
[`kerr_schild_case`](@ref) and [`harmonic_kerr_case`](@ref) take, written
once because the only thing that differs between them is the chart.

The box is `[-halfwidth, halfwidth]³` and is Dirichlet in **every**
dimension: the exact solution is known everywhere at every time, so the
boundary data is the solution (`CODE.md`, "Boundaries"). `CODE.md`'s G4
asks for `halfwidth ≥ 20 M`; the suite's runs are far smaller and say so
where they are written, because the boundary is exact and a small box
costs accuracy rather than validity.

`ε_KO = 1//2` and `γ0 ≈ 1/M` are **GHSO2's measured requirements** with the
horizon in the domain (`notes/methods-ghso2.md`: `γ0 = 0` blows up at the
surface-gravity rate `κ`, and the grid-scale layer is cured by
`ε_KO ≈ 0.5`), so they are the defaults *here* and nowhere else — a
flat-space case has no business inheriting them silently. The default
`γ0` is a [`GaussianDamping`](@ref) of width `3 M` around the hole,
`1/M` at the center and `1/(10 M)` in the wave zone
**(proposed in step 5**: `CODE.md` asks for "a Gaussian of width a few `M`
… tapered to a small value in the wave zone" and leaves the three numbers
open**)**.

`r_0`, `r_1` and `chunk` have no defaults: the two radii are what
[`check_interior_radii`](@ref) measures against the mesh and the horizon,
and the chunk is the cadence the analysis record is written at. A
`:damped`, `:frozen` or `:pasted` layer without both radii is refused by
name, and a tracked one (`interior = FittedSpec(…)`, step 8d) with either —
its radii come from the horizon that was found.

`bounds = nothing` is the one default of step 8b's range projection, and it
means "off" (added in step 8b): a [`StateBounds`](@ref) has no default for
any of its ranges, and [`default_bounds`](@ref) is the named proposal a
caller asks for explicitly.

`octant = true` (added 2026-10-02) puts the hole on the octant `[0,
halfwidth]³` of that box instead: reflecting at the three faces through the
origin, Dirichlet at the outer three. It needs a hole that *is* its own
mirror image in every coordinate plane — at the origin, at rest, without
spin (a spin along `z` keeps only the `z` mirror) — and refuses any other.
`octant = :rotating` (added 2026-10-04) is the octant of a hole spinning
about `z`: the same box, reflecting at `z = 0` only, with TreeAMR's rotating
seam `(1, 2)` gluing the face `x = 0` to the face `y = 0` by a quarter turn
about the `z` axis. It needs a hole at the origin and at rest, with any spin
along `z` — the axisymmetric hole — and refuses any other; `true` is the
same as `:reflecting`. `octant = :quadrant` (added 2026-10-20) is the
quarter `(−halfwidth, halfwidth) × (0, halfwidth)²` of the box, reflecting at
`y = 0` and `z = 0` and Dirichlet at the other four faces: the domain of a
non-spinning hole on the `x` axis moving along it, which is its own mirror
image in both planes at every time. It needs that hole — center `(x₀, 0, 0)`,
velocity `(v, 0, 0)` with any `v`, `a = 0` — and refuses any other; its
forest takes the root brick `(2r, r, r)` ([`gh_forest`](@ref)).
`octant = :rotating_quadrant` (added 2026-10-21) is the quarter `(0,
halfwidth)² × (−halfwidth, halfwidth)` of the box, with the rotating seam
`(1, 2)` of `:rotating` gluing `x = 0` to `y = 0` by a quarter turn about `z`,
no mirror, and Dirichlet data at the four faces `x = L`, `y = L`, `z = ±L`:
the domain of a hole spinning about `z` and moving along it, which quarter
turns about `z` map onto itself at every time while no mirror does — the
motion breaks the `z` mirror and the spin the `x` and `y` ones. It needs that
hole — center `(0, 0, z₀)`, velocity `(0, 0, v)` with any `v`, any spin along
`z`, unrotated — and refuses any other; its forest takes the root brick
`(r, r, 2r)`.
`octant = :bitant` (added 2026-10-24) is the half `(−halfwidth, halfwidth)² ×
(0, halfwidth)` of the box, reflecting at `z = 0` and Dirichlet at the other
five faces: the domain of a hole spinning about `z` and moving in the plane
`z = 0`, which the `z` mirror maps onto itself at every time — a mirror keeps
a velocity in its plane and a spin along its normal. No rotation does: a half
turn keeps only the vectors along its axis, so it holds a spinning hole only
when the spin and the velocity both lie on that axis (`:rotating_quadrant`'s
case). It needs that hole — center `(x₀, y₀, 0)`, velocity `(v_x, v_y, 0)`,
any spin along `z`, unrotated — and refuses any other; its forest takes the
root brick `(2r, 2r, r)`.

`gauge_source` (added 2026-10-02) is `nothing` — the sampled `H_a(x)`, or no
source on a harmonic background — a [`KerrSchildSource`](@ref), or
`:algebraic`, which builds the source of an unrotated `KerrSchild` background
from its own mass and spin (`spin = (0, 0, a)`), at any position and — from
2026-10-20 — under any `boost`, with the hole's lab velocity
[`hole_velocity`](@ref) (`−u` for `boost(m, u)`). That is what lets a moving
Kerr-Schild hole run at all: its prescribed source depends on time, which the
sampled one cannot represent. `:composite` (added in step B1) is the same hole
as a [`CompositeKerrSchildSource`](@ref) of one [`TrackedHole`](@ref) on its
line from `center` ([`tracked_hole`](@ref)), which is `:algebraic` bit for bit;
any other [`AlgebraicGaugeSource`](@ref) — a [`RolledGaugeSource`](@ref) from
the hole's own source to a [`DampedHarmonicSource`](@ref), say — is passed
through, and checked at `t = 0`.
"""
function hole_case(::Type{T}, background; halfwidth, r_0=nothing, r_1=nothing,
                   chunk,
                   M=one(T), center=(zero(T), zero(T), zero(T)),
                   velocity=nothing, interior=:damped,
                   margin::Integer=8, ε_KO=T(1 // 2), γ0=nothing,
                   γ2=zero(T), w_ramp=T(1 // 2), ρ_ramp=T(1 // 2),
                   target=nothing, refinement=nothing, horizon=nothing,
                   bounds=nothing, octant=false,
                   gauge_source=nothing) where {T}
    # `r_0` and `r_1` have no default for step 5's sphere — they are what
    # `check_interior_radii` measures — and no meaning for the tracked
    # geometry, whose radii come from the horizon that was found (step 8d).
    if interior isa FittedSpec
        (r_0 === nothing && r_1 === nothing) || throw(ArgumentError(
            "a tracked case derives its layer's radii from the found horizon " *
            "(offset = m h and thickness = n_L h below it), so it takes no " *
            "r_0 or r_1; got r_0 = $r_0, r_1 = $r_1."))
    elseif interior isa TrackedSpec
        (r_0 === nothing && r_1 === nothing) || throw(ArgumentError(
            "a tracked analytic target's sphere carries its own radii " *
            "(TrackedSpec(T; r_0, r_1, …)), so the case takes no r_0 or r_1 " *
            "beside it; got r_0 = $r_0, r_1 = $r_1."))
    elseif interior !== nothing
        (r_0 === nothing || r_1 === nothing) && throw(ArgumentError(
            "a :$interior layer needs its two radii, r_0 (the frozen core) and " *
            "r_1 (the layer's outer radius), and they have no default: they " *
            "are what check_interior_radii measures against the mesh and the " *
            "horizon (CODE.md, \"The interior\")."))
    end
    # The damping profile moves with the hole, so it is built on the case's
    # own trajectory — the background's velocity unless one is given, and
    # then that one, checked by `GHCase` (amended in step 8e: it was built on
    # the keyword's default zero, which a boosted hole does not have).
    v = case_velocity(T, background, velocity)
    kind = octant === false ? :none : octant === true ? :reflecting : octant
    kind in (:none, :reflecting, :rotating, :quadrant, :rotating_quadrant, :bitant) ||
        throw(ArgumentError(
        "octant is false, true (the same as :reflecting), :rotating, " *
        ":quadrant, :rotating_quadrant or :bitant, got $(repr(octant))."))
    spin = hasproperty(background, :spin) ? background.spin : nothing
    if kind === :rotating
        (all(iszero, center) && all(iszero, v) && spin !== nothing) ||
            throw(ArgumentError(
            "a rotating octant turns the solution by quarter turns about the z " *
            "axis and mirrors it across z = 0, so the hole must be its own image " *
            "under both: at the origin, at rest, and spinning about z (Kerr-Schild " *
            "or Harmonic with any a, unrotated). Got center = $center, velocity = " *
            "$v and " * (spin === nothing ? "a background with no spin parameter" :
                         "a = $spin") * "."))
    elseif kind === :reflecting
        (all(iszero, center) && all(iszero, v) && spin !== nothing &&
         iszero(spin)) || throw(ArgumentError(
            "an octant case mirrors the solution across x = 0, y = 0 and z = 0, " *
            "so the hole must be its own mirror image in all three planes: at " *
            "the origin, at rest and without spin (Kerr-Schild or Harmonic with " *
            "a = 0) — a spinning hole has the rotating octant, octant = " *
            ":rotating. Got center = $center, velocity = $v and " *
            (spin === nothing ? "a background with no spin parameter" :
             "a = $spin") * "."))
    elseif kind === :quadrant
        # The hole may be translated and boosted: its spin is the bare one's.
        qspin = hole_spin(background)
        (iszero(center[2]) && iszero(center[3]) && iszero(v[2]) &&
         iszero(v[3]) && qspin !== nothing && iszero(qspin)) ||
            throw(ArgumentError(
            "a quadrant case mirrors the solution across y = 0 and z = 0, so the " *
            "hole must be its own mirror image in both planes at every time: on " *
            "the x axis, moving along it (or at rest), and without spin " *
            "(Kerr-Schild or Harmonic with a = 0, translated or boosted along x) " *
            "— a spin along z would keep only the z mirror, and one along x " *
            "neither. Got center = $center, velocity = $v and " *
            (qspin === nothing ? "a background with no spin parameter" :
             "a = $qspin") * "."))
    elseif kind === :rotating_quadrant
        # The hole may be translated and boosted along z: its spin is the bare
        # one's, and `hole_spin` refuses a rotated spinning hole (added
        # 2026-10-21).
        rspin = hole_spin(background)
        (iszero(center[1]) && iszero(center[2]) && iszero(v[1]) && iszero(v[2]) &&
         rspin !== nothing) || throw(ArgumentError(
            "a rotating quadrant turns the solution by quarter turns about the z " *
            "axis, so the hole must be its own image under them at every time: " *
            "on the z axis, moving along it (or at rest), and spinning about z " *
            "(Kerr-Schild or Harmonic with any a, unrotated, translated or " *
            "boosted along z) — a spin or a velocity across z would turn with " *
            "the quadrant. Got center = $center, velocity = $v and " *
            (rspin === nothing ? "a background with no spin parameter, or a " *
                                 "rotated spinning hole" : "a = $rspin") * "."))
    elseif kind === :bitant
        # The hole may be translated and boosted in the plane z = 0, and
        # `hole_spin` refuses a rotated spinning hole (added 2026-10-24).
        bspin = hole_spin(background)
        (iszero(center[3]) && iszero(v[3]) && bspin !== nothing) || throw(ArgumentError(
            "a bitant case mirrors the solution across z = 0, so the hole must be " *
            "its own mirror image in that plane at every time: in it, moving in it " *
            "(or at rest), and spinning about z (Kerr-Schild or Harmonic with any " *
            "a, unrotated, translated or boosted in the plane) — a mirror keeps a " *
            "velocity in its plane and a spin along its normal, and flips the " *
            "rest. Got center = $center, velocity = $v and " *
            (bspin === nothing ? "a background with no spin parameter, or a " *
                                 "rotated spinning hole" : "a = $bspin") * "."))
    end
    src = gauge_source === :algebraic ? algebraic_source(T, background) :
          gauge_source === :composite ?
          CompositeKerrSchildSource(tracked_hole(T, background; center=center)) :
          gauge_source
    damping = γ0 !== nothing ? γ0 :
              GaussianDamping(T; near=1 / T(M), far=1 / (10 * T(M)),
                              width=3 * T(M), center=HoleCenter(T, center, v))
    L = T(halfwidth)
    return GHCase(T, background;
                  box=ntuple(d -> (kind === :none ||
                                   (kind === :quadrant && d == 1) ||
                                   (kind === :rotating_quadrant && d == 3) ||
                                   (kind === :bitant && d ≤ 2) ? -L :
                                   zero(T), L), Val(3)),
                  periodic=(false, false, false),
                  reflecting=ntuple(d -> (kind === :reflecting ||
                                          (kind in (:rotating, :bitant) && d == 3) ||
                                          (kind === :quadrant && d ≥ 2), false),
                                    Val(3)),
                  rotating=kind in (:rotating, :rotating_quadrant) ? (1, 2) :
                           nothing, ε_KO=ε_KO,
                  γ0=damping,
                  γ2=γ2, center=center, velocity=v, interior=interior,
                  r_0=r_0 === nothing ? zero(T) : r_0,
                  r_1=r_1 === nothing ? zero(T) : r_1, margin=margin,
                  w_ramp=w_ramp,
                  ρ_ramp=ρ_ramp, target=target, refinement=refinement,
                  horizon=horizon, bounds=bounds, chunk=chunk, gauge_source=src)
end

hole_case(background; kwargs...) = hole_case(Float64, background; kwargs...)

# The spin parameter of the hole under `translate` and `boost`, which do not
# change it, or `nothing` for a background with none (added 2026-10-20). A
# rotation turns the spin's axis, so it is read only where the spin is zero
# and the turn is the identity on the hole.
hole_spin(bg) = hasproperty(bg, :spin) ? bg.spin : nothing
hole_spin(m::Union{SpacetimeMetrics.TranslatedMetric,SpacetimeMetrics.BoostedMetric}) =
    hole_spin(m.metric)
function hole_spin(m::SpacetimeMetrics.RotatedMetric)
    a = hole_spin(m.metric)
    return a !== nothing && iszero(a) ? a : nothing
end

# The `KerrSchildSource` of `gauge_source = :algebraic`: the mass and spin of
# the bare `KerrSchild` under any number of `translate`s and `boost`s, and the
# hole's lab velocity, `hole_velocity`'s — which is `−u` for `boost(m, u)`
# (amended 2026-10-20: it read a hole at rest only). A rotation is refused,
# since it turns the spin the source is given in the rest frame; a boost of a
# spinning hole is the source's own case, and a nested boost, whose rest-frame
# spin is Thomas-rotated, is what `check_gauge_source` refuses at construction.
function algebraic_source(::Type{T}, background) where {T}
    M, a, v = _kerr_schild_parameters(background)
    return KerrSchildSource(T; M=M, spin=(0, 0, a), velocity=v)
end

# The bare hole's mass and spin under `translate`s and `boost`s, the hole's lab
# velocity, and whether it is harmonic Kerr (added in step H4) or Kerr-Schild.
function _hole_parameters(background)
    bare = background
    while bare isa Union{SpacetimeMetrics.TranslatedMetric,SpacetimeMetrics.BoostedMetric}
        bare = bare.metric
    end
    bare isa Harmonic || return (_kerr_schild_parameters(background)..., false)
    v = hole_velocity(background)
    return bare.mass, bare.spin, (v[1], v[2], v[3]), true
end

# The bare `KerrSchild`'s mass and spin under `translate`s and `boost`s, and the
# hole's lab velocity.
function _kerr_schild_parameters(background)
    bare = background
    while bare isa Union{SpacetimeMetrics.TranslatedMetric,SpacetimeMetrics.BoostedMetric}
        bare = bare.metric
    end
    bare isa KerrSchild || throw(ArgumentError(
        "gauge_source = :algebraic reads the mass and spin of a Kerr-Schild hole " *
        "at rest or translated and boosted, unrotated, and its velocity from " *
        "hole_velocity; for any other hole pass KerrSchildSource(T; M, spin, " *
        "velocity) itself. Got a $(typeof(background))."))
    v = hole_velocity(background)
    return bare.mass, bare.spin, (v[1], v[2], v[3])
end

"""
    tracked_hole(T, background; center) -> TrackedHole{T}

The [`TrackedHole`](@ref) of a translated and boosted Kerr-Schild
`background` (added in step B1): its mass, its spin along `z`, its lab
velocity, on the line from `center` at `t = 0` without acceleration. Its
[`KerrSchildSource`](@ref) is `gauge_source = :algebraic`'s, bit for bit.
"""
function tracked_hole(::Type{T}, background; center) where {T}
    M, a, v = _kerr_schild_parameters(background)
    return TrackedHole(T; M=M, spin=(0, 0, a), center=center, velocity=v)
end

"""
    kerr_schild_case(T = Float64; M = 1, a = 0, v = 0, x0 = 0, axis = 1, halfwidth,
                     r_0, r_1, chunk, …)

`CODE.md`'s fourth row: a hole in **Kerr-Schild** Cartesian coordinates,
which is horizon-penetrating and *not* harmonic — so it carries a
**sampled gauge source**, and it is the case that puts the `Hsrc` path
under a hole rather than under a shift.

Its horizon's smallest coordinate radius is `r₊ = M + √(M² − a²)`, twice
the harmonic chart's at `a = 0`, which makes it the cheaper of the two
holes to resolve and the one a first test should use.

`v` and `x0` (added 2026-10-20) move the hole: it is at `(x0 + v t, 0, 0)`,
the background `translate(boost(KerrSchild(M, a), (−v, 0, 0)), (0, x0, 0, 0))`
— `boost(m, u)` moves the hole at `−u` ([`hole_velocity`](@ref)) — and the
case's center `(x0, 0, 0)`, its velocity derived from the background. `axis`
(added 2026-10-21) is the coordinate the hole sits and moves on, `1` by
default; `axis = 3` is the spinning hole moving along its spin, at `(0, 0, x0
+ v t)`, boosted by `(0, 0, −v)` and translated by `(0, 0, 0, x0)`, the hole
of `octant = :rotating_quadrant`. With `a ≠ 0` and `axis = 1` the hole spins
about `z` and moves across its spin, the hole of `octant = :bitant` (added
2026-10-24). A moving
hole needs `gauge_source = :algebraic` (or a [`KerrSchildSource`](@ref)): its
source depends on time, which the sampled one cannot represent. Pass them
exactly (`v = 1//5`), since they are converted once into `T`; `x0` replaces
`center`, which is refused beside it. With both zero the case is the one
above, the static hole at `center`.

Every other keyword is [`hole_case`](@ref)'s.
"""
function kerr_schild_case(::Type{T}=Float64; M=one(T), a=zero(T), v=zero(T),
                          x0=zero(T), axis::Integer=1, kwargs...) where {T}
    return moving_hole_case(T, KerrSchild(T(M), T(a)), "Kerr-Schild"; M=M, v=v, x0=x0,
                            axis=axis, kwargs...)
end

# The hole `bg` moved to `(x0 + v t)` along `axis`: `kerr_schild_case`'s motion,
# shared with `harmonic_kerr_case` (added 2026-11-12, step H2). With `v` and
# `x0` both zero it is the static hole at `center`, as before.
function moving_hole_case(::Type{T}, bg, chart::AbstractString; M, v, x0,
                          axis::Integer, kwargs...) where {T}
    axis in 1:3 || throw(ArgumentError(
        "axis is the coordinate the hole sits and moves on, 1, 2 or 3, got $axis."))
    iszero(v) && iszero(x0) && return hole_case(T, bg; M=T(M), kwargs...)
    xyz = ("x", "y", "z")[axis]
    haskey(kwargs, :center) && throw(ArgumentError(
        "a moving or translated $chart case is placed by x0, the hole's " *
        "$xyz at t = 0 on the $xyz axis, and its center is x0 along it; got " *
        "center = $(kwargs[:center]) beside v = $v and x0 = $x0. Leave center " *
        "unset."))
    on_axis(s) = ntuple(d -> d == axis ? s : zero(T), Val(3))
    iszero(v) || (bg = SpacetimeMetrics.boost(bg, SVector{3,T}(on_axis(-T(v)))))
    bg = SpacetimeMetrics.translate(bg, SVector{4,T}(0, on_axis(T(x0))...))
    return hole_case(T, bg; M=T(M), center=on_axis(T(x0)), kwargs...)
end

"""
    harmonic_kerr_case(T = Float64; M = 1, a = 0, v = 0, x0 = 0, axis = 1, halfwidth,
                       r_0, r_1, chunk, …)

`CODE.md`'s fifth row: a hole in **fully harmonic** Cartesian coordinates,
horizon penetrating and harmonic — `H ≡ 0` exactly, so no `Hsrc` field set
exists and the kernel is compiled without the gauge-source terms — and the
chart the proof-of-concept case is a boost of.

Its horizon's smallest coordinate radius is `√(M² − a²)`, which is `M` at
`a = 0` and about `0.44 M` at `a = 9/10`: the spinning hole is the
expensive one, and `CODE.md` names those bounds, not the exterior, as what
sets the finest spacing a run needs.

`v`, `x0` and `axis` (added 2026-11-12, step H2) move the hole as
[`kerr_schild_case`](@ref)'s do: it is at `x0 + v t` along `axis`, the
background `translate(boost(Harmonic(M, a), −v ê), x0 ê)`. A boost of a
harmonic chart is harmonic, so the moving hole takes no gauge source either —
the route of `CODE.md`'s "Harmonic gauge for the inspiral".

Every other keyword is [`hole_case`](@ref)'s.
"""
function harmonic_kerr_case(::Type{T}=Float64; M=one(T), a=zero(T), v=zero(T),
                            x0=zero(T), axis::Integer=1, kwargs...) where {T}
    return moving_hole_case(T, Harmonic(T(M), T(a)), "harmonic Kerr"; M=M, v=v, x0=x0,
                            axis=axis, kwargs...)
end

"""
    gh_forest(T = Float64, case::GHCase; N, roots, refined = false, comm = nothing)

A forest of `roots³` root blocks of `N³` points each, over the case's box
and with the case's periodicity — the mesh every test in step 3 runs on,
and, with `refined = true`, the **two-level** mesh that step 4 measures the
interface-order rule on.

`N` and `roots` have no defaults: they are the two numbers a convergence
study varies. `roots` is one count for every dimension or a brick of three,
`(r₁, r₂, r₃)` (added 2026-10-20, for the quadrant's `2 × 1 × 1` and the
rotating quadrant's `1 × 1 × 2`, and from 2026-10-24 the bitant's `2 × 2 × 1`;
see [`hole_case`](@ref)). TreeAMR's blocks are cubes with one isotropic spacing,
so the box's widths must be in the brick's proportions — the *cells* are
cubes, `widths[d]/roots[d]` one number — and `h = width[d]/(roots[d]·N)`.

`refined = true` refines the one root block that contains the point three
eighths of the way along each axis, and balances — TreeWave's
`wave_forest` pattern (added in step 4), with two differences that matter
here. It refines a **single** block rather than a middle sub-box, because
the interface study runs at `roots = 2`, where every root block *is* a
half of the domain; and the refined region is a fixed *block*, so that a
convergence study which doubles `N` leaves the block layout alone and
every spacing halves — `CODE.md`'s frozen-hierarchy protocol under
"Refinement and regridding", and the only way a rate measured on a refined
mesh means anything. One refined block in a periodic `2³` root grid has a
coarse-fine face on each of its six sides, so both directions of the
interface — prolongation into the fine ghosts, injection into the coarse
ones — are exercised.

The leading `T` is the type the whole run is computed in and reaches the
field set, the schedule and the state vector through the forest, which is
the only place it has to be said (TreeWave's `wave_forest`, which this
follows).

`comm` distributes the forest's blocks over a communicator — an `MPI.Comm`
with `using MPI` and `MPI.Init()` done, or anything TreeAMR's `communicator`
accepts — and `nothing`, the default, is serial (added 2026-10-19). Every
rank calls this with the same arguments; the forest itself is then whole on
every rank, and [`evolve!`](@ref) runs over it. See "Running distributed" in
`CODE.md`.
"""
function gh_forest(::Type{T}, case::GHCase; N, roots, refined=false,
                   comm=nothing) where {T}
    widths = ntuple(d -> case.box[d][2] - case.box[d][1], Val(3))
    brick = root_brick(roots)
    cell = ntuple(d -> widths[d] / brick[d], Val(3))
    all(c -> c ≈ cell[1], cell) || throw(ArgumentError(
        "TreeAMR's blocks are cubes with a single spacing per level, so a " *
        "brick whose root blocks are not would have anisotropic cells: the " *
        "box's widths $widths over the brick of roots $brick give root blocks " *
        "of widths $cell. The root blocks must be cubes: choose a brick in the " *
        "proportions of the box."))
    forest = Forest{T}(brick; N=N, periodic=case.periodic,
                       reflecting=case.reflecting, rotating=seam_dims(case),
                       extents=case.box, comm=comm)
    refined || return forest
    xref = ntuple(d -> case.box[d][1] + 3 * widths[d] / 8, Val(3))
    targets = filter(forest.leaves) do k
        ext = block_extent(forest, k)
        all(d -> ext[d][1] ≤ xref[d] < ext[d][2], 1:3)
    end
    length(targets) == 1 || throw(ArgumentError(
        "the two-level mesh refines exactly the one root block holding " *
        "$xref, but $(length(targets)) blocks claim it — which means the " *
        "reference point landed on a block face, and a mesh that depends on " *
        "which side it lands is not a mesh a convergence study can be " *
        "frozen on"))
    refine!(forest, targets)
    balance!(forest)
    return forest
end

gh_forest(case::GHCase; kwargs...) = gh_forest(Float64, case; kwargs...)

# The brick of root blocks from `gh_forest`'s `roots`: one count for every
# dimension, or three (added 2026-10-20).
function root_brick(roots)
    brick = roots isa Integer ? (roots, roots, roots) :
            length(roots) == 3 && all(r -> r isa Integer, roots) ?
            (roots[1], roots[2], roots[3]) :
            throw(ArgumentError(
                "roots is one count of root blocks for every dimension or a " *
                "brick of three counts, (r₁, r₂, r₃), got $(repr(roots))."))
    all(>(0), brick) || throw(ArgumentError(
        "every dimension needs at least one root block, got roots = $(repr(roots))."))
    return map(Int, brick)
end

"""
    hole_forest(T = Float64, case::GHCase; N, roots, center = case's, radii,
                levels = length(radii), shape = :ball, path = nothing,
                comm = nothing)

A **fixed** nested hierarchy of `levels` shells around `center`: the
uniform forest of [`gh_forest`](@ref), then, for each level `ℓ`, every
leaf of level `ℓ − 1` whose extent reaches within `radii[ℓ]` of the center
refined and the forest balanced.

This is **not** the refinement mechanism. The indicator that chooses a
mesh from the solution is step 6's `refinement.jl`; this is the *frozen
hierarchy* `CODE.md`'s convergence protocol is stated on — "the block
layout is unchanged and every spacing halves" — and the first mesh the
interior layer is tested on. Which blocks are refined depends on `radii`,
`roots` and `levels` and on nothing else, so **doubling `N` leaves the
layout alone and halves every spacing**, which is the only way a rate
measured around a hole means anything. TreeAMR's `wave_forest` pattern,
as [`gh_forest`](@ref)`(; refined = true)` is.

`radii` is one radius per level and must decrease: the shells nest, and a
shell that grew outward would refine a region its parent level does not
cover, which 2:1 balance would then have to repair by refining half the
domain. The default `center` is the case's own `c(0)`, because that is
where its hole is at the time the hierarchy is built.

`levels` is `length(radii)` and is accepted explicitly so that a caller
that says both is told when they disagree rather than silently getting one
of them.

`shape = :cube` (added 2026-10-02) makes each shell the cube
`|x − center|_∞ < radii[ℓ]` instead of the ball: a leaf is refined when its
extent overlaps the open cube, so a block that only touches the cube's face
is not. With the center on a corner of the box — an octant's origin — the
shells are the boxes `[0, R]³`, and with `radii` a power of two times the
block width they are exactly unions of blocks. The ball keeps its closed
`≤`, which every existing hierarchy was built with.

`path` (added 2026-10-20) is `nothing` or a displacement `Δc`, and then
each shell is swept along the segment `[center, center + Δc]`: the set of
points within `radii[ℓ]` of the segment — the **capsule** for `:ball`
(Euclidean distance `≤ R`, closed as the ball is) and, for `:cube`, the
union of the open cubes centred on the segment, which for a `Δc` along an
axis is the open box `(min − R, max + R)` along it and `(c − R, c + R)`
across. It is the frozen hierarchy of a hole that crosses the mesh: built
once around the whole trajectory `c(t)`, `0 ≤ t ≤ t_end`, with
`Δc = v t_end`, so that the hole never leaves its finest level and no
regrid is needed. With `path = nothing` the shells are the ones above, bit
for bit. `roots` is [`gh_forest`](@ref)'s, a count or a brick of three.

`comm` is [`gh_forest`](@ref)'s (added 2026-10-19).
"""
function hole_forest(::Type{T}, case::GHCase; N, roots,
                     center=center_at(case.center, zero(T)), radii,
                     levels::Integer=length(radii), shape::Symbol=:ball,
                     path=nothing, comm=nothing) where {T}
    shape in (:ball, :cube) || throw(ArgumentError(
        "a shell is a :ball (|x − c| ≤ R) or a :cube (|x − c|_∞ < R), got " *
        ":$shape"))
    path === nothing || length(path) == 3 || throw(ArgumentError(
        "path is nothing or the displacement Δc of the segment [c, c + Δc] the " *
        "shells are swept along, three numbers, got $(repr(path))."))
    length(radii) == levels || throw(ArgumentError(
        "hole_forest takes one radius per refinement level, but levels = " *
        "$levels and radii has $(length(radii)) entries: the shells are the " *
        "hierarchy, and a level without a radius has nothing to be built " *
        "around."))
    all(ℓ -> radii[ℓ] > 0, 1:levels) || throw(ArgumentError(
        "every shell radius must be positive, got radii = $radii"))
    all(ℓ -> radii[ℓ] ≤ radii[ℓ - 1], 2:levels) || throw(ArgumentError(
        "the shells must nest, so the radii must not increase with the " *
        "level, but radii = $radii. A shell wider than its parent's would " *
        "ask for a fine block outside the coarser refined region, and 2:1 " *
        "balance would answer by refining everything between them."))
    forest = gh_forest(T, case; N=N, roots=roots, comm=comm)
    c = ntuple(d -> T(center[d]), Val(3))
    Δc = path === nothing ? nothing : ntuple(d -> T(path[d]), Val(3))
    for ℓ in 1:levels
        R = T(radii[ℓ])
        targets = filter(forest.leaves) do k
            level(k) == ℓ - 1 || return false
            ext = block_extent(T, forest, k)
            return Δc === nothing ?
                   (shape === :ball ? _box_meets_ball(ext, c, R) :
                    _box_meets_cube(ext, c, R)) :
                   (shape === :ball ? _box_meets_capsule(ext, c, Δc, R) :
                    _box_meets_swept_cube(ext, c, Δc, R))
        end
        isempty(targets) && throw(ArgumentError(
            "no leaf of level $(ℓ - 1) comes within radii[$ℓ] = $R of " *
            (Δc === nothing ? "$c" : "the segment from $c by $Δc") *
            ", so shell $ℓ would refine nothing: either the center is " *
            "outside the box, or the radii fall faster than the block size " *
            "does and the hierarchy stops before the level it was asked for."))
        refine!(forest, targets)
        balance!(forest)
    end
    return forest
end

hole_forest(case::GHCase; kwargs...) = hole_forest(Float64, case; kwargs...)

"""
    holes_forest(T = Float64, case::GHCase; N, roots, radii, levels = length(radii),
                 shape = :ball, path = 0, comm = nothing, layout = nothing)

[`hole_forest`](@ref)'s fixed nested hierarchy about **every** hole of a case of
several holes (added in step B3): at level `ℓ` every leaf of level `ℓ − 1` that
meets the shell of radius `radii[ℓ]` about any hole's initial center is refined,
and the forest balanced — the union of the holes' hierarchies, which is what a
frozen-hierarchy run of a pair is stated on: doubling `N` leaves the layout alone
and halves every spacing. `shape` and `comm` are `hole_forest`'s.

`path > 0` (added in step H4) sweeps each shell along the hole's way to the
holes' center of mass, a length `path` from its initial center (never past the
center of mass): the capsule a head-on pair falls through, so that a run to the
merger needs no regrid and is stated on one frozen hierarchy.

With `layout`, a TreeMultiPatch ball (added 2026-12-10, the solved pair on the
ball), the forest is the ball's (`layout_forest`, whose roots are the layout's, so
`roots` is not given), and only the cube's leaves are refined, by their physical
boxes ([`leaf_box`](@ref)): the holes are in the cube, and the shells hold no
refinement (`CODE.md`, "A hole in the cube"). Whether a refined block is one the
ball's regrid would keep at its level is asked once the run's schedule exists
([`check_refined_kept`](@ref), in [`evolve!`](@ref)): TreeAMR's rule needs it.
"""
function holes_forest(::Type{T}, case::GHCase; N, roots=nothing, radii,
                      levels::Integer=length(radii), shape::Symbol=:ball,
                      path=0, comm=nothing, layout=nothing) where {T}
    case.holes === nothing && throw(ArgumentError(
        "holes_forest refines about a case's holes, and this case has none: " *
        "hole_forest is one hole's."))
    shape in (:ball, :cube) || throw(ArgumentError(
        "a shell is a :ball (|x − c| ≤ R) or a :cube (|x − c|_∞ < R), got :$shape"))
    length(radii) == levels || throw(ArgumentError(
        "holes_forest takes one radius per refinement level, but levels = $levels " *
        "and radii has $(length(radii)) entries."))
    all(ℓ -> radii[ℓ] ≤ radii[ℓ - 1], 2:levels) || throw(ArgumentError(
        "the shells must nest, so the radii must not increase with the level, but " *
        "radii = $radii."))
    T(path) ≥ 0 || throw(ArgumentError("path is a length, got $path."))
    (layout === nothing) == (roots !== nothing) || throw(ArgumentError(
        "holes_forest takes roots on a brick and a layout on the ball, whose roots " *
        "are the layout's; got roots = $(repr(roots)) and " *
        "$(layout === nothing ? "no layout" : "a layout")."))
    forest = layout === nothing ? gh_forest(T, case; N=N, roots=roots, comm=comm) :
             TreeMultiPatch.layout_forest(T, layout; N=N, comm=comm)
    # A leaf's box in the holes' coordinates: the brick's own, the cube's mapped
    # (`nothing` on a shell, which is never refined).
    extent(k) = layout === nothing ? block_extent(T, forest, k) :
                (b = leaf_box(T, forest, k, layout); b === nothing ? nothing : b[1])
    cs = [ntuple(d -> T(h.center[d]), Val(3)) for h in case.holes]
    # Each hole's sweep toward the center of mass, `path` long at most (step H4).
    com = center_at(holes_center(ntuple(A -> case.holes[A], length(case.holes))),
                    zero(T))
    Δcs = map(case.holes) do h
        δ = com - SVector{3,T}(h.center)
        n = sqrt(sum(abs2, δ))
        ℓ = min(T(path), n)
        ntuple(d -> n > 0 ? ℓ * δ[d] / n : zero(T), Val(3))
    end
    meets(ext, A, R) = iszero(T(path)) ?
                       (shape === :ball ? _box_meets_ball(ext, cs[A], R) :
                        _box_meets_cube(ext, cs[A], R)) :
                       (shape === :ball ? _box_meets_capsule(ext, cs[A], Δcs[A], R) :
                        _box_meets_swept_cube(ext, cs[A], Δcs[A], R))
    for ℓ in 1:levels
        R = T(radii[ℓ])
        targets = filter(forest.leaves) do k
            level(k) == ℓ - 1 || return false
            ext = extent(k)
            ext === nothing && return false
            return any(A -> meets(ext, A, R), eachindex(cs))
        end
        isempty(targets) && throw(ArgumentError(
            "no leaf of level $(ℓ - 1) comes within radii[$ℓ] = $R of a hole, so " *
            "shell $ℓ would refine nothing."))
        refine!(forest, targets)
        balance!(forest)
    end
    return forest
end

holes_forest(case::GHCase; kwargs...) = holes_forest(Float64, case; kwargs...)

# Whether the extent `ext` overlaps the open cube `|x − c|_∞ < R` — strictly,
# so that a block sharing only a face with the cube is outside it.
_box_meets_cube(ext, c, R) =
    all(d -> ext[d][1] < c[d] + R && ext[d][2] > c[d] - R, 1:3)

# Whether the extent `ext` overlaps the union of the open cubes
# `|x − (c + sΔc)|_∞ < R`, `0 ≤ s ≤ 1` (added 2026-10-20) — `_box_meets_cube`
# swept along the segment, with the same strict overlap. Per dimension the
# cube at `s` overlaps the extent for `s` in an open interval (or for every `s`
# or none, where `Δc[d] = 0`), and the union meets the extent when those
# intervals and `[0, 1]` have a common point.
function _box_meets_swept_cube(ext, c, Δc, R)
    lo, lo_open = zero(R), false     # the common interval's ends, and whether
    hi, hi_open = one(R), false      # each is open
    for d in 1:3
        a = ext[d][1] - c[d] - R     # the overlap is a < s Δc[d] < b
        b = ext[d][2] - c[d] + R
        if iszero(Δc[d])
            (a < 0 && b > 0) || return false
            continue
        end
        sa, sb = a / Δc[d], b / Δc[d]
        Δc[d] < 0 && ((sa, sb) = (sb, sa))
        (sa > lo || (sa == lo && !lo_open)) && ((lo, lo_open) = (sa, true))
        (sb < hi || (sb == hi && !hi_open)) && ((hi, hi_open) = (sb, true))
    end
    return lo < hi || (lo == hi && !lo_open && !hi_open)
end

# Whether the extent `ext` comes within `R` of the segment `[c, c + Δc]`
# (added 2026-10-20): the capsule, closed as `_box_meets_ball` is. The squared
# distance from `c + sΔc` to the box is convex and piecewise quadratic in `s`,
# with breaks where a coordinate crosses a face; on each piece it is minimised
# in closed form.
function _box_meets_capsule(ext, c, Δc, R)
    p(s) = ntuple(d -> c[d] + s * Δc[d], Val(3))
    dist(s) = first(_box_radii(ext, p(s)))
    breaks = [zero(R), one(R)]
    for d in 1:3, face in (ext[d][1], ext[d][2])
        iszero(Δc[d]) && continue
        s = (face - c[d]) / Δc[d]
        zero(R) < s < one(R) && push!(breaks, s)
    end
    sort!(breaks)
    best = min(dist(zero(R)), dist(one(R)))
    for i in 1:(length(breaks) - 1)
        s0, s1 = breaks[i], breaks[i + 1]
        s1 > s0 || continue
        # On this piece each coordinate is below, inside or above its slab
        # throughout; the gaps of those outside are linear in `s`, `α + β s`.
        sm = (s0 + s1) / 2
        num, den = zero(R), zero(R)
        for d in 1:3
            x = c[d] + sm * Δc[d]
            face = x < ext[d][1] ? ext[d][1] : x > ext[d][2] ? ext[d][2] : nothing
            face === nothing && continue
            α, β = c[d] - face, Δc[d]
            num -= α * β
            den += β * β
        end
        s = den > 0 ? clamp(num / den, s0, s1) : sm
        best = min(best, dist(s))
    end
    return best ≤ R
end

"""
    background_state(background, t, x) -> (h, Π, ∂h)

The analytic state of a background at `(t, x)`: the offset metric
`h_ab = g_ab − η_ab`, the densitised momentum
`Π_ab = (√γ/α)(∂_t − β^i ∂_i) g_ab`, and the spatial gradients
`∂h[i] = ∂_i h_ab`, all packed in the `(tt, tx, …, zz)` order.

**This is the one place the two derivative index conventions meet.**
`dmetric` returns `dg[a, b, c] = ∂_c g_ab`, so `dg[:, :, 1]` is `∂_t g`
and `dg[:, :, i+1]` is `∂_i g`; everything downstream of here speaks
GHSO2's `∂_a g_bc` (`CLAUDE.md`, "Two derivative index conventions"). The
gradients are the *analytic* ones, not differences of the sampled state:
`CODE.md`, "Initial data and backgrounds", keeps GHSO2's discrete-gradient
`Π` as a post-pass option for G4 and measures there whether it changes a
hole's stationarity.

Generic in the element type of `x`, including `ForwardDiff` duals, so that
a test may differentiate it — which is how `test/initialdata_tests.jl`
checks the conversion against a spelling that does not use `dmetric` at
all. It is also a kernel argument's body: [`state_callback`](@ref) and
[`dirichlet`](@ref) are closures around it, evaluated per point inside
`fill_by_coordinates!` and the boundary hook.
"""
@inline function background_state(bg, t, x)
    h, Π, ∂h, _ = _background_state(bg, t, x)
    return h, Π, ∂h
end

# The one dual pass, returning `∂_t h` beside the state: `dg[:, :, 1]`, which
# `background_state` reads for `Π` and drops (the rate of a moving layer's
# target, [`background_state_rate`](@ref), keeps it).
@inline function _background_state(bg, t, x)
    D = typeof(x[1])
    p = SVector{4,D}(D(t), x[1], x[2], x[3])
    g, dg = dmetric(bg, p)
    h = pack_g(g)
    ∂ₜg = pack_sym(SMatrix{4,4,D}(dg[a, b, 1] for a in 1:4, b in 1:4))
    ∂h = ntuple(Val(3)) do i
        pack_sym(SMatrix{4,4,D}(dg[a, b, i + 1] for a in 1:4, b in 1:4))
    end
    _, _, α, β, _, sqrtγ = metric_quantities(_sym4(h))
    Π = (sqrtγ / α) * (∂ₜg - β[1] * ∂h[1] - β[2] * ∂h[2] - β[3] * ∂h[3])
    return h, Π, ∂h, ∂ₜg
end

"""
    background_state_rate(background, t, x, δ) -> (h, Π, ∂ₜh, ∂ₜΠ)

The analytic state at `(t, x)` and its rate at fixed `x`: what the `:damped`
layer of a moving hole relaxes toward and how fast that target moves (added
2026-10-20; `CODE.md`, "The interior").

`h`, `Π` and `∂ₜh = ∂_t g_ab` are [`background_state`](@ref)'s one dual pass —
`dmetric`'s `dg[:, :, 1]`, its derivative axis last, packed as the rest of the
state is. `∂ₜΠ` needs the metric's second derivatives, which no pass here
makes; it is the **centered difference** of `Π` at `t ± δ`, two more passes,

    ∂ₜΠ ≈ (Π(t + δ) − Π(t − δ)) / (2δ) ,

divided by the difference of the two times as rounded, not by `2δ`. Why a
difference and not SpacetimeMetrics' `ddmetric` or `−v · ∇Π`: `ddmetric` is a
second nested dual pass in every interior kernel (the ADM monitor's, `18 s` to
compile and register-heavy on a device) plus the chain rule of `√γ/α` in
time, and `−v · ∇Π` needs the same second derivatives and holds only for a
background that translates rigidly. The difference holds for any target —
step 8c's targets included — and costs two passes in the layer only. With
`δ = ε^{1/3} r_0` ([`layer_rate_step`](@ref)) its truncation is
`O(δ² |∂³_t Π|)` and its roundoff `O(ε |Π|/δ)`, about `10⁻¹¹ |Π|` at `Float64`
near a hole — ten orders below the lag `|∂_t u|/ρ_max` the rate removes.
"""
@inline function background_state_rate(bg, t, x, δ)
    h, Π, _, ∂ₜh = _background_state(bg, t, x)
    tp = t + δ
    tm = t - δ
    _, Πp, _, _ = _background_state(bg, tp, x)
    _, Πm, _, _ = _background_state(bg, tm, x)
    ∂ₜΠ = (Πp - Πm) / (tp - tm)
    return h, Π, ∂ₜh, ∂ₜΠ
end

"""
    core_target_rate(interior, background, t, x, δ) -> (∂ₜh, ∂ₜΠ)

The rate of a moving `:damped` core's target at the core point `x` (added
2026-10-20): the time derivative of the analytic state at the core rule's
point, `t ↦ u_exact(t, c(t) + r_0 n̂(t))` with `n̂ = (x − c(t))/|x − c(t)|`
([`core_position`](@ref)), by the centered difference of
[`background_state_rate`](@ref) at `t ± δ` — the target moves with `c(t)` and
turns with `n̂`, so its rate is neither `∂_t u_exact` nor zero.

Scaled by [`core_rate_weight`](@ref), and zero without a pass where that is
zero: `n̂` turns at `|v|/r`, so the rate grows as `r_0/r` toward the center
and jumps where the center's path crosses a grid point, where no difference is
a rate. The points that matter are those about to leave the core on its
trailing side: they spend `(r_0/2)/|v|` in the outer half, many relaxation
times `1/ρ_max`, so what they carry out of the core is the target there.
"""
@inline function core_target_rate(int, bg, t, x, δ)
    T = typeof(δ)
    s = core_rate_weight(int, interior_radius(int, t, x))
    z = zero(SVector{10,T})
    iszero(s) && return z, z
    tp = t + δ
    tm = t - δ
    hp, Πp, _, _ = _background_state(bg, tp, core_position(int, tp, x))
    hm, Πm, _, _ = _background_state(bg, tm, core_position(int, tm, x))
    f = s / (tp - tm)
    return f * (hp - hm), f * (Πp - Πm)
end

"""
    state_tuple(background, t, x) -> NTuple{20}

`(h..., Π...)`, the 20 evolved values at one point — [`background_state`](@ref)
in the shape TreeAMR's `AllVariables` callbacks return.

The spatial gradients are dropped here and *not* stored: the evolution
takes them from the mesh, and keeping the analytic ones would be a second
opinion about a quantity the scheme has to produce for itself.
"""
@inline function state_tuple(bg, t, x)
    h, Π, _ = background_state(bg, t, x)
    return (Tuple(h)..., Tuple(Π)...)
end

"""
    case_state_tuple(background, interior, t, x) -> NTuple{20}

The 20 evolved values the *case* puts at `x`: the background's, except
inside the frozen core, where [`core_position`](@ref) sends the query to
the sphere `r_0` along the ray.

`CODE.md`, "The frozen core": the core holds finite data and is never
read, and it is filled with the analytic solution on the sphere `r_0`
along the ray — continuous at `r_0`, finite everywhere. This is the one
function that applies that rule, and every path that writes the analytic
solution into a field set goes through it: the initial data, the error
reference, and the Dirichlet hook (where the core is nowhere near the
boundary and the rule is the identity, which is why it costs nothing to
be consistent).

`interior === nothing` is no hole and the rule is the identity, so the
whole branch folds away for every case up to step 4.
"""
@inline case_state_tuple(bg, interior, t, x) =
    state_tuple(bg, t, core_position(interior, t, x))

"""
    state_callback(case::GHCase, t) -> AllVariables

The case's exact state at time `t` as the coordinate callback
`fill_by_coordinates!` and `adapt_to_initial_data!` take: `x ↦ (h…, Π…)`,
once per point, all 20 variables at once — with the frozen core's rule
applied (added in step 5; see [`case_state_tuple`](@ref)).

It closes over the background, the interior and `t` — all `isbits`, none a
`Type` — so it is a kernel argument like any other and runs wherever the
field set lives (`CODE.md`, "Initial data and backgrounds"; the dependency
risk it names is what `test/prerequisite_tests.jl` settles on the CPU).

Built fresh at each call with that call's time, which is the rule for
every hook in this package: the initial data at `t = 0`, the error
reference at the end of a chunk, the Dirichlet data at every ghost fill
(`CLAUDE.md`, "Hooks depend on time").
"""
function state_callback(case::GHCase{T}, t; interior=case.interior) where {T}
    bg = data_background(case)
    int = interior
    int isa Union{FittedSpec,TrackedSpec,HolesSpec} && throw(ArgumentError(
        "this case's interior is a $(nameof(typeof(int))), the rule a tracked " *
        "geometry is built by: the core rule needs the geometry itself — pass " *
        "`interior = fitted_interior(…)` or `tracked_interior(…)`, which is " *
        "what evolve! does for the initial data (steps 8d and B2)."))
    interior_variant(int) === :fitted && throw(ArgumentError(
        "a :fitted interior's initial data is the analytic solution outside " *
        "the offset surface and the fit of it inside, read from the target " *
        "cache (fitted_state_kernel!, which evolve! runs): a coordinate " *
        "callback would evaluate the analytic solution inside, where the " *
        "fitted variant exists not to (decided in review, step 8e)."))
    tt = T(t)
    # Several holes with the gauge-consistent momentum (step B3): `Π` from
    # `C_a = 0` under the holes' source at `t = 0`, at the core rule's point.
    if case.interior isa HolesSpec && case.interior.gauge_momentum
        src = holes_data_source(T, case)
        return AllVariables(x -> gauge_state_tuple(bg, src, int, tt, x))
    end
    return AllVariables(x -> case_state_tuple(bg, int, tt, x))
end

"""
    holes_data_source(T, case) -> source

The source a case of several holes' gauge-consistent data are made under at
`t = 0` (`momentum = :gauge`): the holes' composite Kerr-Schild source, or for
harmonic holes `H = 0` — the zero `SVector{4}` [`gauge_consistent_state`](@ref)
takes as the lowered source itself — whatever the case's roll-on later does
(added in step H4). A roll-on from zero at `t_0 = 0` is zero at `t = 0` too.
"""
holes_data_source(::Type{T}, case::GHCase) where {T} =
    case.holes[1].harmonic ? zero(SVector{4,T}) : holes_source(T, case.holes)

"""
    gauge_consistent_state(src, background, t, x) -> (h, Π)

The state at `(t, x)` whose `∂_t g_tb` makes the gauge constraint vanish under
the algebraic source `src` (added in step B3): the background's `g`, its spatial
gradients and its `∂_t g_ij`, and `∂_t g_tt`, `∂_t g_ti` from `C_a = H_a + Γ_a = 0`
— [`gauge_consistent_momentum`](@ref)'s four decoupled equations, `Γ_t = Γ⁰_t +
½ g^{tt} X_t`, `Γ_i = Γ⁰_i + g^{tt} X_i` with `X_b = ∂_t g_tb` — then `Π =
(√γ/α)(∂_t g − β^i ∂_i g)`. What a case of several holes with `momentum = :gauge`
starts from and writes at its boundary.
"""
@inline function gauge_consistent_state(src, bg, t, x)
    h, Π, _, _ = _gauge_consistent_background(src, bg, t, x)
    return h, Π
end

# `gauge_consistent_state` with the spatial gradients and `∂_t g` beside it, in
# `_background_state`'s shape: the state of a superposition whose momentum is
# the gauge's (step H4).
@inline function _gauge_consistent_background(src, bg, t, x)
    D = typeof(x[1])
    p = SVector{4,D}(D(t), x[1], x[2], x[3])
    g, dg = dmetric(bg, p)
    h = pack_g(g)
    gu = inv(g)
    Hl = _source_value(effective_source(src, t), x, t, h)
    # `∂_c g_ab` with `∂_t g_tb = 0`: `dg[a, b, c]` is SpacetimeMetrics' `∂_c g_ab`.
    dz(a, b, c) = (c == 1 && (a == 1 || b == 1)) ? zero(D) : dg[a, b, c]
    Γ0 = SVector{4,D}(sum(gu[b, c] * dz(a, c, b) for b in 1:4, c in 1:4) -
                      sum(gu[b, c] * dz(b, c, a) for b in 1:4, c in 1:4) / 2
                      for a in 1:4)
    Xt = -2 * (Hl[1] + Γ0[1]) / gu[1, 1]
    Xi = SVector{3,D}(-(Hl[i + 1] + Γ0[i + 1]) / gu[1, 1] for i in 1:3)
    ∂ₜg = SMatrix{4,4,D}((a == 1 && b == 1) ? Xt : a == 1 ? Xi[b - 1] :
                         b == 1 ? Xi[a - 1] : dg[a, b, 1] for a in 1:4, b in 1:4)
    ∂h = ntuple(Val(3)) do i
        pack_sym(SMatrix{4,4,D}(dg[a, b, i + 1] for a in 1:4, b in 1:4))
    end
    _, _, α, β, _, sqrtγ = metric_quantities(_sym4(h))
    ∂ₜh = pack_sym(∂ₜg)
    Π = (sqrtγ / α) * (∂ₜh - β[1] * ∂h[1] - β[2] * ∂h[2] - β[3] * ∂h[3])
    return h, Π, ∂h, ∂ₜh
end

"""
    GaugeMomentum(source, background)

What the state of a case with `momentum = :gauge` is evaluated from: the background's
`g` at `(t, x)` and the `Π` that makes `C_a = H_a + Γ_a = 0` under `source` there
([`gauge_consistent_state`](@ref)). [`background_state`](@ref) and everything built on
it take it where they take a metric, so that the initial data, the outer boundary's
hook, its rate and the error's reference are one state ([`data_background`](@ref)).
"""
struct GaugeMomentum{S,B}
    source::S
    background::B
end
Adapt.@adapt_structure GaugeMomentum

@inline _background_state(m::GaugeMomentum, t, x) =
    _gauge_consistent_background(m.source, m.background, t, x)

# The rate of the state as data given at every `t`: `∂_t h` is the background's own,
# not the evolution's `∂_t g` that `Π` was made from, and `∂_t Π` differences the
# gauge-consistent `Π`.
@inline function background_state_rate(m::GaugeMomentum, t, x, δ)
    h, Π, _, _ = _background_state(m, t, x)
    _, _, _, ∂ₜh = _background_state(m.background, t, x)
    tp = t + δ
    tm = t - δ
    _, Πp, _, _ = _background_state(m, tp, x)
    _, Πm, _, _ = _background_state(m, tm, x)
    return h, Π, ∂ₜh, (Πp - Πm) / (tp - tm)
end

"""
    data_background(case::GHCase) -> background or GaugeMomentum

What the case's state is evaluated from: its background, or with `momentum = :gauge`
on one background the [`GaugeMomentum`](@ref) of it under the case's source. The
choice is in the case's type, so a hook built at every fill is type-stable.
"""
data_background(case::GHCase) = _data_background(case.gauge_momentum, case)
_data_background(::Val{false}, case) = case.background
_data_background(::Val{true}, case) = GaugeMomentum(case.gauge, case.background)

# The 20 values of the gauge-consistent state at `x`, with the core rule.
@inline function gauge_state_tuple(bg, src, interior, t, x)
    h, Π = gauge_consistent_state(src, bg, t, core_position(interior, t, x))
    return (Tuple(h)..., Tuple(Π)...)
end

"""
    fill_exact!(fs::FieldSet, case::GHCase, t)

Fill `fs` with the case's exact state at time `t` — the initial data, and
the reference an error norm is taken against.

One line over [`state_callback`](@ref), written out because it is the
call every study makes twice, and because a field set filled from a
*different* layout than the state's would sample the solution at
different points (TreeWave's note on the error field set).

`layout` (added in step B5) is the atlas of a forest of patches, through which
each point's logical position is mapped ([`ball_state_callback`](@ref)); `nothing`
on a brick.
"""
fill_exact!(fs::FieldSet, case::GHCase, t; interior=case.interior, layout=nothing) =
    layout === nothing ?
    fill_by_coordinates!(state_callback(case, t; interior=interior), fs) :
    fill_by_coordinates!(ball_state_callback(case, layout, t; interior=interior), fs)

"""
    add_noise!(U::FieldSet, rng; amplitude, exclude = nothing, layout = nothing) -> U

Add independent uniform noise in `[−amplitude, amplitude]` to every
variable at every **owned** point of `U` — the robust-stability test's
perturbation (added 2026-10-02) — from `rng` (any random number generator;
the caller seeds it, so the package needs none of its own). On a device the
state is copied to the host and back.

**Each point draws from its position.** One `UInt64` is drawn from `rng`,
and every point's draw is a hash of it, the point's position and the
variable. A point on a block face is an own point of every block holding
it (TreeAMR 0.3, closed blocks), and its copies sit at one position bit
for bit, so they draw the same number and the data are one function of
the point. The noise is therefore a function of the seed and the mesh
alone — not the thread count, not the backend, not the rank count or
which rank holds the block — and a rank draws for its own blocks only.
(From 2026-10-19 each block seeded a `Xoshiro` with its Morton key, which
under closed blocks gives the copies of a shared point different values;
until then one stream ran through the leaves in order.) Over MPI every
rank must pass a generator in the same state, which a seeded one is.

**At a reflecting face the noise is projected onto the parity.** The low
wall plane of a vertex-centered set is owned and evolved, and TreeAMR does
not force an odd variable to zero there: it stays zero if it starts zero,
because the mirrored ghosts give `u(−h) = −u(h)` and a centred stencil
respects that. A nonzero odd value on the wall would be a mode the mirrored
problem does not have — a jump in the reflected data — so the odd variables
of each wall plane are set to zero after the draw. Ghosts are not touched;
fill them before reading a stencil.

**On a rotating seam the noise leaves the two seam planes alone** (added
2026-10-04). The low planes of `d1` and of `d2` are both owned and evolved,
and they are the same points a quarter turn apart, so independent draws on
them would be a solution that disagrees with itself; the axis where they
meet is its own image and must be turned into itself. Neither is a mode the
symmetric problem has, so the points of both planes keep their data.

`exclude(x)` (added 2026-10-02) names positions left exactly as they are —
neither perturbed nor projected — such as a hole's frozen core, whose stale
data the core rule fills from the sphere `r_0`: at an octant's corner that
data is not of definite parity, and projecting it there would leave a
non-Lorentzian metric for the monitors to read. The draws are made for every
point regardless, so the noise elsewhere does not depend on `exclude`.

**On the ball** (`layout`, step B4, added 2026-12-08) each point draws from its
physical position through the atlas, and `exclude` is asked of it. The copies
of a point on a glue sit at positions that differ in the last bit, so they draw
different numbers; `evolve!` unifies the state after its `perturb`, which makes
them one. On a ball reduced by a symmetry the points on a mirror plane and on a
turn's cut keep their data: each holds a point and its image as one number, as
the brick's seam planes do, and a draw there would be a mode the symmetric
problem does not have.
"""
function add_noise!(U::FieldSet{T,3}, rng; amplitude, exclude=nothing,
                    layout=nothing) where {T}
    A = T(amplitude)
    A ≥ 0 || throw(ArgumentError("the noise amplitude must be ≥ 0, got $amplitude"))
    layout === nothing || return _add_ball_noise!(U, rng, A, exclude, layout)
    host = hostcopy(U)
    forest = U.forest
    seam = seam_dims(forest)
    base = rand(rng, UInt64)
    for b in 1:nblocks(host)
        k = blockkey(host, b)
        lo = block_origin(T, forest, k)
        xs = map(I -> coordinates(host, b, Tuple(I) .+ host.G),
                 CartesianIndices(interiorview(host, b, 1)))
        keep = exclude === nothing ? nothing : map(x -> !exclude(x), xs)
        # The block's owned planes on the low faces of a rotating seam.
        onseam = ntuple(d -> seam !== nothing && d in seam &&
                             lo[d] == forest.extents[d][1], Val(3))
        for v in 1:U.nvars
            w = interiorview(host, b, v)
            for I in CartesianIndices(w)
                δ = A * T(2 * point_draw(base, xs[I], v) - 1)
                any(d -> onseam[d] && I[d] == 1, 1:3) && continue
                (keep === nothing || keep[I]) && (w[I] += δ)
            end
            U.parity === nothing && continue
            for d in 1:3
                (forest.reflecting[d][1] && U.parity[v][d] === OddParity &&
                 lo[d] == forest.extents[d][1]) || continue
                wall = selectdim(w, d, 1)
                if keep === nothing
                    wall .= zero(T)
                else
                    kw = selectdim(keep, d, 1)
                    wall[kw] .= zero(T)
                end
            end
        end
    end
    host === U || copyto!(U.work, host.work)
    return U
end

# The ball's noise (`add_noise!(…; layout)`): physical positions through the
# atlas, and on a reduced ball the mirror planes and the turn's cuts left alone.
function _add_ball_noise!(U::FieldSet{T,3}, rng, A, exclude, layout) where {T}
    host = hostcopy(U)
    forest = U.forest
    base = rand(rng, UInt64)
    sym = layout isa TreeMultiPatch.SymmetricBall
    cut = sym ? TreeMultiPatch.cut_axes(layout.mirrors, Int(layout.turn)) :
          (false, false, false)
    tol = T(1e-10) * T(TreeMultiPatch.outer_radius(layout))
    for b in 1:nblocks(host)
        p = Int(patch(forest, blockkey(host, b)))
        xs = map(I -> TreeAMR.chart_map(layout, coordinates(host, b, Tuple(I) .+ host.G), p),
                 CartesianIndices(interiorview(host, b, 1)))
        keep = map(xs) do x
            (exclude === nothing || !exclude(x)) && !any(d -> cut[d] && abs(x[d]) ≤ tol, 1:3)
        end
        for v in 1:U.nvars
            w = interiorview(host, b, v)
            for I in CartesianIndices(w)
                δ = A * T(2 * point_draw(base, xs[I], v) - 1)
                keep[I] && (w[I] += δ)
            end
        end
    end
    host === U || copyto!(U.work, host.work)
    return U
end

# A number in `[0, 1)` that is a function of `base`, the position `x` and
# the variable `v` alone: SplitMix64's finalizer over the positions' bits.
function point_draw(base::UInt64, x, v::Integer)
    z = base
    for c in (map(xd -> reinterpret(UInt64, tofloat64(xd)), Tuple(x))..., UInt64(v))
        z = (z ⊻ c) + 0x9e3779b97f4a7c15
        z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
        z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
        z ⊻= z >> 31
    end
    return (z >> 11) * 0x1.0p-53
end

# --- data in 3+1 form (step S1) --------------------------------------------------

"""
    metric_from_3p1(f) -> (g, dg)

`g_ab` and `dg[a, b, c] = ∂_c g_ab` (SpacetimeMetrics' convention, derivative
axis last) from 3+1 fields `f` at one point: `α`, `dα[k] = ∂_kα`, `β^i`,
`dβ[i, k] = ∂_kβ^i`, `γ_ij`, `∂γ[i, j, k] = ∂_kγ_ij` and `K_ij`. The time
derivatives come from the evolution equations, `∂_tγ_ij = −2αK_ij + D_iβ_j +
D_jβ_i`, and from `C_a = 0` at `H = 0` for `∂_t g_tb` — the harmonic gauge's
momentum, as `_gauge_consistent_background` makes it for a superposition.

This is how data solved by another code become a metric this package can start
from (`bench/xcts_metric.jl`; `CODE.md`, "Solved data for the pair"): the
package's second conversion of a metric's derivatives, beside
[`background_state`](@ref)'s, and like it tested against exact data
(`test/initialdata_tests.jl`).
"""
function metric_from_3p1(f)
    α, β, γ, ∂γ, dβ, dα, K = f.α, f.β, f.γ, f.∂γ, f.dβ, f.dα, f.K
    T = typeof(α)
    βl = γ * β                                                  # β_i
    # ∂_k β_i = ∂_k γ_ij β^j + γ_ij ∂_k β^j
    dβl = SMatrix{3,3,T}(sum(∂γ[i, j, k] * β[j] + γ[i, j] * dβ[j, k] for j in 1:3)
                         for i in 1:3, k in 1:3)                # dβl[i,k] = ∂_k β_i
    gtt = -α^2 + sum(βl[i] * β[i] for i in 1:3)
    g = SMatrix{4,4,T}(a == 1 && b == 1 ? gtt :
                       a == 1 ? βl[b - 1] : b == 1 ? βl[a - 1] : γ[a - 1, b - 1]
                       for a in 1:4, b in 1:4)
    # The spatial derivatives, `ds[a, b, k] = ∂_k g_ab`.
    dgtt(k) = -2α * dα[k] + sum(dβ[i, k] * βl[i] + β[i] * dβl[i, k] for i in 1:3)
    ds = SArray{Tuple{4,4,3},T}(a == 1 && b == 1 ? dgtt(k) :
                                a == 1 ? dβl[b - 1, k] : b == 1 ? dβl[a - 1, k] :
                                ∂γ[a - 1, b - 1, k]
                                for a in 1:4, b in 1:4, k in 1:3)
    # ∂_t γ_ij = −2αK_ij + D_iβ_j + D_jβ_i, D_iβ_j = ∂_iβ_j − Γ^l_ij β_l.
    γu = inv(γ)
    Γl(l, i, j) = (∂γ[l, j, i] + ∂γ[l, i, j] - ∂γ[i, j, l]) / 2  # Γ_lij
    Dβ(i, j) = dβl[j, i] - sum(γu[l, m] * Γl(m, i, j) * βl[l] for l in 1:3, m in 1:3)
    dtγ = SMatrix{3,3,T}(-2α * K[i, j] + Dβ(i, j) + Dβ(j, i) for i in 1:3, j in 1:3)
    # ∂_t g_tb from C_a = Γ_a = 0 (H = 0): Γ_a = g^{bc} ∂_b g_ac − ½ g^{bc} ∂_a g_bc,
    # with X_b = ∂_t g_tb entering as Γ_t = Γ⁰_t + ½ g^{tt} X_t and
    # Γ_i = Γ⁰_i + g^{tt} X_i (`gauge_consistent_state`'s four decoupled equations).
    gu = inv(g)
    dz(a, b, c) = c == 1 ? ((a == 1 || b == 1) ? zero(T) : dtγ[a - 1, b - 1]) :
                  ds[a, b, c - 1]
    Γ0 = SVector{4,T}(sum(gu[b, c] * dz(a, c, b) for b in 1:4, c in 1:4) -
                      sum(gu[b, c] * dz(b, c, a) for b in 1:4, c in 1:4) / 2
                      for a in 1:4)
    Xt = -2 * Γ0[1] / gu[1, 1]
    Xi = SVector{3,T}(-Γ0[i + 1] / gu[1, 1] for i in 1:3)
    dt(a, b) = a == 1 && b == 1 ? Xt : a == 1 ? Xi[b - 1] : b == 1 ? Xi[a - 1] :
               dtγ[a - 1, b - 1]
    dg = SArray{Tuple{4,4,4},T}(c == 1 ? dt(a, b) : ds[a, b, c - 1]
                                for a in 1:4, b in 1:4, c in 1:4)
    return g, dg
end

"""
    gauge_3p1(m, p) -> (; α, dα, β, dβ)

The lapse `α`, its gradient `dα[k] = ∂_kα`, the contravariant shift `β^i` and
`dβ[i, k] = ∂_kβ^i` of the metric `m` at the event `p`, from its `g_ab` and
`∂_c g_ab`: `β_i = g_ti`, `β^i = γ^{ij}β_j`, `α² = −g_tt + β^iβ_i`, with
`∂_kγ^{ij} = −γ^{ia}γ^{jb}∂_kγ_ab` — the gauge half of [`metric_from_3p1`](@ref)'s
input, for data whose lapse and shift are taken from another metric
(`bench/xcts_metric.jl`'s `gauge`).
"""
function gauge_3p1(m, p::AbstractVector)
    T = float(eltype(p))
    g, dg = SpacetimeMetrics.dmetric(m, SVector{4,T}(p[1], p[2], p[3], p[4]))
    γ = SMatrix{3,3,T}(g[i + 1, j + 1] for i in 1:3, j in 1:3)
    γu = inv(γ)
    βl = SVector{3,T}(g[1, i + 1] for i in 1:3)
    β = γu * βl
    α = sqrt(-g[1, 1] + sum(β[i] * βl[i] for i in 1:3))
    ∂γ(a, b, k) = dg[a + 1, b + 1, k + 1]
    # Stored, not a closure: called inside the sum below it allocated 34 kB a point.
    ∂γu = SArray{Tuple{3,3,3},T}(-sum(γu[i, a] * γu[j, b] * ∂γ(a, b, k)
                                       for a in 1:3, b in 1:3)
                                  for i in 1:3, j in 1:3, k in 1:3)
    ∂βl(i, k) = dg[1, i + 1, k + 1]
    dβ = SMatrix{3,3,T}(sum(∂γu[i, j, k] * βl[j] + γu[i, j] * ∂βl(j, k) for j in 1:3)
                        for i in 1:3, k in 1:3)
    dα = SVector{3,T}((-dg[1, 1, k + 1] +
                       sum(dβ[i, k] * βl[i] + β[i] * ∂βl(i, k) for i in 1:3)) / (2α)
                      for k in 1:3)
    return (; α, dα, β, dβ)
end

"""
    slice_3p1(g, dg) -> (; α, dα, β, dβ, γ, ∂γ, K)

The 3+1 fields of the four-metric `g_ab` and its derivatives `dg[a, b, c] =
∂_c g_ab` at one point — [`metric_from_3p1`](@ref)'s input, `K_ij` from `∂_tγ_ij =
−2αK_ij + D_iβ_j + D_jβ_i` (added 2026-12-12 for [`BlendedMetric`](@ref)).
`metric_from_3p1(slice_3p1(g, dg))` is `(g, dg)` with `∂_t g_tb` from `C_a = 0`.
"""
function slice_3p1(g::SMatrix{4,4,T}, dg::SArray{Tuple{4,4,4},T}) where {T}
    γ = SMatrix{3,3,T}(g[i + 1, j + 1] for i in 1:3, j in 1:3)
    γu = inv(γ)
    βl = SVector{3,T}(g[1, i + 1] for i in 1:3)
    β = γu * βl
    α = sqrt(-g[1, 1] + sum(β[i] * βl[i] for i in 1:3))
    ∂γ = SArray{Tuple{3,3,3},T}(dg[i + 1, j + 1, k + 1] for i in 1:3, j in 1:3, k in 1:3)
    ∂γu = SArray{Tuple{3,3,3},T}(-sum(γu[i, a] * γu[j, b] * ∂γ[a, b, k]
                                       for a in 1:3, b in 1:3)
                                  for i in 1:3, j in 1:3, k in 1:3)
    ∂βl(i, k) = dg[1, i + 1, k + 1]
    dβ = SMatrix{3,3,T}(sum(∂γu[i, j, k] * βl[j] + γu[i, j] * ∂βl(j, k) for j in 1:3)
                        for i in 1:3, k in 1:3)
    dα = SVector{3,T}((-dg[1, 1, k + 1] +
                       sum(dβ[i, k] * βl[i] + β[i] * ∂βl(i, k) for i in 1:3)) / (2α)
                      for k in 1:3)
    Γl(l, i, j) = (∂γ[l, j, i] + ∂γ[l, i, j] - ∂γ[i, j, l]) / 2  # Γ_lij
    Dβ(i, j) = ∂βl(j, i) - sum(γu[l, m] * Γl(m, i, j) * βl[l] for l in 1:3, m in 1:3)
    K = SMatrix{3,3,T}((Dβ(i, j) + Dβ(j, i) - dg[i + 1, j + 1, 1]) / (2α)
                       for i in 1:3, j in 1:3)
    return (; α, dα, β, dβ, γ, ∂γ, K)
end

# --- data blended into the case's background near the outer boundary ------------

"""
    BlendedMetric(inner, outer; r0, r1, box = false) <: SpacetimeMetrics.AbstractMetric

Data `inner` blended into `outer` near the outer boundary (added 2026-12-12): the
metric is `inner`'s where the weight `w = 0` and `outer`'s where `w = 1`, with
`g_ab = (1 − w) g_ab^inner + w g_ab^outer` between, its derivatives those of that
blend (the weight's gradient times the two metrics' difference included), and
`∂_t g_tb` from `C_a = 0` at `H = 0` ([`metric_from_3p1`](@ref)): the blended data
hold the harmonic gauge's constraint exactly, as each of the two does.

`w` rises from `0` at `ρ = r0` to `1` at `ρ = r1`, `C^∞`, with `ρ = |x|` about the
origin — the ball's sphere — or, with `box = true`, `w = 1 − ∏ᵢ (1 − s(|xᵢ|))` with
the same step `s` along each axis — the brick's faces.

**Why.** A start from data solved elsewhere (`evolve!`'s `initial_data`, XCTS's)
puts those data on the grid, while the outer boundary keeps the case's own data, a
superposition, frozen at `t = 0`. The two differ there (`2.5·10⁻⁴` in `g_ab` at the
ball's sphere for step S2's pair), and the finite differences across the boundary's
ghosts turn that into `ℋ ∼ δg/h²` and `C_a ∼ δg/h` in the cells next to it, growing
with resolution (`CODE.md`, "Solved data for the pair"). With `inner` the solved
data, `outer` the case's background and `r1` short of the boundary by the stencil's
reach, the data at the boundary are the case's own, so the frozen boundary holds the
data's own values at `t = 0`. What the blend costs instead is a constraint violation
in the shell `r0 < ρ < r1`, of order `δg/(r1 − r0)²` and smooth, so it converges.

It is a host object, like the data it wraps: `initial_data` is evaluated at
`t = 0` on the CPU, and never in a kernel. Where `w` is `0` or `1` its `dmetric` and
its state are the one metric's own bit for bit, and it never evaluates the other —
the case's superposition may not be finite at the holes' cores. The state, not only
the metric: a harmonic pair's superposition takes `Π` from `C_a = 0` in its state
(`SuperposedMetric{…,true}`), and the boundary writes that state.
"""
struct BlendedMetric{T,I,O} <: SpacetimeMetrics.AbstractMetric
    inner::I
    outer::O
    r0::T
    r1::T
    box::Bool
end

function BlendedMetric(inner, outer; r0, r1, box::Bool=false)
    T = float(promote_type(typeof(r0), typeof(r1)))
    zero(T) ≤ r0 < r1 || throw(ArgumentError(
        "a blend rises from r0 to r1, so it needs 0 ≤ r0 < r1, got r0 = $r0, r1 = $r1"))
    return BlendedMetric{T,typeof(inner),typeof(outer)}(inner, outer, T(r0), T(r1), box)
end

Base.nameof(m::BlendedMetric) =
    "$(nameof(m.inner)), blended into $(nameof(m.outer)) from $(m.r0) to $(m.r1)" *
    (m.box ? " along each axis" : "")

# The `C^∞` step `s(u)`, `0` for `u ≤ 0` and `1` for `u ≥ 1`, and its derivative:
# `s = a/(a + b)` with `a = e^{−1/u}`, `b = e^{−1/(1−u)}`.
# ForwardDiff cannot differentiate it exactly at an end: its comparisons break a
# tie by the partials, so a dual number at `u = 0` rising takes the middle branch,
# and `e^{−1/u}`'s derivative there is `0·∞`. No `Float64` evaluation meets this.
function _blend_step(u)
    u > 0 || return zero(u), zero(u)
    u < 1 || return one(u), zero(u)
    a = exp(-1 / u)
    b = exp(-1 / (1 - u))
    return a / (a + b), a * b * (1 / u^2 + 1 / (1 - u)^2) / (a + b)^2
end

"""
    blend_weight(m::BlendedMetric, x) -> (w, ∇w)

The weight of `m.outer` at the spatial point `x`, and its gradient.
"""
function blend_weight(m::BlendedMetric, x::SVector{3,S}) where {S}
    Δ = m.r1 - m.r0
    if !m.box
        r = sqrt(x[1]^2 + x[2]^2 + x[3]^2)
        s, ds = _blend_step((r - m.r0) / Δ)
        return s, (r > 0 ? ds / (Δ * r) : zero(ds)) * x
    end
    st = ntuple(i -> _blend_step((abs(x[i]) - m.r0) / Δ), Val(3))
    q = ntuple(i -> 1 - st[i][1], Val(3))
    w = 1 - q[1] * q[2] * q[3]
    ∇w = SVector{3}(st[i][2] / Δ * sign(x[i]) * q[mod1(i + 1, 3)] * q[mod1(i + 2, 3)]
                    for i in 1:3)
    return w, ∇w
end

function SpacetimeMetrics.dmetric(m::BlendedMetric, p::AbstractVector)
    T = float(eltype(p))
    w, ∇w = blend_weight(m, SVector{3,T}(p[2], p[3], p[4]))
    iszero(w) && return SpacetimeMetrics.dmetric(m.inner, p)
    isone(w) && return SpacetimeMetrics.dmetric(m.outer, p)
    gi, dgi = SpacetimeMetrics.dmetric(m.inner, p)
    go, dgo = SpacetimeMetrics.dmetric(m.outer, p)
    Δg = SMatrix{4,4,T}(go) - SMatrix{4,4,T}(gi)
    g = SMatrix{4,4,T}(gi) + w * Δg
    dg = SArray{Tuple{4,4,4},T}(dgi[a, b, c] + w * (dgo[a, b, c] - dgi[a, b, c]) +
                                (c == 1 ? zero(T) : ∇w[c - 1] * Δg[a, b])
                                for a in 1:4, b in 1:4, c in 1:4)
    return metric_from_3p1(slice_3p1(g, dg))
end

SpacetimeMetrics.metric(m::BlendedMetric, p::AbstractVector) =
    SpacetimeMetrics.dmetric(m, p)[1]

# The state where the weight is `0` or `1` is that metric's own state, by its own
# rule, bit for bit: a superposition whose momentum is the harmonic gauge's takes
# `Π` from `C_a = 0` in `_background_state`, not in its `dmetric`, and that is what
# the boundary's hook writes (`dirichlet`, `ball_dirichlet`) — with its raw
# `dmetric` the data next to the boundary would carry the superposition's own `Γ_a`
# (`2.5·10⁻⁶` at `r = 90` for step S2's pair). Between, the blend's `dmetric`, whose
# `∂_t g_tb` is from `C_a = 0` at `H = 0` as well.
@inline function _background_state(m::BlendedMetric, t, x)
    D = typeof(x[1])
    w, _ = blend_weight(m, SVector{3,D}(x[1], x[2], x[3]))
    iszero(w) && return _background_state(m.inner, t, x)
    isone(w) && return _background_state(m.outer, t, x)
    return invoke(_background_state, Tuple{Any,Any,Any}, m, t, x)
end

# --- the state from sampled 3+1 data (GH-9) ----------------------------------------

"""
    slice_metric(α, β, γ) -> SVector{10}

The packed offset `h_ab = g_ab − η_ab` of the four-metric with lapse `α`,
contravariant shift `β^i` and spatial metric `γ_ij` (GH-9, added 2026-11-30):
`g_tt = −α² + β_iβ^i`, `g_ti = β_i = γ_ij β^j`, `g_ij = γ_ij`. The offsets are
formed as offsets — `h_tt = (1 − α)(1 + α) + β_iβ^i` — so that a weak field keeps
the digits [`metric_quantities`](@ref) reads back. Kernel-safe: no closure, no
branch.
"""
@inline function slice_metric(α::T, β::SVector{3,T}, γ::SMatrix{3,3,T}) where {T}
    βl = γ * β
    htt = (one(T) - α) * (one(T) + α) + (βl[1] * β[1] + βl[2] * β[2] + βl[3] * β[3])
    return SVector{NC,T}(htt, βl[1], βl[2], βl[3],
                         γ[1, 1] - one(T), γ[2, 1], γ[3, 1],
                         γ[2, 2] - one(T), γ[3, 2], γ[3, 3] - one(T))
end

"""
    slice_momentum(h, ∂h, K, Hl) -> SVector{10}

The momentum `Π_ab` at one point of a slice whose metric is the packed offset `h`,
with spatial gradients `∂h[k] = ∂_k h` and extrinsic curvature `K_ij` (the NR sign,
[`adm_vars`](@ref)'s), under the lowered gauge source `Hl` (GH-9, added
2026-11-30; `CODE.md`, "The initial state from 3+1 data (GH-9)"):

- `∂_t γ_ij = −2αK_ij + D_iβ_j + D_jβ_i`, with `D_iβ_j = ∂_i g_tj − β^m Γ_mij` and
  `Γ_mij = (∂_i γ_mj + ∂_j γ_mi − ∂_m γ_ij)/2`, every derivative read from `∂h`;
- `∂_t g_tb` from `C_a = H_a + Γ_a = 0`: with `X_b = ∂_t g_tb` and `Γ⁰_a` the trace
  at `X = 0`, `Γ_t = Γ⁰_t + ½ g^{tt} X_t` and `Γ_i = Γ⁰_i + g^{tt} X_i` — the four
  decoupled equations of [`gauge_consistent_momentum`](@ref) and
  [`metric_from_3p1`](@ref), here on the gradients the scheme forms rather than
  on analytic ones;
- `Π = (√γ/α)(∂_t h − β^k ∂_k h)`, the first evolution equation's inverse.

`α`, `β^i` and `√γ` are [`metric_quantities`](@ref)'s of `h`, the right-hand
side's own, so that the state the constraint monitor reads back has `C_a = 0` to
roundoff. Kernel-safe: no closure, no branch, generic in `T`.
"""
@inline function slice_momentum(h::SVector{NC,T}, ∂h::NTuple{3,SVector{NC,T}},
                                K::SMatrix{3,3,T}, Hl::SVector{4,T}) where {T}
    g4, gu4, α, β, _, sqrtγ = metric_quantities(_sym4(h))
    # `ds[k][a, b] = ∂_k g_ab`.
    ds = (_sym4(∂h[1]), _sym4(∂h[2]), _sym4(∂h[3]))
    # `Γ_mij`, lowered on its first index: `Γ_mij = ½(∂_i γ_mj + ∂_j γ_mi − ∂_m γ_ij)`.
    # `Γ^l_ij β_l = β^m Γ_mij`, since `β^m = γ^{ml} β_l`.
    Dβ = SMatrix{3,3,T}(ds[i][1, j + 1] -
                        sum(β[m] * (ds[i][m + 1, j + 1] + ds[j][m + 1, i + 1] -
                                    ds[m][i + 1, j + 1]) for m in 1:3) / 2
                        for i in 1:3, j in 1:3)                  # Dβ[i, j] = D_iβ_j
    Y = -2 * α * K + Dβ + transpose(Dβ)                         # ∂_t γ_ij
    # `D[c][a, b] = ∂_c g_ab`, with `∂_t g_tb = 0` for the trace `Γ⁰_a`.
    dt0 = SMatrix{4,4,T}((a == 1 || b == 1) ? zero(T) : Y[a - 1, b - 1]
                         for a in 1:4, b in 1:4)
    D = (dt0, ds[1], ds[2], ds[3])
    Γ0 = SVector{4,T}(sum(gu4[b, c] * D[b][a, c] for b in 1:4, c in 1:4) -
                      sum(gu4[b, c] * D[a][b, c] for b in 1:4, c in 1:4) / 2
                      for a in 1:4)
    gutt = gu4[1, 1]
    Xt = -2 * (Hl[1] + Γ0[1]) / gutt
    Xi = SVector{3,T}(-(Hl[i + 1] + Γ0[i + 1]) / gutt for i in 1:3)
    ∂ₜg = SMatrix{4,4,T}((a == 1 && b == 1) ? Xt : a == 1 ? Xi[b - 1] :
                         b == 1 ? Xi[a - 1] : Y[a - 1, b - 1] for a in 1:4, b in 1:4)
    ∂ₜh = pack_sym(∂ₜg)
    return (sqrtγ / α) * (∂ₜh - β[1] * ∂h[1] - β[2] * ∂h[2] - β[3] * ∂h[3])
end
