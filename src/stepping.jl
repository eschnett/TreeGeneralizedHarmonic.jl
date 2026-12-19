# The time integrator: IMEXRungeKutta's classical RK4, its stage arithmetic
# run by block owner (amended 2026-09-26, replacing OrdinaryDiffEq's RK4;
# `CODE.md`, "Time integration").
#
# Why a second package and not OrdinaryDiffEq: on a 64-core node
# OrdinaryDiffEq's RK4 forms its stage vectors with a serial broadcast on
# one core (12–14 % of a step, and the cross-core migration TreeAMR's
# ownership policy removed from everything else), copies and allocates its
# buffers serially at every `solve`, and evaluates the right-hand side once
# more per `solve` for its FSAL start (measured 2026-09-25, Symmetry job
# 563749; TreeAMR's `CODE.md`, "Open questions"). IMEXRungeKutta's explicit
# `RK4()` forms each combination as one pass over the state, split by the
# partition below so that every block's entries are combined on the thread
# `map_blocks!` runs that block on, and its scratch arrays are first-touched
# through the same partition. The result is bitwise the same on every path
# and at every thread count.

"""
    state_partition(U::FieldSet, u) -> Vector{UnitRange{Int}} or nothing

The block-ownership partition of the state vector `u` of `U`, as
IMEXRungeKutta's `partition` keyword takes it: element `c` holds the entries
of the blocks in chunk `c` of TreeAMR's `threadchunks(nblocks(U))` — the
chunk `launch_by_owner!` and `threaded_chunks` run on default-pool thread
`c` — one element per thread, padded with empty ranges where there are
fewer blocks than threads. A block's entries are contiguous in the state
vector (`statearray`'s last index is the block), so each thread owns one
range.

`nothing` for a state that is not a CPU `Array`, which is IMEXRungeKutta's
broadcast path: a device array is combined by one fused broadcast on the
device, and the partition would be refused there.

TreeAMR's test suite carries the same helper (`test/imex_tests.jl`,
`state_partition`) as a candidate for its own API; this is the copy this
package runs until it is named there.
"""
function state_partition(U::FieldSet{T,D}, u) where {T,D}
    u isa Array || return nothing
    L = prod(U.forest.N .+ staggers(U)) * U.nvars
    length(u) == L * nblocks(U) || throw(DimensionMismatch(
        "the state vector has $(length(u)) entries but the field set's blocks " *
        "hold $(L * nblocks(U)): a partition of one mesh's state cannot be " *
        "applied to another's."))
    parts = UnitRange{Int}[(first(r) - 1) * L + 1:last(r) * L
                           for r in TreeAMR.threadchunks(nblocks(U))]
    while length(parts) < Threads.nthreads()
        push!(parts, 1:0)
    end
    return parts
end

"""
    gh_limiter!(u, integrator, p, t)

The one limiter [`gh_integrator`](@ref) passes, **as both the stage and the
step limiter** (decided 2026-09-26, Erik: the limiter applies to every state
vector): the range projection ([`gh_stage_limiter!`](@ref)), then the
`:pasted` variant's paste ([`gh_step_limiter!`](@ref)). IMEXRungeKutta calls
the stage limiter on the three stage values of an RK4 step that the
right-hand side reads, and the step limiter once on the step's result, which
the next step's first stage reads; so every right-hand-side input and every
stored state has been projected and pasted — the README's rule for a
correction that must reach every right-hand-side input. Both writers are
no-ops where they do not apply (no bounds; any variant but `:pasted`), and
on a static hole pasting a stage value changes no bit: inside `r_1` the
`:pasted` right-hand side is zero, so the stage value there is `uⁿ`'s paste,
and the analytic solution does not depend on the stage's time.

It is [`stage_limit!`](@ref), the limiter a script calls, under
IMEXRungeKutta's signature (GH-4, amended 2026-11-09).
"""
gh_limiter!(u, integrator, p, t) = stage_limit!(u, p, t)

"""
    stage_limit!(u, p::GHProblem, t)
    step_limit!(u, p::GHProblem, t)

The limiters without an integrator (GH-4 of the coupling contract with
TreeGRRMHD, added 2026-11-09; `CODE.md`, "The verbs (GH-4)"): the range
projection ([`apply_bounds!`](@ref)) and then the `:pasted` variant's paste
([`paste_interior!`](@ref)), on the state `u` at `t`. The two are the same
function, because this package passes one limiter as both IMEXRungeKutta's stage
and step limiter ([`gh_limiter!`](@ref), which calls `stage_limit!`); the two
names are the script's, which calls each package's limiter of each kind. A
no-op, writing nothing, for a case without bounds and any variant but
`:pasted`; where either wrote, `u` is unified after it ([`unify_state!`](@ref)).
`u` may be a segment of a multi-set state vector. They do not touch
the working array, so a `prepare!` before them is stale after them where they
wrote. Public, not exported.
"""
function stage_limit!(u, p::GHProblem, t)
    n = apply_bounds!(p, u, t)
    gh_step_limiter!(u, nothing, p, t)
    # A writer unifies what it wrote (`CODE.md`, "Every state is unified"): the
    # projection where it fired — `n` is agreed over the ranks, and a run where
    # it never fires stays bit for bit the run without it — and the paste,
    # which writes the core at every call.
    (n > 0 || interior_variant(p.interior) === :pasted) && unify_state!(u, p)
    return nothing
end

step_limit!(u, p::GHProblem, t) = stage_limit!(u, p, t)

"""
    initial_state!(u, p::GHProblem, t) -> u

The case's exact state at `t` in `u`, limited: [`fill_exact!`](@ref) into the
problem's field set, through the core rule with the problem's interior, then
`gather!` into `u`, [`unify_state!`](@ref) — a copy of a point is evaluated at
its own block's position, which across a glue differs in the last bit — and
[`stage_limit!`](@ref), since the data has not been through a stage (GH-4, added 2026-11-09). What `evolve!` starts from on an
analytic case, without its initial-data cycle, its perturbation or a fitted
target's data. `u` may be a segment of a multi-set state vector. Public, not
exported.
"""
function initial_state!(u, p::GHProblem{T}, t) where {T}
    fill_exact!(p.U, p.case, T(t); interior=p.interior, layout=ball_layout(p.ball))
    gather!(u, p.U)
    unify_state!(u, p)
    stage_limit!(u, p, T(t))
    return u
end

"""
    initial_state!(u, p::GHProblem, adm, t) -> u

The state at `t` from 3+1 data sampled at this package's owned vertices, in `u`,
limited (GH-9 of the coupling contract with TreeGRRMHD, added 2026-11-30;
`CODE.md`, "The initial state from 3+1 data (GH-9)"). What a script starts from
when its data have no closed form — a solved binary sampled at the vertices —
where the three-argument method evaluates the case's background.

`adm` is a metric adapter in the coupling contract's form, as TreeGRRMHD's
`SampledADM` and this package's own [`ADMMetric`](@ref) are: bound to this
package's field set, `at = adm(p.U)`, it answers `(; α, β, γ, K) = at(n, b)` at
an owned vertex `n` (`1 ≤ n[d] ≤ N + 1`) of local block `b`, with `β` the
contravariant shift and `K` the NR sign. Only those four fields are read.

1. `h_ab` from `(α, β, γ)` at the owned vertices ([`slice_metric`](@ref));
2. the ghosts from this package's fill, with its outer hook at `t`;
3. `∂_k g_ab` the scheme's own derivative at `q`, as
   [`discrete_gradient_momentum!`](@ref) takes it; `∂_t γ_ij = −2αK_ij + D_iβ_j +
   D_jβ_i`; `∂_t g_tb` from `C_a = 0` under the problem's gauge source, whichever
   kind it is; and `Π` from them ([`slice_momentum`](@ref));
4. `gather!` into `u`, [`unify_state!`](@ref) and [`stage_limit!`](@ref), as the
   three-argument method.

`u` is returned unified: the copies of a shared vertex computed each block's own
`Π`, and the unify gives them the value the fill would, as every stored state
holds (`CODE.md`, "Every state is unified"). `u` may be a segment of a multi-set state
vector, and `adm` must not read this problem's field set, which this overwrites.

**On the ball** (GH-11, added 2026-12-18) the adapter answers at the owned
vertices of every block, in Cartesian components, and the gradient of step 3 is
the right-hand side's there: along a shell's logical axes, with the chain rule of
its patch's map, and the cube's at its physical spacing. The sphere's points hold
the hook's `h` after the fill of step 2, as every state on the ball does there,
and their `Π` is solved as everywhere else.

**Refused:** a problem with an interior, whose core rule evaluates the case's
background inside the core, where sampled data have nothing. Public, not
exported.
"""
function initial_state!(u, p::GHProblem{T}, adm, t) where {T}
    p.interior === nothing || throw(ArgumentError(
        "initial_state! from 3+1 data refuses a problem with an interior: the core " *
        "rule writes the case's analytic background inside the core, where sampled " *
        "data have no values and no derivatives (CODE.md, \"The initial state from " *
        "3+1 data (GH-9)\"). Build the problem with `interior = nothing`, or start " *
        "an analytic case from initial_state!(u, p, t)."))
    tt = T(t)
    at = adm(p.U)
    map_blocks!(slice_metric_kernel!, p.U, p.U.work, at, p.valG)
    if p.hasdirichlet
        fill_ghosts!(p.U, p.schedule; boundary=gh_boundary(p, tt))
    else
        fill_ghosts!(p.U, p.schedule)
    end
    g = p.ball
    if g === nothing
        map_blocks!(slice_momentum_kernel!, p.U, p.U.work, at, gauge_work(p.Hsrc, tt),
                    p.origins, p.spacings, tt, p.valG, p.valq, p.valH)
    else
        map_blocks!(slice_momentum_ball_kernel!, p.U, p.U.work, at,
                    gauge_work(p.Hsrc, tt), p.origins, g.corigins, g.cspacings,
                    g.patches, g.layout, tt, p.valG, p.valq, p.valH)
    end
    gather!(u, p.U)
    unify_state!(u, p)
    stage_limit!(u, p, tt)
    return u
end

# GH-9's first step: `h` from the adapter's `(α, β, γ)` at every owned vertex, and
# `Π = 0` there until the second step writes it, so that the fill between them
# moves numbers and nothing that was in the array before.
@kernel function slice_metric_kernel!(work, at, ::Val{G}) where {G}
    I = @index(Global, NTuple)
    b = I[4]
    T = eltype(work)
    st, sv, sb = work_strides(work)
    var = 1 + (b - 1) * sb +
          (I[1] + G[1] - 1) * st[1] + (I[2] + G[2] - 1) * st[2] +
          (I[3] + G[3] - 1) * st[3]
    a = at((I[1], I[2], I[3]), b)
    hv = slice_metric(T(a.α), SVector{3,T}(a.β), SMatrix{3,3,T}(a.γ))
    ntuple(Val(NC)) do v
        work[var + (v - 1) * sv] = hv[v]
        work[var + (NC + v - 1) * sv] = zero(T)
        nothing
    end
end

# GH-9's third step, at every owned vertex of the filled field set: the gradient
# the right-hand side forms, the adapter's `K`, the problem's source at the point
# (`gauge_source`, the kernels' one call; every source reads `g` and not its time
# derivative for its value, so `∂_t h = 0` is passed), and `Π` into slots 11–20,
# which no stencil of this kernel reads.
@kernel function slice_momentum_kernel!(work, at, Hwork, @Const(origins),
                                        @Const(spacings), t, ::Val{G}, ::Val{q},
                                        ::Val{HASH}) where {G,q,HASH}
    I = @index(Global, NTuple)
    b = I[4]
    inner = (I[1], I[2], I[3])
    T = eltype(work)
    inv_h = inv(spacings[b])
    w1 = derivative_weights(T, Val(q), Val(1))
    st, sv, sb = work_strides(work)
    var = 1 + (b - 1) * sb +
          (I[1] + G[1] - 1) * st[1] + (I[2] + G[2] - 1) * st[2] +
          (I[3] + G[3] - 1) * st[3]
    hv = SVector{NC,T}(ntuple(v -> (@inbounds work[var + (v - 1) * sv]), Val(NC)))
    ∂h = ntuple(Val(3)) do d
        inv_h * SVector{NC,T}(ntuple(Val(NC)) do v
            axis_stencil(w1, work, var + (v - 1) * sv, st[d])
        end)
    end
    K = SMatrix{3,3,T}(at(inner, b).K)
    x = point_position(origins, spacings, b, I)
    Hl, _ = gauge_source(T, Hwork, inner, b, Val(HASH), x, t, hv,
                         zero(SVector{NC,T}), ∂h)
    Π = slice_momentum(hv, ∂h, K, SVector{4,T}(Hl))
    ntuple(Val(NC)) do v
        work[var + (NC + v - 1) * sv] = Π[v]
        nothing
    end
end

# GH-9's third step on the ball (GH-11, added 2026-12-18): a cube block's gradient
# is the brick's at the cube's physical spacing, a shell block's along its logical
# axes with the chain rule of its patch's map, spelled as the shells' right-hand
# side spells it (`gh_shell_head`), so that the solve is exact for the monitor's
# discrete `C_a` on every patch. The position is physical on every patch
# (`BallCorners`), for the gauge source.
@kernel function slice_momentum_ball_kernel!(work, at, Hwork, @Const(origins),
                                             @Const(corigins), @Const(cspacings),
                                             @Const(patches), layout, t, ::Val{G},
                                             ::Val{q}, ::Val{HASH}) where {G,q,HASH}
    I = @index(Global, NTuple)
    b = I[4]
    inner = (I[1], I[2], I[3])
    T = eltype(work)
    inv_h = inv(cspacings[b])
    w1 = derivative_weights(T, Val(q), Val(1))
    st, sv, sb = work_strides(work)
    var = 1 + (b - 1) * sb +
          (I[1] + G[1] - 1) * st[1] + (I[2] + G[2] - 1) * st[2] +
          (I[3] + G[3] - 1) * st[3]
    hv = SVector{NC,T}(ntuple(v -> (@inbounds work[var + (v - 1) * sv]), Val(NC)))
    Dh = ntuple(Val(3)) do d
        inv_h * SVector{NC,T}(ntuple(Val(NC)) do v
            axis_stencil(w1, work, var + (v - 1) * sv, st[d])
        end)
    end
    pch = Int(patches[b])
    ∂h = pch == 1 ? Dh :
         _slice_chain_rule(Dh, _inv3(TreeAMR.chart_jacobian(layout,
                                                            point_position(corigins,
                                                                           cspacings,
                                                                           b, I),
                                                            pch)))
    K = SMatrix{3,3,T}(at(inner, b).K)
    x = point_position(origins, cspacings, b, I)
    Hl, _ = gauge_source(T, Hwork, inner, b, Val(HASH), x, t, hv,
                         zero(SVector{NC,T}), ∂h)
    Π = slice_momentum(hv, ∂h, K, SVector{4,T}(Hl))
    ntuple(Val(NC)) do v
        work[var + (NC + v - 1) * sv] = Π[v]
        nothing
    end
end

# `∂_i h = (∂ξ^a/∂x^i) D_a h`, as `gh_shell_head` forms it.
@inline _slice_chain_rule(Dh, jinv) =
    (_scale(jinv[1][1], Dh[1]) + _scale(jinv[2][1], Dh[2]) + _scale(jinv[3][1], Dh[3]),
     _scale(jinv[1][2], Dh[1]) + _scale(jinv[2][2], Dh[2]) + _scale(jinv[3][2], Dh[3]),
     _scale(jinv[1][3], Dh[1]) + _scale(jinv[2][3], Dh[2]) + _scale(jinv[3][3], Dh[3]))

"""
    evolved_sets(p::GHProblem) -> Tuple

The field sets this package evolves, in the order of its segment of a state
vector: `(p.U,)`. A script concatenates them with the other package's into one
state vector (TreeAMR's `statevector(sets)`, AMR-1). GH-4, added 2026-11-09.
Public, not exported.
"""
evolved_sets(p::GHProblem) = (p.U,)

# --- the regrid and the constraints of a segment (GH-7) ---------------------------

"""
    flags(p::GHProblem, u, t; buffer = 0, travel = 0) -> Vector

The refinement flags of the state `u` at `t`, one per local block, for TreeAMR's
`regrid!`: [`gh_indicator!`](@ref)'s `flags` (GH-7 of the coupling contract with
TreeGRRMHD; `CODE.md`, "The regrid and the constraints of a segment (GH-7)").
`u` may be a segment of a multi-set state vector. Like every monitor it scatters
`u` and fills the ghosts, so it invalidates a preceding [`prepare!`](@ref).
`buffer` and `travel` are `gh_indicator!`'s. A script that also wants the
indicator's `τ_max` or centroid calls `gh_indicator!` itself, as `evolve!` does.
Public, not exported.
"""
flags(p::GHProblem{T}, u, t; buffer::Integer=0, travel=zero(T)) where {T} =
    gh_indicator!(p, u, t; buffer=buffer, travel=travel).flags

"""
    regrid_pairs(p::GHProblem, t; case = p.case) -> Tuple

What TreeAMR's `regrid!` over several field sets takes for this problem, to be
concatenated with the other package's pairs into one call (GH-7): the state's
set with its schedule and the outer hook at `t`, `(p.U => (p.schedule, hook),)`,
or `(p.U => p.schedule,)` where the case has no outer face. The hook is the one
the right-hand side fills with ([`gh_boundary`](@ref)): a brick's Dirichlet
faces, the ball's sphere. `case` replaces the problem's for the hook, which is
how `evolve!` regrids a pair whose chunk carries its tracks' case.

The problem's other sets — the monitors' `diag`, a sampled gauge source — are not
moved: [`rebuild`](@ref) makes them anew on the new mesh, and resizing them
through the transfer would be work thrown away. Public, not exported.
"""
function regrid_pairs(p::GHProblem, t; case=p.case)
    hook = _gh_boundary(p.ball, case, t)
    return hook === nothing ? (p.U => p.schedule,) : (p.U => (p.schedule, hook),)
end

"""
    rebuild(p::GHProblem, t; case = p.case, interior = p.interior, target, fits,
            t_target = p.t_target) -> GHProblem

The problem on the mesh TreeAMR's `regrid!` just made (GH-7): a new schedule with
`p`'s operators (and on the ball its atlas), the gauge source resampled at `t`,
the monitors' set and the per-block metadata made anew, and every other setting
of `p` carried over — the accounting, the target's rate, the trailing ramp, the
exact target, the SIMD width, the layout and the sphere's `frozen`. A `:fitted`
problem's target cache is made anew on the new mesh, empty: its fits are kept,
and it is filled at the next refill (`refill_target`).

It does not form a state: `statevector`, the gather, the fill that unifies the
transferred copies ([`settle!`](@ref)) and [`stage_limit!`](@ref) are the
script's, over the whole state vector, as `evolve!` does them. The keywords
replace what is carried, for a caller whose geometry, case or target moved with
the mesh (`evolve!`'s tracked geometry). Public, not exported.
"""
function rebuild(p::GHProblem{T,G,q,HASH,DISS,INT,W}, t; case=p.case,
                 interior=p.interior,
                 target=p.target === nothing ? nothing : target_cache(p.U),
                 fits=p.fits, t_target=p.t_target) where {T,G,q,HASH,DISS,INT,W}
    layout = ball_layout(p.ball)
    schedule = GhostSchedule(p.U, p.schedule.operators; atlas=layout)
    return GHProblem(p.U, schedule, case; q=q, t=T(t), interior=interior,
                     accounting=p.accounting, target=target, fits=fits,
                     t_target=T(t_target), target_rate=p.target_rate, trail=p.trail,
                     target_exact=p.target_exact, simd_width=W, layout=layout,
                     frozen=p.ball === nothing ? false : p.ball.frozen)
end

"""
    constraint_norms(p::GHProblem, u, t; matter = nothing,
                     mask = interior_mask(p.interior, t)) -> NamedTuple

The constraints of the state `u` at `t`, as [`constraint_norms`](@ref)`(p)` reads
them — `gauge_l2`, `gauge_linf`, `ham_l2`, `ham_linf`, `mom_l2`, `mom_linf` —
after [`gh_constraint!`](@ref) and [`adm_constraint!`](@ref) with `matter` (GH-7):
with a matter adapter the ADM rows are `ℋ − 16πρ` and `ℳ_i − 8πS_i`. `u` may be a
segment; like every monitor this scatters it and invalidates a preceding
[`prepare!`](@ref). On the ball the norms weigh a point by its physical volume
and take a glued point once. Public; `constraint_norms` is exported.
"""
function constraint_norms(p::GHProblem{T}, u, t; matter=nothing,
                          mask=interior_mask(p.interior, T(t))) where {T}
    gh_constraint!(p, u, t; mask=mask)
    adm_constraint!(p, u, t; mask=mask, matter=matter)
    return constraint_norms(p)
end

"""
    ProblemRef(p)

A mutable holder for a [`GHProblem`](@ref), the `p` of an integrator built
with `swappable = true` ([`gh_integrator`](@ref)): the integrator's own `p`
is a constant, and a moving hole's chunk refills its target — a new
`GHProblem` — between pieces of the same chunk (`CODE.md`, "The fitted
target"). Assigning `integ.p.p = p′` between steps is how the refilled
problem reaches the remaining steps on the same integrator — its step count,
its time and its scratch — instead of a new one per piece. The field is untyped, since a refill can
change the problem's type (its `fits`), which costs one dynamic dispatch per
right-hand side and per limiter call.
"""
mutable struct ProblemRef
    p::Any
end

_gh_rhs_ref!(du, u, r::ProblemRef, t) = gh_rhs!(du, u, r.p, t)
_gh_limiter_ref!(u, integ, r::ProblemRef, t) = gh_limiter!(u, integ, r.p, t)

# The right-hand side with a matter adapter held fixed (GH-3, added 2026-11-09):
# what [`gh_integrator`](@ref) passes in place of `gh_rhs!` when it is given
# `matter`. A struct and not a closure, so that its type names the adapter's.
struct MatterRHS{M}
    matter::M
end
(f::MatterRHS)(du, u, p::GHProblem, t) = gh_rhs!(du, u, p, t; matter=f.matter)
(f::MatterRHS)(du, u, r::ProblemRef, t) = gh_rhs!(du, u, r.p, t; matter=f.matter)

"""
    gh_integrator(p::GHProblem, u, tspan; dt, alias_u0 = false, swappable = false,
                  matter = nothing)

A fixed-step RK4 integrator for `p` from `u` over `tspan = (t0, t1)`, in
steps of at most `dt` — IMEXRungeKutta's `init(IMEXProblem(gh_rhs!, nothing,
u, tspan, p), RK4(); …)` with this package's limiter and the ownership
partition of [`state_partition`](@ref). Advance it with IMEXRungeKutta's
`step!` or `solve!`; its `u` is then the state and its `t` the time.

**The step.** IMEXRungeKutta takes `nsteps = ⌈(t1 − t0)/dt⌉` (with a few
ulps' tolerance, so that a span meant to be a whole number of steps is not
given one more) and `Δt = (t1 − t0)/nsteps`.

**The limiter** (`CODE.md`, "The interior": the state's second and third
writers). [`gh_limiter!`](@ref) — the range projection, then the paste — is
passed as both the stage and the step limiter, so every state vector the
integrator forms is limited: the three stage values of a step that the
right-hand side reads, and the result, which the next step's first stage
reads. Under OrdinaryDiffEq's RK4 only the projection reached the stage
values and the paste was a step limiter alone, after the FSAL evaluation of
the unpasted result; on a static hole the difference is nothing (see
`gh_limiter!`), on a moving one the ball is pasted at every stage's time.

**`alias_u0 = true`** makes the integrator step `u` itself, in place, which
is what [`evolve!`](@ref) does: `u` is the run's state vector, first-touched
by owner, and no copy of it is made. The scratch — four state-sized arrays
for RK4 — is allocated and first-touched through the partition, unless
`reuse` is given.

**`reuse = integ′`**, an earlier integrator on the same mesh, makes this one
take over `integ′`'s scratch instead (IMEXRungeKutta 1.2's `init(…; reuse)`,
used from 2026-09-26): no allocation and no first touch, which was 0.13–0.36 s
at 64 threads on 320 MB. IMEXRungeKutta refuses, by name, scratch that does
not fit — another length, array type or partition — so a caller passes it
only while the mesh is the one `integ′` was built on, and `nothing` after a
regrid. The two share the scratch and must not step at the same time.

**`swappable = true`** gives the integrator a [`ProblemRef`](@ref) as its
`p` instead of `p` itself, so that a caller may replace the problem between
steps (`integ.p.p = p′`) — how [`evolve!`](@ref) refills a moving hole's
target within one chunk on one integrator. `p′` must be a problem on the
same field set.

**`matter`** (GH-3, added 2026-11-09) is [`gh_rhs!`](@ref)'s: a matter adapter that
every right-hand side of the integration binds and reads, or `nothing` for vacuum,
which is the integrator of before. It is **held fixed**: the adapter answers with
whatever it holds, at every stage and every step, so an integration with matter is
the spacetime evolving under a stress-energy that does not — the "anti-Cowling"
setting `test/matter_tests.jl` runs. A coupled run, whose matter moves, calls
`gh_rhs!` stage by stage itself.
"""
function gh_integrator(p::GHProblem{T}, u, tspan; dt, alias_u0::Bool=false,
                       swappable::Bool=false, reuse=nothing,
                       matter=nothing) where {T}
    t0, t1 = T(tspan[1]), T(tspan[2])
    part = state_partition(p.U, u)
    if swappable
        f = matter === nothing ? _gh_rhs_ref! : MatterRHS(matter)
        return IRK.init(IRK.IMEXProblem(f, nothing, u, (t0, t1),
                                        ProblemRef(p)), IRK.RK4();
                        dt=T(dt), stage_limiter=_gh_limiter_ref!,
                        step_limiter=_gh_limiter_ref!, partition=part,
                        alias_u0=alias_u0, reuse=reuse)
    end
    f = matter === nothing ? gh_rhs! : MatterRHS(matter)
    return IRK.init(IRK.IMEXProblem(f, nothing, u, (t0, t1), p), IRK.RK4();
                    dt=T(dt), stage_limiter=gh_limiter!, step_limiter=gh_limiter!,
                    partition=part, alias_u0=alias_u0, reuse=reuse)
end

"""
    gh_solve(p::GHProblem, u, tspan; dt, alias_u0 = false, matter = nothing) -> u′

Integrate `p` from `u` over `tspan` with [`gh_integrator`](@ref) and return
the state at `tspan[2]`, unified as every state is (`CODE.md`, "Every state is
unified"; it was settled until 2026-12-01): a fresh vector, or `u` itself,
updated in place, with `alias_u0 = true`. `matter` is the
integrator's, held fixed.
"""
function gh_solve(p::GHProblem, u, tspan; dt, alias_u0::Bool=false, matter=nothing)
    integ = gh_integrator(p, u, tspan; dt=dt, alias_u0=alias_u0, matter=matter)
    IRK.solve!(integ)
    return integ.u
end
