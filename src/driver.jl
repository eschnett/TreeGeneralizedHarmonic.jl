# The driver: **one** chunked evolve-and-regrid loop, and the analysis
# record a run is judged by.
#
# `CODE.md`, "Refinement and regridding" (the loop) and "Analysis
# quantities" (what it writes down). Regridding changes both the length and
# the meaning of the state vector, so a run cannot be one `solve` call:
# every chunk is a fresh `solve` on a fresh [`GHProblem`](@ref), and between
# chunks the mesh is rebuilt. That is TreeAMR's prescription and TreeWave's,
# TreeHydro's and Burgers' practice, and this file is TreeHydro's one loop
# with cases as data.
#
# Three things in the loop are easy to get wrong and are each written out
# where they happen:
#
#   * **`ρ_max` is per chunk.** The interior the kernel sees is rebuilt at
#     every chunk ([`with_interior`](@ref)) — not taken from the case, which
#     carries a placeholder. By default it relaxes at the physical rate
#     `4/M` of [`default_relaxation_rate`](@ref), the same in every chunk
#     (decided 2026-09-23, step 8c′); `ρ_max_factor` selects the grid rate
#     `factor/dt` instead, which follows *this* chunk's `dt` and was the
#     default until then. RK4 bounds either at about `2.8/dt` on the
#     negative real axis, and a run that blows up in the layer after
#     raising `ρ_max` has found the integrator, not the physics.
#   * **The boundary hook goes to three places** — `fill_ghosts!` (inside
#     the right-hand side), `regrid!`, and `adapt_to_initial_data!` — each
#     with that call's `t`. All three are here from step 6; forgetting the
#     second is the bug that arrives one chunk late, and passing a stale
#     `t` is the bug that arrives as a boundary reflection.
#   * **Chunks are counted, not accumulated.** `nchunks = chunk_count(t_end,
#     chunk)` and `chunk_bounds`, never a `while t < t_end − tiny` guard: an
#     absolute slack is meaningless at a type whose ulp is larger than it
#     (TreeHydro's note on precision). The count tolerates a quotient an ulp
#     off an integer, and the last chunk ends at `t_end` itself (amended
#     2026-10-09; `ceilint(t_end / chunk)` gave a sliver chunk at
#     `0.33/0.03`).
#
# **The mesh (added in step 6).** `adapt = true` runs `CODE.md`'s
# initial-data cycle with the masked Löhner indicator before the first
# chunk, and `regrid = true` flags with the same indicator at every chunk
# boundary but the last. Both refuse a case with no [`Refinement`](@ref) by
# name, because this package has exactly one refinement mechanism: a driver
# that regridded on some other criterion would be a second one to delete
# later. The regrid is skipped after the final chunk, so the forest that
# comes back and the state that comes back describe the same mesh.

"""
    check_cfl(dt, h_min, cfl, λ_end; chunk = nothing, λ = nothing)

The end-of-chunk CFL recheck: throw an `ArgumentError` unless the step
actually taken satisfies `dt · λ_end / h_min ≤ cfl` against the fastest
signal now present. Returns the CFL number the step achieved.

**It throws on purpose** (`CODE.md`, "The time step": *throw, do not warn,
if the step used violated the bound*). `λ_max` is measured once per chunk
from the state at its start, which is a bound within the chunk only in
practice; this turns "in practice" into a fact. It is a *detector* rather
than a guard — it fires after the chunk that violated the condition has
been integrated — and the remedy is a shorter chunk or a smaller `cfl`,
never deleting the check.

The bound is compared with a few ulp of slack, because the step actually
taken is `(stop − t)/steps` with an integer `steps` and is therefore *at
most* the step asked for: the equality case is real and must not fail on
rounding.

A pure function of its four numbers, so the tests can exercise it on
synthetic ones; the keywords are context and enter only the message.
"""
function check_cfl(dt, h_min, cfl, λ_end; chunk=nothing, λ=nothing)
    ν = dt * λ_end / h_min
    ν ≤ cfl * (1 + 8 * eps(float(one(ν)))) && return ν
    where = chunk === nothing ? "" : " in chunk $chunk"
    sized = λ === nothing ? "" : " The step was sized from λ = $λ."
    throw(ArgumentError(
        "the CFL condition was violated$where: the step actually taken, " *
        "dt = $dt at h_min = $h_min, is the step for a fastest signal of " *
        "$(cfl * h_min / dt), and the fastest signal at the end of the " *
        "chunk is λ_end = $λ_end — a CFL number of $ν against the requested " *
        "$cfl." * sized *
        " λ_max is measured once per chunk and this recheck is a detector " *
        "rather than a guard, so the chunk has already been integrated at " *
        "the wrong step: shorten the chunk so that the speed has less room " *
        "to grow between measurements, or lower cfl. Do not delete the " *
        "check."))
end

"""
    forest_levels(forest) -> Vector{Int}

How many leaves sit at each level, `0` first — `CODE.md`'s "leaf count per
level" row of the mesh statistics.
"""
function forest_levels(forest::Forest)
    counts = zeros(Int, maxlevel(forest) + 1)
    for k in forest.leaves
        counts[level(k) + 1] += 1
    end
    return counts
end

"""
    horizon_shell(case::GHCase, T) -> (lo, hi)

The band of radii the gauge drift is measured over: from the horizon's
smallest coordinate radius to its largest plus one `M`-ish margin — the
shell `CODE.md` calls "at the horizon".

The margin is the layer's own width, `r_1 − r_0`, rather than a number
picked out of the air: it is the only length in the case that is set by the
hole and known to be resolved. A case with no interior has no shell, and the
empty band `(0, −1)` is what the error kernel then writes zeros for.

**(Proposed in step 5.)** `CODE.md` asks for "the gauge drift rate of
`h_tt` at the horizon" and does not say over what set; this is the set.
"""
horizon_shell(case::GHCase) = horizon_shell(case, case.interior)

horizon_shell(case::GHCase{T}, ::Nothing) where {T} = (zero(T), -one(T))

function horizon_shell(case::GHCase{T}, int::Interior) where {T}
    lo = T(horizon_min_radius(case.background))
    hi = T(horizon_max_radius(case.background)) + (int.r_1 - int.r_0)
    return (lo, hi)
end

# The tracked geometry's shell (added in step 8d): the same band about its
# own center, from the tracked horizon's smallest radius to its largest plus
# the ramp — the layer's width, as for the sphere.
horizon_shell(case::GHCase, int::FittedInterior) =
    (int.r_in, int.r_out + int.thickness)

# The tracked analytic target's sphere (step B2) has step 5's band: its radii
# are the spec's and the horizon's are the background's.
function horizon_shell(case::GHCase{T}, spec::TrackedSpec) where {T}
    lo = T(horizon_min_radius(case.background))
    hi = T(horizon_max_radius(case.background)) + (spec.r_1 - spec.r_0)
    return (lo, hi)
end

# Several holes (step B3) have no drift to measure: the drift is `h_tt`'s distance
# from the exact solution, and a superposition is not one.
horizon_shell(case::GHCase{T}, ::Union{HolesSpec,HoleInteriors}) where {T} =
    (zero(T), -one(T))

horizon_shell(case::GHCase, ::FittedSpec) = throw(ArgumentError(
    "a tracked case's drift shell is stated about its geometry, which is " *
    "built from the track once per chunk: pass the geometry, " *
    "horizon_shell(case, fitted_interior(…))."))

# The observer with the chunk's record row if it takes one (added
# 2026-10-02), and without it otherwise, so that every existing three-argument
# observer is called as it was.
call_observer(f, p, t, u, row) =
    applicable(f, p, t, u, row) ? f(p, t, u, row) : f(p, t, u)

"""
    evolve!([T], case::GHCase; forest, q, ops, t_end, chunk = case's,
            cfl = 1//4, regrid = false, adapt = false, buffer = nothing,
            maxpasses = 8, adm_every = 0, backend = CPU(),
            observer = nothing, perturb = nothing, ρ_max_factor = nothing,
            ρ_max_fixed = nothing, find = find_gh_horizon,
            fit_initial_cont = 1, fit_initial_depth = 0, handover = 0,
            target_source = :fit, comm = the forest's, check_unified = true,
            layout = nothing, extract = nothing)

**The** time-stepping loop: fill the initial data on `forest`, then evolve
in chunks of `chunk`, writing `CODE.md`'s analysis record at every chunk
boundary. Returns a named tuple of everything the claims are made of — the
record per chunk, the mesh statistics, the final state, state vector and
forest.

There is **one** of these for every case, which is the decision recorded in
`CODE.md`'s "The driver"; what differs between cases is data
([`GHCase`](@ref)), and nothing here knows what a black hole is beyond
asking the case for its interior.

## Why a chunk is a restart

Regridding changes both the *length* and the *meaning* of the state
vector, so each chunk is a fresh fixed-step `solve`. It is a restart even
when nothing regrids, because `ρ_max` changes from chunk to chunk and that
is the same rebuild.

## The step, the relaxation rate, and the recheck

One global step for the whole hierarchy, `dt = cfl · h_min / λ` with `λ`
from [`max_speed`](@ref) at the chunk's start. At the chunk's end the speed
is measured again and [`check_cfl`](@ref) **throws** if the step actually
taken violated the bound.

**The layer relaxes at `4/M` by default (decided 2026-09-23, step 8c′).**
With neither rate keyword given, `ρ_max` is
[`default_relaxation_rate`](@ref) of the case — `4/M`, `M` the hole's mass
parameter — in every chunk. Two keywords choose otherwise, and are refused
together, because they are two answers to one question:

  * `ρ_max_factor` selects the **grid rate** `ρ_max_factor/dt`, per chunk —
    `CODE.md`'s former `ρ_max · dt = 1`, which relaxes by a factor `e` per
    step and was the default until step 8c′. It is about `107/M` on the
    suite's fixture at `cfl = 1/5`, a paste two cells deep, and on the exact target it
    ends a `50 M` run with six times the error `4/M` does (step 8c); it
    stays as the option a study of the rate, or a replay of step 5's
    numbers, asks for.
  * `ρ_max_fixed` selects a fixed rate in the case's units (added in step
    8c).

A fixed rate — the default's included — above `1/dt` is refused at the
chunk that would take it: it would relax harder than the grid rate, and
RK4's real-axis limit is `2.79/dt` **(proposed in step 8c)**. The default
is far below it on every mesh that resolves a hole (`0.04/dt` to `0.05/dt`
on the suite's fixture). The record's `ρ_max` row is the rate the chunk ran at,
whichever rule chose it. A case with no interior has no rate, and none of
this touches it.

## What is recorded, and when

At every chunk boundary, and once at `t = 0`: the masked gauge-constraint
norms, the masked error against the analytic solution, the interior
residual, the gauge drift in the horizon shell, the fastest speed, the step
and the mesh statistics — including, for a case that carries a
[`Refinement`](@ref), the indicator's `τ_max` and the refinement centroid
against the analytic center. The ADM monitor runs every `adm_every`-th
chunk (`0` means never, which is what a short run wants — `CODE.md` prices
it at about one right-hand-side evaluation and compiles in 18 s). **Every
norm is masked** by the interior at that chunk's `t`: the layer and the core
are not a numerical solution and are not reported as one.

Every row has the **validity monitor** (added in step 8b): the minimum of
`det γ`, the minimum signed lapse and the largest `|h_ab|` and `|Π_ab|` over
the layer and over the `G` points outside `r_1` ([`validity_rows`](@ref)) —
and the **range projection's** counts for the chunk, `bounds_hits`,
`bounds_nonfinite` and `bounds_r_max` (the outermost radius it fired at, `−1`
where it did not), which are `nothing` for a case whose `bounds` is
`nothing`. `finite` is the evolved region's: a `NaN` in the frozen core is
the projection's business, not the end of the run ([`evolved_nonfinite`](@ref)).

A case that carries a [`Horizon`](@ref) adds the horizon rows every `k`-th
chunk (added in step 7): the found `origin` and its distance from the
analytic center, the coordinate radii `r_min`, `r_mean`, `r_max`, the
proper `area`, `M_irr`, the Korzyński `J` with its `spin_axis`, `M_ch`, and
the shape `hlm` — which is also the next find's seed. They are `nothing` on
a chunk the cadence skips, as the ADM rows are, and a find that fails
leaves `horizon_success = false` and its message in `horizon_note` rather
than ending the run.

## Keywords

`forest` has no default: the mesh is the study's, built by
[`gh_forest`](@ref) or [`hole_forest`](@ref) — or, with `adapt = true`, by
the indicator's own cycle starting from whichever of those was passed. A
restart takes its forest from `restart_file` instead, and refuses one passed
beside it.
`q`, `ops`, `t_end` and `chunk` have none either, for `PLAN.md`'s reason —
the operator order in particular, since this system takes second
derivatives and a prolongation below `q + 2` costs the scheme an order.

`adapt` runs `CODE.md`'s initial-data cycle before the first chunk: fill,
flag with [`indicator_flags`](@ref), regrid *without transferring*, and
re-evaluate the initial data on the new mesh, until the hierarchy stops
changing — re-evaluating rather than interpolating, since interpolating
would bake the coarse mesh's resolution into the refined blocks. It throws
if the cycle has not converged within `maxpasses`.

`regrid` flags with the same indicator at the end of every chunk but the
last, and rebuilds the schedule, the problem (which re-samples the gauge
source and **re-asserts the interior's radius requirements**) and the state
vector whenever the mesh moved. It is skipped after the final chunk so that
the forest and the state that come back describe the same mesh. Both
keywords refuse a case with no `Refinement` by name.

`buffer` is the travelling margin in cells; left at `nothing` it is derived
by [`refinement_buffer`](@ref) from the hole's own speed and the chunk,
`|v| · chunk`, which is one cell for a static hole and grows with `|v|` in
G5.

`observer(p, t, u)` is called with the state scattered into `p.U` and the
analysis record for that chunk already written — once at `t = 0` and once
per chunk — which is what keeps a viewer free of any time stepping of its
own. An observer that also takes a fourth argument, `observer(p, t, u,
row)`, is handed that chunk's record row, the `NamedTuple` the returned
`records` holds — the horizon's numbers, the track, the fit — so that a
monitor (a SimWatch status file, say) need not repeat what the record already
computed (added 2026-10-02).

`perturb(U)` (added 2026-10-02) is called once, with the initial data
filled into the state field set `U` and before anything reads it — the
initial projection and paste, the problem, the first record row — so that a
perturbation, [`add_noise!`](@ref)'s robust-stability noise above all, is the
initial data from the run's point of view. It is not part of the recipe: a
restart takes its state from the checkpoint and never calls it.

## Running distributed (added 2026-10-19)

`comm` is the communicator the run is distributed over, and the forest's own
by default: build the forest with `gh_forest(…; comm)` or `hole_forest(…;
comm)` — `MPI.COMM_WORLD` with `using MPI` and `MPI.Init()` done, or anything
TreeAMR's `communicator` accepts — and the run is distributed over it; a
restart, which has no forest, takes `comm` to distribute the checkpoint's. A
forest over another communicator is refused. TreeAMR holds the forest whole
on every rank and splits its blocks between them, and **every rank calls
`evolve!` with the same arguments**: it is collective from start to finish.
This package never loads MPI: the caller does. See "Running distributed" in
`CODE.md`.

The state, the mesh, the step and chunk counts, the speeds and every maximum
come out the serial run's at any rank count; the norms are sums, and agree
with it to roundoff. **The horizon finder, the track and the fitted target's
fits run on rank 0 alone**, the other ranks serving its ghost fills and
interpolations, and every rank adopts rank 0's answer — so the record, the
track, the geometry and the fits are the same bits on every rank, and are
the serial run's wherever the state is. What comes back is the same on every
rank except `U`, `u` and `problem`, which hold this rank's blocks.

An `observer` is called on every rank, with each rank's own `U` and `u`; a
diagnostic it computes must be one of the collective ones (the norms, an
interpolation every rank makes alike), or it reads one rank's blocks. A
checkpoint written at one rank count restarts at any other, or serially.

## On the ball (holes in the cube, added 2026-12-01)

`layout` is TreeMultiPatch's atlas of a forest of patches — the thirteen-patch
ball, or one reduced by a symmetry — and `forest` is then its
`layout_forest`. The state is interpolated across every glue (`glue =
:interpolate`), its schedule takes the atlas, so `ops` must name the
interpolation across a glue (`Operators(prolongation = q + 2, restriction = q +
2, glue = q + 2)`, [`ball_problem`](@ref)'s), the data are filled through the
atlas, every problem is built on it, and the step is the ball's
([`dt_spacing`](@ref)). Every row of the record is the ball's: the monitors
branch per block on the patch, the norms weigh a point by `√g h³`, and `h` is
the cube's finest physical spacing. The state is unified as on a brick, so the
run is [`gh_solve`](@ref)'s chunk by chunk. The hole's sphere must lie in the cube
([`check_interior_in_cube`](@ref)). A refining case adapts and regrids the cube
alone (added 2026-12-01): the indicator is the brick's on the cube's blocks and
zero on the shells' ([`gh_ball_tau_kernel!`](@ref)), the floor is measured at the
cube's physical extents, and every block TreeAMR's `regrid!` keeps at its level
keeps it (TreeAMR's `kept_blocks`: the blocks on a kinked glued face and those
the glue stencils read; a reduced ball's mirror plane and seam keep nothing). A checkpoint records the layout in its recipe, and a
restart is given the same `layout`. A tracked hole runs too (added 2026-12-02):
its finds and fits interpolate through the atlas, and its geometry is stated
in the cube's physical spacings (`fitted_interior(…; ball)`). What is not built
on patches yet is refused by name ([`check_ball_run`](@ref)): several holes and
other initial data. So is a run whose outer sphere reaches a hole before `t_end`
([`check_ball_reach`](@ref), added 2026-12-08): the sphere's data are not the
solution, and `causal_boundary = false` admits such a run only to measure the
sphere.

## Gravitational waves (step B6)

`extract` is an [`Extraction`](@ref), the coordinate spheres to sample and what to
write about them: worldtube files for the characteristic extraction, and `Ψ₄`, the
radiated energy and momenta and the ADM integrals at finite radius (`CODE.md`,
"The waveform"). The state is sampled at `t = 0` and every `cadence` after it,
between two steps, on ghosts filled with that time's hook; over MPI rank 0 samples
and writes. The steps of a chunk are then a multiple of its samples, so the time
step may be shorter than without it, and nothing else of the run changes. The
record's rows have `extraction`, the samples so far and the last energies, and the
result has `extraction`, the files and the cost.

A checkpoint has the number and the time of the last sample and the running
integrals, and its recipe the spheres, the cadence and what is recorded. A restart
is given the same `Extraction` (its directory may be another, if the files were moved
there), cuts the files back to that sample and goes on, so that a chain of jobs writes
the files of the uninterrupted run. Without `extract` the run is bit for bit what it was.

## The range projection (added in step 8b)

A case with [`StateBounds`](@ref) gets `CODE.md`'s third state writer:
[`gh_stage_limiter!`](@ref) is the integrator's stage limiter and the first
half of its step limiter, beside the `:pasted` variant's paste
([`gh_integrator`](@ref)), and runs on every stage vector and every step's
result; the same projection is applied once to the initial data and once to
every freshly regridded state, neither of which went through a stage —
TreeHydro's atmosphere reset, applied where TreeHydro applies it. One
[`BoundsAccounting`](@ref) is made per run, handed to every problem the run
builds, and returned as `bounds`; for a case without bounds the limiter is
a no-op and `bounds` is `nothing`. Where the projection never fires, the
run is **bit for bit** the run without it.

## The fitted target's switches (added in steps 8e and 8f)

`fit_initial_cont` and `fit_initial_depth` are step 8e's study knobs for a
`:fitted` case's initial data: the radial order of the analytic fit, and how
far below the offset surface the analytic solution gives way to it (`0`, the
decision, or down to the core surface `n_L h`, which needs the analytic
solution regular on the whole layer).

`handover > 0` runs a `:fitted` case on the analytic `:damped` layer of the
*same* tracked geometry until the first chunk that starts at or after
`handover`, fitting the evolved state at every row all the while, and on the
`:fitted` target from then on: a newly found horizon's first fit made from
evolved data (step 8f's hand-over row). Its initial data is the analytic
layer's, through the core rule.

`target_source = :snapshot` fills a `:fitted` case's target cache with the
state itself at every refill instead of the fit — the snapshot control of
step 8f's matrix ([`snapshot_target_kernel!`](@ref)).

`fit_initial_blend = true` (added in step 8) replaces the step at
`fit_initial_depth` by a `C²` blend in the fit's variables from the analytic
solution at the offset surface to the fit at that depth
([`fitted_state_kernel!`](@ref)).

`trail_ramp`, `target_exact` and `refill_cells` are step 8′'s levers on the
trailing side of a moving `:fitted` layer, each off (or at step 8e's value)
by default and a run without it bit for bit: `ρ`'s ramp narrowed by
`1 − trail_ramp · max(0, −n̂·v̂)`, so that it rises faster where grid points
leave the layer; the target in the layer and the core the latest fit
evaluated at `(x, t)` in the kernel — carried by its tracked center exactly
instead of linearly between refills; and the refill cadence, the track's
travel between refills in cells (`1/4`).

`target_rate = true` (added in step 8, the default) feeds the target's rate
forward: the cache's slope includes the fit's translation with the track,
and the kernel adds `(1 − w) ∂_t u_fit` to the layer and the core, so that a
point relaxing toward a *moving* target follows it instead of lagging it by
`|∂_t u_fit|/ρ` — which on harmonic Kerr at `a = 7/10` moving at `0.3` is
thousands, released on the trailing side into the evolved region
(`CODE.md`, "The fitted target"). `false` is step 8e's layer.

`adapt = true` on a `:fitted` case chooses the mesh on the case's own
initial data — the analytic solution outside the offset surface, the fit of
it inside — rebuilt with the geometry on every pass
([`adapt_fitted_initial_data!`](@ref); amended in step 8, which replaced
step 8f's cycle on the analytic `:damped` data and so lifted its refusal of
a chart whose analytic core meets the singular set, G5's). A hand-over case
still chooses it on the analytic layer, which is its initial data.

## Checkpoint and restart (added 2026-10-01)

A run writes checkpoints and restarts from one through TreeAMR's
`save_checkpoint` and `load_checkpoint`; HDF5, which loads TreeAMR's
extension with them, is a hard dependency here. The
keywords, the file names, the rotation and the refusals are **TreeHydro's**,
so that the applications of TreeAMR checkpoint alike; see "Checkpoint and
restart" in `CODE.md` and [`latest_checkpoint`](@ref) for the job-chain
idiom.

A checkpoint is written at a chunk boundary **after the analysis row and
before the regrid** — the one difference from TreeHydro (decided
2026-10-01): a restart regrids first, with the regridding criterion it is
given, and then steps. With the criterion unchanged a restarted run, or a
chain of them, is the uninterrupted run bit for bit — its state, its mesh,
its record and every number returned here. The last chunk is a restart
point too where `t_end` is a whole number of chunks in `T`, so that a
finished run can be continued.

- `checkpoint_path_prefix` — the files are
  `"\$checkpoint_path_prefix.it0000001234.h5"`, numbered by the cumulative
  step count since `t = 0`; the prefix may include a directory, which must
  exist.
- `checkpoint_every_chunks` — write every this many chunks.
- `checkpoint_interval_seconds` — write when this much wall-clock time has
  passed since the last write (or the call); `0` writes at every boundary.
- `max_walltime_seconds` — the job's limit, timed from the call. When the
  elapsed time plus the longest chunk so far plus the longest write so far
  would pass it, the run writes a checkpoint and **stops**, before the
  regrid. Startup and compilation are not counted: leave a margin below the
  queue's limit.
- `num_checkpoints_keep` — after each successful write, every file of the
  prefix but the one just written and the newest `num_checkpoints_keep − 1`
  others is deleted, **including files an earlier job left behind**.
- `checkpoint_hdf5_filters`, `checkpoint_sync_to_disk` — TreeAMR's
  `filters` and `sync`. The tests turn the flush off.
- `checkpoint_io` — TreeAMR's `io`, over MPI the grouping of the ranks
  into I/O processes that each write a part file beside the index: `:node`
  (the default), `:all`, or a number of groups (added 2026-10-19). Serially
  a checkpoint is one file whatever it says.
- `restart_file` — continue from this checkpoint rather than from the
  initial data, with no `forest`.
- `t_end = 0` (added in step S1) — integrate nothing and write the run's start
  as a checkpoint (chunk 0): the state after the initial-data row, with its
  finds and fits. A restart from it does not regrid first, and is the
  uninterrupted run.
- `initial_data` (added in step S1) — a metric that replaces the case's
  background at `t = 0` alone: the initial-data cycle, the fills, the holes'
  finds and their fits are made from it, and the boundary and every later
  target stay the case's. For a `:fitted` interior without a hand-over, on a
  fresh run; with `t_end = 0` it is how data solved by another code
  (`bench/xcts_metric.jl`) become a checkpoint any host can continue.

`check_unified` (added 2026-12-01) checks at every row, exactly, that the state
is unified — every copy of a shared point the value the fill would give it
([`state_unified`](@ref); `CODE.md`, "Every state is unified") — and stops the
run with an internal error where it is not, naming the largest difference
([`state_deviation`](@ref)). It needs no second state vector (TreeAMR's
`isunified`) and costs about one `unify!`; `false` skips it.

`simd_width` is the right-hand-side kernel's (added 2026-10-05): `nothing` lets
[`GHProblem`](@ref) choose the host's ([`default_simd_width`](@ref)), and `1` asks
for the scalar kernel. It is not part of a restart's recipe: the lanes compute the
scalar kernel's numbers to roundoff.

A restart must be called with the same case and the same keywords, **except
`t_end` and the regridding criterion** — the case's `Refinement`, `regrid`
and `buffer` — which may change; anything else that decides a number is
refused with one `ArgumentError` naming every field that differs
([`run_recipe`](@ref)), and a changed criterion is reported and returned as
`criterion_changed`. The initial-data cycle does not run and the observer is
**not** called for the rows the file brought back.

`finished` is `false` when `max_walltime_seconds` stopped the run: then `t`
is the end of the last chunk run, and `U`, `u` and `forest` are the
checkpointed state, before that chunk's regrid. `checkpoints_written` lists
the files this call wrote, and `restart_file` is the file it started from.

**A moving hole (added in step 8).** `regrid = true` flags the evolved state
at every chunk boundary with the geometry the next chunk runs on, and the
level floor is widened by `|v| · chunk` inward and outward (`travel`, `v`
the case's analytic velocity), so that the layer stays in blocks the floor
held while it moves; the travelling margin `buffer` is derived from the same
distance.
"""
evolve!(case::GHCase{T}; kwargs...) where {T} = evolve!(T, case; kwargs...)

evolve!(::Type{S}, case::GHCase{T}; kwargs...) where {S,T} = throw(ArgumentError(
    "evolve! was asked for $S but the case is stated in $T: a case carries " *
    "its own working type — its box, its radii and its damping rates are " *
    "all in it — so the type is chosen when the case is built and not when " *
    "it is run. Build the case at $S instead."))

function evolve!(::Type{T}, case::GHCase{T}; forest=nothing, q::Integer, ops,
                 t_end,
                 chunk=case.chunk, cfl=T(1 // 4), regrid::Bool=false,
                 adapt::Bool=false, buffer=nothing, maxpasses::Integer=8,
                 adm_every::Integer=0, backend=CPU(), observer=nothing,
                 perturb=nothing, ρ_max_factor=nothing, ρ_max_fixed=nothing,
                 find=find_gh_horizon, fit_initial_cont::Integer=1,
                 fit_initial_depth=0, handover=0,
                 target_source::Symbol=:fit, target_rate::Bool=true,
                 fit_initial_blend::Bool=false, trail_ramp=0,
                 target_exact::Bool=false, refill_cells=1 // 4,
                 checkpoint_path_prefix=nothing, checkpoint_every_chunks=nothing,
                 checkpoint_interval_seconds=nothing, max_walltime_seconds=nothing,
                 num_checkpoints_keep=2, checkpoint_hdf5_filters=(),
                 checkpoint_sync_to_disk::Bool=true, checkpoint_io=:node,
                 restart_file=nothing, simd_width=nothing, comm=nothing,
                 rollon_separation=nothing, hole_find_interval=nothing,
                 initial_data=nothing, common_horizon=nothing,
                 common_find=common_horizon_row, check_unified::Bool=true,
                 layout=nothing, causal_boundary::Bool=true, extract=nothing) where {T}
    # The job's wall clock starts here: whatever ran before the call —
    # startup, compilation, the queue — is the caller's margin to leave
    # (TreeHydro's rule for `max_walltime_seconds`).
    t0_wall = time()
    # The communicator (added 2026-10-19), as TreeAMR sees it: the forest's
    # own unless one is named, and a forest built over another is refused,
    # since every agreement below goes over this one and the exchange over
    # the forest's. A restart distributes the checkpoint's forest over it.
    comm = communicator(comm === nothing && forest !== nothing ? forest.comm : comm)
    forest === nothing || forest.comm === comm || throw(ArgumentError(
        "evolve! was given comm = $comm and a forest distributed over " *
        "$(forest.comm): the forest is the mesh the run is distributed by, so " *
        "build it over the run's communicator — gh_forest(…; comm) or " *
        "hole_forest(…; comm) — and pass the same one here, or leave comm out."))
    # The tracked geometry (step 8d) is built from the horizon that was found,
    # so a case that asks for it must carry the finder's parameters.
    fitted = case.interior isa FittedSpec
    # The tracked analytic target (step B2): step 5's sphere about the track,
    # relaxing toward the Kerr-Schild hole on the track's line, rebuilt every
    # piece. It shares the track, its record rows and its checkpoint with the
    # fitted geometry (`tracked`), and nothing of the fit.
    targeted = case.interior isa TrackedSpec
    # Several holes (step B3; `CODE.md`, "One interior per hole"): one track per
    # hole, the composite of their tracked targets rebuilt every piece, and the
    # gauge source and the holes' profiles fed by the tracks (pairing (α),
    # decided by Erik 2026-10-26). `tr` is then the vector of the `K` tracks,
    # and everything below that reads one track has a branch of its own.
    binary = case.interior isa HolesSpec
    nhole = binary ? length(case.holes) : 1
    # Fitted holes (step H4): each hole of several takes step 8e's fitted target
    # about its own track, with its own fits, ranges and part of the cache;
    # everything below that holds one fit has a branch of its own for them.
    hfit = binary && first(case.interior.specs) isa FittedSpec
    tracked = fitted || targeted || binary
    tracked && (case.horizon === nothing || case.horizon.every < 1) &&
        throw(ArgumentError(
            "this case's layer follows the tracked horizon (its interior is a " *
            "$(nameof(typeof(case.interior)))) but it carries no horizon finder " *
            "to track it with" *
            (case.horizon === nothing ? "" : " (its Horizon has every = 0, " *
                                             "which is never)") *
            ": the geometry is rebuilt from each find, and a track that is " *
            "never updated is the analytic seed carried along forever — step " *
            "5's layer with extra steps. Give the case `horizon = Horizon(T; " *
            "every ≥ 1, N, …)`, or use a :damped/:frozen/:pasted sphere."))
    (regrid || adapt) && case.refinement === nothing && throw(ArgumentError(
        "evolve! was asked to $(regrid ? "regrid" : "adapt the initial data") " *
        "but this case carries no refinement parameters, so there are no " *
        "thresholds to flag with. Build the case with `refinement = " *
        "Refinement(T; refine_tol, coarsen_tol, maxlevel_cap, floor_margin, " *
        "…)`: CODE.md's loop flags with the masked Löhner indicator — its " *
        "interior mask, its level floor around the horizon and its ceiling at " *
        "the outer boundary — and with nothing else, and a driver that " *
        "regridded on some other criterion would be a second refinement " *
        "mechanism to delete later."))
    # On the ball (holes in the cube, added 2026-12-01): one hole's sphere in the
    # cube. What is not built on patches yet is refused here, before anything is
    # filled.
    layout === nothing || check_ball_run(case; initial_data, common_horizon, handover)
    # And one whose outer sphere can reach a hole before the run ends (added
    # 2026-12-08): the sphere's data are not the solution.
    layout === nothing || !causal_boundary || check_ball_reach(case, layout, t_end)
    # And on a ball reduced by a symmetry, a case its group does not hold (step B4).
    layout === nothing || check_ball_symmetry(case, layout)
    extract === nothing || extract isa Extraction || throw(ArgumentError(
        "extract is an Extraction(; radii, directory, lmax, …), what to record on " *
        "which spheres, or nothing; got a $(typeof(extract))."))
    t_end, chunk, cfl = T(t_end), T(chunk), T(cfl)
    t_end ≥ 0 || throw(ArgumentError("t_end must not be negative, got $t_end."))
    # `t_end = 0` integrates nothing: it writes the run's start — the initial
    # data, the finds and the fits at `t = 0` — as a checkpoint that a later call
    # continues by `restart_file` (added in step S1, for data solved elsewhere).
    t_end == 0 && (checkpoint_path_prefix === nothing || restart_file !== nothing) &&
        throw(ArgumentError(
            "t_end = 0 integrates nothing: it writes the run's start — the initial " *
            "data, the finds and the fits at t = 0 — as a checkpoint, which a later " *
            "call continues with restart_file (step S1). Pass checkpoint_path_prefix " *
            "and no restart_file, or a positive t_end."))
    chunk > 0 || throw(ArgumentError(
        "chunk must be positive, got $chunk: it is the cadence the analysis " *
        "record is written at and the regrid cadence from step 6, and the " *
        "number of chunks is counted as ⌈t_end / chunk⌉. The case " *
        "carries one; pass it here if the case does not."))
    (ρ_max_factor === nothing || ρ_max_fixed === nothing) ||
        throw(ArgumentError(
            "evolve! was given both ρ_max_factor = $ρ_max_factor and " *
            "ρ_max_fixed = $ρ_max_fixed, but they are two answers to one " *
            "question: the layer's relaxation rate is either the grid rate " *
            "factor/dt (CODE.md's former ρ_max · dt = 1) or a fixed physical " *
            "rate (step 8c), and with neither it is the default 4/M " *
            "(step 8c′). Pass one of them, or none."))
    ρ_max_factor === nothing || T(ρ_max_factor) > 0 || throw(ArgumentError(
        "ρ_max_factor scales the grid rate 1/dt and must be positive, got " *
        "$ρ_max_factor; it exists so that a study may measure what the grid " *
        "rate is worth against the default 4/M, not so that a run may " *
        "switch the layer off."))
    ρ_max_fixed === nothing || T(ρ_max_fixed) > 0 || throw(ArgumentError(
        "ρ_max_fixed is the layer's relaxation rate and must be positive, " *
        "got $ρ_max_fixed; a rate of zero is the :frozen variant, which is " *
        "selected by name."))
    # The rule, resolved once for the whole run: the grid rate if a factor
    # was given, a fixed rate if one was, and otherwise the default — read
    # from the hole's mass, and only where there is a hole, since a case
    # without an interior has neither a mass nor a layer to relax.
    ρ_max_default = ρ_max_factor === nothing && ρ_max_fixed === nothing &&
                    case.interior !== nothing
    ρ_max_factor = ρ_max_factor === nothing ? nothing : T(ρ_max_factor)
    # The rates as given, for the recipe: what the caller said, before the
    # default is resolved from the hole.
    ρ_given = (ρ_max_factor, ρ_max_fixed)
    ρ_max_fixed = ρ_max_fixed !== nothing ? T(ρ_max_fixed) :
                  ρ_max_default ? default_relaxation_rate(case) : nothing

    # Checkpoint and restart (added 2026-10-01; `src/checkpoint.jl`). The
    # keywords are refused here, before anything is built, so that a job
    # script's mistake costs a second and not an initial-data cycle; a
    # restart reads its file first, and refuses it, for the same reason: the
    # forest is the file's, and every parameter that decides a number must be
    # the one it was written with — all but `t_end` and the regridding
    # criterion, which a restart may change.
    # Agreed over the ranks, since whether a directory or a file exists is
    # each rank's own view of the file system (TreeHydro's).
    agree_refusal(comm) do
        check_checkpoint_keywords(; checkpoint_path_prefix, checkpoint_every_chunks,
                                  checkpoint_interval_seconds, max_walltime_seconds,
                                  num_checkpoints_keep, restart_file)
    end
    (forest === nothing) == (restart_file !== nothing) || throw(ArgumentError(
        forest === nothing ?
        "evolve! needs a forest: the mesh is the study's, built by gh_forest or " *
        "hole_forest — or a restart_file, whose forest is the checkpoint's." :
        "evolve! was given both a forest and restart_file = " *
        "$(repr(restart_file)): a restart continues on the checkpoint's own " *
        "mesh, so a second one has nowhere to go. Drop the forest."))
    checkpointing = checkpoint_path_prefix !== nothing
    recipe, criterion = if checkpointing || restart_file !== nothing
        (run_recipe(T, case; q=q, ops=ops, chunk=chunk, cfl=cfl, adapt=adapt,
                    adm_every=adm_every, ρ_max_factor=ρ_given[1],
                    ρ_max_fixed=ρ_given[2], fit_initial_cont=fit_initial_cont,
                    fit_initial_depth=fit_initial_depth, handover=handover,
                    target_source=target_source, target_rate=target_rate,
                    fit_initial_blend=fit_initial_blend, trail_ramp=trail_ramp,
                    target_exact=target_exact, refill_cells=refill_cells,
                    layout=layout, extract=extract),
         run_criterion(T, case; regrid=regrid, buffer=buffer))
    else
        (nothing, nothing)
    end
    ck = restart_file === nothing ? nothing :
         load_run(restart_file, T; backend=backend, comm=comm)
    criterion_changed = nothing
    if ck !== nothing
        check_recipe(ck.recipe, recipe, restart_file)
        eltype(ck.U.work) === T || throw(ArgumentError(
            "restart_file $(repr(restart_file)) holds its state in " *
            "$(eltype(ck.U.work)) and this run computes in $T, although its " *
            "recipe names $(ck.recipe.float_type): the file is damaged."))
        changes = plain_differences(ck.criterion, criterion)
        criterion_changed = first.(changes)
        isempty(changes) || !isroot(comm) || @info "restarting $(repr(restart_file)) with a " *
                                  "changed regridding criterion, which the " *
                                  "first regrid uses: " * join(last.(changes), "; ")
        forest = ck.forest
    end

    # The extraction on spheres (step B6; `src/extraction.jl`): its checks here, before
    # anything is built, its files once there is a state to sample.
    xrun = extract === nothing ? nothing :
           start_extraction(T, extract, case; chunk=chunk, t_end=t_end, layout=layout,
                            N=forest.N, restarting=ck !== nothing, comm=comm)

    G = q ÷ 2 + 1
    # The outer boundary's hook at `t` for a regrid or the initial-data cycle,
    # which have no problem to ask: the brick's faces, or the ball's sphere
    # through the atlas (added 2026-12-01).
    outer_hook(c, t) = layout === nothing ? dirichlet(c, t) : ball_dirichlet(layout, c, t)
    U = if ck === nothing
        gh_fields(T, forest; q=q, layout=layout, backend=backend)
    else
        # The loaded field set's layout is the file's; it is checked against
        # the run's, since every kernel and the schedule assume this one.
        # On the ball the recipe has already compared the layouts; the field set
        # must also be the one a ball's run writes (added 2026-12-01).
        (ck.U.glue === :interpolate) == (layout !== nothing) || throw(ArgumentError(
            "restart_file $(repr(restart_file)) holds a field set with glue = " *
            ":$(ck.U.glue), and this run " *
            (layout === nothing ? "was given no layout" : "on a ball needs " *
                                                          ":interpolate") *
            ": a ball's run writes its state interpolated across the glues, a " *
            "brick's copies, so the file is not this run's."))
        (ck.U.nvars == 2NC && all(==(G), ck.U.G) &&
         ck.U.centering == vertexcentered(3)) || throw(ArgumentError(
            "restart_file $(repr(restart_file)) holds a field set of " *
            "$(ck.U.nvars) variables with ghost widths $(ck.U.G) and centering " *
            "$(ck.U.centering), where this run at q = $q needs $(2NC), G = $G and " *
            "a vertex-centered set: the file was not written by evolve!, or is " *
            "damaged."))
        ck.U
    end
    # The restored run state, decoded once (`src/checkpoint.jl`).
    saved = ck === nothing ? nothing : ck.run
    t_saved = saved === nothing ? zero(T) : from_plain(T, saved.t)

    # The travelling margin, in cells at the finest level the indicator may
    # reach: `CODE.md`'s `|v| · chunk`, the hole's own speed times the
    # regrid cadence, plus one — TreeAMR measured that a margin narrower
    # than the motion it covers is worse than none at all. A static hole
    # still gets the one cell.
    speed = sqrt(sum(abs2, case.center.v))
    # Several holes (step B3): the fastest hole's speed at the end of its first
    # chunk on its seed's acceleration — a pair from rest is at rest, and moves
    # (proposed in step B3).
    if binary
        speed = maximum(h -> sqrt(sum(abs2, h.velocity)) +
                             sqrt(sum(abs2, h.acceleration)) * chunk, case.holes)
    end
    # The distance the hole moves between two regrids, which the level floor
    # is widened by (added in step 8; zero for a static hole).
    travel = speed * chunk
    bufferwidth = buffer !== nothing ? Int(buffer) :
                  case.refinement === nothing ? 0 :
                  refinement_buffer(forest, case.refinement.maxlevel_cap,
                                    speed * chunk;
                                    scale=layout === nothing ? 1 :
                                          cube_map(T, layout)[2])

    # The geometry (step 8d). For step 5's sphere it is the case's own
    # interior, the same in every chunk; for a tracked case it is built from
    # the track — the analytic seed first, each find's answer after it — on
    # the mesh as it is, once per chunk and after every regrid. `n_L` is step
    # 8c's rule at this scheme's `G` and this run's rate (the default `4/M`
    # where the rate is the grid's, whose value changes per chunk; proposed
    # in step 8d).
    spec = tracked ? case.interior : nothing
    # The track's type in the run state: one track, or several holes' vector.
    TrackT = binary ? Vector{HorizonTrack{T}} : HorizonTrack{T}
    # On a ball reduced by a symmetry (step B4, added 2026-12-08): the holes that
    # are another's image, which are never found and whose tracks, offsets and
    # rows are their hole's carried by the group (`hole_images`), so that the two
    # are each other's image to the bit, as the full ball's data are.
    images = binary ? hole_images(case.holes, layout) : nothing
    tr = !tracked ? nothing :
         saved === nothing ?
         (binary ? symmetrize_tracks(seed_tracks(case, zero(T)), images) :
          seed_track(case, zero(T))) :
         from_plain(TrackT, saved.track; path="run.track")
    n_L = !fitted ? 0 :
          spec.n_L > 0 ? spec.n_L :
          layer_cells(G, ρ_max_fixed === nothing ? default_relaxation_rate(case) :
                         ρ_max_fixed, hole_mass(case.background))
    # Each fitted hole's ramp (step H4): its spec's, or step 8c's rule at its own
    # mass.
    n_Ls = !hfit ? nothing :
           [s.n_L > 0 ? s.n_L :
            layer_cells(G, ρ_max_fixed === nothing ? default_relaxation_rate(case) :
                           ρ_max_fixed, case.holes[A].mass)
            for (A, s) in enumerate(case.interior.specs)]
    # The tracked analytic target's hole (step B2): the background's mass and
    # spin, which `GHCase` checked is a Kerr-Schild hole's — or (step H4) a
    # harmonic one's, whose target is then harmonic Kerr.
    ks_mass, ks_spin, _, ks_harmonic = targeted ? _hole_parameters(case.background) :
                                       (zero(T), zero(T), nothing, false)
    # The roll-on's start (step H4): the case's own `t_0`, or — with
    # `rollon_separation = d_g` — the first record row whose tracks are at most
    # `d_g` apart, an event of the run carried in its state and checkpoint
    # (`PLAN.md`, "Sharp edges for steps H1–H5": `t_0` is run state). Until
    # then the case's roll-on from zero is no source at all.
    rollon = Ref(case.gauge isa RolledGaugeSource ? T(case.gauge.t_0) : T(Inf))
    if rollon_separation !== nothing
        (binary && case.gauge isa RolledGaugeSource && case.gauge.from isa ZeroGaugeSource &&
         isinf(case.gauge.t_0)) || throw(ArgumentError(
            "rollon_separation = $rollon_separation starts a case's roll-on when its " *
            "holes' tracks are that far apart; it takes a case of several holes whose " *
            "source is RolledGaugeSource(ZeroGaugeSource(T), to; σ_g, t_0 = Inf), the " *
            "start left to the event (step H4). This case's source is a " *
            "$(typeof(case.gauge))."))
        T(rollon_separation) > 0 || throw(ArgumentError(
            "rollon_separation is a separation and must be positive, got " *
            "$rollon_separation."))
    end
    saved === nothing || !haskey(saved, :rollon_t0) ||
        (rollon[] = from_plain(T, saved.rollon_t0))
    # The common horizon (step B7): an attempt at every row whose tracks are at
    # most `d_c` apart, which observes and changes nothing the run carries — so it
    # is not in the recipe, and a restart may switch it on or off. Its state (the
    # next seed, the streak, the formation time) is the run's from a checkpoint
    # that has it, and the start's otherwise.
    common_horizon === nothing || (common_horizon isa CommonHorizon && binary &&
                                   nhole == 2) || throw(ArgumentError(
        "common_horizon looks for the horizon that encloses a pair of holes: it " *
        "takes a CommonHorizon and a case of two holes (binary_case), and got a " *
        "$(typeof(common_horizon)) for a case " *
        (binary ? "of $nhole holes." : "of one hole.")))
    cstate = Ref{Any}(saved !== nothing && haskey(saved, :common) ?
                      plain_common_state(saved.common) : common_state0())
    # The handover (step B7; `CODE.md`, "The common horizon and the handover"):
    # after it the pair is one remnant, a `:fitted` hole about the common horizon
    # — a composite of one piece on the same path, its track, fit and ranges in
    # place of the holes' — and the holes' tracks are retired, kept at the
    # handover's time for the profiles of `γ0` and `ε_KO` that followed them.
    # Built for fitted harmonic holes, whose gauge follows no hole.
    handing = common_horizon !== nothing && common_horizon.handover
    handing && !(hfit && all(h -> h.harmonic, case.holes)) && throw(ArgumentError(
        "the handover replaces a pair of fitted harmonic holes by one fitted " *
        "remnant (step B7): its gauge source follows no hole, so there is none to " *
        "hand over. This case's holes are " *
        (hfit ? "Kerr-Schild holes, whose source follows the tracks." :
         "not fitted: the remnant's layer is :fitted, and so must the holes' be.")))
    merged = Ref(false)
    t_merged = Ref(zero(T))
    retired = Ref{Any}(nothing)
    # The remnant's growth rate of its least radius, from its last two finds,
    # which paces its finds (`growth_finds`).
    rem_rate = Ref(zero(T))
    # The remnant's spacing (`fitted_interior`'s `h_cap`): the holes' spacing
    # scaled by the masses, chosen at the handover, so that it happens on the
    # pair's mesh, whose blocks about the common horizon may be a level coarser
    # than the remnant's, and the regrid after it refines them. `Inf` where the
    # run does not regrid, and in a checkpoint written before it was kept.
    rem_h = Ref(T(Inf))
    capping = regrid && case.refinement !== nothing
    if saved !== nothing && haskey(saved, :merged)
        merged[] = true
        t_merged[] = from_plain(T, saved.merged.t)
        retired[] = from_plain(Vector{HorizonTrack{T}}, saved.merged.retired;
                               path="run.merged.retired")
        rem_rate[] = from_plain(T, saved.merged.rate)
        haskey(saved.merged, :h) && (rem_h[] = from_plain(T, saved.merged.h))
    end
    merged_state() = merged[] ?
                     (t=t_merged[], retired=retired[], rate=rem_rate[], h=rem_h[]) :
                     nothing
    # Set by the row that hands over, for the loop's own bookkeeping after it.
    handed = Ref(false)
    # How many pieces the composite has: the holes, or the remnant.
    npiece() = merged[] ? 1 : nhole
    M_rem = binary ? sum(h -> h.mass, case.holes) : zero(T)
    # The remnant's spec: the first hole's at the total mass, its margin and
    # ramp `remnant_depth` times the holes' (a diagnostic, default 1).
    rdepth = handing ? common_horizon.remnant_depth : 1
    remspec = handing ? deepened_spec(scaled_spec(case.interior.specs[1],
                                                  M_rem / case.holes[1].mass), rdepth) :
              nothing
    piece_spec(A) = merged[] ? remspec : case.interior.specs[A]
    remnant_interior(f, t, track; h_cap=rem_h[]) =
        HoleInteriors((fitted_interior(remspec, track[1], f, G; t=T(t),
                                       n_L=rdepth * n_Ls[1],
                                       h_cap=h_cap),),
                      (hole_on_line(T, M_rem, zero(T), track_center(track[1], T(t));
                                    harmonic=true),))
    # The case a piece about `t` runs (step B3): a case of several holes has
    # its source and its holes' profiles on the tracks.
    case_at(t, track) = merged[] ?
                        holes_case_at(case, retired[], t_merged[]; t_0=rollon[]) :
                        holes_case_at(case, track, T(t); t_0=rollon[])
    geometry(f, t, track) = fitted ?
                            fitted_interior(spec, track, f, G; t=T(t), n_L=n_L,
                                            ball=layout) :
                            binary && merged[] ? remnant_interior(f, t, track) :
                            binary ? holes_interior(case, track, T(t); forest=f, G=G,
                                                    n_L=n_Ls, ball=layout) :
                            tracked_interior(spec, track, T(t); mass=ks_mass,
                                             spin=ks_spin, harmonic=ks_harmonic)
    # On a restart, the geometry the next chunk runs on: `record!`'s
    # `track!` built it from the updated track at the checkpoint's time, on
    # the mesh the checkpoint holds, which is the one the file has.
    geom = tracked ? geometry(forest, t_saved, tr) : case.interior
    # The spacing a geometry's lengths and its checks are stated in: the
    # fitted geometry carries it, and the sphere's is read off the mesh where
    # its `r_1` lies (`layer_spacing`, step 5's).
    geom_h(g, f, t) = g isa FittedInterior ? g.h :
                      first(layer_spacing(f, g, T(t); ball=layout))
    # The find cadence of the tracked analytic target (step B2): as often as
    # `|a| Δt² ≤ G h/4` asks and at least once a chunk, capped by the spec's
    # `max_interval` — `chunk_finds(track, h, span)` finds over a span, at the
    # pieces' boundaries, the last of them the record's.
    # Several holes may cap it for every hole (`hole_find_interval`, added in
    # step H4): a fitted hole states none of its own, and under a gauge that
    # grows the horizon's coordinate radius the track's radius check needs finds
    # closer than a chunk (the roll-on grew it by `0.05 M` per `M` at `σ_g = 5 M`).
    hole_find_interval === nothing || (binary && T(hole_find_interval) > 0) ||
        throw(ArgumentError(
            "hole_find_interval caps the interval between several holes' finds and " *
            "is a positive time; this case is $(binary ? "" : "not ")a case of " *
            "several holes, and the cap is $hole_find_interval."))
    interval_cap = targeted && spec.max_interval > 0 ? min(spec.max_interval, chunk) :
                   binary ? min(minimum(s -> _max_interval(s) > 0 ?
                                             min(_max_interval(s), chunk) : chunk,
                                        spec.specs),
                                hole_find_interval === nothing ? chunk :
                                T(hole_find_interval)) :
                   chunk
    chunk_finds(track, h, span) =
        max(find_count(track.pred.a, G, h, span),
            ceil(Int, span / interval_cap - sqrt(eps(T))))
    # Several holes find together (proposed in step B3): as often as the hole
    # that asks most often, each at the spacing its own layer lives in.
    # The remnant's horizon grows, and its finds are paced by that too (step B7).
    holes_finds(tracks, hs, span) =
        max(maximum(A -> chunk_finds(tracks[A], hs[A], span), 1:npiece()),
            merged[] ? growth_finds(rem_rate[], G, hs[1], span) : 1)
    hole_spacings(g, f, t) = [first(layer_spacing(f, g.holes[A], T(t); ball=layout))
                              for A in 1:npiece()]

    # The fitted target (step 8e). Its ranges come from the seed's analytic
    # data on the offset surface unless the spec states them, and the first
    # fit is of the *analytic* solution, `cont = 1`, from `Float64` samples
    # whatever `T` is (both decided in review, step 8e): it is the initial
    # data inside the offset surface and the first chunk's target. After
    # that every record row fits the state it records (`refit!`, below).
    # Both are built once the mesh is settled, after the initial-data cycle.
    fitmode = (fitted && interior_variant(spec) === :fitted) || hfit
    # The hand-over (added in step 8f): a `:fitted` case that runs the
    # analytic `:damped` layer on the same tracked geometry until `handover`,
    # fitting the evolved state at every row all the while, and relaxes
    # toward the fit from the first chunk that starts at or after it — a
    # newly found horizon's first fit made from evolved data.
    handover_t = T(handover)
    handover_t ≥ 0 || throw(ArgumentError(
        "handover is the time the :fitted target takes over, got $handover."))
    # **Initial data from elsewhere are `:fitted` only (step S1)**: a `:damped`
    # layer relaxes toward the case's analytic metric, which data solved by
    # another code are not, and a hand-over starts from that layer. The metric
    # replaces the case's background at `t = 0` alone — the cycle, the fills, the
    # finds and the fits — and the boundary and every later target stay the
    # case's (`PLAN.md`, "Sharp edges for steps S1–S2").
    initial_data === nothing || (fitmode && handover_t == 0 && restart_file === nothing) ||
        throw(ArgumentError(
            "initial_data replaces the case's background at t = 0 for a :fitted " *
            "interior without a hand-over, and on a fresh run: a :damped layer (or " *
            "a hand-over's) relaxes toward the case's analytic metric, which data " *
            "solved elsewhere are not, and a restart's data are the checkpoint's. " *
            "Got interior $(nameof(typeof(case.interior))), handover = $handover, " *
            "restart_file = $(repr(restart_file))."))
    handover_t > 0 && !fitmode && throw(ArgumentError(
        "handover = $handover asks a :fitted case to start on the analytic " *
        ":damped layer and hand over to its fit; this case's interior is " *
        "not :fitted."))
    target_source in (:fit, :snapshot) || throw(ArgumentError(
        "target_source is :fit (the fitted target, step 8e) or :snapshot (the " *
        "state at the chunk's start, step 8f's control), got :$target_source."))
    target_source === :snapshot && !fitmode && throw(ArgumentError(
        "target_source = :snapshot is the :fitted variant's cache filled with " *
        "the state; this case's interior is not :fitted."))
    # The target's rate (added in step 8): fed forward on the `:fitted`
    # target unless asked not to; the snapshot control's slope is zero.
    rate_on = fitmode && target_rate && target_source === :fit
    # Step 8′'s three levers on the trailing side, each off by default and a
    # run without it bit for bit: the ramp narrowed where grid points leave
    # the layer, the latest fit evaluated exactly at `t` as the target, and
    # the refill cadence in cells of the track's travel (`1/4`, step 8e's).
    trail_on = fitmode ? T(trail_ramp) : zero(T)
    zero(T) ≤ trail_on < one(T) || throw(ArgumentError(
        "trail_ramp narrows ρ's ramp on the trailing side by 1 − trail_ramp·ζ " *
        "and must lie in [0, 1), got $trail_ramp."))
    exact_on = fitmode && target_exact && target_source === :fit
    refill_frac = T(refill_cells)
    refill_frac > 0 || throw(ArgumentError(
        "refill_cells is the track's travel between refills in cells and must " *
        "be positive, got $refill_cells."))
    # Fitted holes take the fitted target as it is (step H4): step 8f's and
    # step 8′'s switches, and the `:fitted` cycle, are one hole's.
    hfit && (handover_t > 0 || target_source !== :fit || target_exact ||
             !iszero(trail_on) || adapt) && throw(ArgumentError(
        "fitted holes run the fitted target without the hand-over, the snapshot, " *
        "the exact target, the trailing ramp or the :fitted initial-data cycle " *
        "(handover = $handover, target_source = :$target_source, target_exact = " *
        "$target_exact, trail_ramp = $trail_ramp, adapt = $adapt): each is built " *
        "for one hole's fit, and none is for several (step H4)."))
    d_init = T(fit_initial_depth)
    thinnest(g) = g isa HoleInteriors ? minimum(h -> h.thickness, g.holes) : g.thickness
    fitmode && handover_t == 0 && !(zero(T) ≤ d_init ≤ thinnest(geom)) &&
        throw(ArgumentError(
            "fit_initial_depth = $d_init must lie between 0 (the offset " *
            "surface, the decision) and the ramp's thickness $(geom.thickness)."))
    # The layer the kernel runs at time `t`: the geometry, or before the
    # hand-over the same geometry's analytic `:damped` layer.
    kgeom(g, t) = handover_t > 0 && t < handover_t ? with_variant(g, :damped) : g
    refilling(t) = fitmode && !(handover_t > 0 && t < handover_t)
    tbounds = nothing
    fit_initial = nothing
    fits = nothing
    # What the fits and the cache cost, and how often the cache is refilled
    # (the numbers step 8e records).
    fitcost = (build_ns=Ref(0), nbuild=Ref(0), fill_ns=Ref(0), nfill=Ref(0),
               nrefills=Ref(0), chunk_refills=Ref(0), nfailed=Ref(0))

    # The range projection's record (step 8b), made once and handed to every
    # problem the run builds — or the checkpoint's, which a restart continues.
    reseed_hlm = nothing
    # Several holes' horizon offsets (step B3): where the data put each hole's
    # horizon about the hole's own center, measured at `t = 0` and carried by the
    # run — a find's origin less the offset is what updates the hole's track, and
    # the track is what the target, the layer and the source follow.
    hole_offsets = binary ?
                   (saved === nothing ? [zero(SVector{3,T}) for _ in 1:nhole] :
                    SVector{3,T}[from_plain(SVector{3,T}, x) for x in saved.hole_offsets]) :
                   nothing
    acc = case.bounds === nothing ? nothing :
          ck === nothing ? BoundsAccounting() :
          from_plain(BoundsAccounting, saved.bounds; path="run.bounds")
    if ck === nothing
        # The initial-data cycle, or the plain fill. The cycle fills the data
        # itself — that is what it is for: it re-evaluates it on each new mesh
        # rather than interpolating, since interpolating would bake the coarse
        # mesh's resolution into the blocks the refinement just bought.
        #
        # `dcase` is the case whose background the data are evaluated from: the
        # case itself, or with `initial_data` in its place (step S1) — for the
        # cycle, the fills and the fits, and nothing after `t = 0`.
        dcase = initial_data === nothing ? case : with_background(case, initial_data)
        passes = 0
        converged = true
        schedule = GhostSchedule(U, ops; atlas=layout)
        # A refined block the ball's regrid would keep at its level is refused here,
        # where the schedule that decides it exists (added 2026-12-14).
        layout === nothing || check_refined_kept(U, schedule)
        if adapt && fitmode && handover_t == 0
            # **A `:fitted` case's mesh is chosen on its own initial data (added
            # in step 8)** — the analytic solution outside the offset surface and
            # the fit of it inside, rebuilt with the geometry on every pass's
            # mesh — so that a chart whose analytic interior is singular, G5's,
            # has a cycle at all. See `adapt_fitted_initial_data!`.
            schedule, passes, converged, geom = adapt_fitted_initial_data!(
                U, ops, dcase, g -> geometry(g, zero(T), tr); G=G,
                buffer=bufferwidth, travel=travel, maxpasses=maxpasses,
                cont=fit_initial_cont, depth=d_init, backend=backend,
                blend=fit_initial_blend, layout=layout)
            converged || throw(ErrorException(
                "the initial-data cycle of this :fitted case had not converged " *
                "after $passes passes: the hierarchy was still changing when " *
                "maxpasses ran out. Raise maxpasses only if the passes were still " *
                "making progress; otherwise the criterion never stops asking, " *
                "which is a maxlevel_cap too high for the data or a refine_tol " *
                "below what the mesh can reach."))
        elseif adapt
            # The margin is dilated inside the indicator, so that the level
            # ceiling is applied *after* it — `buffer = 0` here and there is
            # what `refine_flags` means by "the caller passes zero". A tracked
            # geometry is rebuilt on each pass's mesh, since its offset and ramp
            # are stated in that mesh's spacings.
            #
            # **A hand-over case's mesh is chosen on the analytic `:damped` data
            # of the same geometry (added in step 8f** for every `:fitted` case;
            # **amended in step 8**, which gave a `:fitted` case without a
            # hand-over a cycle on its own data, the branch above**)**: its
            # initial data *is* that analytic layer's. That needs the analytic
            # solution regular on the core surface, which `check_interior_radii`
            # asserts for the `:damped` geometry — it refuses harmonic Kerr's
            # spinning charts by name.
            acycle(g) = fitmode ? with_variant(g, :damped) : g
            fitmode && check_interior_radii(forest, acycle(geom), case.background,
                                            G; t=zero(T), center=case.center,
                                            ball=layout)
            # Not `criterion`: that name is the recipe's regridding criterion,
            # which the checkpoint saves, and a local function of the same name
            # in this body would be that variable (step H2, 2026-11-12).
            cycle_flags(fs) = indicator_flags(fs, case, zero(T); G=G,
                                              buffer=bufferwidth, travel=travel,
                                              interior=tracked ?
                                                       acycle(geometry(fs.forest,
                                                                       zero(T), tr)) :
                                                       case.interior,
                                              layout=layout,
                                              schedule=layout === nothing ? nothing :
                                                       GhostSchedule(fs, ops;
                                                                     atlas=layout)).flags
            # On the ball (added 2026-12-01) the data, the hook and the
            # schedules go through the atlas.
            schedule, passes, converged = adapt_to_initial_data!(
                U, ops; initial=layout === nothing ?
                                state_callback(dcase, zero(T); interior=acycle(geom)) :
                                ball_state_callback(dcase, layout, zero(T);
                                                    interior=acycle(geom)),
                flags=cycle_flags, buffer=0, maxpasses=maxpasses,
                boundary=outer_hook(dcase, zero(T)), atlas=layout)
            converged || throw(ErrorException(
                "the initial-data cycle had not converged after $passes passes: " *
                "the hierarchy was still changing when maxpasses ran out. The " *
                "cycle re-evaluates the initial data on each new mesh rather " *
                "than interpolating it, so it terminates when the criterion " *
                "stops asking for anything new — and a criterion that never " *
                "stops is either a maxlevel_cap too high for the data or a " *
                "refine_tol below what the mesh can reach. Raise maxpasses only " *
                "if the passes were still making progress."))
            # The cycle filled with the geometry of the mesh it started from;
            # a tracked geometry is rebuilt on the mesh it settled at, and the
            # data re-evaluated with its core rule — re-evaluated, not
            # interpolated, for the cycle's own reason.
            if tracked
                geom = geometry(forest, zero(T), tr)
                (fitmode && handover_t == 0) ||
                    fill_exact!(U, dcase, zero(T); interior=kgeom(geom, zero(T)),
                                layout=layout)
            end
        elseif !fitmode || handover_t > 0
            fill_exact!(U, dcase, zero(T); interior=kgeom(geom, zero(T)), layout=layout)
        elseif hfit
            # Fitted holes (step H4): the analytic `:damped` layer's data on the
            # same geometry first, so that the holes' horizons can be found on it
            # (`reseed_holes!`, below); the fitted data are made on the geometry
            # the finds give, after it.
            fill_exact!(U, dcase, zero(T); interior=with_variant(geom, :damped),
                        layout=layout)
        end
        # **Several holes' horizons are found once on the initial data, and
        # their offsets from the holes kept (proposed in step B3).** The
        # superposed data's horizons are not centred on the holes' Kerr-Schild
        # centers — the companion's field displaces them, by `0.022 M` toward it
        # at `d = 8` (`0.35` cells at `h = 1/16`) — and a first find that far from
        # its seed is read as motion: blended into the seed's prediction over the
        # next interval it is a velocity `σ′ δ/Δt`, `2` at `Δt = M/50`, and a
        # track moved onto the found origin puts the target off the data's hole
        # (a layer residual of `12.7` at `t = 0`). So the track stays on the
        # hole, takes the found surface's radii and shape, and every later find's
        # origin is corrected by the offset measured here before it updates the
        # track (`reseed_holes!`). The composite's spheres and targets follow the
        # track's line alone, so they are the seed's, and the data with them.
        if binary
            reseed = reseed_holes!(U, schedule, case, tr,
                                   hfit ? with_variant(geom, :damped) : geom; q=q,
                                   find=find, comm=comm, simd_width=simd_width,
                                   layout=layout, images=images,
                                   geometry=tr′ -> geometry(U.forest, zero(T), tr′))
            tr, geom, reseed_hlm = reseed.tracks, reseed.geom, reseed.hlm
            hole_offsets .= reseed.offsets
        end
        # The fitted variant's initial data (decided in review, step 8e): the
        # cache is filled from the analytic solution's fit first, and the state
        # is the analytic solution outside the offset surface and the cache
        # inside it — no analytic evaluation below the surface, so a chart whose
        # interior is singular gets regular data (`fill_fitted_initial!`, which
        # the `:fitted` cycle flags on; factored out in step 8). Before a
        # hand-over the data is the analytic layer's, and only the fit is made.
        target0 = nothing
        if hfit
            # Each hole's fit of the analytic data in its own geometry, the cache
            # filled hole by hole, and the data the analytic solution outside
            # every offset surface and the acting hole's fit inside (step H4).
            ff = fill_holes_fitted_initial!(U, dcase, geom; cont=fit_initial_cont,
                                            depth=d_init, backend=backend,
                                            rate=rate_on, blend=fit_initial_blend,
                                            layout=layout)
            tbounds, fit_initial, target0 = ff.bounds, ff.fit, ff.target
            fits = ntuple(A -> (fit_initial[A], nothing), nhole)
        elseif fitmode && handover_t == 0
            ff = fill_fitted_initial!(U, dcase, geom; cont=fit_initial_cont,
                                      depth=d_init, backend=backend, rate=rate_on,
                                      blend=fit_initial_blend, layout=layout)
            tbounds, fit_initial, target0 = ff.bounds, ff.fit, ff.target
            fits = (fit_initial, nothing)
        elseif fitmode
            tbounds = spec.target_bounds !== nothing ?
                      _bounds_in(T, spec.target_bounds) :
                      derive_target_bounds(T, dcase.background, geom; t=0,
                                           L=spec.lmax_fit)
            fit_initial = shared_fit(U; backend=backend) do
                build_fit(analytic_sampler(dcase.background, 0.0;
                                           δ=tofloat64(geom.h) / 8),
                          geom, spec; cont=fit_initial_cont,
                          bounds=tbounds, backend=backend)
            end
            fits = (fit_initial, nothing)
            target0 = target_cache(U)
        end
        perturb === nothing || perturb(U)
        u = statevector(U)
        gather!(u, U)
        # The initial data must be finite *everywhere*, core and layer included:
        # the core rule makes it so, and a non-finite value here is a case whose
        # analytic solution is singular somewhere the mesh reaches — a
        # configuration error, not something for the range projection to repair
        # (kept unmasked in step 8b, where the per-chunk check became the
        # evolved region's). Counted over every rank's blocks, so that every
        # rank refuses together (amended 2026-10-19).
        nbad = rank_reduce(+, comm, count(!isfinite, u))
        nbad == 0 || throw(ArgumentError(
            "the initial data is not finite: $nbad of " *
            "$(rank_reduce(+, comm, length(u))) values are NaN or Inf. The core rule fills every point " *
            "inside r_0 from the sphere r_0, so this is a case whose analytic " *
            "solution is singular somewhere the mesh reaches — check r_0 against " *
            "the chart's singular set and against where |h| is still moderate."))

        # The problem is built once here — the gauge source is sampled in it,
        # which is the expensive setup phase — and only its interior is
        # replaced per chunk. Its constructor is also where `CODE.md`'s two
        # interior radius requirements are asserted, so the mesh the cycle just
        # chose is checked before anything is integrated on it. The range
        # projection's record is made once, before this branch, and every
        # problem the run builds shares it (step 8b).
        p0 = GHProblem(U, schedule, case; q=q, t=zero(T),
                       interior=kgeom(geom, zero(T)), accounting=acc,
                       target=target0, fits=fits, target_rate=rate_on,
                       trail=trail_on, target_exact=exact_on,
                       simd_width=simd_width, layout=layout)
        # The geometry the gauge source was sampled with (step 8d): the sample
        # applies the core rule, so a tracked core that moves far from it asks
        # for a fresh sample — see the chunk loop.
        geom_sampled = geom
        sample_t, sample_track = zero(T), tr
        nresamples = 0
    else
        # **A restart (added 2026-10-01)**: the checkpoint was written after
        # chunk `saved.chunk`'s analysis row and **before its regrid**, so what
        # comes back is the state at the end of that chunk, on that chunk's mesh,
        # with everything the row updated — the track, the fits, the finder's
        # seed, the projection's accounting, the record itself. The problem is
        # rebuilt as the row saw it, its gauge source sampled with the core it
        # was sampled with in the uninterrupted run (`sample_t`, `sample_track`),
        # and its interior the chunk's own — which is what the indicator below
        # flags with, and what the next chunk carries forward when the regrid
        # does not move the mesh. Nothing here is an initial-data cycle: the
        # observer is not called at `t = 0`, the run not being there.
        passes, converged = saved.passes, saved.converged
        schedule = GhostSchedule(U, ops; atlas=layout)
        if hfit
            # One of each per hole (step H4).
            tbounds = Tuple(from_plain(Union{Nothing,StateBounds{T}}, x;
                                       path="run.target_bounds")
                            for x in saved.target_bounds)
            fit_initial = Tuple(fit_from_plain(T, x; backend=backend,
                                               path="run.fit_initial")
                                for x in saved.fit_initial)
            fits = Tuple((fit_from_plain(T, f[1]; backend=backend, path="run.fits[A][1]"),
                          fit_from_plain(T, f[2]; backend=backend, path="run.fits[A][2]"))
                         for f in saved.fits)
        else
            tbounds = from_plain(Union{Nothing,StateBounds{T}}, saved.target_bounds;
                                 path="run.target_bounds")
            fit_initial = fit_from_plain(T, saved.fit_initial; backend=backend,
                                         path="run.fit_initial")
            fits = saved.fits === nothing ? nothing :
                   (fit_from_plain(T, saved.fits[1]; backend=backend, path="run.fits[1]"),
                    fit_from_plain(T, saved.fits[2]; backend=backend, path="run.fits[2]"))
        end
        u = ck.u
        sample_t = from_plain(T, saved.sample_t)
        sample_track = tracked ? from_plain(TrackT, saved.sample_track;
                                            path="run.sample_track") : nothing
        geom_sampled = tracked ? geometry(forest, sample_t, sample_track) : geom
        nresamples = saved.nresamples
        t_chunk = from_plain(T, saved.t_chunk)
        ρ_chunk = from_plain(T, saved.rho_chunk)
        # A tracked analytic target's record ran on the sphere at the chunk's
        # end, built from the track before the row's find, which is what the
        # checkpoint's `track_chunk` holds for it (step B2); the fitted
        # geometry is the chunk's own, from the chunk's start.
        track_chunk = tracked ? from_plain(TrackT, saved.track_chunk;
                                           path="run.track_chunk") : nothing
        int_chunk = case.interior === nothing ? nothing :
                    with_ρ_max(tracked ?
                               kgeom(geometry(forest, targeted || binary ? t_saved :
                                                      t_chunk, track_chunk),
                                     t_chunk) : case.interior, ρ_chunk)
        # A checkpoint of the row that handed over holds the pair's mesh, which
        # the remnant's geometry is not checked against until the regrid below
        # has refined it (step B7; `handover_attempt`), as in the run.
        p0 = GHProblem(U, schedule, case; q=q, t=sample_t,
                       interior=tracked ? kgeom(geom_sampled, sample_t) : geom,
                       accounting=acc, target=fitmode ? target_cache(U) : nothing,
                       fits=fits, t_target=t_saved, target_rate=rate_on,
                       trail=trail_on, target_exact=exact_on, simd_width=simd_width,
                       layout=layout, margin_check=!(merged[] && isfinite(rem_h[]) &&
                                      t_merged[] == t_saved))
        # Several holes (step B3): the row's case as well — its source and its
        # profiles on the tracks the row's composite was built from.
        p0 = binary ? with_case(p0, case_at(t_saved, track_chunk);
                                       interior=int_chunk) :
             with_interior(p0, int_chunk)
        # A checkpoint written since 2026-12-01 holds a unified state, and this
        # changes no bit of it; an older one is unified here (`CODE.md`, "Every
        # state is unified").
        unify_state!(u, p0)
    end
    # **The record is `Float64` whatever the run computes in.** That is
    # what `precision.jl`'s `tofloat64` exists for: the analysis time
    # series, the numbers a test compares against `CODE.md`, and the I/O of
    # step 9 are `Float64` at every element type, so a `Float32` run's
    # table is comparable with a `Float64` one without a conversion at
    # every call site. It is host-side and at chunk frequency, which is the
    # only place that function is allowed.
    R = tofloat64

    # Each assigned once, for the closures below that capture them; a
    # restart's from the checkpoint.
    records = saved === nothing ? NamedTuple[] : NamedTuple[r for r in saved.records]
    nsteps = saved === nothing ? 0 : saved.nsteps
    nregrids = saved === nothing ? 0 : saved.nregrids
    λ_initial = saved === nothing ? zero(T) : from_plain(T, saved.lambda_initial)
    if saved !== nothing
        for k in keys(fitcost)
            fitcost[k][] = saved.fit_cost[k]
        end
    end
    # The previous find's shape, which the next one is seeded with
    # (`CODE.md`: "Each find is seeded with the previous result, recentred
    # on `c(t)`"). It is the *shape* that is carried and not the origin:
    # `find_gh_horizon` recentres on the analytic center at every call.
    #
    # A tracked run's *first* find is seeded with the seed track's own shape
    # — the analytic horizon, zero-padded onto the finder's grid — rather
    # than with a sphere (proposed in step 8e): on harmonic Kerr at
    # `a = 9/10` the sphere of the mean radius, `0.72`, lies inside the
    # offset surface's equator at `0.92`, so its first iterates read the
    # layer and the footprint guard refuses them, and a track whose first
    # three finds fail is lost. On a spherical horizon the two seeds are the
    # same surface.
    hlm_seed = saved !== nothing ? (binary ? Any[x for x in saved.hlm_seed] :
                                    saved.hlm_seed) :
               binary ? Any[reseed_hlm[A] for A in 1:nhole] :
               tracked && case.horizon !== nothing ?
               complex_from_real(tr.shape, case.horizon.N - 1) : nothing
    # The lapse-collapse trigger (step 8d): set by a row whose evolved region
    # has `min α` below the spec's `α_trigger`, it forces a find at the next
    # chunk boundary whatever the cadence, and that row says so.
    trigger_pending = saved === nothing ? false : saved.trigger_pending

    # The track's rows for one record entry, and the next chunk's geometry:
    # after this row's find, `update_track`, then `fitted_interior` from the
    # updated track on this mesh — asserted against it like the sphere, and
    # priced in e-folds (step 8d). A lost track is *returned*, so that the row
    # of its last miss is recorded before the run ends with it.
    no_track = (track_source=nothing, track_center=nothing,
                track_velocity=nothing, track_r_min=nothing,
                track_r_max=nothing, track_offset=nothing,
                track_misses=nothing, track_prediction=nothing,
                track_trigger=nothing, margin_efolds=nothing, layer_h=nothing,
                layer_offset=nothing, layer_thickness=nothing,
                layer_r_in=nothing, layer_r_out=nothing)
    # The quadratic track's rows (step B2), `nothing` on every other run: the
    # finds this chunk made (the record's and the ones at its pieces'
    # boundaries), the largest prediction error among them in cells of the
    # finest spacing, the acceleration the track now predicts with, and the
    # find interval it asks for.
    no_cadence = (track_finds=nothing, track_prediction_max=nothing,
                  track_acceleration=nothing, track_interval=nothing)
    # What the finds between two rows saw (step B2): reset by every row.
    piece_finds = Ref(0)
    piece_prediction = Ref(0.0)
    # The same per hole, for several holes (step B3).
    hole_finds = zeros(Int, npiece())
    hole_prediction = zeros(Float64, npiece())
    no_fit = (fit_valid=nothing, fit_residual=nothing, fit_min_detγ=nothing,
              fit_min_α=nothing, fit_min_λ=nothing, fit_hits=nothing,
              fit_refills=nothing)

    # The fit of the state at a record row (step 8e): on the geometry the
    # next chunk runs on (`track!` has just rebuilt it), from the state
    # sampler on freshly filled ghosts — the find filled them, but so may
    # every monitor since, and a fill is a fifth of a right-hand side —
    # `cont = spec.fit_cont` (`1` unless the spec asks for curvatures, added
    # 2026-10-03), into the target ranges. A fit whose sweep is not a metric
    # does not become the target: the previous fits are kept, the row says
    # `fit_valid = false`, and the run goes on (proposed in step 8e — the
    # find's coasting, applied to the fit).
    #
    # **It is two halves over MPI (amended 2026-10-19)**: `refit!` builds the
    # fit, on rank 0 inside the row's analysis (`on_root`), and returns it with
    # its cost; `adopt_fit!` makes it the run's, on every rank, from rank 0's
    # bits. Neither assigns what the other reads.
    function refit!(p, u, t, g; sp=spec, bounds=tbounds, fill=true)
        fill && fill_state!(p, u, t)
        t0 = time_ns()
        # On the ball the sampler interpolates through the atlas, and its
        # curvature's step is the cube's physical spacing (the tracked hole in
        # the cube, added 2026-12-02).
        f = build_fit(state_sampler(p.U, q; t=T(t), order=sp.fit_cont, atlas=layout,
                                    h_min=physical_min_spacing(T, p.U.forest, layout)),
                      g, sp;
                      cont=sp.fit_cont, bounds=bounds, backend=backend, check=false)
        ns = time_ns() - t0
        return (fit=isdistributed_over(comm) ? host_fit(f) : f, ns=ns)
    end

    # Fitted holes (step H4): one fill, then each hole's fit of the state in its
    # own geometry, at its own spec and ranges.
    function refit_holes!(p, u, t, g)
        fill_state!(p, u, t)
        return [refit!(p, u, t, g.holes[A]; sp=piece_spec(A),
                       bounds=tbounds[A], fill=false) for A in 1:npiece()]
    end

    # The handover's attempt at a row (step B7), on rank 0 inside the row's
    # analysis after the common find `cm`, with the common state `st′` after it
    # and the holes' tracks `trs` after this row's finds: the remnant's track,
    # its geometry, its ranges and its fit of the state — or a note saying why
    # not yet. It assigns nothing.
    #
    # The geometry is the one the mesh will have after this row's regrid: its
    # spacing the holes' scaled by the masses (the remnant keeps their `h/M`),
    # halved down to the holes' own while the layer does not fit inside the
    # common horizon, and checked at that spacing — the level floor this
    # geometry asks for refines the pair's coarser blocks about the common
    # horizon at the regrid, one level, which is why a mesh more than one level
    # coarser there is not yet. The pair's mesh alone held the remnant three
    # rows past formation on H4's pair (`CODE.md`, "The common horizon and the
    # handover").
    #
    # And the surface must be round enough (`handover_aspect`): on H4's pair a
    # remnant handed its `1.88 : 1` surface at formation failed within a `M`, its
    # layer's lapse collapsing toward the fit's, and every one handed a
    # `1.74 : 1` or rounder surface held.
    function handover_attempt(p, u, t, cm, st′, trs)
        why(msg) = (ok=false, note=msg)
        st′.t_formed === nothing && return why("the common horizon has not formed")
        t ≥ common_horizon.handover_from ||
            return why("held back until t = $(common_horizon.handover_from)")
        cm.success === true || return why("this row's common find failed")
        aspect = cm.r_max / cm.r_min
        aspect ≤ common_horizon.handover_aspect || return why(
            "the common surface is not round enough: its radii are $(cm.r_min)–" *
            "$(cm.r_max) about its origin, $(aspect) : 1, above " *
            "$(common_horizon.handover_aspect) : 1")
        (cm.core_gap !== nothing && all(>(0), cm.core_gap)) ||
            return why("the common core does not hold both holes' cores (core gap " *
                       "$(cm.core_gap))")
        mesh = U.forest
        trr = remnant_track(t, cm, trs, map(h -> h.mass, case.holes);
                            lmax=remspec.lmax_shape)
        # No regrid follows the initial row, so a handover there keeps the mesh's
        # own spacing.
        capped = capping && t > 0
        hsp = p.interior.holes
        h_least = minimum(hl -> hl.h, hsp)
        h_rem = capped ? minimum(A -> hsp[A].h * M_rem / case.holes[A].mass, 1:nhole) :
            T(Inf)
        g = nothing
        while true
            g = try
                remnant_interior(mesh, t, [trr]; h_cap=h_rem)
            catch e
                e isa ArgumentError || rethrow()
                capped && h_rem / 2 ≥ h_least * (1 - 8 * eps(T)) || return why(
                    "the remnant's geometry: " * first(split(sprint(showerror, e), '\n')))
                nothing
            end
            g === nothing || break
            h_rem /= 2
        end
        g_rem = g.holes[1]
        if capped
            h_have, _ = geometry_spacing(mesh, g_rem, T(t))
            h_have ≤ 2 * g_rem.h * (1 + 8 * eps(T)) || return why(
                "the mesh about the common horizon has h = $h_have, more than one " *
                "level coarser than the remnant's h = $(g_rem.h), and one regrid " *
                "refines by one level")
        end
        try
            check_interior_radii(mesh, g_rem, g.own[1], G; t=T(t),
                                 h_cap=capped ? g_rem.h : nothing)
            check_bounds_gate(mesh, g_rem, case.bounds, q; t=T(t),
                              h_cap=capped ? g_rem.h : nothing)
        catch e
            e isa ArgumentError || rethrow()
            return why("the remnant's geometry: " * first(split(sprint(showerror, e), '\n')))
        end
        tb = remnant_bounds(tbounds, g.holes[1])
        r = refit!(p, u, t, g.holes[1]; sp=remspec, bounds=tb)
        r.fit.valid ||
            return why("the remnant's fit is not a metric (min det γ " *
                       "$(r.fit.sweep.min_detγ), min α $(r.fit.sweep.min_α))")
        st = cstate[]
        rate = st.r_min === nothing || !(t > st.t_last) ? zero(T) :
               T(abs(cm.r_min - st.r_min) / (t - st.t_last))
        return (ok=true, note="handed over", track=trr, geom=g, fit=r, bounds=tb,
                retired=trs, rate=rate, h=capped ? g_rem.h : T(Inf))
    end

    # The handover adopted on every rank (step B7): the run is the remnant's from
    # here on. `tr` and `geom` are the row's to set.
    function adopt_handover!(ho, t)
        f = isdistributed_over(comm) ? backend_fit(ho.fit.fit, backend) : ho.fit.fit
        fitcost.build_ns[] += ho.fit.ns
        fitcost.nbuild[] += 1
        merged[] = true
        t_merged[] = T(t)
        retired[] = ho.retired
        rem_rate[] = ho.rate
        rem_h[] = ho.h
        fits = ((f, nothing),)
        tbounds = (ho.bounds,)
        hlm_seed = Any[complex_from_real(ho.track.shape, case.horizon.N - 1)]
        resize!(hole_offsets, 1)
        hole_offsets[1] = zero(SVector{3,T})
        resize!(hole_finds, 1)
        hole_finds[1] = 0
        resize!(hole_prediction, 1)
        hole_prediction[1] = 0.0
        return nothing
    end

    # The remnant's growth rate from a find that moved its track (step B7).
    function remnant_rate!(old, new)
        new.source === :found && new.t_find > old.t_find &&
            (rem_rate[] = abs(new.r_min - old.r_min) / (new.t_find - old.t_find))
        return nothing
    end

    function adopt_fit!(r)
        f = isdistributed_over(comm) ? backend_fit(r.fit, backend) : r.fit
        fitcost.build_ns[] += r.ns
        fitcost.nbuild[] += 1
        if f.valid
            fits = (f, fits[1])
        else
            fitcost.nfailed[] += 1
        end
        rows = (fit_valid=f.valid, fit_residual=f.residual.overall,
                fit_min_detγ=f.sweep.min_detγ, fit_min_α=f.sweep.min_α,
                fit_min_λ=f.sweep.min_λ, fit_hits=f.sweep.hits,
                fit_refills=fitcost.chunk_refills[])
        fitcost.chunk_refills[] = 0
        return rows
    end

    # And for each fitted hole (step H4): hole `A`'s fits replaced, the others
    # kept, the rows its own; the refills are the chunk's, every hole's.
    function adopt_hole_fits!(rs)
        rows = map(1:npiece()) do A
            r = rs[A]
            f = isdistributed_over(comm) ? backend_fit(r.fit, backend) : r.fit
            fitcost.build_ns[] += r.ns
            fitcost.nbuild[] += 1
            if f.valid
                fits = ntuple(B -> B == A ? (f, fits[B][1]) : fits[B], npiece())
            else
                fitcost.nfailed[] += 1
            end
            (fit_valid=f.valid, fit_residual=f.residual.overall,
             fit_min_detγ=f.sweep.min_detγ, fit_min_α=f.sweep.min_α,
             fit_min_λ=f.sweep.min_λ, fit_hits=f.sweep.hits,
             fit_refills=fitcost.chunk_refills[])
        end
        fitcost.chunk_refills[] = 0
        return rows
    end

    # The cache, refilled from the current fits at `t` (step 8e), timed — or,
    # for step 8f's snapshot control, from the state `u` itself.
    function refill(p, t, u)
        t0 = time_ns()
        p′ = if target_source === :snapshot
            fill_snapshot!(p.target, statearray(u, p.U), p.origins, p.spacings,
                           p.interior, T(t))
            with_interior(p, p.interior; fits=fits, t_target=T(t))
        else
            refill_target(p, t; fits=fits)
        end
        fitcost.fill_ns[] += time_ns() - t0
        fitcost.nfill[] += 1
        return p′
    end

    # The fits' costs as one rank's numbers for every rank (added
    # 2026-10-19): the build is rank 0's alone, and each rank times its own
    # cache fills, so the largest is taken — what the checkpoint holds must be
    # the same on every rank, and what `evolve!` returns is.
    agreed_fit_cost() = rank_reduce((a, b) -> map(max, a, b), comm,
                                    map(r -> r[], fitcost))

    # The closures below read the mesh as `U.forest` — the same object, which
    # `regrid!` changes in place — and not as `forest`, which a restart rebinds
    # to the checkpoint's: a closure that captures a name assigned twice boxes
    # it ("Things that will bite").
    #
    # It returns the updated track and geometry rather than assigning them
    # (amended 2026-10-19): over MPI it runs on rank 0 inside the row's
    # analysis, and every rank adopts what it returns.
    function track!(t, hz, c_pred, forced; span=chunk)
        mesh = U.forest
        h_fine = physical_min_spacing(T, mesh, layout)
        prediction = hz.success === true ?
                     R(sqrt(sum(abs2, SVector{3,T}(Tuple(hz.origin)) - c_pred)) /
                       h_fine) : nothing
        lost = nothing
        tr′, geom′ = tr, geom
        h_geom = geom_h(geom, mesh, t)
        try
            tr′ = update_track(tr, hz, t; max_misses=spec.max_misses, G=G,
                               h=h_geom)
            # A quadratic track's new prediction takes over over the interval
            # to the next find (step B2): the cadence its own acceleration asks
            # for over `span`, the chunk the next finds divide.
            if tr′.quadratic && hz.success === true
                tr′ = _with_prediction(tr′; blend=span / chunk_finds(tr′, h_geom, span))
            end
        catch e
            e isa TrackLostError || rethrow()
            lost = e
            tr′ = e.track
        end
        if lost === nothing
            geom′ = geometry(mesh, t, tr′)
            check_interior_radii(mesh, kgeom(geom′, T(t)), case.background, G;
                                 t=T(t), center=case.center, ball=layout)
            check_bounds_gate(mesh, geom′, case.bounds, q; t=T(t), ball=layout)
        end
        ct = track_position(tr′, T(t))
        ca = center_at(case.center, T(t))
        leaf_h(x) = something(physical_leaf_spacing(T, mesh, layout, x), h_fine)
        efolds = targeted ? nothing :
                 margin_efolds(case.background, geom′, q; t=T(t),
                               ε_KO=case.ε_KO, spacing=leaf_h).min
        layer = targeted ?
                (layer_h=R(geom_h(geom′, mesh, t)), layer_offset=nothing,
                 layer_thickness=R(geom′.r_1 - geom′.r_0), layer_r_in=R(geom′.r_0),
                 layer_r_out=R(geom′.r_1)) :
                (layer_h=R(geom′.h), layer_offset=R(geom′.offset),
                 layer_thickness=R(geom′.thickness), layer_r_in=R(geom′.r_in),
                 layer_r_out=R(geom′.r_out))
        rows = (track_source=tr′.source, track_center=ntuple(d -> R(ct[d]), 3),
                track_velocity=ntuple(d -> R(tr′.v_est[d]), 3),
                track_r_min=R(tr′.r_min), track_r_max=R(tr′.r_max),
                track_offset=R(sqrt(sum(abs2, ct - ca)) / h_fine),
                track_misses=tr′.misses, track_prediction=prediction,
                track_trigger=forced, margin_efolds=efolds, layer...)
        return (rows=rows, lost=lost, tr=tr′, geom=geom′)
    end

    # The tracks of several holes after their finds at `t` (step B3): each hole's
    # track updated from its own find, at the spacing its own layer lives in —
    # the jump checks, the coasting and the loss are step B2's, hole by hole — the
    # new predictions blended in over the interval to the holes' next common
    # find, the composite rebuilt from the new tracks and checked hole by hole,
    # and each hole's rows. A new vector, never the old one changed: the chunk's
    # tracks are what a checkpoint after the row restores the row's composite
    # from. On rank 0 inside the row's analysis, as `track!`.
    function holes_track!(t, hzs, c_preds; span=chunk)
        mesh = U.forest
        h_fine = physical_min_spacing(T, mesh, layout)
        hs = hole_spacings(geom, mesh, t)
        tr′ = copy(tr)
        lost = nothing
        preds = Any[nothing for _ in 1:npiece()]
        for A in 1:npiece()
            # An image hole's track is its hole's carried by the group, below.
            images === nothing || images[A] === nothing || continue
            hz = hzs[A]
            hz.success === true &&
                (preds[A] = R(sqrt(sum(abs2, SVector{3,T}(Tuple(hz.origin)) - c_preds[A])) /
                              h_fine))
            # The find's origin less the hole's horizon offset is the hole's
            # center, which the track follows.
            hc = hz.success === true ?
                 merge(hz, (origin=Tuple(SVector{3,T}(Tuple(hz.origin)) - hole_offsets[A]),)) :
                 hz
            try
                tr′[A] = update_track(tr[A], hc, t; max_misses=piece_spec(A).max_misses,
                                      G=G, h=hs[A])
            catch e
                e isa TrackLostError || rethrow()
                lost === nothing &&
                    (lost = TrackLostError("hole $A: " * e.msg, e.track, e.records))
                tr′[A] = e.track
            end
        end
        nf = holes_finds(tr′, hs, span)
        for A in 1:npiece()
            (tr′[A].quadratic && hzs[A].success === true) &&
                (tr′[A] = _with_prediction(tr′[A]; blend=span / nf))
        end
        if images !== nothing
            tr′ = symmetrize_tracks(tr′, images)
            for B in 1:npiece()
                images[B] === nothing || (preds[B] = preds[images[B][1]])
            end
        end
        geom′ = geom
        if lost === nothing
            geom′ = geometry(mesh, t, tr′)
            check_interior_radii(mesh, geom′, case.background, G; t=T(t), ball=layout)
            check_bounds_gate(mesh, geom′, case.bounds, q; t=T(t), ball=layout)
        end
        rows = ntuple(npiece()) do A
            ct = track_position(tr′[A], T(t))
            (track_source=tr′[A].source, track_center=ntuple(d -> R(ct[d]), 3),
             track_velocity=ntuple(d -> R(tr′[A].v_est[d]), 3),
             track_r_min=R(tr′[A].r_min), track_r_max=R(tr′[A].r_max),
             track_misses=tr′[A].misses, track_prediction=preds[A],
             horizon_offset=ntuple(d -> R(hole_offsets[A][d]), 3), layer_h=R(hs[A]),
             (geom′.holes[A] isa FittedInterior ?
              (layer_offset=R(geom′.holes[A].offset),
               layer_thickness=R(geom′.holes[A].thickness),
               layer_r_in=R(geom′.holes[A].r_in), layer_r_out=R(geom′.holes[A].r_out)) :
              (;))...)
        end
        return (rows=rows, lost=lost, tr=tr′, geom=geom′)
    end

    function record!(p, t, u, dt, steps, λ, λ_end, cflnum)
        mesh = U.forest
        # **Every state is unified** (`CODE.md`, "Every state is unified"):
        # checked exactly at every row, before anything reads `u`, so that a
        # writer that forgot to unify stops the run instead of feeding the record
        # a stale copy.
        check_unified && !state_unified(p, u) && error(
            "internal error: the state at t = $t is not unified — a copy of a " *
            "shared point differs by up to $(state_deviation(p, u)) from the " *
            "value the fill would give it. Every " *
            "writer of a state unifies after it wrote (rhs! its du, the limiters, " *
            "the initial data, the regrid's transfer, a restart); one did not " *
            "(CODE.md, \"Every state is unified\").")
        shell = horizon_shell(case, p.interior)
        # The three monitors write disjoint `diag` slots, so one fold after
        # them is every norm of the row (amended 2026-10-23: 24 reductions,
        # 41 on an ADM chunk, until then).
        gh_constraint!(p, u, t)
        ran_adm = adm_every > 0 && iszero(mod(length(records), adm_every))
        ran_adm && adm_constraint!(p, u, t)
        gh_error!(p, u, t; shell=shell)
        c = e = record_norms(p)
        adm = ran_adm ?
              (ham_l2=c.ham_l2, ham_linf=c.ham_linf, mom_l2=maximum(c.mom_l2),
               mom_linf=maximum(c.mom_linf)) :
              (ham_l2=nothing, ham_linf=nothing, mom_l2=nothing, mom_linf=nothing)
        # The horizon, every `k`-th chunk of the record — `CODE.md`'s
        # cadence, counted on the same `length(records)` the ADM monitor
        # is. It runs *before* the indicator and after the norms because
        # it scatters and fills ghosts of its own; nothing it does
        # survives into the flags.
        # A tracked run looks from where its track predicts the hole to be,
        # and measures the radii from there — so `center_offset` is the
        # track's prediction error — and a pending lapse-collapse trigger
        # forces the find whatever the cadence (step 8d).
        forced = fitted && trigger_pending
        trigger_pending = false
        c_pred = tracked && !binary ? track_position(tr, T(t)) : nothing
        # Several holes (step B3): each finds at every row, from where its own
        # track predicts it, and the tracks are updated together.
        # Each hole's horizon is looked for where its track puts the hole plus the
        # hole's horizon offset.
        c_preds = binary ?
                  [track_position(tr[A], T(t)) + hole_offsets[A] for A in 1:npiece()] :
                  nothing
        # The tracked analytic target finds at every row whatever the cadence
        # (proposed in step B2): the row's find is the last of the chunk's,
        # which the cadence between rows divides the chunk for.
        # **The find, the track and the fit run on rank 0 (decided
        # 2026-10-19)**, the other ranks serving its ghost fills and
        # interpolations, and every rank adopts what it returns — so the
        # track, the geometry and the fits are rank 0's bits everywhere
        # (`on_root`, `src/distributed.jl`). Serially this is the three calls.
        an = on_root(comm; serve=(p, u)) do
            if binary
                # An image hole is not found: its row is its hole's carried by the
                # group (step B4).
                founds = Any[images === nothing || images[A] === nothing ?
                             horizon_row(p, u, t, hlm_seed[A], length(records);
                                         force=true, origin=c_preds[A],
                                         center=c_preds[A], find=find) : nothing
                             for A in 1:npiece()]
                images === nothing || for B in 1:npiece()
                    images[B] === nothing ||
                        (founds[B] = image_row(founds[images[B][1]], images[B][2]))
                end
                founds = [f for f in founds]
                tk = holes_track!(t, founds, c_preds)
                fs = hfit && tk.lost === nothing ? refit_holes!(p, u, t, tk.geom) : nothing
                # The common horizon after the holes' own (step B7), on the tracks
                # and the geometry this row built.
                cm = common_horizon === nothing || merged[] ? nothing :
                     sqrt(sum(abs2, track_position(tk.tr[2], T(t)) -
                                    track_position(tk.tr[1], T(t)))) >
                     common_horizon.d_c ? NO_COMMON :
                     common_find(p, u, t, founds, map(h -> h.mass, case.holes),
                                 tk.geom, cstate[].hlm, common_horizon)
                # And the handover, where the common horizon allows it (step B7).
                ho = !handing || cm === nothing ? nothing :
                     handover_attempt(p, u, t, cm,
                                      common_state_after(cstate[], cm, t, common_horizon),
                                      tk.tr)
                (hz=founds, tk=tk, fs=fs, cm=cm, ho=ho)
            else
                found = horizon_row(p, u, t, hlm_seed, length(records);
                                    force=forced || targeted, origin=c_pred,
                                    center=c_pred, find=find)
                tk = tracked ? track!(t, found, c_pred, forced) : nothing
                fs = fitmode && tk.lost === nothing ? refit!(p, u, t, tk.geom) : nothing
                (hz=found, tk=tk, fs=fs)
            end
        end
        # Several holes (step B3): the holes' rows, and a row of their own at the
        # top level — `horizon_success` every hole's, the rest `nothing`.
        hole_rows = nothing
        if binary
            founds = an.hz
            for A in 1:npiece()
                founds[A].hlm === nothing || (hlm_seed[A] = founds[A].hlm)
            end
            # Each fitted hole's fit adopted, and its rows (step H4).
            hole_fit_rows = hfit && an.fs !== nothing ? adopt_hole_fits!(an.fs) : nothing
            hole_rows = ntuple(npiece()) do A
                f = founds[A]
                nf = hole_finds[A] + (f.success === nothing ? 0 : 1)
                pr = an.tk.rows[A].track_prediction
                pm = pr === nothing ? hole_prediction[A] : max(hole_prediction[A], pr)
                trA = an.tk.tr[A]
                (success=f.success, origin=f.origin, center_offset=f.center_offset,
                 r_min=f.r_min, r_mean=f.r_mean, r_max=f.r_max, area=f.area,
                 M_irr=f.M_irr, J=f.J, spin_axis=f.spin_axis, M_ch=f.M_ch,
                 hlm=f.hlm, note=f.note, an.tk.rows[A]..., track_finds=nf,
                 track_prediction_max=nf == 0 ? nothing : pm,
                 track_acceleration=R(sqrt(sum(abs2, trA.pred.a))),
                 track_interval=R(trA.blend),
                 (p.case.gauge isa CompositeKerrSchildSource ?
                  source_rows(p.case.gauge.holes[A]) : (;))...,
                 (hole_fit_rows === nothing ? (;) : hole_fit_rows[A])...)
            end
            fill!(hole_finds, 0)
            fill!(hole_prediction, 0.0)
        end
        hz = binary ?
             (success=all(r -> r.success === true, hole_rows), origin=nothing,
              center_offset=nothing, r_min=nothing, r_mean=nothing, r_max=nothing,
              area=nothing, M_irr=nothing, J=nothing, spin_axis=nothing, M_ch=nothing,
              hlm=nothing, note=nothing) : an.hz
        binary || hz.hlm === nothing || (hlm_seed = hz.hlm)
        trk, lost = if binary
            # The remnant's growth rate from its last two finds (step B7).
            merged[] && remnant_rate!(tr[1], an.tk.tr[1])
            tr, geom = an.tk.tr, an.tk.geom
            no_track, an.tk.lost
        elseif tracked
            tr, geom = an.tk.tr, an.tk.geom
            an.tk.rows, an.tk.lost
        else
            no_track, nothing
        end
        cad = if targeted
            nf = piece_finds[] + (hz.success === nothing ? 0 : 1)
            pm = trk.track_prediction === nothing ? piece_prediction[] :
                 max(piece_prediction[], trk.track_prediction)
            (track_finds=nf, track_prediction_max=nf == 0 ? nothing : pm,
             track_acceleration=R(sqrt(sum(abs2, tr.pred.a))),
             track_interval=R(tr.blend))
        else
            no_cadence
        end
        piece_finds[] = 0
        piece_prediction[] = 0.0
        # The handover (step B7): the remnant's track, geometry, fit and ranges
        # adopted on every rank from rank 0's, the holes' tracks retired, and a
        # track lost in this row no loss — the pair is gone.
        handed_now = binary && an.ho !== nothing && an.ho.ok
        if handed_now
            adopt_handover!(an.ho, t)
            geom = an.ho.geom
            tr = [an.ho.track]
            lost = nothing
        end
        fr = an.fs === nothing || binary ? no_fit : adopt_fit!(an.fs)
        # The indicator last, and only where the case refines: it writes
        # `DIAG_TAU` and reads nothing the norms above left behind, and the
        # flags it produces are what the regrid below uses — one evaluation
        # of the criterion per chunk, so that the number the record holds
        # and the number the mesh was chosen by are the same number.
        # After a handover the regrid is the remnant's: its level floor on the
        # common horizon (step B7).
        ind = case.refinement === nothing ? nothing :
              gh_indicator!(handed_now ?
                            with_interior(p, with_ρ_max(geom, interior_ρ_max(p.interior))) :
                            p, u, t; buffer=bufferwidth, travel=travel)
        centroid = ind === nothing || ind.centroid === nothing ? nothing :
                   ntuple(d -> R(ind.centroid[d]), 3)
        # The range projection's counts since the previous row, and the
        # validity monitor (step 8b). Both read the state array and nothing
        # the rows above left in `diag`.
        bh = acc === nothing ? (hits=nothing, nonfinite=nothing,
                                r_max=nothing) : take_chunk!(acc)
        # One sweep for both (amended 2026-10-23).
        val, nonfinite = validity_and_nonfinite(p, u, t)
        if fitted && spec.α_trigger > 0 && val.min_α_evolved !== nothing &&
           val.min_α_evolved < spec.α_trigger
            trigger_pending = true
        end
        # A case of several holes has no exact solution (step B3): no error and no
        # drift, and the residual is the layers' distance from their targets.
        rec = (t=R(t), dt=R(dt), steps=steps, λ=R(λ), λ_end=R(λ_end),
               cfl=R(cflnum),
               gauge_l2=R(maximum(c.gauge_l2)),
               gauge_linf=R(maximum(c.gauge_linf)),
               ham_l2=adm.ham_l2, ham_linf=adm.ham_linf,
               mom_l2=adm.mom_l2, mom_linf=adm.mom_linf,
               err_l2=binary ? nothing : R(e.err_l2),
               err_linf=binary ? nothing : R(e.err_linf),
               residual=R(e.residual), drift=binary ? nothing : R(e.drift),
               horizon_success=hz.success, origin=hz.origin,
               center_offset=hz.center_offset, r_min=hz.r_min,
               r_mean=hz.r_mean, r_max=hz.r_max, area=hz.area,
               M_irr=hz.M_irr, J=hz.J, spin_axis=hz.spin_axis,
               M_ch=hz.M_ch, hlm=hz.hlm, horizon_note=hz.note,
               ρ_max=R(interior_ρ_max(p.interior)),
               variant=interior_variant(p.interior),
               τ_max=ind === nothing ? nothing : R(ind.τ_max),
               centroid=centroid,
               centroid_offset=centroid === nothing ? nothing :
                               R(centroid_offset(case, t, ind.centroid)),
               bounds_hits=bh.hits, bounds_nonfinite=bh.nonfinite,
               bounds_r_max=bh.r_max, val..., trk..., cad..., fr...,
               nblocks=nleaves(mesh), levels=forest_levels(mesh),
               h=R(record_spacing(p)),
               finite=nonfinite == 0)
        # Several holes (step B3; `CODE.md`, "The record"): each hole's rows, and
        # the pair's separation and orbital phase — the angle of `c_2 − c_1` in
        # the plane `z = 0` — from the tracks.
        if binary && length(hole_rows) == 1
            # The remnant (step B7): one hole, no separation.
            rec = (; rec..., holes=hole_rows, separation=nothing, phase=nothing)
            case.gauge isa RolledGaugeSource && (rec = (; rec..., rollon_t0=R(rollon[])))
        elseif binary
            c1 = SVector{3,Float64}(hole_rows[1].track_center)
            c2 = SVector{3,Float64}(hole_rows[2].track_center)
            Δ = c2 - c1
            rec = (; rec..., holes=hole_rows, separation=sqrt(sum(abs2, Δ)),
                   phase=atan(Δ[2], Δ[1]))
            # The roll-on's start as the row sees it, and its event (step H4):
            # the first row whose tracks are `d_g` apart starts it at its own
            # time, so that the next chunk is the first to carry the source.
            if rollon_separation !== nothing && isinf(rollon[]) &&
               rec.separation ≤ Float64(rollon_separation)
                rollon[] = T(t)
            end
            case.gauge isa RolledGaugeSource && (rec = (; rec..., rollon_t0=R(rollon[])))
            # The common horizon's row and the run's streak after it (step B7).
            if an.cm !== nothing
                cstate[] = common_state_after(cstate[], an.cm, t, common_horizon)
                rec = (; rec..., common=common_record(an.cm, cstate[]))
                handing && (rec = (; rec..., common=(; rec.common...,
                                                     handover=an.ho === nothing ? nothing :
                                                              an.ho.note)))
            end
        end
        handing && (rec = (; rec..., merged=merged[] ? R(t_merged[]) : nothing))
        # The extraction's samples so far, the last of them this row's time (step B6).
        xrun === nothing || (rec = (; rec..., extraction=(; xrun.rows, xrun.last...)))
        handed[] = handed_now
        push!(records, rec)
        observer === nothing || call_observer(observer, p, t, u, rec)
        lost === nothing ||
            throw(TrackLostError(lost.msg, lost.track, Any[records...]))
        return ind
    end

    if ck === nothing
        # `t = 0`, before anything has been integrated: the record's first row
        # is the initial data's own, which is what makes "the error grew from
        # zero" a statement a test can check rather than assume.
        λ_initial = max_speed(p0, u, zero(T))
        dt0 = cfl * dt_spacing(p0) / λ_initial
        p0 = with_interior(p0, chunk_interior(case, dt0, ρ_max_factor,
                                              ρ_max_fixed; default=ρ_max_default,
                                              interior=kgeom(geom, zero(T))))
        # The initial data has not been through a stage, so neither limiter
        # has seen it: the range projection first, in the order RK4 applies
        # the two (stage, then step), and the paste after it **(proposed in
        # step 8b** — on analytic data neither fires**)**: the limiter a script
        # calls, `stage_limit!` (GH-4). Unified first (`CODE.md`, "Every state is
        # unified"): each copy of a shared point was filled at its own block's
        # position, which across a glue differs in the last bit, and a
        # perturbation draws per entry.
        unify_state!(u, p0)
        stage_limit!(u, p0, zero(T))
        # The extraction's first sample, before the row that reports it (step B6).
        xrun === nothing || extract!(open_extraction!(xrun, comm), p0, u, zero(T))
        record!(p0, zero(T), u, zero(T), 0, λ_initial, λ_initial, zero(T))
    end

    nchunks = chunk_count(t_end, chunk)
    # The chunk the checkpoint ended, and the refusals of a restart with
    # nothing left to run or with chunks that would not line up (TreeHydro's).
    c_done = saved === nothing ? 0 : saved.chunk
    nchunks > c_done || (nchunks == 0 && ck === nothing) || throw(ArgumentError(
        "t_end = $t_end lies at or before the checkpoint's t = $t_saved, the " *
        "end of its chunk $c_done: there is nothing left to run. A restart may " *
        "move t_end, but only beyond the time the checkpoint reached."))
    c_done == 0 || min(c_done * chunk, t_end) == t_saved || throw(ArgumentError(
        "restart_file $(repr(restart_file)) ends at t = $t_saved, and chunk " *
        "$(c_done + 1) of this call would start at $(min(c_done * chunk, t_end)): " *
        "the file was not written by this recipe, or is damaged."))
    # A restart's extraction files, cut back to the checkpoint's last sample (step B6) —
    # here, where every refusal of the restart is behind.
    xrun === nothing || saved === nothing || open_extraction!(xrun, comm, saved.extraction)
    p = p0
    # **A moving hole's step is sized for the speed it will have (proposed in
    # step 8f).** `λ_max` is measured at the chunk's start and the recheck
    # throws if the speed at its end asks for a smaller step; a hole crossing
    # the box raises the fastest speed monotonically, by 0.1–0.3 % a chunk of
    # `M/4` on step 8f's boosted rows, and a step that rounds to within that
    # of the requested one then fails the recheck at any `cfl` (measured:
    # chunk 7 at `cfl = 1/4`, chunk 5 at `1/5`). So for a case whose hole
    # moves, the step is sized from `λ` times the square of the growth the
    # previous chunk measured, `(λ_end/λ)²` when that is above one — a
    # static hole's step is unchanged, bit for bit. The recheck stays.
    # **And never by less than 1 % (amended in step 8)**: the growth is not
    # monotonic once the hole crosses a mesh finer than step 8f's capsule —
    # on step 8's uniform `5/128` control the speed grew 0.27 % in chunk 4
    # after a quieter chunk 3, and the recheck stopped the run at a CFL
    # number of `0.20003` against `0.2`. A 1 % margin costs 1 % of the steps.
    # Several holes move whatever their initial velocities: a pair from rest
    # accelerates (step B3). **And a gauge that rolls on (added 2026-12-03)**
    # changes the speeds of a hole at rest: on the ball's harmonic hole at
    # `σ_g = 10` the fastest speed sat at its `t = 0` value for 23 chunks while
    # the gauge changed about the hole, and then rose 3.4 % in one chunk of `M/4` —
    # a step sized without a margin fails the recheck at the first rise
    # (`CODE.md`, "A gauge source on the ball"). A roll-on that never starts
    # (`t_0 = Inf` on one hole) keeps the run without one, bit for bit.
    moving = binary || sum(abs2, case.center.v) > 0 ||
             (case.gauge isa RolledGaugeSource && isfinite(case.gauge.t_0))
    growth = saved === nothing ? one(T) : from_plain(T, saved.growth)
    # The previous chunk's integrator, whose scratch the next one takes over
    # while the mesh is unchanged (`reuse`); `nothing` before the first chunk
    # and after a regrid that moved the mesh — and after a restart:
    # IMEXRungeKutta's scratch carries no value from one step to the next, so
    # a fresh one is the same run.
    integ_prev = nothing

    # The regrid at a chunk boundary, on the flags the record computed from
    # this state, with this `t`'s hook — the loop's and a restart's, one code
    # path, which is what makes a restart that regrids first the run that
    # regridded there (added 2026-10-01). `regrid!` is handed the state field
    # set alone — the fresh `GHProblem` below allocates a new `diag` and
    # re-samples the gauge source on the new mesh, so resizing either of them
    # through the transfer would be work thrown away (amended in step 6;
    # `CODE.md`'s loop lists all three). It returns what it rebuilt rather
    # than assigning it, so that the loop's `p` and `u` are not captured.
    #
    # **The regrid and the rebuild are two calls (amended in step H2,
    # 2026-11-12)**, so that the loop drops the previous chunk's integrator
    # between them: its scratch is four state-sized vectors, and a run that
    # fills a device — the following mesh at `1/48` on an H200, 115 of 143 GB
    # — cannot hold them beside the new problem's arrays. Dropped there and
    # not before the regrid, a regrid that leaves the mesh as it was keeps
    # the scratch for the next chunk.
    #
    # **Both are the script's verbs (GH-7, added 2026-12-18)**: the pairs are
    # `regrid_pairs`'s and the problem `rebuild`'s, so that a script that regrids
    # this package's set beside another's does what `evolve!` does. `evolve!`
    # passes its own case — a pair's chunk carries its tracks' case
    # (`case_at`), and the hook and the rebuilt problem are the run's case's —
    # and the geometry, the target and the fits it moved with the mesh.
    regrid_forest(p, stop, flags) =
        regrid!(U.forest, regrid_pairs(p, stop; case=case); flags=flags, buffer=0)
    function rebuild_problem(p_old, stop)
        # A tracked geometry is rebuilt on the new mesh from the same track —
        # its offset and ramp are stated in the mesh's spacings — and the
        # problem's constructor asserts it, as it asserts the sphere (step 8d).
        g = tracked ? geometry(U.forest, stop, tr) : geom
        # A fitted run's cache is made anew on the new mesh and filled at the
        # next chunk's start from the same fits — a fit is a polynomial in `x`
        # and does not know the mesh (proposed in step 8e).
        p_new = rebuild(p_old, stop; case=case, interior=tracked ? kgeom(g, stop) : g,
                        target=fitmode ? target_cache(U) : nothing, fits=fits,
                        t_target=stop)
        u_new = statevector(U)
        gather!(u_new, U)
        # The transfer leaves the copies of a shared point as each block's
        # prolongation or copy made them: unified first (`CODE.md`, "Every state
        # is unified"), by a fill with the hook and a gather — a unify alone runs
        # no hook, and a refined block's new points on a prescribed wall hold
        # interpolated values (TreeAMR's recipe after `regrid!`).
        settle!(p_new, u_new, stop)
        # The transferred state has not been through a step, so neither
        # limiter has run on it: the range projection (a no-op without
        # bounds) — the prolongation into a fresh fine block is unlimited and
        # can leave an owned point outside every range, TreeHydro's reason for
        # the same call — and the `:pasted` variant's paste, which every other
        # variant compiles away: `stage_limit!` (GH-4).
        stage_limit!(u_new, p_new, stop)
        return (; p=p_new, u=u_new, schedule=p_new.schedule, geom=g)
    end

    # **A restart regrids first** (decided 2026-10-01): the checkpoint was
    # written before chunk `c_done`'s regrid, so the flags are computed again
    # — from the same state with the same indicator, and so the same flags
    # unless the criterion was changed, which is what a restart may do — and
    # the mesh is regridded before the next step, exactly where the
    # uninterrupted run regridded.
    # Not from the run's start (step S1), where the uninterrupted run did not
    # regrid: its mesh is the initial-data cycle's.
    if ck !== nothing && c_done > 0 && regrid && c_done < nchunks &&
       case.refinement !== nothing
        ind0 = gh_indicator!(p, u, t_saved; buffer=bufferwidth, travel=travel)
        if regrid_forest(p, t_saved, ind0.flags)
            nregrids += 1
            rg = rebuild_problem(p, t_saved)
            p, u, schedule, geom = rg.p, rg.u, rg.schedule, rg.geom
            tracked && ((geom_sampled, sample_t, sample_track) = (geom, t_saved, tr))
        end
    end

    # When to write and when to stop, by the wall clock (TreeHydro's): the
    # longest chunk seen, regrid included, and the longest write are what
    # the next chunk and its checkpoint are expected to cost. Timing decides
    # *when* a file is written and never what is in it.
    chunk_max = 0.0
    write_max = 0.0
    last_write = t0_wall
    written = String[]
    finished = true
    t_done = t_saved
    # **The run's start as a checkpoint (added in step S1)**: `t_end = 0` writes
    # chunk 0 — the state after the initial-data row, with the finds, the fits and
    # the track it made — and runs nothing, so that data solved elsewhere are put
    # onto the mesh by a host that has their solver (`initial_data`) and continued
    # by `restart_file` on one that has not. The track the row's geometry was
    # built from is the one before its find, as `track_chunk` is after a chunk.
    if nchunks == 0
        path = checkpoint_filename(checkpoint_path_prefix, nsteps)
        state = run_state(T; chunk=0, t=zero(T), t_chunk=zero(T), nsteps, nregrids,
                          nresamples, passes, converged, λ_initial, growth,
                          ρ_chunk=interior_ρ_max(p.interior), tr,
                          tr_chunk=sample_track, sample_t, sample_track, fits, tbounds,
                          fit_initial, hfit, binary, hlm_seed, trigger_pending,
                          hole_offsets, rollon_t0=rollon[], acc,
                          fit_cost=agreed_fit_cost(), records,
                          common_state=common_horizon === nothing ? nothing : cstate[],
                          merged_state=merged_state(),
                          extraction=xrun === nothing ? nothing : extraction_state(xrun))
        save_run(path, U.forest, U, u; recipe=recipe, criterion=criterion, run=state,
                 filters=checkpoint_hdf5_filters, sync=checkpoint_sync_to_disk,
                 io=checkpoint_io)
        push!(written, path)
        isroot(comm) &&
            rotate_checkpoints!(checkpoint_path_prefix, num_checkpoints_keep; keep=path)
    end
    for c in (c_done + 1):nchunks
        chunk_start = time()
        tstart, stop = chunk_bounds(c, nchunks, t_end, chunk)
        stop > tstart || break
        # The track this chunk's geometry is built from, which a checkpoint
        # after the row needs to rebuild the chunk's interior (the row's
        # `track!` moves `tr` on).
        tr_chunk = tr

        # (0) a tracked run's geometry for this chunk (step 8d), built from
        # the track at the previous row. The gauge source was sampled with
        # the core rule of an earlier geometry: a point that core released
        # into the layer reads the source of its projection, weighted by a
        # `w` that vanishes to second order at the core surface — harmless
        # while the surface has moved by a small fraction of a cell, and
        # re-sampled, by rebuilding the problem, once it has moved half of
        # one (proposed in step 8d).
        if tracked
            if p.Hsrc isa FieldSet &&
               surface_shift(geom_sampled, geom, tstart) > geom_h(geom, U.forest, tstart) / 2
                p = GHProblem(U, schedule, case; q=q, t=tstart,
                              interior=kgeom(geom, tstart), accounting=acc,
                              target=p.target, fits=p.fits,
                              t_target=p.t_target, target_rate=rate_on,
                              trail=trail_on, target_exact=exact_on,
                              simd_width=simd_width, layout=layout)
                geom_sampled = geom
                sample_t, sample_track = tstart, tr
                nresamples += 1
            end
            p = binary ?
                with_case(p, case_at(tstart, tr);
                          interior=with_ρ_max(kgeom(geom, tstart),
                                              interior_ρ_max(p.interior))) :
                with_interior(p, with_ρ_max(kgeom(geom, tstart),
                                            interior_ρ_max(p.interior)))
        end

        # (1) the step, and with it this chunk's relaxation rate.
        λ = max_speed(p, u, tstart)
        # The ball's is its own (`dt_spacing`): the shells' logical spacings over
        # their logical speed of light.
        h_min = dt_spacing(p)
        dt = cfl * h_min / (moving ? λ * max(growth * growth, T(101 // 100)) : λ)
        # With an extraction the steps are a multiple of the chunk's samples, so that each
        # falls on a step (step B6).
        nsamples = xrun === nothing ? 0 : chunk_samples(xrun, c, nchunks)
        steps = xrun === nothing ? max(1, ceilint((stop - tstart) / dt)) :
                sampled_steps(stop - tstart, dt, nsamples)
        dt_used = (stop - tstart) / steps
        p = with_interior(p, chunk_interior(case, dt_used, ρ_max_factor,
                                            ρ_max_fixed;
                                            default=ρ_max_default,
                                            interior=tracked ? kgeom(geom, tstart) :
                                                     geom))
        # The fitted target for this chunk (step 8e): the cache refilled from
        # the fits the last row built, at the chunk's start — and, for a
        # geometry that moves, again whenever the tracked center would move
        # by more than `h/4` since the last fill: the chunk's steps are split
        # into `npieces` solves of at most `h/(4|v|)` each, with a refill
        # between (proposed in step 8e, over lowering the chunk: the record's
        # cadence stays the case's). A static hole's `v_est` is the finder's
        # noise, a ten-thousandth of a cell per `M`, and is one piece.
        npieces = 1
        if refilling(tstart) && !binary
            p = refill(p, tstart, u)
            speed = sqrt(sum(abs2, tr.v_est))
            npieces = speed > 0 ?
                      clamp(ceilint(speed * (stop - tstart) /
                                    (refill_frac == T(1 // 4) ? geom.h / 4 :
                                     geom.h * refill_frac)), 1, steps) : 1
        end
        # The tracked analytic target's pieces (step B2): the target and its
        # sphere rebuilt from the track at each piece's midpoint — pieces of
        # at most `h/(4|v|)`, as a moving `:fitted` target is refilled — and
        # the chunk's finds, as many as the cadence asks (`chunk_finds`), at
        # the pieces' boundaries; the last of them is the row's.
        nfinds = 1
        piece_interior(t) = chunk_interior(case, dt_used, ρ_max_factor, ρ_max_fixed;
                                           default=ρ_max_default,
                                           interior=geometry(U.forest, t, tr))
        piece_end(k) = tstart + ((steps * k) ÷ npieces) * dt_used
        # Several holes (step B3): the composite, the gauge source and the holes'
        # profiles rebuilt from the tracks at each piece's midpoint, on pieces of
        # at most `h/(4|v|)` for the fastest hole and its finest spacing, and the
        # holes' common finds at the pieces' boundaries, the last the row's — step
        # B2's schedule over every hole.
        piece_problem(p, t) = binary ?
                              with_case(p, case_at(t, tr); interior=piece_interior(t)) :
                              with_interior(p, piece_interior(t))
        if binary
            hs_g = hole_spacings(geom, U.forest, tstart)
            speed = maximum(A -> sqrt(sum(abs2, track_state(tr[A], tstart)[2])), 1:npiece())
            nmove = speed > 0 ? ceilint(speed * (stop - tstart) / (minimum(hs_g) / 4)) : 1
            nfinds = holes_finds(tr, hs_g, stop - tstart)
            npieces = clamp(nfinds * cld(nmove, nfinds), 1, steps)
            p = piece_problem(p, (tstart + piece_end(1)) / 2)
            # Fitted holes' cache on the piece's geometry (step H4), from the fits
            # the last row built, at the chunk's start.
            hfit && (p = refill(p, tstart, u))
        end
        if targeted
            h_g = geom_h(geom, U.forest, tstart)
            speed = sqrt(sum(abs2, track_state(tr, tstart)[2]))
            nmove = speed > 0 ? ceilint(speed * (stop - tstart) / (h_g / 4)) : 1
            nfinds = chunk_finds(tr, h_g, stop - tstart)
            npieces = clamp(nfinds * cld(nmove, nfinds), 1, steps)
            p = piece_problem(p, (tstart + piece_end(1)) / 2)
        end
        # Whether the piece `k` starts with a find: where `⌊(k − 1) nfinds/npieces⌋`
        # steps up, so that `nfinds − 1` finds fall evenly between the rows.
        find_before(k) = k > 1 && fld((k - 1) * nfinds, npieces) > fld((k - 2) * nfinds, npieces)

        # The steps, through IMEXRungeKutta's RK4 by block owner
        # (`gh_integrator`; amended 2026-09-26, replacing OrdinaryDiffEq's
        # `solve`). **One integrator per chunk.** It steps `u` in place
        # (`alias_u0`), so the run's state vector — allocated and
        # first-touched by owner — is the one every step writes, and the
        # stage arithmetic runs on the threads that own the blocks. Its step
        # and span are the chunk's; a moving hole's pieces refill the target
        # into a new problem, which is swapped into the same integrator
        # between steps (`swappable`, a `ProblemRef`) rather than built into
        # a new one. **The scratch is the previous chunk's** while the mesh
        # is unchanged (`reuse`, IMEXRungeKutta 1.2; amended 2026-09-26):
        # an `init` would otherwise allocate and first-touch four
        # state-sized vectors, 0.13–0.36 s at 64 threads on 320 MB, once a
        # chunk. A regrid that moves the mesh drops it (`integ_prev =
        # nothing` below), and the next chunk allocates on the new mesh.
        integ = gh_integrator(p, u, (tstart, stop); dt=dt_used, alias_u0=true,
                              swappable=npieces > 1, reuse=integ_prev)
        integ_prev = integ
        integ.nsteps == steps || error(
            "internal error: the integrator counts $(integ.nsteps) steps over " *
            "this chunk where the driver sized $steps; the step would not be " *
            "the one the CFL check and the relaxation rate were computed for.")
        nstepped = 0
        for piece in 1:npieces
            nk = (steps * piece) ÷ npieces - (steps * (piece - 1)) ÷ npieces
            if piece > 1 && binary
                if find_before(piece)
                    # The holes' finds at the piece's boundary (step B3), as the
                    # row's: on rank 0, every rank adopting the tracks.
                    t_f = integ.t
                    c_fs = [track_position(tr[A], t_f) + hole_offsets[A] for A in 1:npiece()]
                    span = stop - tstart
                    pf = on_root(comm; serve=(p, integ.u)) do
                        founds = [horizon_row(p, integ.u, t_f, hlm_seed[A],
                                              length(records); force=true,
                                              origin=c_fs[A], center=c_fs[A],
                                              find=find) for A in 1:npiece()]
                        (hz=founds, tk=holes_track!(t_f, founds, c_fs; span=span))
                    end
                    for A in 1:npiece()
                        pf.hz[A].hlm === nothing || (hlm_seed[A] = pf.hz[A].hlm)
                        hole_finds[A] += 1
                        pr = pf.tk.rows[A].track_prediction
                        pr === nothing || (hole_prediction[A] = max(hole_prediction[A], pr))
                    end
                    merged[] && remnant_rate!(tr[1], pf.tk.tr[1])
                    tr, geom = pf.tk.tr, pf.tk.geom
                    pf.tk.lost === nothing ||
                        throw(TrackLostError(pf.tk.lost.msg, pf.tk.lost.track,
                                             Any[records...]))
                end
                p = piece_problem(p, (integ.t + piece_end(piece)) / 2)
                if hfit
                    # And the fitted holes' cache on it (step H4).
                    p = refill(p, integ.t, u)
                    fitcost.nrefills[] += 1
                    fitcost.chunk_refills[] += 1
                end
                integ.p.p = p
            elseif piece > 1 && targeted
                if find_before(piece)
                    # A find at the piece's boundary (step B2), without the
                    # analysis row: the finder and the track on rank 0, as the
                    # row's, every rank adopting the result.
                    t_f = integ.t
                    c_f = track_position(tr, t_f)
                    span = stop - tstart
                    pf = on_root(comm; serve=(p, integ.u)) do
                        found = horizon_row(p, integ.u, t_f, hlm_seed, length(records);
                                            force=true, origin=c_f, center=c_f,
                                            find=find)
                        (hz=found, tk=track!(t_f, found, c_f, false; span=span))
                    end
                    pf.hz.hlm === nothing || (hlm_seed = pf.hz.hlm)
                    tr, geom = pf.tk.tr, pf.tk.geom
                    piece_finds[] += 1
                    pr = pf.tk.rows.track_prediction
                    pr === nothing || (piece_prediction[] = max(piece_prediction[], pr))
                    pf.tk.lost === nothing ||
                        throw(TrackLostError(pf.tk.lost.msg, pf.tk.lost.track,
                                             Any[records...]))
                end
                p = piece_problem(p, (integ.t + piece_end(piece)) / 2)
                integ.p.p = p
            elseif piece > 1
                p = refill(p, integ.t, u)
                integ.p.p = p
                fitcost.nrefills[] += 1
                fitcost.chunk_refills[] += 1
            end
            for _ in 1:nk
                IRK.step!(integ)
                nstepped += 1
                # The extraction (step B6), between two steps, as a find is: it reads the
                # state and changes the working array alone.
                xrun !== nothing && iszero(nstepped % (steps ÷ nsamples)) &&
                    extract!(xrun, p, integ.u, integ.t)
            end
        end
        integ.t == stop || error(
            "internal error: the chunk's integrator ended at t = $(integ.t), " *
            "not at the chunk's end $stop.")
        u = integ.u
        nsteps += steps
        # The tracked analytic target's row runs on the sphere at the chunk's
        # end, from the track before the row's find — which is what a restart
        # rebuilds it from, so that track is the checkpoint's `track_chunk`
        # (step B2).
        if targeted
            tr_chunk = tr
            p = piece_problem(p, stop)
        elseif binary
            # And for several holes the row's source and profiles too (step B3).
            tr_chunk = tr
            p = piece_problem(p, stop)
        end

        # (2) the recheck. It throws, and it is meant to.
        λ_end = max_speed(p, u, stop)
        growth = max(one(T), λ_end / λ)
        cflnum = check_cfl(dt_used, h_min, cfl, λ_end; chunk=c, λ=λ)

        # (3) the record, and whatever is watching — before the regrid that
        # would invalidate the mesh the record describes.
        ind = record!(p, stop, u, dt_used, steps, λ, λ_end, cflnum)
        t_done = stop
        # After a handover (step B7) the remnant's track is the one the next
        # chunk's geometry, a checkpoint's rebuild and the gauge source's sample
        # are of, as after a regrid's rebuild.
        if handed[]
            tr_chunk = tr
            geom_sampled, sample_t, sample_track = geom, stop, tr
            handed[] = false
        end

        # (4) the checkpoint, **before the regrid** (decided 2026-10-01; after
        # it in TreeHydro): the state at the end of the chunk on the chunk's
        # own mesh, with everything the row updated, so that a restart
        # regrids first — with the criterion it is given, which may differ —
        # and then steps. The last chunk is a restart point too, where `t_end`
        # lies on a chunk boundary: a longer run would have regridded there,
        # and the restart does. `u` and not `U.work`, which the row's find,
        # fit and indicator have scattered into.
        stopping = false
        if checkpointing && (c < nchunks || stop == c * chunk)
            now = time()
            chunk_cost = max(chunk_max, now - chunk_start)
            due = (checkpoint_every_chunks !== nothing &&
                   c % checkpoint_every_chunks == 0) ||
                  (checkpoint_interval_seconds !== nothing &&
                   now - last_write ≥ checkpoint_interval_seconds)
            stopping = c < nchunks && max_walltime_seconds !== nothing &&
                       (now - t0_wall) + chunk_cost + write_max >
                       max_walltime_seconds
            # Each rank's own clock, agreed (added 2026-10-19): a rank that
            # entered the collective save while another went on to its regrid
            # would wait forever.
            due, stopping = agree_any(comm, (due, stopping))
            if due || stopping
                path = checkpoint_filename(checkpoint_path_prefix, nsteps)
                state = run_state(T; chunk=c, t=stop, t_chunk=tstart, nsteps, nregrids,
                                  nresamples, passes, converged, λ_initial, growth,
                                  ρ_chunk=interior_ρ_max(p.interior), tr, tr_chunk,
                                  sample_t, sample_track, fits, tbounds, fit_initial,
                                  hfit, binary, hlm_seed, trigger_pending, hole_offsets,
                                  rollon_t0=rollon[], acc, fit_cost=agreed_fit_cost(),
                                  records,
                                  common_state=common_horizon === nothing ? nothing :
                                               cstate[],
                                  merged_state=merged_state(),
                                  extraction=xrun === nothing ? nothing :
                                             extraction_state(xrun))
                save_run(path, U.forest, U, u; recipe=recipe, criterion=criterion,
                         run=state, filters=checkpoint_hdf5_filters,
                         sync=checkpoint_sync_to_disk, io=checkpoint_io)
                push!(written, path)
                isroot(comm) &&
                    rotate_checkpoints!(checkpoint_path_prefix, num_checkpoints_keep;
                                        keep=path)
                last_write = time()
                write_max = max(write_max, last_write - now)
            end
        end
        # Stopped with the checkpoint just written: the state that comes back
        # is the one in the file, before the regrid.
        if stopping
            finished = false
            break
        end

        # (5) the regrid. **Not after the last chunk**: the forest that comes
        # back is then the one the returned state was computed on.
        if regrid && c < nchunks && ind !== nothing
            if regrid_forest(p, stop, ind.flags)
                nregrids += 1
                integ_prev = nothing        # its scratch is the old mesh's
                rg = rebuild_problem(p, stop)
                p, u, schedule, geom = rg.p, rg.u, rg.schedule, rg.geom
                tracked && ((geom_sampled, sample_t, sample_track) = (geom, stop, tr))
            end
        end
        chunk_max = max(chunk_max, time() - chunk_start)
    end

    xrun === nothing || close_extraction!(xrun)
    cost = fitmode ? agreed_fit_cost() : nothing
    return (records=records, nsteps=nsteps, nchunks=length(records) - 1,
            nregrids=nregrids, passes=passes, converged=converged,
            buffer=bufferwidth, bounds=acc,
            λ_initial=R(λ_initial), h=R(record_spacing(p)),
            nblocks=nleaves(forest), levels=forest_levels(forest),
            interior=p.interior, problem=p, U=U, u=u, forest=forest,
            track=tr, geometry=tracked ? geom : nothing, n_L=n_L,
            nresamples=nresamples, fits=fits, fit_initial=fit_initial,
            target_bounds=tbounds, handover=R(handover_t),
            target_source=target_source, finished=finished, t=t_done,
            checkpoints_written=written, restart_file=restart_file,
            criterion_changed=criterion_changed,
            extraction=xrun === nothing ? nothing :
                       (rows=xrun.rows, t=xrun.t, cadence=tofloat64(xrun.cadence),
                        paths=[extraction_paths_written(extract, s) for s in extract.spheres],
                        radiated=xrun.radiated, nsampled=xrun.nsampled,
                        seconds=xrun.seconds),
            fit_cost=fitmode ?
                     (build_ms=cost.build_ns / 1e6, nbuild=cost.nbuild,
                      fill_ms=cost.fill_ns / 1e6, nfill=cost.nfill,
                      nrefills=cost.nrefills, nfailed=cost.nfailed) :
                     nothing)
end

"""
    reseed_holes!(U, schedule, case, tracks, geom; q, find, comm, simd_width)
        -> (; tracks, geom, hlm)

Re-seed a case of several holes' tracks from a find on the initial data already in
`U` (added in step B3; [`evolve!`](@ref) says why): each hole is found from its
seed's center and shape on the evolved region of `geom`, and its track keeps its
seed — the hole's center, velocity and acceleration, `source = :analytic`, no find
in its history, so that the `t = 0` row's find is its first — with the found
surface's radii and shape, and the found origin's displacement from the hole's
center is returned as the hole's **horizon offset**, which every later find is
corrected by before it updates the track. A hole whose find fails keeps its seed
and a zero offset. On rank 0, as every find is, and every rank adopts the result.
"""
function reseed_holes!(U::FieldSet{T,3}, schedule, case::GHCase{T}, tracks, geom; q,
                       find=find_gh_horizon, comm=U.forest.comm,
                       simd_width=nothing,
                       geometry=tr -> holes_interior(case, tr, zero(T)),
                       layout=nothing, images=nothing) where {T}
    hz = case.horizon
    p = GHProblem(U, schedule, case; q=q, t=zero(T), interior=geom,
                  simd_width=simd_width, layout=layout)
    u = statevector(U)
    gather!(u, U)
    K = length(tracks)
    # An image hole is not found (step B4): its row is its hole's image.
    primary(A) = images === nothing || images[A] === nothing
    founds = on_root(comm; serve=(p, u)) do
        rows = Any[primary(A) ?
                   horizon_row(p, u, zero(T), complex_from_real(tracks[A].shape, hz.N - 1),
                               0; force=true, origin=track_position(tracks[A], zero(T)),
                               center=track_position(tracks[A], zero(T)), find=find) :
                   nothing for A in 1:K]
        for B in 1:K
            primary(B) || (rows[B] = image_row(rows[images[B][1]], images[B][2]))
        end
        [r for r in rows]
    end
    new = map(1:K) do A
        f = founds[A]
        tr = tracks[A]
        (primary(A) && f.success === true) || return tr
        base = HorizonTrack{T}(tr.t_find, tr.c_find, tr.v_est, T(f.origin_r_min),
                               T(f.origin_r_max), real_shape(f.hlm, f.grid, tr.lmax),
                               tr.lmax, nothing, nothing, :analytic, 0, 0)
        tr.quadratic || return base
        return _with_prediction(base; quadratic=true, pred=tr.pred, prev=tr.prev,
                                t_blend=tr.t_blend, blend=tr.blend)
    end
    tracks′ = symmetrize_tracks(HorizonTrack{T}[x for x in new], images)
    hlm = Any[founds[A].success === true ? founds[A].hlm :
              complex_from_real(tracks[A].shape, hz.N - 1) for A in 1:K]
    offsets = SVector{3,T}[founds[A].success === true ?
                           SVector{3,T}(Tuple(founds[A].origin)) -
                           track_position(tracks[A], zero(T)) : zero(SVector{3,T})
                           for A in 1:K]
    return (tracks=tracks′, geom=geometry(tracks′), hlm=hlm, offsets=offsets)
end

"""
    fill_fitted_initial!(U, case, geom; cont = 1, depth = 0, backend = CPU())
        -> (; bounds, fit, target)

A `:fitted` case's initial data on `U`'s mesh for the geometry `geom`
(decided in review, step 8e): the target ranges (the spec's, or derived from
the analytic data on the offset surface), the `cont` fit of the **analytic**
solution on it from `Float64` samples, the target cache filled from that fit
at `t = 0`, and the state — the analytic solution outside the depth `depth`
below the offset surface and the cache inside it ([`fitted_state_kernel!`](@ref))
— written into `U`'s owned points. Ghosts are not filled.

What [`evolve!`](@ref) fills a `:fitted` run with, and what
[`adapt_fitted_initial_data!`](@ref) flags on at every pass (factored out in
step 8, so that the two are one computation).

On the ball (`layout`, the tracked hole in the cube, added 2026-12-02) the
points are placed at their physical positions on every patch
([`BallCorners`](@ref)), as a problem places them.
"""
function fill_fitted_initial!(U::FieldSet{T,3}, case::GHCase{T},
                              geom::FittedInterior; cont::Integer=1, depth=0,
                              backend=get_backend(U.work),
                              rate::Bool=false, blend::Bool=false,
                              layout=nothing) where {T}
    spec = case.interior
    spec isa FittedSpec || throw(ArgumentError(
        "fill_fitted_initial! fills a tracked :fitted case, whose interior is " *
        "a FittedSpec; this case's is $(typeof(spec))."))
    bounds = spec.target_bounds !== nothing ? _bounds_in(T, spec.target_bounds) :
             derive_target_bounds(T, case.background, geom; t=0,
                                  L=spec.lmax_fit)
    # On rank 0, and its bits on every rank (added 2026-10-19).
    fit = shared_fit(U; backend=backend) do
        build_fit(analytic_sampler(case.background, 0.0; δ=tofloat64(geom.h) / 8),
                  geom, spec; cont=cont, bounds=bounds, backend=backend)
    end
    target = target_cache(U)
    origins, spacings = state_positions(U, layout, backend)
    fill_target!(target, origins, spacings, geom, (fit, nothing), zero(T);
                 rate=rate)
    u = statevector(U)
    map_blocks!(fitted_state_kernel!, U, statearray(u, U), target.work,
                origins, spacings, case.background, geom, zero(T), zero(T),
                T(depth), blend, spec.fit_tilde)
    scatter!(U, u)
    return (bounds=bounds, fit=fit, target=target)
end

"""
    fill_holes_fitted_initial!(U, case, geom::HoleInteriors; cont = 1, depth = 0,
                               backend = CPU(), rate = false, blend = false)
        -> (; bounds, fit, target)

[`fill_fitted_initial!`](@ref) for several fitted holes (added in step H4): each
hole's target ranges and `cont` fit of the analytic data — the superposition —
in its own geometry, the cache filled hole by hole ([`fill_target!`](@ref)), and
the state the data outside every hole's offset surface and the acting hole's fit
inside it ([`fitted_state_kernel!`](@ref) on the composite). `bounds` and `fit`
are tuples, one per hole.
"""
function fill_holes_fitted_initial!(U::FieldSet{T,3}, case::GHCase{T},
                                    geom::HoleInteriors{K}; cont::Integer=1, depth=0,
                                    backend=get_backend(U.work), rate::Bool=false,
                                    blend::Bool=false, layout=nothing) where {T,K}
    specs = case.interior.specs
    bounds = ntuple(A -> specs[A].target_bounds !== nothing ?
                         _bounds_in(T, specs[A].target_bounds) :
                         derive_target_bounds(T, case.background, geom.holes[A]; t=0,
                                              L=specs[A].lmax_fit), Val(K))
    fit = Tuple(shared_fit(U; backend=backend) do
                    build_fit(analytic_sampler(case.background, 0.0;
                                               δ=tofloat64(geom.holes[A].h) / 8),
                              geom.holes[A], specs[A]; cont=cont, bounds=bounds[A],
                              backend=backend)
                end for A in 1:K)
    target = target_cache(U)
    origins, spacings = state_positions(U, layout, backend)
    fill_target!(target, origins, spacings, geom, ntuple(A -> (fit[A], nothing), Val(K)),
                 zero(T); rate=rate)
    u = statevector(U)
    map_blocks!(fitted_state_kernel!, U, statearray(u, U), target.work,
                origins, spacings, case.background, geom, zero(T), zero(T),
                T(depth), blend, specs[1].fit_tilde)
    scatter!(U, u)
    return (bounds=bounds, fit=fit, target=target)
end

"""
    adapt_fitted_initial_data!(U, ops, case, geometry; G, buffer, travel = 0,
                               maxpasses = 8, cont = 1, depth = 0,
                               backend = CPU())
        -> (schedule, passes, converged, geom)

`CODE.md`'s initial-data cycle for a tracked **`:fitted`** case, flagging on
the data the run will start from: on every pass the geometry is rebuilt on
the current mesh (`geometry(forest)`, the driver's `fitted_interior` of the
seed track), the case's initial data is filled on it by
[`fill_fitted_initial!`](@ref) — the analytic solution outside the offset
surface, the fit of it inside — the ghosts are filled with the `t = 0` hook,
the masked indicator ([`indicator_flags`](@ref), with the geometry's mask and
floor) flags, and `regrid!` rebuilds the mesh **without transferring**, until
the hierarchy stops changing. TreeAMR's `adapt_to_initial_data!` is this
loop for a coordinate callback; a `:fitted` case's data lives partly in a
cache that a callback cannot read, so the loop is written out here with the
same four calls in the same order.

**Why (added in step 8).** Step 8f's cycle chose a `:fitted` case's mesh on
the analytic `:damped` data of the same geometry and refused a chart whose
analytic core surface meets its singular set — G5's own, harmonic Kerr at
`a = 7/10`, where there is then nothing to flag on. The indicator is masked
inside the offset surface, so outside it the two data are the same analytic
solution and flag the same blocks; what this cycle adds is that the one
point of Löhner's stencil that reaches inside reads the fit, which is finite
on every chart, rather than the core rule's analytic data, which is not.
The returned `geom` is the geometry of the mesh the cycle settled at; the
state in `U` is that mesh's initial data.

`buffer` and `travel` are the driver's: the travelling margin, applied
inside the indicator (so `regrid!` gets `buffer = 0`), and the distance the
level floor is widened by.
"""
function adapt_fitted_initial_data!(U::FieldSet{T,3}, ops, case::GHCase{T},
                                    geometry; G::Integer, buffer::Integer,
                                    travel=zero(T), maxpasses::Integer=8,
                                    cont::Integer=1, depth=0,
                                    backend=get_backend(U.work),
                                    blend::Bool=false, layout=nothing) where {T}
    forest = U.forest
    # On the ball (added 2026-12-02) the hook is the sphere's, the schedule goes
    # through the atlas, and the indicator is the cube's ([`indicator_flags`]).
    boundary = layout === nothing ? dirichlet(case, zero(T)) :
               ball_dirichlet(layout, case, zero(T))
    fill!(fs, sched) = boundary === nothing ? fill_ghosts!(fs, sched) :
                       fill_ghosts!(fs, sched; boundary=boundary)
    schedule = GhostSchedule(U, ops; atlas=layout)
    geom = geometry(forest)
    fill_fitted_initial!(U, case, geom; cont=cont, depth=depth,
                         backend=backend, blend=blend, layout=layout)
    for pass in 1:maxpasses
        fill!(U, schedule)
        flags = indicator_flags(U, case, zero(T); G=G, buffer=buffer,
                                interior=geom, travel=travel, layout=layout,
                                schedule=layout === nothing ? nothing :
                                         schedule).flags
        changed = boundary === nothing ?
                  regrid!(forest, U => schedule; flags=flags, buffer=0,
                          transfer=false) :
                  regrid!(forest, U => schedule; flags=flags, buffer=0,
                          boundary=boundary, transfer=false)
        schedule = GhostSchedule(U, ops; atlas=layout)
        geom = geometry(forest)
        fill_fitted_initial!(U, case, geom; cont=cont, depth=depth,
                             backend=backend, blend=blend, layout=layout)
        changed || return (schedule, pass, true, geom)
    end
    return (schedule, Int(maxpasses), false, geom)
end

# The distance from the indicator's centroid to the hole's analytic center
# at this time — `CODE.md`'s "the refinement centroid against the analytic
# center", which G5 asks to stay within a few finest spacings. A case with
# no hole measures it against the origin, which is where its `HoleCenter`
# already is.
function centroid_offset(case::GHCase{T}, t, centroid) where {T}
    c = center_at(case.center, T(t))
    return sqrt(sum(abs2, SVector{3,T}(centroid) - c))
end


# The horizon rows of one record entry: the find at `t` when this is a
# `k`-th chunk and the case asks for one, and a row of `nothing` otherwise.
# `CODE.md`'s analysis table, "every `k`-th chunk, `k` a case parameter".
#
# **The find is caught (proposed in step 7).** The horizon is a
# *diagnostic* — nothing in the evolution reads it — and a diagnostic that
# ends a run is worse than one that says it failed: the interpolating
# provider throws by design where a query reaches the layer, and a flow
# that wanders inward for one chunk would otherwise take the whole run and
# its record with it. What the record holds instead is
# `horizon_success = false` and the message in `horizon_note`, beside the
# chunk it happened at, and a test asserts on `horizon_success` rather than
# on the absence of an exception.
#
# **A tracked run passes three more things (step 8d)**: `force`, the
# lapse-collapse trigger, which runs the find whatever the cadence; `origin`
# and `center`, the tracked center predicted to `t`, which the find starts
# from and measures its radii from; and `find`, the function called — the
# finder, or a test's wrapper around it. The row also carries the radii about
# the found origin and the finder's grid, which the track is updated from and
# the record does not keep.
function horizon_row(p::GHProblem{T}, u, t, seed, index; force::Bool=false,
                     origin=nothing, center=nothing,
                     find=find_gh_horizon) where {T}
    empty = (success=nothing, origin=nothing, center_offset=nothing,
             r_min=nothing, r_mean=nothing, r_max=nothing, area=nothing,
             M_irr=nothing, J=nothing, spin_axis=nothing, M_ch=nothing,
             hlm=nothing, note=nothing, origin_r_min=nothing,
             origin_r_max=nothing, grid=nothing, H_norm=nothing)
    hz = p.case.horizon
    hz === nothing && return empty
    force || (hz.every > 0 && iszero(mod(index, hz.every))) || return empty
    out = try
        find(p, u, t; N=hz.N,
             r_seed=iszero(hz.r_seed) ? nothing : tofloat64(hz.r_seed),
             origin=origin, center=center, hlm=seed, spin=hz.spin,
             unif_tol=hz.unif_tol, atol=hz.atol, maxiters=hz.maxiters,
             verbosity=hz.verbosity)
    catch e
        e isa InterruptException && rethrow()
        return merge(empty, (success=false,
                             note=first(split(sprint(showerror, e), '\n'))))
    end
    return (success=out.success, origin=Tuple(out.origin),
            center_offset=out.center_offset, r_min=out.r_min,
            r_mean=out.r_mean, r_max=out.r_max, area=out.area,
            M_irr=out.M_irr, J=out.J, spin_axis=Tuple(out.spin_axis),
            M_ch=out.M_ch, hlm=out.hlm, note=nothing,
            origin_r_min=out.origin_r_min, origin_r_max=out.origin_r_max,
            grid=out.grid, H_norm=get(out, :H_norm, nothing))
end

"""
    default_relaxation_rate(case::GHCase) -> T

The layer's relaxation rate when [`evolve!`](@ref) is given no rate keyword:
**`ρ_max = 4/M`**, `M` the hole's mass parameter ([`hole_mass`](@ref) of the
case's background), in the case's own units and type. This is the one place
the `4` is written.

**Why a physical rate and not the grid rate `1/dt` (decided 2026-09-23, step
8c′, on step 8c's measurement).** `ρ_max · dt = 1` — step 5's default —
relaxes by a factor `e` per step, which on the suite's fixture at
`cfl = 1/5` is about `107/M` against the hole's surface gravity
`κ = 1/(4M)`: with the quintic ramp it is `37/M` two cells inside `r_1`, so
the layer is a **paste two cells deep** with a two-cell transition. A
target that is not an exact solution, pinned that hard that close to the
evolved stencils, is a kink the compact second derivative turns into an
`O(1)` right-hand-side error, and every inexact target step 8c tried ended
its run at the grid rate on every ramp up to 8 cells; at `4/M` on a ramp of
at least `4G` cells the same targets leave the exterior where the exact one
leaves it. Even on the **exact** target, where the paste survives, it ends
a `50 M` run with six times the error: the shell's `C_a` L2 `0.181`
against `0.029` on the fixture's own layer (`CODE.md`, "The layer for an
inexact target"). `4/M` is `16 κ`, and it is fast: the layer forgets a
perturbation in `M/4`. The grid rate stays available as `ρ_max_factor`.

It asks the background for its mass and nothing else, so a case whose
background has none is refused by `hole_mass`, by name.
"""
default_relaxation_rate(case::GHCase{T}) where {T} =
    _spec_rate(case.interior, T) > 0 ? _spec_rate(case.interior, T) :
    T(4) / _case_mass(case)

# A tracked case may state its own default rate (step 8d); `0` is the rule.
_spec_rate(int, ::Type{T}) where {T} = zero(T)
_spec_rate(spec::Union{FittedSpec,TrackedSpec}, ::Type{T}) where {T} = T(spec.ρ_max)
# Several holes (step B3): the first hole's stated rate, which `scaled_spec`
# states alike for an equal-mass pair.
_spec_rate(spec::HolesSpec, ::Type{T}) where {T} = T(spec.specs[1].ρ_max)

# A hole's cap on the interval between finds: a tracked target's, and none for a
# fitted hole (step H4), whose finds are the cadence's.
_max_interval(s::TrackedSpec) = s.max_interval
_max_interval(s::FittedSpec{T}) where {T} = zero(T)

# The mass the default rate is stated in: the hole's, and for several holes the
# lightest's — `4/M_A`, `8/M` for an equal-mass pair of total mass one (proposed
# in step B3; per-hole rates for unequal masses are not built).
_case_mass(case::GHCase{T}) where {T} =
    case.interior isa HolesSpec ? minimum(h -> h.mass, case.holes) :
    T(hole_mass(case.background))

# The interior the kernel sees this chunk: the case's radii and variant at
# `ρ_max = factor/dt`, or at the fixed rate where one is given — the
# default `4/M` is one (step 8c′). `nothing` stays `nothing`.
#
# **The guard `fixed · dt ≤ 1` at the default (checked in step 8c′).** On
# every hole the suite evolves the default is a twenty-eighth to an
# eleventh of the grid rate — `4/M · dt`, over the chunks and the `t = 0`
# row, is `0.040–0.047` on the fixture at `h = 5/64`, `cfl = 1/4`
# (`dt ≈ 0.01 M`), `0.036–0.037` at `N = 10`, `0.057–0.062` at its coarsest
# `N = 6`, and `0.067–0.092` on the refinement's fixture at `h = 5/32`, both
# of its runs — so the guard never fires on a mesh that resolves a hole, and
# when it does, the step is longer than `M/4` and the refusal says the mesh,
# not the rate, is what is wrong.
chunk_interior(case::GHCase, dt, factor) = chunk_interior(case, dt, factor,
                                                          nothing)

function chunk_interior(case::GHCase, dt, factor, fixed; default::Bool=false,
                        interior=case.interior)
    # `interior` is the geometry this chunk runs on: the case's own sphere, or
    # a tracked case's geometry built from the track (step 8d).
    interior === nothing && return nothing
    fixed === nothing &&
        return _check_core_rate(with_ρ_max(interior, factor / dt), dt)
    fixed * dt ≤ 1 || throw(ArgumentError(default ?
        "the default relaxation rate ρ_max = 4/M = $fixed is above this " *
        "chunk's grid rate 1/dt = $(1 / dt): the step is longer than a " *
        "quarter of the hole's mass, so the mesh does not resolve the time " *
        "scale the default is stated in. Refine the mesh around the hole, or " *
        "pass ρ_max_factor for a grid rate or a lower ρ_max_fixed." :
        "the fixed relaxation rate ρ_max = $fixed is above this chunk's grid " *
        "rate 1/dt = $(1 / dt): a fixed rate is the physical alternative to " *
        "the grid rate ρ_max · dt = 1, and one above it relaxes harder than " *
        "a paste, up to RK4's real-axis limit of 2.79/dt — which a run then " *
        "finds as a blow-up in the layer. Lower ρ_max_fixed, or pass " *
        "ρ_max_factor for a grid rate."))
    return _check_core_rate(with_ρ_max(interior, fixed), dt)
end

# A moving `:damped` core relaxes at `core_rate`, `max(ρ_max, κ |v|/r_0)`
# (amended 2026-10-22), and where the second term is the larger the same
# guard holds for it: `ρ dt ≤ 1`.
function _check_core_rate(c::HoleInteriors, dt)
    foreach(h -> _check_core_rate(h, dt), c.holes)
    return c
end

function _check_core_rate(int, dt)
    (int isa Interior && core_follows(int)) || return int
    ρc = core_rate(int)
    (ρc == int.ρ_max || ρc * dt ≤ 1) || throw(ArgumentError(
        "the moving :damped core relaxes at $CORE_TRANSIT_EFOLDS |v|/r_0 = $ρc, " *
        "above this chunk's grid rate 1/dt = $(1 / dt): the hole crosses its " *
        "core radius r_0 = $(int.r_0) in fewer than $CORE_TRANSIT_EFOLDS steps, " *
        "so the core cannot relax the jump of its target where the center's " *
        "path crosses a point before it releases that point into the layer " *
        "(core_rate). Refine the mesh around the hole, or widen the core."))
    return int
end

# What the record reports as this chunk's relaxation rate.
interior_ρ_max(::Nothing) = 0
interior_ρ_max(int::Interior) = int.ρ_max
interior_ρ_max(int::FittedInterior) = int.ρ_max
interior_ρ_max(c::HoleInteriors) = interior_ρ_max(c.holes[1])

"""
    discrete_gradient_momentum!(U::FieldSet, case::GHCase, t, q, schedule)

GHSO2's **discrete-gradient `Π` post-pass**: recompute `Π` from the
*differenced* spatial gradients of `h` rather than from the background's
analytic ones, so that a static solution has `∂_t g = 0` to roundoff rather
than to truncation order.

`CODE.md`, "Initial data and backgrounds", keeps this as an option after
the initial-data cycle converges and asks G4 to measure whether it changes
a hole's stationarity visibly **(predicted: not beyond the first chunk)**.
The relation inverted is the first evolution equation,

    ∂_t g_ab = β^i ∂_i g_ab + (α/√γ) Π_ab ,

with `∂_t g` the background's analytic value: `Π = (√γ/α)(∂_t g − β^i D_i
h)` with `D_i` the scheme's own first-derivative operator. Where the
background is static the first term is zero and this is exactly "the
momentum that makes the discrete right-hand side vanish".

It fills ghosts first, because `D_i` reaches `q/2` points past the owned
range, and it writes the state — which is legitimate here and only here:
this runs on the initial data, before the integrator exists.
"""
function discrete_gradient_momentum!(U::FieldSet{T,3}, case::GHCase{T}, t,
                                     q::Integer, schedule;
                                     interior=case.interior) where {T}
    interior isa Union{FittedSpec,TrackedSpec} && throw(ArgumentError(
        "the Π post-pass applies the core rule, which on a tracked case needs " *
        "the geometry: pass `interior = fitted_interior(…)` (step 8d) or " *
        "`tracked_interior(…)` (step B2)."))
    case.gauge_momentum === Val(true) && throw(ArgumentError(
        "the Π post-pass writes the background's own ∂_t g, and this case's momentum " *
        "is the gauge's (momentum = :gauge): it would undo C_a = 0."))
    boundary = dirichlet(case, t)
    if boundary === nothing
        fill_ghosts!(U, schedule)
    else
        fill_ghosts!(U, schedule; boundary=boundary)
    end
    origins = to_backend(get_backend(U.work), block_corners(U.forest, T))
    spacings = to_backend(get_backend(U.work), block_spacings(U.forest, T))
    map_blocks!(discrete_momentum_kernel!, U, U.work, origins, spacings,
                case.background, interior, T(t), Val(U.G), Val(Int(q)))
    return U
end

@kernel function discrete_momentum_kernel!(work, @Const(origins),
                                           @Const(spacings), bg, interior, t,
                                           ::Val{G}, ::Val{q}) where {G,q}
    I = @index(Global, NTuple)
    b = I[4]
    T = eltype(work)
    inv_h = inv(spacings[b])
    w1 = derivative_weights(T, Val(q), Val(1))
    st, sv, sb = work_strides(work)
    var = 1 + (b - 1) * sb +
          (I[1] + G[1] - 1) * st[1] + (I[2] + G[2] - 1) * st[2] +
          (I[3] + G[3] - 1) * st[3]

    hv = SVector{NC,T}(ntuple(v -> (@inbounds work[var + (v - 1) * sv]),
                              Val(NC)))
    ∂h = ntuple(Val(3)) do d
        inv_h * SVector{NC,T}(ntuple(Val(NC)) do v
            axis_stencil(w1, work, var + (v - 1) * sv, st[d])
        end)
    end
    _, _, α, β, _, sqrtγ = metric_quantities(_sym4(hv))

    x = point_position(origins, spacings, b, I)
    xe = core_position(interior, t, x)
    D = T
    g, dg = dmetric(bg, SVector{4,D}(D(t), xe[1], xe[2], xe[3]))
    ∂ₜg = pack_sym(SMatrix{4,4,D}(dg[a, c, 1] for a in 1:4, c in 1:4))
    Π = (sqrtγ / α) * (∂ₜg - β[1] * ∂h[1] - β[2] * ∂h[2] - β[3] * ∂h[3])

    ntuple(Val(NC)) do v
        work[var + (NC + v - 1) * sv] = Π[v]
        nothing
    end
end

"""
    run_state(T; chunk, t, t_chunk, …) -> NamedTuple

The run state a checkpoint carries beside the forest and the state: everything
the loop carries from one chunk to the next, as TreeAMR's plain data
(`CODE.md`, "Checkpoint and restart"). One function for the two places a
checkpoint is written — after a chunk's row, and at the run's start when
`t_end = 0` (step S1) — so that what goes into the file is written once.
**Anything added to the loop's carried state goes in here**, and into the
restore branch of [`evolve!`](@ref), or restarts silently stop being the run.
"""
function run_state(::Type{T}; chunk, t, t_chunk, nsteps, nregrids, nresamples, passes,
                   converged, λ_initial, growth, ρ_chunk, tr, tr_chunk, sample_t,
                   sample_track, fits, tbounds, fit_initial, hfit, binary, hlm_seed,
                   trigger_pending, hole_offsets, rollon_t0, acc, fit_cost,
                   records, common_state=nothing, merged_state=nothing,
                   extraction=nothing) where {T}
    return (; chunk, t=plain_reals(T(t)), t_chunk=plain_reals(T(t_chunk)),
            nsteps, nregrids, nresamples, passes, converged,
            lambda_initial=plain_reals(T(λ_initial)),
            growth=plain_reals(T(growth)),
            rho_chunk=plain_reals(T(ρ_chunk)),
            track=to_plain(tr; path="run.track"),
            track_chunk=to_plain(tr_chunk; path="run.track_chunk"),
            sample_t=plain_reals(T(sample_t)),
            sample_track=to_plain(sample_track; path="run.sample_track"),
            fits=fits === nothing ? nothing :
                 hfit ? Tuple((to_plain(f[1]; path="run.fits[A][1]"),
                               to_plain(f[2]; path="run.fits[A][2]"))
                              for f in fits) :
                 (to_plain(fits[1]; path="run.fits[1]"),
                  to_plain(fits[2]; path="run.fits[2]")),
            target_bounds=hfit ?
                          Tuple(to_plain(b; path="run.target_bounds")
                                for b in tbounds) :
                          to_plain(tbounds; path="run.target_bounds"),
            fit_initial=hfit ?
                        Tuple(to_plain(f; path="run.fit_initial")
                              for f in fit_initial) :
                        to_plain(fit_initial; path="run.fit_initial"),
            hlm_seed=binary ? Tuple(hlm_seed) : hlm_seed, trigger_pending,
            (binary ? (; hole_offsets=Tuple(to_plain(δ) for δ in hole_offsets),
                       rollon_t0=plain_reals(T(rollon_t0))) :
             (;))...,
            bounds=to_plain(acc; path="run.bounds"),
            fit_cost, records=Tuple(records),
            # The common horizon's state (step B7), where the run looks for one.
            (common_state === nothing ? (;) : (; common=common_state))...,
            # The handover's (step B7), once it has happened.
            (merged_state === nothing ? (;) :
             (; merged=(t=plain_reals(T(merged_state.t)),
                        retired=to_plain(merged_state.retired; path="run.merged.retired"),
                        rate=plain_reals(T(merged_state.rate)),
                        h=plain_reals(T(merged_state.h)))))...,
            # The extraction's (step B6): up to when each file is valid, and the
            # running integrals.
            (extraction === nothing ? (;) : (; extraction))...)
end
