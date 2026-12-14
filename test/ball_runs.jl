# Step B5's runs on the cube and the shells, one run per call: the Teukolsky
# wave through every glue and off the outer sphere, and random data on flat
# space. `CODE.md`, "The cube and the shells"; `PLAN.md`, step B5's acceptance.
#
#     julia --project=. --threads=4 test/ball_runs.jl case=teukolsky N=8 t_end=1 out=out/b5
#
# Options, `key=value`:
#
# - `case`: `teukolsky` (the wave; its error is against the wave) or `noise`
#   (uniform random data of size `noise` at every point the state holds, on flat
#   space; its "error" is the state itself);
# - the ball: `Lc` (1), `Rm` (5/2), `R1` (4), `roots` (`2,1,1`: the cube's per
#   side, the inner and the outer shells' radial), `N` (8), `q` (4);
#   `grading=Rg,β` (none; added 2026-12-13): the outer shells' radius uniform out
#   to about `Rg` and growing by `e^β` a root beyond (TreeMultiPatch 0.1.4);
# - the wave: `a` (`1e-6`), `width` (2), `center` (`0,0,0`: the wave's origin,
#   displaced by `SpacetimeMetrics.translate`, so that a wave off the ball's
#   centre carries higher multipoles about it); the noise: `noise` (`1e-6`),
#   `seed` (1);
# - the cube's middle one level finer: `fine` (0, none; else the half-width
#   inside which the cube's root blocks are refined once);
# - the run: `t_end` (1), `chunk` (`1/4`, the analysis cadence), `cfl` (`1/4`),
#   `eps_KO` (`1/2`), `gamma0` (1), `frozen` (0: the exact wave on the outer
#   sphere at every time; 1: the data at `t = 0`, `CODE.md`'s option 1);
# - where it runs (added 2026-12-09): `backend=cpu|cuda`, from an environment
#   with CUDA added (not the package's);
# - output: `out` (a directory for `records.csv` and `simwatch.toml`), `group`
#   (the SimWatch group), `name`;
# - restarts, SimLaunch's contract (its `SPEC.md`, "Restarts"): `checkpoint`
#   (a directory: every chunk writes `ck.jls` there, through a temporary name),
#   `restart_from` (an earlier job's checkpoint directory, read only), and
#   `walltime` (seconds: a run that would pass it stops after a chunk with its
#   checkpoint written and exit code 3). A run continues from `restart_from`, or
#   else from its own `checkpoint` directory, and a finished run starts nothing.
#
# Each chunk prints and records the time, the `√g`-weighted L2 and the L∞ of
# `|u − u_exact|` (over the twenty components) in the cube, the inner shells,
# the outer shells and the ball, and the wall time.
#
# And in radial bins (added 2026-12-08, for the far field's resolution, the
# angular resolution and the jump at the cube's face; `bins`, the edges, default
# every `bin_width` (4) from 0 to `R1`), into `bins.csv` with a line per bin and
# chunk: the wave's own size `|u_exact|` (the state is `g − η` and `Π`), the error relative to it, and
# that error split against the exact wave into its part along the wave
# (`inphase`, `⟨e, w⟩/⟨w, w⟩`: an amplitude error) and the rest (`quad`: to
# first order a phase error), all `√g`-weighted over the bin. Where the wave is
# zero (`case=noise`) the error's own L2 is the number to read.

using Printf: @printf, @sprintf
using Random: Xoshiro
using Serialization: serialize, deserialize
using SpacetimeMetrics: Minkowski, translate
using StaticArrays: SVector
using TreeAMR
using TreeGeneralizedHarmonic
using TreeGeneralizedHarmonic: DIAG_ERR
const TMP = TreeGeneralizedHarmonic.TreeMultiPatch

const OPTS = Dict(split(a, "="; limit=2) for a in ARGS if occursin('=', a))
opt(k, d) = get(OPTS, k, d)
numval(v) = occursin('/', v) ? (let (a, b) = split(v, "/")
                                   parse(Int, a) // parse(Int, b)
                               end) : parse(Float64, v)
num(k, d) = (v = opt(k, nothing); v === nothing ? d : numval(v))

const T = Float64
casename = opt("case", "teukolsky")
casename in ("teukolsky", "noise") ||
    error("case=$casename: the cases are teukolsky and noise")
N = parse(Int, opt("N", "8"))
q = parse(Int, opt("q", "4"))
roots = Tuple(parse.(Int, split(opt("roots", "2,1,1"), ",")))
Lc, Rm, R1 = T(num("Lc", 1)), T(num("Rm", 5 // 2)), T(num("R1", 4))
t_end = T(num("t_end", 1))
chunk = T(num("chunk", 1 // 4))
cfl = T(num("cfl", 1 // 4))
ε_KO = T(num("eps_KO", 1 // 2))
γ0 = T(num("gamma0", 1))
frozen = opt("frozen", "0") == "1"
outdir = opt("out", nothing)
ckdir = opt("checkpoint", nothing)
fromdir = opt("restart_from", nothing)
walltime = num("walltime", Inf)
# `cpu`, `cuda` or `amdgpu` (`bench/script_backend.jl`).
include(joinpath(@__DIR__, "..", "bench", "script_backend.jl"))
ondevice = opt("backend", "cpu") != "cpu"
backend = script_backend(opt("backend", "cpu"))

grading = haskey(OPTS, "grading") ? Tuple(T.(numval.(split(OPTS["grading"], ",")))) :
          nothing
layout = TMP.ThirteenPatchBall{T}(Lc, Rm, R1, roots; grading=grading)
center = T.(numval.(split(opt("center", "0,0,0"), ",")))
wave = TeukolskyWave(T; amplitude=num("a", 1e-6), width=num("width", 2))
bg = casename == "teukolsky" ?
     (iszero(center) ? wave : translate(wave, SVector{4,T}(0, center...))) : Minkowski()
case = ball_case(T, bg; layout=layout, ε_KO=ε_KO, γ0=γ0, γ2=zero(T))
# `fine=<w>` (added 2026-12-08): the cube's root blocks inside `|x|∞ < w` one
# level finer, so that its outer ring — the face, the shells' angular spacing —
# is coarser than its middle, as a binary's cube with its refinement is. The
# problem is then `ball_problem`'s, built on that forest; a refined block that
# TreeAMR's regrid would keep at its level for the glue is refused.
fine = T(num("fine", 0))
p = if fine > 0
    G = TreeGeneralizedHarmonic
    forest = TMP.layout_forest(T, layout; N=N)
    targets = filter(forest.leaves) do k
        patch(forest, k) == 1 || return false
        ext = block_extent(T, forest, k)
        corners = (TreeAMR.chart_map(layout, SVector(ext[1][i], ext[2][j], ext[3][l]), 1)
                   for i in 1:2, j in 1:2, l in 1:2)
        all(c -> maximum(abs, c) ≤ fine * (1 + sqrt(eps(T))), corners)
    end
    isempty(targets) && error("fine=$fine: no root block of the cube lies inside it")
    refine!(forest, targets)
    balance!(forest)
    U = FieldSet{T}(forest, 2G.NC; G=q ÷ 2 + 1, centering=vertexcentered(3),
                    glue=:interpolate, parity=G.state_parity(forest),
                    rotation=G.state_rotation(forest), halfturn=G.state_halfturn(forest),
                    backend=backend)
    ops = Operators(prolongation=q + 2, restriction=q + 2, glue=q + 2)
    schedule = GhostSchedule(U, ops; atlas=layout)
    kept = G.glue_kept(U, schedule)
    bad = count(b -> kept[b] && level(forest.leaves[blockrange(forest)[b]]) > 0,
                1:nblocks(U))
    bad == 0 || error("fine=$fine refines $bad blocks that the glue keeps at the " *
                      "root level: TreeAMR's regrid would not, so this is not a mesh a " *
                      "run with holes could have")
    G.GHProblem(U, schedule, case; q=q, layout=layout, frozen=frozen)
else
    ball_problem(T, case, layout; N=N, q=q, frozen=frozen, backend=backend)
end
u = statevector(p.U)
TreeGeneralizedHarmonic.initial_state!(u, p, zero(T))
if casename == "noise"
    A = T(num("noise", 1e-6))
    rng = Xoshiro(parse(Int, opt("seed", "1")))
    copyto!(u, A .* (2 .* rand(rng, T, length(u)) .- 1))
    # One draw per entry gives the copies of a shared point different values
    # (TreeAMR 0.3, closed blocks); settling makes them one, the mean across a
    # glue, before the first step.
    TreeGeneralizedHarmonic.settle!(p, u, zero(T))
end
dt0 = gh_dt(p, u; cfl=cfl)

# The checkpoint: the time, the step and the state, on this run's mesh, which
# never changes (no regrid on the ball yet).
function read_checkpoint()
    for d in (fromdir, ckdir)
        d === nothing && continue
        f = joinpath(d, "ck.jls")
        isfile(f) && return open(deserialize, f)
    end
    return nothing
end
function write_checkpoint(t)
    ckdir === nothing && return nothing
    mkpath(ckdir)
    f = joinpath(ckdir, "ck.jls")
    open(io -> serialize(io, (; t, dt0, N, roots, casename, u=Array(u))), f * ".tmp", "w")
    mv(f * ".tmp", f; force=true)
    return nothing
end
ck = read_checkpoint()
t_start = zero(T)
if ck !== nothing
    (ck.N, ck.roots, ck.casename) == (N, roots, casename) ||
        error("the checkpoint is of another run: N = $(ck.N), roots = $(ck.roots), " *
              "case = $(ck.casename)")
    length(ck.u) == length(u) || error("the checkpoint's state has $(length(ck.u)) " *
                                       "entries and this run's $(length(u))")
    copyto!(u, ck.u)
    dt0 = ck.dt0
    t_start = ck.t
    if t_start ≥ t_end - chunk / 1000
        @info "nothing left to run: the checkpoint is at t = $t_start, t_end = $t_end"
        write_checkpoint(t_start)
        exit(0)
    end
end
npoints = statelength(p.U) ÷ p.U.nvars
@printf("ball %s: Lc=%g Rm=%g R1=%g roots=%s grading=%s N=%d, %d blocks, %d points, dt=%.4g, frozen=%s, %s\n",
        casename, Lc, Rm, R1, string(roots), string(grading), N, nblocks(p.U), npoints, dt0, frozen,
        nameof(typeof(backend)))

regions = (("cube", 1:1), ("inner", 2:7), ("outer", 8:13), ("ball", 1:13))

# The radial bins: each point counted once (`primaries`), at its physical radius
# through the atlas (its patch the block's `tag`), weighted by its physical volume
# `√g h³`, against the exact state there. The state is `(g − η, Π)`, so flat space
# is zero and the exact state is the wave itself.
bin_edges = haskey(OPTS, "bins") ? T.(numval.(split(OPTS["bins"], ","))) :
            collect(zero(T):T(num("bin_width", 4)):R1)
last(bin_edges) < R1 && push!(bin_edges, R1)
const NB = length(bin_edges) - 1
wbin(::Type{S}) where {S} = (vol=TreeAMR.Sum(zero(S)), ww=TreeAMR.Sum(zero(S)),
                             ew=TreeAMR.Sum(zero(S)), ee=TreeAMR.Sum(zero(S)),
                             emax=TreeAMR.Max(zero(S)), wmax=TreeAMR.Max(zero(S)))
struct WaveBins{L,E,B,S}
    layout::L
    edges::E
    bg::B
    t::S
end
@inline function (f::WaveBins)(acc, q)
    x = TreeAMR.chart_map(f.layout, q.x, q.tag)
    r = sqrt(x[1] * x[1] + x[2] * x[2] + x[3] * x[3])
    k = sum(ntuple(i -> (f.edges[i] ≤ r) & (r < f.edges[i + 1]) ? i : 0, Val(NB)); init=0)
    k == 0 && return acc
    w = TMP.volume_element(f.layout, q.x, q.tag) * q.h^3
    ex = TreeGeneralizedHarmonic.state_tuple(f.bg, f.t, SVector{3}(x[1], x[2], x[3]))
    ww = ew = ee = zero(w)
    emax = wmax = zero(w)
    for v in 1:20
        wv = ex[v]
        ev = q.u[v] - ex[v]
        ww += wv * wv
        ew += ev * wv
        ee += ev * ev
        emax = max(emax, abs(ev))
        wmax = max(wmax, abs(wv))
    end
    return TreeAMR.addto(acc, k, (vol=TreeAMR.Sum(w), ww=TreeAMR.Sum(w * ww),
                                  ew=TreeAMR.Sum(w * ew), ee=TreeAMR.Sum(w * ee),
                                  emax=TreeAMR.Max(emax), wmax=TreeAMR.Max(wmax)))
end
function wave_bins(t)
    scatter!(p.U, u)
    fo = p.U.forest
    init = ntuple(_ -> wbin(T), Val(NB))
    bins = mesh_fold(WaveBins(layout, Tuple(bin_edges), bg, t), TreeAMR.combine, init,
                     p.U; vars=1:20, tag=k -> Int(TreeAMR.patch(fo, k)), primaries=true)
    return map(bins) do b
        vol, ww, ew, ee = b.vol.value, b.ww.value, b.ew.value, b.ee.value
        amp = vol > 0 ? sqrt(ww / vol) : zero(T)
        err = vol > 0 ? sqrt(ee / vol) : zero(T)
        rel = ww > 0 ? sqrt(ee / ww) : T(NaN)
        inphase = ww > 0 ? ew / ww : T(NaN)
        quad = ww > 0 ? sqrt(max(zero(T), ee / ww - inphase^2)) : T(NaN)
        (; amp, err, rel, inphase, quad, emax=b.emax.value, wmax=b.wmax.value)
    end
end
bins_csv = outdir === nothing ? nothing : joinpath(outdir, "bins.csv")
header = "t," * join(["err_l2_$(r[1]),err_linf_$(r[1])" for r in regions], ",") *
         ",walltime"
sw = nothing
csv = nothing
if outdir !== nothing
    mkpath(outdir)
    csv = joinpath(outdir, "records.csv")
    open(io -> println(io, header), csv, "w")
    open(io -> println(io, "t,r_lo,r_hi,amp_l2,err_l2,rel,inphase,quad,err_linf,amp_linf"),
         bins_csv, "w")
    # Under SimLaunch the status goes where its job merges it into the run's.
    swdir = get(ENV, "SIMLAUNCH_SIMWATCH_DIR", outdir)
    sw = SimWatchWriter(swdir; name=opt("name", basename(abspath(outdir))),
                        code="TreeGeneralizedHarmonic", group=opt("group", nothing),
                        summary=[(key="error.ball_l2", label="err"),
                                 (key="error.cube_l2", label="cube"),
                                 (key="error.outer_l2", label="outer")])
    simwatch_update!(sw; force=true, status="starting", time=Float64(t_start),
                     time_end=Float64(t_end),
                     message="building the ball and compiling",
                     extra=Dict("setup" => Dict("case" => casename, "N" => N,
                                                "roots" => collect(roots),
                                                "Lc" => Lc, "Rm" => Rm, "R1" => R1,
                                                "grading" => string(grading),
                                                "frozen" => frozen, "cfl" => cfl,
                                                "eps_KO" => ε_KO,
                                                "points" => npoints,
                                                "options" => join(ARGS, " "))))
end

function record(t, wall)
    ball_error!(p, u, t)
    rows = [ball_norms(p, DIAG_ERR; patches=r[2]) for r in regions]
    line = @sprintf("%.6g", t) * "," *
           join([@sprintf("%.6e,%.6e", r.l2, r.linf) for r in rows], ",") *
           @sprintf(",%.3f", wall)
    println(line)
    csv === nothing || open(io -> println(io, line), csv, "a")
    bs = wave_bins(t)
    println("  by r: ", join((@sprintf("[%g,%g) %.2e %.2e", bin_edges[i], bin_edges[i + 1],
                                       bs[i].amp, bs[i].rel) for i in 1:NB), "  "))
    if bins_csv !== nothing
        open(bins_csv, "a") do io
            for i in 1:NB
                b = bs[i]
                @printf(io, "%.6g,%g,%g,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e\n", t,
                        bin_edges[i], bin_edges[i + 1], b.amp, b.err, b.rel, b.inphase,
                        b.quad, b.emax, b.wmax)
            end
        end
    end
    if sw !== nothing
        hist = Dict("error.$(regions[i][1])_l2" => rows[i].l2 for i in eachindex(rows))
        simwatch_update!(sw; time=Float64(t), time_end=Float64(t_end), history=hist)
    end
    return rows
end

println(header)
wall0 = time()
t = t_start
t_start > 0 && @printf("continuing from t = %g\n", t_start)
record(t, 0.0)
status = "finished"
last_chunk = 0.0
try
    while t < t_end - chunk / 1000
        # Stop before a chunk that would pass the walltime, as SimLaunch's
        # contract asks: the checkpoint is the last chunk's, written below.
        if time() - wall0 + 1.2 * last_chunk > walltime
            global status = "stopped"
            break
        end
        c0 = time()
        t1 = min(t + chunk, t_end)
        gh_solve(p, u, (t, t1); dt=dt0, alias_u0=true)
        global t = t1
        rows = record(t, time() - wall0)
        all(r -> isfinite(r.l2), rows) || error("the state is not finite at t = $t")
        write_checkpoint(t)
        global last_chunk = time() - c0
    end
catch err
    global status = "failed"
    sw === nothing || simwatch_finish!(sw; status="failed", message=sprint(showerror, err))
    rethrow()
end
if status == "stopped"
    write_checkpoint(t)
    sw === nothing || simwatch_update!(sw; force=true, status="stopped", time=Float64(t),
                                       time_end=Float64(t_end),
                                       message="stopped at the walltime; continues from the checkpoint")
    @printf("stopped at t = %g before the walltime (%g s); continue from the checkpoint\n",
            t, walltime)
    exit(3)
end
sw === nothing || simwatch_finish!(sw; status=status, time=Float64(t),
                                   time_end=Float64(t_end))
