# A pair of holes on the ball, whole or reduced by a symmetry (step B4's part 2,
# added 2026-12-08), one run per call: the seam crossing — hole 1 crossing the
# half turn's cut `x = 0` and its image crossing with it — tracked through the
# crossing, and the same pair on the full ball as its control. `CODE.md`, "The
# symmetric domains"; `PLAN.md`, step B4.
#
#     julia --project=. --threads=4 test/ball_pair_runs.jl symmetry=half_bitant t_end=1/4
#
# Options, `key=value`:
#
# - `symmetry`: a reduction (`half_bitant`, `octant`, …) or `none`, the full ball;
# - `case`: `seam` (default: two unit Kerr-Schild holes at `(∓x0, ±y0, 0)` moving
#   at `(±v, 0, 0)`, each accelerating toward the other as Newton says, so that
#   hole 1 crosses `x = 0` at `t = x0/v`; the half turn carries each onto the
#   other) or `headon` (at rest at `z = ±d/2`, the octant's);
#   `x0` (1), `y0` (3), `v` (`1/5`), `d` (6);
# - the ball: `Lc` (5), `Rm` (11), `R1` (15), `roots` (`10,3,1`: the cube at
#   `2Lc/(10·8) = 1/8`, the inner shells at radial `1/4` and the outer at `1/2` at
#   `N = 8`, the outer sphere beyond the holes' reach: `CODE.md`, "A hole in the
#   cube"), `N` (8);
# - the run: `t_end` (9), `chunk` (`1/4`), `q` (2), `cfl` (`1/4`);
# - where it runs (added 2026-12-09): `backend=cpu|cuda`, `mpi=true` (the forest
#   over `MPI.COMM_WORLD`, one GPU a rank on a device) and `deviceaware=true`
#   (device buffers handed to MPI), as `test/binary_runs.jl` has them; CUDA and
#   MPI come from the environment the run is started in, not the package's;
# - output: `out` (a directory for `records.csv`), written by rank 0.
#
# The layer is the brick suite's tracked one (`r_0 = 3/5`, `r_1 = 7/5`, margin 4) at
# `h = 1/8`, and the source is fed by the holes' seeds (`source_feed = :seed`), which
# a run that must reach its end passes (`CLAUDE.md`). Every row prints, as the run
# reaches it, each hole's find, track and horizon, and the constraints.

using Printf: @printf, @sprintf
using TreeAMR
using TreeGeneralizedHarmonic
const TMP = TreeGeneralizedHarmonic.TreeMultiPatch

const OPTS = Dict(split(a, "="; limit=2) for a in ARGS if occursin('=', a))
opt(k, d) = get(OPTS, k, d)
rat(v) = occursin('/', v) ? (let (a, b) = split(v, "/")
                                 parse(Int, a) // parse(Int, b)
                             end) : parse(Float64, v)
num(k, d) = haskey(OPTS, k) ? rat(OPTS[k]) : d

const T = Float64
symmetry = Symbol(opt("symmetry", "half_bitant"))
casename = opt("case", "seam")
q = parse(Int, opt("q", "2"))
N = parse(Int, opt("N", "8"))
roots = Tuple(parse.(Int, split(opt("roots", "10,3,1"), ",")))
Lc, Rm, R1 = num("Lc", 5), num("Rm", 11), num("R1", 15)
t_end, chunk, cfl = T(num("t_end", 9)), T(num("chunk", 1 // 4)), T(num("cfl", 1 // 4))
outdir = opt("out", nothing)

use_mpi = opt("mpi", "false") in ("true", "1")
if use_mpi
    @eval using MPI
    MPI.Init()
end
isrank0 = !use_mpi || MPI.Comm_rank(MPI.COMM_WORLD) == 0
ondevice = opt("backend", "cpu") == "cuda"
backend = if ondevice
    @eval using CUDA
    if use_mpi
        node = MPI.Comm_split_type(MPI.COMM_WORLD, MPI.COMM_TYPE_SHARED,
                                   MPI.Comm_rank(MPI.COMM_WORLD))
        Base.invokelatest(() -> CUDA.device!(MPI.Comm_rank(node) % length(CUDA.devices())))
        MPI.free(node)
    end
    Base.invokelatest(() -> CUDA.CUDABackend())
else
    TreeGeneralizedHarmonic.CPU()
end
comm = use_mpi ? communicator(MPI.COMM_WORLD;
                              deviceaware=opt("deviceaware", "false") in ("true", "1")) :
       nothing
nranks = use_mpi ? MPI.Comm_size(MPI.COMM_WORLD) : 1
# The device's memory in use, in GB (`NaN` on the host).
function device_gb()
    ondevice || return NaN
    try
        free, total = Base.invokelatest(() -> CUDA.memory_info())
        return (total - free) / 1e9
    catch
        return NaN
    end
end

unit = TrackedSpec(T; r_0=T(3 // 5), r_1=T(7 // 5), margin=4)
holes = if casename == "seam"
    x0, y0, v = T(num("x0", 1)), T(num("y0", 3)), T(num("v", 1 // 5))
    # Each hole accelerates toward the other at Newton's `M/d²`: the seed knows its
    # acceleration, or the first finds are refused as jumps (`CLAUDE.md`).
    δ = [2x0, -2y0, 0]
    a = δ / sqrt(sum(abs2, δ))^3
    (HoleSpec(T; mass=1, center=(-x0, y0, 0), velocity=(v, 0, 0),
              acceleration=Tuple(a), interior=unit),
     HoleSpec(T; mass=1, center=(x0, -y0, 0), velocity=(-v, 0, 0),
              acceleration=Tuple(-a), interior=unit))
elseif casename == "headon"
    head_on_holes(T; d=num("d", 6), masses=(1, 1), axis=3, interior=unit)
else
    error("case=$casename: the cases are seam and headon")
end
pair = binary_case(T; holes=holes, halfwidth=R1, chunk=chunk, source_feed=:seed,
                   horizon=Horizon(T; every=1, N=12, spin=false),
                   symmetry=symmetry === :none ? :none : symmetry)
layout = symmetry === :none ? TMP.ThirteenPatchBall(Lc, Rm, R1, roots) :
         TMP.ThirteenPatchBall(Lc, Rm, R1, roots; symmetry=symmetry)
forest = TMP.layout_forest(T, layout; N=N, comm=comm)
ops = Operators(prolongation=q + 2, restriction=q + 2, glue=q + 2)
isrank0 && println("pair $casename on the ball ($Lc, $Rm, $R1) of roots $roots, N = $N, " *
                   "symmetry $symmetry, $(length(forest.leaves)) blocks, t_end $t_end, " *
                   "chunk $chunk, threads $(Threads.nthreads()), backend " *
                   "$(nameof(typeof(backend))), ranks $nranks")
flush(stdout)

csv = nothing
cols = ["t", "nblocks", "gauge_l2", "gauge_linf", "residual", "separation", "walltime",
        "device_gb"]
for A in 1:2, k in ("success", "x", "y", "z", "M_irr", "r_mean", "pred", "track_x",
                    "track_y")
    push!(cols, "h$(A)_$k")
end
if outdir !== nothing && isrank0
    mkpath(outdir)
    csv = joinpath(outdir, "records.csv")
    open(io -> println(io, join(cols, ",")), csv, "w")
end
g(x) = x === nothing ? NaN : x === true ? 1 : x === false ? 0 : x
function row(r)
    vals = Any[r.t, r.nblocks, r.gauge_l2, r.gauge_linf, r.residual, g(r.separation),
               time() - t0, device_gb()]
    for h in r.holes
        o = h.origin === nothing ? (NaN, NaN, NaN) : h.origin
        append!(vals, (g(h.success), o..., g(h.M_irr), g(h.r_mean),
                       g(h.track_prediction), h.track_center[1], h.track_center[2]))
    end
    return vals
end
t0 = time()
function live(p, t, u, r)
    isrank0 || return nothing
    v = row(r)
    @printf("t %.4f  wall %.0f s  C_a %.3e/%.3e  res %.3e  sep %.5f  dev %.1f GB", r.t,
            time() - t0, r.gauge_l2, r.gauge_linf, r.residual, g(r.separation), device_gb())
    for (A, h) in enumerate(r.holes)
        @printf("  | %d %s c=(%.4f, %.4f) M_irr %.6f r %.4f pred %.3f", A, h.success,
                h.track_center[1], h.track_center[2], g(h.M_irr), g(h.r_mean),
                g(h.track_prediction))
    end
    println()
    csv === nothing || open(io -> println(io, join(v, ",")), csv, "a")
    flush(stdout)
    return nothing
end
res = try
    evolve!(T, pair; forest=forest, layout=layout, q=q, ops=ops, t_end=t_end,
            chunk=chunk, cfl=cfl, backend=backend, observer=live)
catch err
    # One rank's error would leave the others waiting in a collective.
    use_mpi || rethrow()
    showerror(stderr, err, catch_backtrace())
    println(stderr)
    MPI.Abort(MPI.COMM_WORLD, 1)
end
isrank0 && @printf("done: t = %g, %d steps, %.1f s\n", res.records[end].t, res.nsteps,
                   time() - t0)
use_mpi && MPI.Finalize()
