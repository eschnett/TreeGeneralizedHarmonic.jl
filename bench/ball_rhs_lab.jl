# The right-hand-side kernel on the 13-patch ball, block kind by block kind (added
# 2026-12-30; `CODE.md`, "The ball's right-hand side on an H100").
#
# The case is step H5's: two orbiting harmonic holes with `:fitted` interiors in the
# cube of the half turn's ball (`ball_symmetry=half_bitant`), its graded outer shells,
# its per-hole `γ0` and its target rate. The problem is built directly — the seeds'
# geometries and one fit a hole to the analytic data — with no find and no step.
#
# Every row launches one kernel over a contiguous range of blocks (a patch's blocks are
# contiguous, so the cube is a range and the shells are the rest) and prints the least
# of `reps` launches in ns per computed point, `(N + 1)³` a block, and per owned point,
# `N³` a block, which is what a run's points are counted in.
#
# CUDA is not a dependency of this package: on a device, run it from a copy whose
# environment has CUDA added.
#
#     julia --project=. -t 4 bench/ball_rhs_lab.jl N=8 roots=8,4,2 margin=2 n_L=3
#     julia --project=<env with CUDA> bench/ball_rhs_lab.jl backend=cuda N=24
#
#   N= q= roots=n,m,m′ radii=…   the mesh (24, 4, "8,2,2", "8,4,2,1"); at N=8 the
#                                shells need roots=8,4,2
#   margin= n_L=                 the layers, in cells (8, 10)
#   width=                       the CPU kernel's SIMD width (the package's choice)
#   reps=                        timed launches a row (8)
#   rows=a,b                     only the rows whose label starts with one of these
#   sass=<dir>                   write each row's SASS there (bench/sass_stats.jl counts it)
#   extra=<file>                 rows of one's own: bench/ball_rhs_variants.jl has a
#                                variant of the kernel for each cause measured
#   save=<file> check=<file>     save `du` of the package's kernel, or compare with a file
using TreeAMR, TreeGeneralizedHarmonic, KernelAbstractions, StaticArrays, Printf,
      Serialization
const TGH = TreeGeneralizedHarmonic
const TMP = TGH.TreeMultiPatch

const OPTS = Dict(String(split(a, "="; limit=2)[1]) => String(split(a, "="; limit=2)[2])
                  for a in ARGS if occursin('=', a))
opt(k, d) = get(OPTS, k, d)
int(k, d) = parse(Int, opt(k, d))
const T = Float64
const DEVICE = opt("backend", "cpu") == "cuda"
DEVICE && @eval using CUDA
const BACKEND = DEVICE ? Base.invokelatest(() -> CUDA.CUDABackend()) : TGH.CPU()

function setup()
    N, q = int("N", "24"), int("q", "4")
    G = q ÷ 2 + 1
    roots = Tuple(parse.(Int, split(opt("roots", "8,2,2"), ',')))
    radii = Tuple(parse.(T, split(opt("radii", "8,4,2,1"), ',')))
    layout = TMP.ThirteenPatchBall(T(32), T(64), T(160), roots; grading=(T(100), one(T)),
                                   symmetry=:half_bitant)
    spec = FittedSpec(T; variant=:fitted, margin=int("margin", "8"), n_L=int("n_L", "10"),
                      fit_cont=2, lmax_fit=int("lmax", "4"))
    holes = orbiting_holes(T; d=10, interior=spec, chart=:harmonic)
    case = binary_case(T; holes=holes, halfwidth=160, chunk=one(T),
                       horizon=Horizon(T; every=1, N=16, spin=true),
                       symmetry=:half_bitant)
    forest = holes_forest(T, case; N=N, radii=radii, layout=layout)
    U = TGH.gh_fields(T, forest; q=q, layout=layout, backend=BACKEND)
    sched = GhostSchedule(U, TGH.gh_operators(q; layout=layout); atlas=layout)
    tracks = TGH.seed_tracks(case, 0)
    nL = int("n_L", "10")
    geom = TGH.with_ρ_max(TGH.holes_interior(case, tracks, zero(T); forest=forest, G=G,
                                             n_L=(nL, nL), ball=layout), T(8))
    st = TGH.fill_holes_fitted_initial!(U, case, geom; cont=2, depth=0, backend=BACKEND,
                                  layout=layout, rate=true)
    p = GHProblem(U, sched, case; q=q, interior=geom, target=st.target,
                  target_rate=true, fits=st.fit, layout=layout, frozen=true,
                  margin_check=false,
                  simd_width=haskey(OPTS, "width") ? int("width", "1") : nothing)
    u = statevector(U)
    gather!(u, U)
    unify!(u, U, sched)
    TGH.prepare!(p, u, zero(T))
    return p, u, N
end

sync() = KernelAbstractions.synchronize(BACKEND)
function timed(f)
    f(); sync()
    best = Inf
    for _ in 1:int("reps", "8")
        t0 = time_ns()
        f(); sync()
        best = min(best, (time_ns() - t0) / 1e9)
    end
    return best
end

# The package's launch over the blocks `r`: views of the arrays with a block axis,
# which on a device are the arrays of a contiguous range.
# On the CPU they are wrapped as arrays, since the SIMD lanes take no view.
function lastview(a, r)
    v = view(a, ntuple(_ -> Colon(), ndims(a) - 1)..., r)
    return v isa SubArray ? unsafe_wrap(Array, pointer(v), size(v)) : v
end
function ranged(p, du, r)
    a = TGH.gh_rhs_kernel_args(p, du, zero(T), nothing)
    g = p.ball
    cut(x) = x isa AbstractArray ? lastview(x, r) : x
    rest = map(cut, a[6:end])
    ball = (cut(a[1]), cut(a[2]), a[3], cut(g.corigins), cut(g.cspacings),
            cut(g.corigins), cut(g.cspacings), cut(g.patches), g.layout, rest...)
    brick = (cut(a[1]), cut(a[2]), a[3], cut(g.corigins), cut(g.cspacings), rest...)
    return ball, brick
end
swap(t::Tuple, k, x) = ntuple(i -> i == k ? x : t[i], length(t))

const ROWS = split(opt("rows", ""), ','; keepempty=false)
wanted(label) = isempty(ROWS) || any(r -> startswith(label, r), ROWS)

function row(label, kernel, args, N, nb; wg=nothing, backend=BACKEND)
    wanted(label) || return nothing
    nr = (N + 1, N + 1, N + 1, nb)
    k = kernel(backend)
    f = wg === nothing ? (() -> k(args...; ndrange=nr)) :
        (() -> k(args...; ndrange=nr, workgroupsize=wg))
    if haskey(OPTS, "sass") && DEVICE
        mkpath(OPTS["sass"])
        open(io -> Base.invokelatest(dump_sass, io, f),
             joinpath(OPTS["sass"], replace(label, r"[^A-Za-z0-9]+" => "-") * ".txt"), "w")
    end
    s = timed(f)
    @printf("%-44s %6d blocks %9.3f ms %8.3f ns/computed %8.3f ns/owned\n", label, nb,
            1e3s, 1e9s / (nb * (N + 1)^3), 1e9s / (nb * N^3))
    flush(stdout)
    return s
end
DEVICE && @eval dump_sass(io, f) = CUDA.@device_code_sass io=io f()

# --- the rows ----------------------------------------------------------------------

isdefined(Main, :EXTRA_ROWS) || (EXTRA_ROWS = Function[])
haskey(OPTS, "extra") && include(abspath(OPTS["extra"]))

function main()
    t0 = time()
    p, u, N = setup()
    du = similar(u)
    fill!(du, zero(T))
    nb = nblocks(p.U)
    patches = Array(p.ball.patches)
    cube = findall(==(1), patches)
    cube == cube[1]:cube[end] || error("the cube's blocks are not one range")
    c = cube[1]:cube[end]
    s = c[1] == 1 ? ((c[end] + 1):nb) : (1:(c[1] - 1))
    println("# ", layoutline(p), " N=$N blocks=$nb cube=$(length(c)) shells=$(length(s)) ",
            "sizeof(interior)=", sizeof(p.interior), " set-up ", round(time() - t0; digits=1),
            " s")
    DEVICE && Base.invokelatest(() -> println("# ", CUDA.name(CUDA.device())))
    ballc, brickc = ranged(p, du, c)
    balls, _ = ranged(p, du, s)
    balla, _ = ranged(p, du, 1:nb)
    row("ball all", TGH.gh_ball_rhs_kernel!, balla, N, nb)
    haskey(OPTS, "save") && serialize(OPTS["save"], Array(du))
    if haskey(OPTS, "check")
        ref = deserialize(OPTS["check"])
        d = Array(du)
        @printf("# against %s: %s, largest difference %.3g of %.3g\n", OPTS["check"],
                isequal(d, ref) ? "bit for bit" : "not bit for bit",
                maximum(abs, d .- ref), maximum(abs, ref))
    end
    row("ball cube", TGH.gh_ball_rhs_kernel!, ballc, N, length(c))
    row("ball shells", TGH.gh_ball_rhs_kernel!, balls, N, length(s))
    row("brick fitted, cube", TGH.gh_rhs_kernel!, brickc, N, length(c))
    none = swap(swap(brickc, 10, nothing), 21, Val(:none))
    row("brick none, cube", TGH.gh_rhs_kernel!, none, N, length(c))
    for f in EXTRA_ROWS
        Base.invokelatest(f, (; p, u, du, N, nb, c, s, ballc, balls, balla, brickc, none))
    end
    return nothing
end
layoutline(p) = string(nameof(typeof(p.ball.layout)))

main()
