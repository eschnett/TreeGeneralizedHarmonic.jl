# The right-hand-side kernel's workgroup on an MI250X GCD (added 2026-12-14;
# hole kernels and packed shapes 2026-12-21; `CODE.md`, "The right-hand side on
# an MI250X").
#
#     julia --project=<env with AMDGPU> -t 7 bench/rhs_amdgpu_probe.jl case=fitted N=32 roots=4
#     julia --project=. bench/rhs_amdgpu_probe.jl backend=cpu sweep=1 case=hole N=16 roots=1 reps=1
#
# AMDGPU.jl bounds a kernel's registers by its workgroup only where the kernel is
# built for it, `kernel(backend, workgroupsize)`, as TreeAMR's
# `map_blocks!(…; workgroupsize)` does. Without a bound the compiler budgets for a
# workgroup of 1024 and the kernel spills. `(64, 1, 1, 1)` halved the gauge wave's
# cost and doubled a hole's (OLCF jobs 6188839 and 6198014), so the kernel to
# measure is the one a run uses:
#
#   case=wave     the gauge wave, uniform (roots=8 by default)
#   case=hole     `bench/stepping.jl`'s hole: Kerr-Schild, the `:damped` layer,
#                 the sampled source (roots=1)
#   case=fitted   `test/octant_runs.jl`'s hole on the octant, the `:fitted` layer
#                 and the algebraic source, after two steps (L=32, roots=4,
#                 radii 16, 8, 4)
#
# 1. the package's path: `gh_rhs!`, `scatter!`, `fill_ghosts!`, and the kernel
#    through `map_blocks!` with the backend's own workgroup, in ns per owned point;
# 2. the kernel built for each fixed workgroup, over `map_blocks!`'s range (each
#    block's closed box, `(N + 1)³`): its time, the time per wavefront launched,
#    the share of the wavefronts' lanes that hold a point, the assembly's counts
#    (registers, spills, scratch, occupancy), and how many entries of its `du`
#    differ from the backend's launch (none may).
#
# The shapes: the package's default (`packed_workgroup`), `(64, 1, 1)`, `(32, 2, 1)` and
# `(8, 8, 1)`, and for each bound of 64,
# 128 and 256 lanes the two that fill the most lanes at this `N`. A block's edge is
# `N + 1` points, which no power of two divides.
#
# Each compile's assembly is written to `out/gcn-<label>.s`. On a CPU `sweep=1` runs
# the second part too, without assembly: a check that every shape gives the same `du`.

using TreeAMR, TreeGeneralizedHarmonic, KernelAbstractions, Printf
include(joinpath(pkgdir(TreeGeneralizedHarmonic), "test", "helpers", "evolution_cases.jl"))
const TGH = TreeGeneralizedHarmonic
const KA = KernelAbstractions

const OPTS = Dict(String(split(a, "=")[1]) => String(split(a, "=")[2])
                  for a in ARGS if occursin('=', a))
opt(k, d) = get(OPTS, k, d)

include(joinpath(@__DIR__, "script_backend.jl"))
const backend = script_backend(opt("backend", "amdgpu"))
const ONDEVICE = !(backend isa TGH.CPU)

const T = Float64
const Q = 4
const GG = Q ÷ 2 + 1
const N = parse(Int, opt("N", "32"))
const CASE = opt("case", "wave")
const ROOTS = parse(Int, opt("roots", CASE == "wave" ? "8" : CASE == "hole" ? "1" : "4"))
const REPS = parse(Int, opt("reps", "8"))
const OUT = opt("out", "out")
mkpath(OUT)

sync() = KA.synchronize(backend)

function timeit(f; n=REPS)
    f()
    sync()
    best = Inf
    for _ in 1:n
        t0 = time_ns()
        f()
        sync()
        best = min(best, (time_ns() - t0) / 1e9)
    end
    return best
end

# --- the case, on any backend: the problem, a state and its time --------------

function problem(case, forest)
    U = FieldSet{T}(forest, 20; G=GG, centering=vertexcentered(3),
                    parity=state_parity(forest), backend=backend)
    fill_exact!(U, case, zero(T); interior=case.interior)
    u = statevector(U)
    gather!(u, U)
    ops = Operators(prolongation=Q + 2, restriction=Q + 2)
    return GHProblem(U, GhostSchedule(U, ops), case; q=Q, t=zero(T)), u, zero(T)
end
p, u, t0 = if CASE == "wave"
    case = gauge_wave_case(T; ε_KO=T(1 // 2), γ0=one(T), γ2=zero(T))
    problem(case, gh_forest(T, case; N=N, roots=ROOTS))
elseif CASE == "hole"
    case = hole_fixture(T; q=Q, halfwidth=T(5))
    problem(case, hole_forest(T, case; N=N, roots=ROOTS, radii=(T(6), T(3), T(3 // 2))))
elseif CASE == "fitted"
    L = parse(Int, opt("L", "32"))
    radii = [L // 2, L // 4, L // 8]
    hfine = T(L) / (ROOTS * N) / 8
    case = kerr_schild_case(T; halfwidth=L, chunk=T(1 // 2), ε_KO=T(1 // 2),
                            octant=:reflecting, gauge_source=:algebraic,
                            interior=FittedSpec(T; variant=:fitted, margin=8, n_L=0,
                                                lmax_shape=4, lmax_fit=8, fit_cont=1),
                            horizon=Horizon(T; every=1, N=12, spin=false),
                            bounds=default_bounds(T; M=1, r_gate=min(T(9 // 10),
                                                                     2 - (8 + 2GG) * hfine)))
    forest = hole_forest(T, case; N=N, roots=ROOTS, center=(0, 0, 0), radii=radii,
                         shape=:cube)
    out = evolve!(T, case; forest=forest, q=Q, t_end=hfine / 2, chunk=hfine / 2,
                  ops=Operators(prolongation=Q + 2, restriction=Q + 2), cfl=T(1 // 2),
                  backend=backend)
    out.problem, out.u, T(out.t)
else
    error("case is wave, hole or fitted, got $CASE")
end
U = p.U
nb = nblocks(U)
npts = nb * N^3
@printf("# rhs_amdgpu_probe: case=%s N=%d roots=%d blocks=%d points=%.3e backend=%s threads=%d julia=%s\n",
        CASE, N, ROOTS, nb, npts, nameof(typeof(backend)), Threads.nthreads(), VERSION)
row(n, t) = @printf("  %-44s %9.3f ms  %8.3f ns/pt\n", n, 1e3t, 1e9t / npts)

# --- 1. the package's own path ------------------------------------------------

du = similar(u)
ref = fill!(similar(u), 0)
TGH.prepare!(p, u, t0)         # scatters and fills the working array
sync()
# The kernel alone, through `map_blocks!` as `rhs!` launches it, into `ref`:
# the reference every launch below is compared with (no unification). Its
# first launch compiles it, which on a device is where its assembly is kept.
refargs = TGH.gh_rhs_kernel_args(p, ref, t0)
first_launch() = map_blocks!(TGH.gh_rhs_kernel!, p.U, refargs...)
# `f()`, and the assembly of the kernels it launches (AMDGPU's `@device_code_gcn`,
# which also reports a kernel found in the cache); "" off the device. AMDGPU is
# loaded by `script_backend` at run time, so its macro is reached through `eval`.
function launch_gcn(f)
    ONDEVICE || (f(); return "")
    io = IOBuffer()
    Core.eval(Main, :(AMDGPU.@device_code_gcn io = $io $f()))
    return String(take!(io))
end
default_asm = launch_gcn(first_launch)
sync()
println("## the package's path")
row("gh_rhs!", timeit(() -> gh_rhs!(du, u, p, t0)))
row("scatter! (TreeAMR)", timeit(() -> scatter!(p.U, u)))
row("prepare!: scatter! and fill_ghosts!", timeit(() -> TGH.prepare!(p, u, t0)))
row("kernel, the backend's workgroup", timeit(first_launch))
# The package's launches after `prepare!`: the fused kernel, and the split ones
# (`src/split.jl`), each with the default workgroup, and their largest difference.
let fused = similar(u), split = similar(u),
    pf = TGH.with_split_rhs(p, false), ps = TGH.with_split_rhs(p, true)
    local tf = timeit(() -> TGH.rhs!(fused, pf, t0))
    local ts = timeit(() -> TGH.rhs!(split, ps, t0))
    row("rhs!, the fused kernel", tf)
    row("rhs!, the split kernels", ts)
    off = mapreduce((a, b) -> isequal(a, b) ? zero(a) : abs(a - b), max, split, fused)
    scale = mapreduce(a -> isnan(a) ? zero(a) : abs(a), max, fused)
    @printf("  split: %.2f times faster, off the fused kernel's du by %.1e of its maximum\n",
            tf / ts, off / scale)
end
flush(stdout)

# On a CPU `sweep=1` runs the second part too, without assembly: a check that
# every workgroup gives the default launch's `du`.
ONDEVICE || opt("sweep", "0") == "1" || (println("# backend=cpu: the device part is skipped"); exit(0))

# --- 2. the kernel's workgroup ------------------------------------------------

if ONDEVICE
    AMD = getfield(Main, :AMDGPU)
    devname = try
        string(AMD.HIP.name(AMD.device()))
    catch
        string(AMD.device())
    end
    println("## device: ", devname, "   AMDGPU ", pkgversion(AMD), "   KernelAbstractions ", pkgversion(KA),
            "   local ROCm: ", isdefined(AMD, :local_rocm) ? AMD.local_rocm : "?")
end

# The counts the assembly states, one line per key, in the order listed.
const ASM_KEYS = ("; NumVgprs:", "; NumAgprs:", "; TotalNumVgprs:", "; NumSgprs:",
                  "; ScratchSize:", "; Occupancy:", ".vgpr_spill_count:",
                  ".sgpr_spill_count:", ".private_segment_fixed_size:", ".vgpr_count:",
                  ".agpr_count:", ".max_flat_workgroup_size:")

function asm_counts(asm)
    found = String[]
    for line in eachline(IOBuffer(asm)), key in ASM_KEYS
        st = strip(line)
        startswith(st, key) && push!(found, replace(st, r"\s+" => " "))
    end
    return unique(found)
end

# `map_blocks!`'s own range: a block's closed box, `(N + 1)³` vertices. The
# rates stay per `N³`, the package's convention (`bench/gauge_source_cost.jl`).
const ndrange = (TreeAMR.ownextents(p.U)..., nb)

# What a workgroup's launch costs in wavefronts of 64 lanes, and the share of
# those lanes that hold a point.
wavefronts(wg) = prod(cld.(ndrange, wg)) * cld(prod(wg), 64)
lane_share(wg) = prod(ndrange) / (64 * wavefronts(wg))

const EDGE = ndrange[1]
# The package's default on an AMD GPU first.
shapes = [(TGH.packed_workgroup(ndrange[1:3])..., 1), (64, 1, 1, 1), (32, 2, 1, 1), (8, 8, 1, 1)]
for bound in (64, 128, 256)
    all_ = [(x, y, z, 1) for x in 4:EDGE for y in 1:EDGE for z in 1:4
            if bound ÷ 2 < x * y * z <= bound]
    # The fullest first; among equals the longest in x, then the flattest.
    append!(shapes, first(sort!(all_; by=wg -> (-round(lane_share(wg); digits=3), -wg[1], wg[3])), 2))
end
unique!(shapes)

println("## the kernel built for each workgroup")
function report(label, wg, launch, asm)
    fill!(du, 0)
    launch()
    sync()
    # `isequal`, so that a NaN in a frozen core equals itself
    differ = mapreduce((a, b) -> isequal(a, b) ? 0 : 1, +, du, ref)
    t = timeit(launch)
    write(joinpath(OUT, "gcn-$label.s"), asm)
    @printf("  %-14s %9.3f ms  %8.3f ns/pt", label, 1e3t, 1e9t / npts)
    wg === nothing ||
        @printf("  %6.3f us/wavefront  lanes %5.1f%%", 1e6t / wavefronts(wg), 100lane_share(wg))
    println("  differ ", differ)
    ONDEVICE && println("      ", join(asm_counts(asm), "   "))
    flush(stdout)
    return differ
end

bad = report("backend", nothing,
             () -> map_blocks!(TGH.gh_rhs_kernel!, U, TGH.gh_rhs_kernel_args(p, du, t0)...),
             default_asm)
for wg in shapes
    label = join(wg[1:3], "x")
    try
        args = TGH.gh_rhs_kernel_args(p, du, t0)
        launch() = map_blocks!(TGH.gh_rhs_kernel!, U, args...; workgroupsize=wg)
        # TreeAMR's CPU launch ignores the size, so the check there builds the kernel.
        check() = TGH.gh_rhs_kernel!(backend, wg)(args...; ndrange=ndrange)
        f = ONDEVICE ? launch : check
        asm = launch_gcn(f)
        sync()
        global bad += report(label, wg, f, asm)
    catch e
        @printf("  %-14s failed: %s\n", label, first(sprint(showerror, e), 400))
        global bad += 1
        flush(stdout)
    end
end
println("# done")
bad == 0 || exit(1)
