# The right-hand-side kernel's workgroup on an MI250X GCD (added 2026-12-14,
# rewritten 2026-12-16 for AMDGPU 2.13 and KernelAbstractions 0.10).
#
#     julia --project=<env with AMDGPU> -t 7 bench/rhs_amdgpu_probe.jl [N=32 roots=8 reps=8 out=out]
#     julia --project=. bench/rhs_amdgpu_probe.jl backend=cpu N=16 roots=2   # the setup only
#
# Frontier's first job (OLCF 6178724, AMDGPU 2.8) measured the kernel at
# 21–39 ns a point on a GCD against the H200's 1.05–1.74, 20–26×, where the
# hardware is 2–3× apart. The probe of OLCF 6179956 found why: compiled
# without a launch bound, the backend budgets registers for a workgroup of
# 1024, 128 VGPRs a lane on gfx90a, and the kernel spilled about 790 VGPRs to
# scratch; under a bound of 256 it spilled none, and under 128 or 64 it ran at
# about 5.3 ns a point. AMDGPU 2.11 and later give a kernel whose workgroup is
# fixed when it is built, `kernel(backend, workgroupsize)`, the bound
# `prod(workgroupsize)`; a size passed at the launch, which is what TreeAMR
# 0.4's `map_blocks!(…; workgroupsize)` does, is not a bound.
#
# The probe, on `bench/rhs_lab.jl`'s case (the gauge wave, `ε_KO = 1/2`,
# `γ0 = 1`, uniform periodic, `q = 4`; 512 blocks of `32³` by default, the H200
# study's main mesh):
#
# 1. the package's own path: `gh_rhs!`, `scatter!`, `fill_ghosts!` and the
#    kernel through `map_blocks!`, in ns per owned point;
# 2. the kernel over `map_blocks!`'s range (each block's closed box) as the
#    default launch builds it, with a size passed at the launch, and built for
#    each fixed workgroup (x along the block's first axis): its time, the
#    workgroups' share of lanes that hold a point, the assembly's counts
#    (VGPRs, AGPRs, spills, scratch, occupancy, the workgroup bound), and its
#    `du` against the default launch's, which must agree bit for bit.
#
# Each compile's assembly is written to `out/gcn-<label>.s`. On a CPU
# (`backend=cpu`) only the first part runs, which is how the setup is checked
# off the device.

using TreeAMR, TreeGeneralizedHarmonic, KernelAbstractions, Printf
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
const ROOTS = parse(Int, opt("roots", "8"))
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

# --- the case: `bench/rhs_lab.jl`'s setup, on any backend --------------------

case = gauge_wave_case(T; ε_KO=T(1 // 2), γ0=one(T), γ2=zero(T))
forest = gh_forest(T, case; N=N, roots=ROOTS)
ops = Operators(prolongation=Q + 2, restriction=Q + 2)
U = FieldSet{T}(forest, 20; G=GG, centering=vertexcentered(3), backend=backend)
fill_exact!(U, case, zero(T))
u = statevector(U)
gather!(u, U)
p = GHProblem(U, GhostSchedule(U, ops), case; q=Q, t=zero(T))
nb = nblocks(U)
npts = nb * N^3
@printf("# rhs_amdgpu_probe: N=%d roots=%d blocks=%d points=%.3e backend=%s threads=%d julia=%s\n",
        N, ROOTS, nb, npts, nameof(typeof(backend)), Threads.nthreads(), VERSION)
row(n, t) = @printf("  %-44s %9.3f ms  %8.3f ns/pt\n", n, 1e3t, 1e9t / npts)

# --- 1. the package's own path ------------------------------------------------

du = similar(u)
ref = similar(u)
TGH.prepare!(p, u, zero(T))         # scatters and fills the working array
sync()
# The kernel alone, through `map_blocks!` as `rhs!` launches it, into `ref`:
# the reference every launch below is compared with (no unification). Its
# first launch compiles it, which on a device is where its assembly is kept.
refargs = TGH.gh_rhs_kernel_args(p, ref, zero(T))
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
row("gh_rhs!", timeit(() -> gh_rhs!(du, u, p, zero(T))))
row("scatter! (TreeAMR)", timeit(() -> scatter!(p.U, u)))
row("fill_ghosts! (TreeAMR)", timeit(() -> fill_ghosts!(p.U, p.schedule)))
row("kernel, map_blocks! (KA default)", timeit(first_launch))
row("kernel, map_blocks! (the package's, $(something(p.workgroupsize, "default")))",
    timeit(() -> map_blocks!(TGH.gh_rhs_kernel!, p.U, refargs...; workgroupsize=p.workgroupsize)))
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

# The share of the lanes of the launch's workgroups that hold a point.
function lane_share(wg)
    groups = prod(cld.(ndrange, wg))
    return prod(ndrange) / (groups * prod(wg))
end

# Fixed workgroups (x, y, 1, 1) of 64 to 1024 lanes, x at most the box's edge
# rounded up to a power of two.
edge = ndrange[1]
shapes = Tuple{Int,Int,Int,Int}[]
for n in (64, 128, 256, 512, 1024), x in (8, 16, 32, 64)
    x <= nextpow(2, edge) || continue
    y = n ÷ x
    1 <= y <= edge || continue
    push!(shapes, (x, y, 1, 1))
end

println("## the kernel's workgroup (bits: max |du − du_default| over max |du_default|)")
function report(label, wg, launch, asm)
    fill!(du, 0)
    launch()
    sync()
    err = maximum(abs.(du .- ref)) / maximum(abs, ref)
    written = count(!iszero, du) == count(!iszero, ref)
    t = timeit(launch)
    write(joinpath(OUT, "gcn-$label.s"), asm)
    @printf("  %-16s wg %-17s lanes %5.1f%%  %9.3f ms  %8.3f ns/pt  bits %.1e%s\n",
            label, wg === nothing ? "default" : string(wg), wg === nothing ? NaN : 100lane_share(wg),
            1e3t, 1e9t / npts, err, written ? "" : "  (nonzeros differ)")
    println("      ", join(asm_counts(asm), "   "))
    flush(stdout)
end

# the default launch again, into `du`
report("default", nothing,
       () -> map_blocks!(TGH.gh_rhs_kernel!, p.U, TGH.gh_rhs_kernel_args(p, du, zero(T))...), default_asm)

variants = Any[("atlaunch-32x4", (32, 4, 1, 1), :atlaunch)]
for wg in shapes
    push!(variants, ("wg$(wg[1])x$(wg[2])", wg, :fixed))
end
for (label, wg, how) in variants
    try
        args = TGH.gh_rhs_kernel_args(p, du, zero(T))
        # A size passed at the launch, as `map_blocks!(…; workgroupsize)` does,
        # or a kernel built for its workgroup, which AMDGPU bounds.
        obj = how === :atlaunch ? TGH.gh_rhs_kernel!(backend) : TGH.gh_rhs_kernel!(backend, wg)
        launch() = how === :atlaunch ? obj(args...; ndrange=ndrange, workgroupsize=wg) :
                                       obj(args...; ndrange=ndrange)
        asm = launch_gcn(launch)
        sync()
        report(label, wg, launch, asm)
    catch e
        @printf("  %-16s failed: %s\n", label, first(sprint(showerror, e), 400))
        flush(stdout)
    end
end
println("# done")
