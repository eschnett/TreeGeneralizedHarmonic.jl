# Why the right-hand-side kernel is slow on an MI250X GCD (added 2026-12-14).
#
#     julia --project=<env with AMDGPU> -t 7 bench/rhs_amdgpu_probe.jl [N=32 roots=8 reps=8 out=out]
#     julia --project=. bench/rhs_amdgpu_probe.jl backend=cpu N=16 roots=2   # the setup only
#
# Frontier's first job (OLCF 6178724, `jobs/frontier-gpu.toml`) measured the
# kernel at 21–39 ns a point on a GCD against the H200's 1.05–1.74
# (`bench/gauge_source_cost.jl`), 20–26×, where the hardware is 2–3× apart;
# the rest of a right-hand side cost about what it does on the H200. The
# suspect is the register budget: KernelAbstractions' ROC backend compiles a
# kernel without launch bounds, GPUCompiler then leaves
# `amdgpu-flat-work-group-size` unset, and the AMDGPU backend sizes the budget
# for a workgroup of 1024 — 128 VGPRs a lane on a gfx90a SIMD — so a kernel
# tuned to the H200's 255 registers spills to scratch.
#
# The probe, on `bench/rhs_lab.jl`'s case (the gauge wave, `ε_KO = 1/2`,
# `γ0 = 1`, uniform periodic, `q = 4`; 512 blocks of `32³` by default, the H200
# study's main mesh):
#
# 1. the package's own path: `gh_rhs!`, `scatter!`, `fill_ghosts!` and the
#    kernel through `map_blocks!`, in ns per owned point;
# 2. the same kernel compiled with each launch bound `maxthreads` (none, 1024,
#    512, 256, 128, 64), through GPUCompiler's GCN target directly, since
#    KernelAbstractions cannot pass one: per compile the HIP attributes
#    (registers, scratch bytes a lane, the most threads a group) and the
#    assembly's own counts (VGPRs, AGPRs, SGPRs, spills, scratch, occupancy),
#    then launched with a static workgroup of that many threads, timed, and
#    compared bit for bit with the default compile's `du`.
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
gh_rhs!(ref, u, p, zero(T))         # also scatters and fills the working array
sync()
println("## the package's path")
row("gh_rhs!", timeit(() -> gh_rhs!(du, u, p, zero(T))))
row("scatter! (TreeAMR)", timeit(() -> scatter!(p.U, u)))
row("fill_ghosts! (TreeAMR)", timeit(() -> fill_ghosts!(p.U, p.schedule)))
# The kernel alone, through `map_blocks!` as `rhs!` launches it, into `ref`:
# the reference every compile below is compared with (no unification).
refargs = TGH.gh_rhs_kernel_args(p, ref, zero(T))
row("kernel, map_blocks! (KA default)", timeit(() -> map_blocks!(TGH.gh_rhs_kernel!, p.U, refargs...)))
flush(stdout)

ONDEVICE || (println("# backend=cpu: the device part is skipped"); exit(0))

# --- 2. the kernel under launch bounds ---------------------------------------

const AMD = getfield(Main, :AMDGPU)
const GPUC = isdefined(AMD, :GPUCompiler) ? AMD.GPUCompiler : AMD.Compiler.GPUCompiler
const HIP = AMD.HIP

devname = try
    string(AMD.HIP.name(AMD.device()))
catch
    string(AMD.device())
end
println("## device: ", devname, "   GPUCompiler ", pkgversion(GPUC), "   AMDGPU ", pkgversion(AMD),
        "   KernelAbstractions ", pkgversion(KA))

function hip_attribute(fun, attr)
    v = Ref{Cint}(0)
    HIP.hipFuncGetAttribute(v, attr, fun.handle)
    return Int(v[])
end

# The counts the assembly states, one line per key, in the order listed.
const ASM_KEYS = ("; NumVgprs:", "; NumAgprs:", "; TotalNumVgprs:", "; NumSgprs:",
                  "; ScratchSize:", "; Occupancy:", ".vgpr_spill_count:",
                  ".sgpr_spill_count:", ".private_segment_fixed_size:", ".vgpr_count:",
                  ".agpr_count:", ".max_flat_workgroup_size:")

function asm_counts(asm)
    found = String[]
    for line in eachline(IOBuffer(asm)), key in ASM_KEYS
        s = strip(line)
        startswith(s, key) && push!(found, replace(s, r"\s+" => " "))
    end
    return unique(found)
end

# Compile the kernel's function for `ctx` and `args` with the launch bound
# `maxthreads` (`nothing`: AMDGPU's own configuration, what KA uses), and keep
# its assembly.
function compile_bounded(obj, ctx, args, maxthreads, label)
    f = AMD.rocconvert(obj.f)
    kargs = map(AMD.rocconvert, (ctx, args...))
    tt = Tuple{map(Core.Typeof, kargs)...}
    dev = AMD.device()
    cfg0 = AMD.Compiler.compiler_config(dev)
    cfg = if maxthreads === nothing
        cfg0
    else
        tgt = cfg0.target
        GPUC.CompilerConfig(cfg0; target=GPUC.GCNCompilerTarget(; dev_isa=tgt.dev_isa,
                                                                 features=tgt.features,
                                                                 backend=tgt.backend,
                                                                 maxthreads=maxthreads))
    end
    source = GPUC.methodinstance(typeof(f), tt)
    io = IOBuffer()
    fun = nothing
    AMD.@device_code_gcn io = io begin
        fun = AMD.Compiler.hipfunction_lookup(source, cfg, dev)
    end
    asm = String(take!(io))
    write(joinpath(OUT, "gcn-$label.s"), asm)
    return AMD.Runtime.HIPKernel{typeof(f),tt}(f, fun), asm
end

# A static workgroup of `n` threads over (x, y, z, block), x first.
function workgroup(n)
    x = min(N, 32, n)
    y = n ÷ x
    y <= N || return nothing
    return (x, y, 1, 1)
end

# `map_blocks!`'s own range: a block's closed box, `(N + 1)³` vertices (TreeAMR
# 0.3). The rates stay per `N³`, the package's convention (`bench/gauge_source_cost.jl`).
# The first job of this probe (OLCF 6179956) launched over `(N, N, N, nb)`, which
# leaves the upper planes unwritten: its `bits` were 1 throughout, and its times
# cover `(N/(N+1))³` of the points.
ndrange = (TreeAMR.ownextents(p.U)..., nb)
variants = Any[(nothing, :dynamic), (nothing, 256)]
for mt in (1024, 512, 256, 128, 64)
    push!(variants, (mt, mt))
end

println("## the kernel under launch bounds (bits: max |du − du_default| over max |du_default|)")
for (mt, wgn) in variants
    label = "mt" * (mt === nothing ? "none" : string(mt)) * "-wg" * string(wgn)
    try
        fill!(du, 0)
        args = TGH.gh_rhs_kernel_args(p, du, zero(T))
        if wgn === :dynamic
            # As KA's ROC backend launches it: the dynamic kernel, its group the
            # occupancy API's choice for the compiled function.
            obj = TGH.gh_rhs_kernel!(backend)
            ndr, _, iterspace, _ = KA.launch_config(obj, ndrange, nothing)
            kern, asm = compile_bounded(obj, KA.mkcontext(obj, ndr, iterspace), args, mt, label)
            (; groupsize) = AMD.launch_configuration(kern)
            wg = AMD.ROCKernels.threads_to_workgroupsize(groupsize, ndrange)
            iterspace, _ = KA.partition(obj, ndrange, wg)
            ctx = KA.mkcontext(obj, ndrange, iterspace)
            kern, asm = compile_bounded(obj, ctx, args, mt, label)
        else
            wg = workgroup(wgn)
            wg === nothing && (println("  $label: no workgroup of $wgn at N = $N"); continue)
            obj = TGH.gh_rhs_kernel!(backend, wg)
            ndr, _, iterspace, _ = KA.launch_config(obj, ndrange, nothing)
            ctx = KA.mkcontext(obj, ndr, iterspace)
            kern, asm = compile_bounded(obj, ctx, args, mt, label)
        end
        fun = kern.fun
        nregs = hip_attribute(fun, HIP.HIP_FUNC_ATTRIBUTE_NUM_REGS)
        local_b = hip_attribute(fun, HIP.HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)
        maxtpb = hip_attribute(fun, HIP.HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK)
        groups = length(KA.blocks(iterspace))
        threads = length(KA.workitems(iterspace))
        launch() = kern(ctx, args...; groupsize=threads, gridsize=groups)
        launch()
        sync()
        scale = maximum(abs, ref)
        err = maximum(abs.(du .- ref)) / scale
        written = count(!iszero, du) == count(!iszero, ref)
        t = timeit(launch)
        @printf("  %-22s wg %-14s regs %4d  scratch %6d B  maxtpb %5d  %9.3f ms  %8.3f ns/pt  bits %.1e%s\n",
                label, string(wg), nregs, local_b, maxtpb, 1e3t, 1e9t / npts, err,
                written ? "" : "  (nonzeros differ)")
        println("      ", join(asm_counts(asm), "   "))
    catch e
        @printf("  %-22s failed: %s\n", label, first(sprint(showerror, e), 400))
    end
    flush(stdout)
end
println("# done")
