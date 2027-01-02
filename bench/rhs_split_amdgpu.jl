# The right-hand side split into two and three kernels, on an AMD GPU (added
# 2027-01-01; `CODE.md`, "The right-hand side on an MI250X"). The gauge wave, so no
# hole's layer and no gauge source.
#
#     julia --project=<env with AMDGPU> -t 7 bench/rhs_split_amdgpu.jl N=32 roots=8
#     julia --project=. bench/rhs_split_amdgpu.jl backend=cpu N=8 roots=2 reps=1
#
# The fused kernel wants every vector register of a lane (486 of 512), so a compute
# unit holds one wavefront at a time and nothing runs while it waits for memory. Each
# part of a split wants fewer, at the price of a second pass over the state and of the
# numbers handed on through memory. On an H200 the same split gained 6 %
# (`bench/rhs_lab.jl`, round 9).
#
#   fused   the package's kernel
#   two     K1: `gh_rhs_head` — `∂ₜh`, the source and the thirteen coefficients the Π
#           components read, stored; K2: the ten `gh_rhs_pi`
#   three   K1a: `∂ₜh` and the coefficients; K1b: the source, which takes the most
#           registers, from the state and the stored `∂ₜh`; K2 as above
#   K2v     K2 with one Π component a lane instead of a loop over ten
#
# Every part is the package's own functions, called from other kernels. Each kernel is
# timed by itself with the backend's workgroup and with four others, then each split as
# a whole with its parts' fastest shapes; `du` is compared with the fused kernel's.
# Nanoseconds are per owned point (`N³`); a kernel runs over the closed box.

using TreeAMR, TreeGeneralizedHarmonic, KernelAbstractions, StaticArrays, Printf
using Base.Cartesian: @nexprs, @ntuple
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
const N = parse(Int, opt("N", "32"))
const ROOTS = parse(Int, opt("roots", "8"))
const REPS = parse(Int, opt("reps", "8"))
const OUT = opt("out", "out")
mkpath(OUT)
sync() = KA.synchronize(backend)

function timeit(f; n=REPS)
    f(); sync()
    best = Inf
    for _ in 1:n
        t0 = time_ns()
        f(); sync()
        best = min(best, (time_ns() - t0) / 1e9)
    end
    return best
end

# --- the parts, point by point ---------------------------------------------------

const NC = TGH.NC
const NCOEF = 13                   # β^i, ∂_iβ^i, ∂_i(α√γ γ^{ij}), α√γ γ^{ij}

# The point's linear index in the working array, as `gh_rhs_point!` forms it.
@inline function point(work, spacings, I, ::Val{G}) where {G}
    st, sv, sb = TGH.work_strides(work)
    var = 1 + (I[4] - 1) * sb + (I[1] + G[1] - 1) * st[1] + (I[2] + G[2] - 1) * st[2] +
          (I[3] + G[3] - 1) * st[3]
    return st, sv, var, inv(spacings[I[4]])
end

@inline function store_coefficients!(coef, I, β, divβ, divA, A)
    o, sd = TGH.state_offset(coef, I)
    c = (β[1], β[2], β[3], divβ, divA[1], divA[2], divA[3],
         A[1, 1], A[1, 2], A[1, 3], A[2, 2], A[2, 3], A[3, 3])
    @nexprs 13 k -> (@inbounds coef[o + (k - 1) * sd] = c[k])
    return nothing
end

@inline function load_coefficients(::Type{S}, coef, I) where {S}
    o, sd = TGH.state_offset(coef, I)
    c = @ntuple 13 k -> (@inbounds coef[o + (k - 1) * sd])
    A = SMatrix{3,3,S}(c[8], c[9], c[10], c[9], c[11], c[12], c[10], c[12], c[13])
    return (; β=SVector{3,S}(c[1], c[2], c[3]), divβ=c[4],
            divA=SVector{3,S}(c[5], c[6], c[7]), A)
end

@inline function head_point!(du, coef, work, Hwork, origins, spacings, damping, γ2, ε_KO,
                             t, I, ::Val{G}, ::Val{q}, ::Val{HASH},
                             ::Val{DISS}) where {G,q,HASH,DISS}
    S = eltype(du)
    st, sv, var, inv_h = point(work, spacings, I, Val(G))
    x = TGH.point_position(origins, spacings, I[4], I)
    h = TGH.gh_rhs_head(S, work, Hwork, (I[1], I[2], I[3]), I[4], x, t, var, st, sv, inv_h,
                        TGH.damping_rate(damping, t, x), γ2,
                        TGH.dissipation_rate(ε_KO, t, x) * inv_h, Val(q), Val(HASH),
                        Val(DISS))
    o, sd = TGH.state_offset(du, I)
    ∂ₜh, msrc = h.∂ₜh, h.msrc
    @nexprs 10 v -> (@inbounds du[o + (v - 1) * sd] = ∂ₜh[v])
    @nexprs 10 v -> (@inbounds du[o + (NC + v - 1) * sd] = msrc[v])
    store_coefficients!(coef, I, h.β, h.divβ, h.divA, h.A)
    return nothing
end

# `gh_rhs_head` without its source, term for term.
@inline function coefficients_point!(du, coef, work, origins, spacings, ε_KO, t, I,
                                     ::Val{G}, ::Val{q}, ::Val{DISS}) where {G,q,DISS}
    S = eltype(du)
    st, sv, var, inv_h = point(work, spacings, I, Val(G))
    x = TGH.point_position(origins, spacings, I[4], I)
    εh = TGH.dissipation_rate(ε_KO, t, x) * inv_h
    w1 = TGH.derivative_weights(S, Val(q), Val(1))
    wD = TGH.dissipation_weights(S, TGH.dissipation_rank(Val(q)))
    hv = SVector{NC,S}(@ntuple 10 v -> (@inbounds work[var + (v - 1) * sv]))
    Πv = SVector{NC,S}(@ntuple 10 v -> (@inbounds work[var + (NC + v - 1) * sv]))
    ∂h = @ntuple 3 d -> inv_h * SVector{NC,S}(@ntuple 10 v ->
        TGH.axis_stencil(w1, work, var + (v - 1) * sv, st[d]))
    _, gu4, α, β, γu, sqrtγ = TGH.metric_quantities(TGH._sym4(hv))
    a_div = α / sqrtγ
    o, sd = TGH.state_offset(du, I)
    @nexprs 10 v -> (@inbounds du[o + (v - 1) * sd] =
        TGH._dth(work, var + (v - 1) * sv, st, εh, β, a_div, ∂h[1][v], ∂h[2][v], ∂h[3][v],
                 Πv[v], wD, Val(DISS)))
    A = TGH._scale(α * sqrtγ, γu)
    divβ, divA = TGH.metric_divergences(gu4, α, β, γu, sqrtγ, ∂h)
    store_coefficients!(coef, I, β, divβ, divA, A)
    return nothing
end

@inline function source_point!(du, work, Hwork, origins, spacings, damping, γ2, t, I,
                               ::Val{G}, ::Val{q}, ::Val{HASH}) where {G,q,HASH}
    S = eltype(du)
    st, sv, var, inv_h = point(work, spacings, I, Val(G))
    x = TGH.point_position(origins, spacings, I[4], I)
    w1 = TGH.derivative_weights(S, Val(q), Val(1))
    hv = SVector{NC,S}(@ntuple 10 v -> (@inbounds work[var + (v - 1) * sv]))
    ∂h = @ntuple 3 d -> inv_h * SVector{NC,S}(@ntuple 10 v ->
        TGH.axis_stencil(w1, work, var + (v - 1) * sv, st[d]))
    o, sd = TGH.state_offset(du, I)
    ∂ₜh = SVector{NC,S}(@ntuple 10 v -> (@inbounds du[o + (v - 1) * sd]))
    g4, gu4, α, _, _, sqrtγ = TGH.metric_quantities(TGH._sym4(hv))
    Hl, dHl = TGH.gauge_source(S, Hwork, (I[1], I[2], I[3]), I[4], Val(HASH), x, t, hv,
                               ∂ₜh, ∂h)
    msrc = TGH.gh_node_source_lean(g4, gu4, α, sqrtγ, ∂ₜh, ∂h, Hl, dHl,
                                   TGH.damping_rate(damping, t, x), γ2)
    @nexprs 10 v -> (@inbounds du[o + (NC + v - 1) * sd] = msrc[v])
    return nothing
end

@inline function pi_point!(du, coef, work, origins, spacings, ε_KO, t, I, vs, ::Val{G},
                           ::Val{q}, ::Val{DISS}) where {G,q,DISS}
    S = eltype(du)
    st, sv, var, inv_h = point(work, spacings, I, Val(G))
    x = TGH.point_position(origins, spacings, I[4], I)
    εh = TGH.dissipation_rate(ε_KO, t, x) * inv_h
    c = load_coefficients(S, coef, I)
    o, sd = TGH.state_offset(du, I)
    for v in vs
        i = o + (NC + v - 1) * sd
        @inbounds du[i] = TGH.gh_rhs_pi(S, work, var, st, sv, v, inv_h, εh, c, Val(q),
                                        Val(DISS)) + du[i]
    end
    return nothing
end

@kernel function k_head!(du, coef, @Const(work), Hwork, @Const(origins), @Const(spacings),
                         damping, γ2, ε_KO, t, ::Val{G}, ::Val{q}, ::Val{HASH},
                         ::Val{DISS}) where {G,q,HASH,DISS}
    head_point!(du, coef, work, Hwork, origins, spacings, damping, γ2, ε_KO, t,
                @index(Global, NTuple), Val(G), Val(q), Val(HASH), Val(DISS))
end
@kernel function k_coefficients!(du, coef, @Const(work), @Const(origins), @Const(spacings),
                                 ε_KO, t, ::Val{G}, ::Val{q}, ::Val{DISS}) where {G,q,DISS}
    coefficients_point!(du, coef, work, origins, spacings, ε_KO, t,
                        @index(Global, NTuple), Val(G), Val(q), Val(DISS))
end
@kernel function k_source!(du, @Const(work), Hwork, @Const(origins), @Const(spacings),
                           damping, γ2, t, ::Val{G}, ::Val{q}, ::Val{HASH}) where {G,q,HASH}
    source_point!(du, work, Hwork, origins, spacings, damping, γ2, t,
                  @index(Global, NTuple), Val(G), Val(q), Val(HASH))
end
@kernel function k_pi!(du, @Const(coef), @Const(work), @Const(origins), @Const(spacings),
                       ε_KO, t, ::Val{G}, ::Val{q}, ::Val{DISS}) where {G,q,DISS}
    pi_point!(du, coef, work, origins, spacings, ε_KO, t, @index(Global, NTuple), 1:NC,
              Val(G), Val(q), Val(DISS))
end
# One component a lane: the range is the box, the component, the block.
@kernel function k_pi_component!(du, @Const(coef), @Const(work), @Const(origins),
                                 @Const(spacings), ε_KO, t, ::Val{G}, ::Val{q},
                                 ::Val{DISS}) where {G,q,DISS}
    J = @index(Global, NTuple)
    pi_point!(du, coef, work, origins, spacings, ε_KO, t, (J[1], J[2], J[3], J[5]),
              J[4]:J[4], Val(G), Val(q), Val(DISS))
end

# --- the case ----------------------------------------------------------------------

case = gauge_wave_case(T; ε_KO=T(1 // 2), γ0=one(T), γ2=zero(T))
forest = gh_forest(T, case; N=N, roots=ROOTS)
U = FieldSet{T}(forest, 20; G=Q ÷ 2 + 1, centering=vertexcentered(3),
                parity=state_parity(forest), backend=backend)
fill_exact!(U, case, zero(T); interior=case.interior)
u = statevector(U)
gather!(u, U)
# The scalar kernel everywhere, so that the CPU check compares like with like.
p = GHProblem(U, GhostSchedule(U, Operators(prolongation=Q + 2, restriction=Q + 2)), case;
              q=Q, t=zero(T), simd_width=1)
TGH.prepare!(p, u, zero(T))
nb = nblocks(U)
npts = nb * N^3
ext = TreeAMR.ownextents(U)
@printf("# rhs_split: wave N=%d roots=%d blocks=%d points=%.3e backend=%s threads=%d julia=%s\n",
        N, ROOTS, nb, npts, nameof(typeof(backend)), Threads.nthreads(), VERSION)

ref, du = fill!(similar(u), 0), fill!(similar(u), 0)
args(d) = TGH.gh_rhs_kernel_args(p, d, zero(T))
# The package's argument list, by `gh_rhs_kernel!`'s signature.
d_, work, Hwork, origins, spacings, _, damping, γ2, ε_KO, _, t_ = args(du)[1:11]
vG, vq, vH, vD = args(du)[17:20]
coef = similar(d_, T, (size(d_, 1), size(d_, 2), size(d_, 3), NCOEF, nb))

# --- timing one kernel over its workgroups -------------------------------------------

function launch_gcn(f)
    ONDEVICE || (f(); return "")
    io = IOBuffer()
    Core.eval(Main, :(AMDGPU.@device_code_gcn io = $io $f()))
    return String(take!(io))
end
const ASM_KEYS = (".vgpr_count:", ".vgpr_spill_count:", ".sgpr_spill_count:",
                  "; ScratchSize:", "; Occupancy:")
asm_counts(asm) = join(unique(strip(l) for l in eachline(IOBuffer(asm))
                              if any(k -> startswith(strip(l), k), ASM_KEYS)), "  ")

# The launch of `kernel` with the workgroup `wg` of its range, or the backend's own.
launcher(kernel, range, wg, a) = wg === nothing ?
                                 (k = kernel(backend); () -> k(a...; ndrange=range)) :
                                 (k = kernel(backend, wg); () -> k(a...; ndrange=range))
box = (ext..., nb)
shapes = unique(Any[nothing, (TGH.packed_workgroup(ext)..., 1),
                    (TGH.packed_workgroup(ext; lanes=128)..., 1),
                    (TGH.packed_workgroup(ext; lanes=64)..., 1), (min(64, ext[1]), 1, 1, 1)])

function sweep(name, kernel, range, shapes, a)
    best, fastest = Inf, nothing
    for wg in shapes
        label = wg === nothing ? "backend" : join(wg, "x")
        try
            f = launcher(kernel, range, wg, a)
            asm = launch_gcn(f)
            t = timeit(f)
            write(joinpath(OUT, "gcn-$(name)-$(label).s"), asm)
            @printf("  %-8s %-14s %9.3f ms  %7.3f ns/pt   %s\n", name, label, 1e3t,
                    1e9t / npts, asm_counts(asm))
            t < best && ((best, fastest) = (t, f))
        catch e
            @printf("  %-8s %-14s failed: %s\n", name, label, first(sprint(showerror, e), 300))
        end
        flush(stdout)
    end
    return fastest
end

a_fused(d) = args(d)
a_head = (d_, coef, work, Hwork, origins, spacings, damping, γ2, ε_KO, t_, vG, vq, vH, vD)
a_coef = (d_, coef, work, origins, spacings, ε_KO, t_, vG, vq, vD)
a_src = (d_, work, Hwork, origins, spacings, damping, γ2, t_, vG, vq, vH)
a_pi = (d_, coef, work, origins, spacings, ε_KO, t_, vG, vq, vD)

println("## each kernel by itself")
f_fused = sweep("fused", TGH.gh_rhs_kernel!, box, shapes, a_fused(ref))
f_head = sweep("K1", k_head!, box, shapes, a_head)
f_coef = sweep("K1a", k_coefficients!, box, shapes, a_coef)
f_src = sweep("K1b", k_source!, box, shapes, a_src)
f_pi = sweep("K2", k_pi!, box, shapes, a_pi)
# The component is the fourth axis: 64 lanes of a row, or a packed box, of one component.
f_piv = sweep("K2v", k_pi_component!, (ext..., NC, nb),
              unique(Any[nothing; [(wg[1:3]..., 1, 1) for wg in shapes if wg !== nothing]]),
              a_pi)

println("## the right-hand side, each kernel with its fastest workgroup")
f_fused(); sync()
scale = maximum(abs, ref)
failed = false
for (name, parts) in ("fused" => (f_fused,), "two" => (f_head, f_pi),
                      "two, K2v" => (f_head, f_piv), "three" => (f_coef, f_src, f_pi),
                      "three, K2v" => (f_coef, f_src, f_piv))
    any(isnothing, parts) && (println("  $name: a part failed"); global failed = true; continue)
    run() = foreach(f -> f(), parts)
    t = timeit(run)
    if name == "fused"
        @printf("  %-12s %9.3f ms  %7.3f ns/pt\n", name, 1e3t, 1e9t / npts)
        continue
    end
    fill!(du, 0)
    run(); sync()
    err = mapreduce((a, b) -> abs(a - b), max, du, ref) / scale
    @printf("  %-12s %9.3f ms  %7.3f ns/pt   du off the fused kernel's by %.1e of its maximum\n",
            name, 1e3t, 1e9t / npts, err)
    err < 1e-12 || (global failed = true)
end
println(failed ? "# FAILED" : "# done")
failed && exit(1)
