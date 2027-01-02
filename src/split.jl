# The right-hand side split into several kernels (added 2027-01-01; `CODE.md`, "The
# right-hand side split into kernels").
#
# The fused kernel (`gh_rhs_kernel!`) wants every vector register of an AMD GPU's lane,
# and a hole's spills. A compute unit then holds one wavefront, and nothing runs while it
# waits for memory. Here the same arithmetic is four launches that hand their numbers on
# through memory:
#
#   1. `gh_split_coefficients!`  `∂ₜh`, and the thirteen coefficients the Π components
#                                read, from the state and its first derivatives;
#   2. `gh_split_source!`        the source, from the state, its first derivatives (formed
#                                again) and the stored `∂ₜh`, into `∂ₜΠ`'s slots;
#   3. `gh_split_pi!`            one Π component a lane, added to its source;
#   4. `gh_split_layer!`         with a hole: its layer and core, from the stored `F`.
#
# 1 to 3 know nothing of the interior and run in the core too, whose stale data may make
# `F` a `NaN`. Launch 4 overwrites every such point and never multiplies one: in the core
# `gh_rhs_point!` stores the core's own `du` and reads no `F`, as in the fused kernel. So
# `0 · NaN` is not formed, which is what the rule that `F` is not evaluated where `w = 0`
# is for.

# β^i, ∂_iβ^i, ∂_i(α√γ γ^{ij}) and the six of α√γ γ^{ij}.
const NSPLIT = 13

"""
    default_split_rhs(backend) -> Bool

Whether the right-hand side on a brick is launched as the kernels of `split.jl` instead
of the fused one: on an AMD GPU, where they are 1.6 to 1.9 times faster (`CODE.md`, "The
right-hand side split into kernels"). An H200 gains about 6 % from such a split, and the
CPU loses by it. The backend is told by its type's name, as
[`default_workgroupsize`](@ref) tells it.
"""
default_split_rhs(backend) = is_amd_gpu(backend)

# The coefficients' array, or `nothing` for the fused kernel: one per problem, shared by
# the problems made from it, like `diag`.
split_work(U::FieldSet{T}, split::Bool) where {T} =
    split ? FieldSet{T}(U.forest, NSPLIT; G=0, centering=U.centering,
                        parity=even_parity(U.forest, NSPLIT),
                        rotation=identity_rotation(U.forest, NSPLIT),
                        backend=get_backend(U.work)) : nothing

# `p` with the split kernels or with the fused one, everything else its own: what
# compares the two on a problem that `evolve!` built.
function with_split_rhs(p::GHProblem, split::Bool)
    coef = split_work(p.U, split)
    names = fieldnames(GHProblem)
    vals = ntuple(i -> names[i] === :split ? coef : getfield(p, i), length(names))
    P = typeof(p).parameters
    return GHProblem{P[1:end-1]...,typeof(coef)}(vals...)
end

# The point's strides and linear index in the working array, and `1/h`, as
# `gh_rhs_point!` forms them.
@inline function split_point(work, spacings, I, ::Val{G}) where {G}
    st, sv, sb = work_strides(work)
    var = 1 + (I[4] - 1) * sb + (I[1] + G[1] - 1) * st[1] + (I[2] + G[2] - 1) * st[2] +
          (I[3] + G[3] - 1) * st[3]
    return st, sv, var, inv(spacings[I[4]])
end

# The state at the point and the 30 first derivatives of `h`, as `gh_rhs_head` forms them.
@inline function split_gradients(::Type{T}, work, var::Int, st, sv::Int, inv_h,
                                 ::Val{q}) where {T,q}
    w1 = derivative_weights(T, Val(q), Val(1))
    hv = SVector{NC,T}(@ntuple 10 v -> (@inbounds work[var + (v - 1) * sv]))
    ∂h = @ntuple 3 d -> inv_h * SVector{NC,T}(@ntuple 10 v ->
        axis_stencil(w1, work, var + (v - 1) * sv, st[d]))
    return hv, ∂h
end

# `gh_rhs_head` without its source: the same operations in the same order.
@inline function split_coefficients_point!(du, coef, work, origins, spacings, ε_KO, t, I,
                                           ::Val{G}, ::Val{q}, ::Val{DISS}) where {G,q,DISS}
    T = eltype(du)
    st, sv, var, inv_h = split_point(work, spacings, I, Val(G))
    x = point_position(origins, spacings, I[4], I)
    εh = dissipation_rate(ε_KO, t, x) * inv_h
    wD = dissipation_weights(T, dissipation_rank(Val(q)))
    hv, ∂h = split_gradients(T, work, var, st, sv, inv_h, Val(q))
    Πv = SVector{NC,T}(@ntuple 10 v -> (@inbounds work[var + (NC + v - 1) * sv]))
    _, gu4, α, β, γu, sqrtγ = metric_quantities(_sym4(hv))
    a_div = α / sqrtγ
    o, sd = state_offset(du, I)
    @nexprs 10 v -> (@inbounds du[o + (v - 1) * sd] =
        _dth(work, var + (v - 1) * sv, st, εh, β, a_div, ∂h[1][v], ∂h[2][v], ∂h[3][v],
             Πv[v], wD, Val(DISS)))
    A = _scale(α * sqrtγ, γu)
    divβ, divA = metric_divergences(gu4, α, β, γu, sqrtγ, ∂h)
    c = (β[1], β[2], β[3], divβ, divA[1], divA[2], divA[3],
         A[1, 1], A[1, 2], A[1, 3], A[2, 2], A[2, 3], A[3, 3])
    oc, sc = state_offset(coef, I)
    @nexprs 13 k -> (@inbounds coef[oc + (k - 1) * sc] = c[k])
    return nothing
end

@inline function split_source_point!(du, work, Hwork, origins, spacings, damping, γ2, t, I,
                                     ::Val{G}, ::Val{q}, ::Val{HASH}, mat,
                                     ::Val{HASMATTER}) where {G,q,HASH,HASMATTER}
    T = eltype(du)
    b = I[4]
    inner = (I[1], I[2], I[3])
    st, sv, var, inv_h = split_point(work, spacings, I, Val(G))
    x = point_position(origins, spacings, b, I)
    hv, ∂h = split_gradients(T, work, var, st, sv, inv_h, Val(q))
    o, sd = state_offset(du, I)
    ∂ₜh = SVector{NC,T}(@ntuple 10 v -> (@inbounds du[o + (v - 1) * sd]))
    g4, gu4, α, β, γu, sqrtγ = metric_quantities(_sym4(hv))
    Hl, dHl = gauge_source(T, Hwork, inner, b, Val(HASH), x, t, hv, ∂ₜh, ∂h)
    msrc = gh_node_source_lean(g4, gu4, α, sqrtγ, ∂ₜh, ∂h, Hl, dHl,
                               damping_rate(damping, t, x), γ2)
    if HASMATTER
        m = matter_at(T, mat, inner, b)
        msrc = msrc + matter_source(g4, α, β, γu, sqrtγ, m.ρ, m.S, m.Sij)
    end
    @nexprs 10 v -> (@inbounds du[o + (NC + v - 1) * sd] = msrc[v])
    return nothing
end

@inline function split_pi_point!(du, coef, work, origins, spacings, ε_KO, t, I, v::Int,
                                 ::Val{G}, ::Val{q}, ::Val{DISS}) where {G,q,DISS}
    T = eltype(du)
    st, sv, var, inv_h = split_point(work, spacings, I, Val(G))
    εh = dissipation_rate(ε_KO, t, point_position(origins, spacings, I[4], I)) * inv_h
    oc, sc = state_offset(coef, I)
    c = @ntuple 13 k -> (@inbounds coef[oc + (k - 1) * sc])
    head = (; β=SVector{3,T}(c[1], c[2], c[3]), divβ=c[4],
            divA=SVector{3,T}(c[5], c[6], c[7]),
            A=SMatrix{3,3,T}(c[8], c[9], c[10], c[9], c[11], c[12], c[10], c[12], c[13]))
    o, sd = state_offset(du, I)
    i = o + (NC + v - 1) * sd
    @inbounds du[i] = gh_rhs_pi(T, work, var, st, sv, v, inv_h, εh, head, Val(q),
                                Val(DISS)) + du[i]
    return nothing
end

@kernel function gh_split_coefficients!(du, coef, @Const(work), @Const(origins),
                                        @Const(spacings), ε_KO, t, ::Val{G}, ::Val{q},
                                        ::Val{DISS}) where {G,q,DISS}
    I = @index(Global, NTuple)                    # (i1, i2, i3, block)
    split_coefficients_point!(du, coef, work, origins, spacings, ε_KO, t, I, Val(G),
                              Val(q), Val(DISS))
end

@kernel function gh_split_source!(du, @Const(work), Hwork, @Const(origins),
                                  @Const(spacings), damping, γ2, t, ::Val{G}, ::Val{q},
                                  ::Val{HASH}, mat,
                                  ::Val{HASMATTER}) where {G,q,HASH,HASMATTER}
    I = @index(Global, NTuple)
    split_source_point!(du, work, Hwork, origins, spacings, damping, γ2, t, I, Val(G),
                        Val(q), Val(HASH), mat, Val(HASMATTER))
end

@kernel function gh_split_pi!(du, @Const(coef), @Const(work), @Const(origins),
                              @Const(spacings), ε_KO, t, ::Val{G}, ::Val{q},
                              ::Val{DISS}) where {G,q,DISS}
    J = @index(Global, NTuple)                    # (i1, i2, i3, component, block)
    split_pi_point!(du, coef, work, origins, spacings, ε_KO, t, (J[1], J[2], J[3], J[5]),
                    J[4], Val(G), Val(q), Val(DISS))
end

# The layers and the cores: `gh_rhs_point!` with `F` read from `du`. It leaves a point
# outside every layer alone, which most are.
@kernel function gh_split_layer!(du, @Const(work), Hwork, @Const(origins),
                                 @Const(spacings), bg, damping, γ2, ε_KO, interior, t, tw,
                                 t_f, rate, trail, fitp, ::Val{G}, ::Val{q}, ::Val{HASH},
                                 ::Val{DISS}, ::Val{INT}) where {G,q,HASH,DISS,INT}
    I = @index(Global, NTuple)
    gh_rhs_point!(du, work, Hwork, origins, spacings, bg, damping, γ2, ε_KO, interior, t,
                  tw, t_f, rate, trail, fitp, I, Val(G), Val(q), Val(HASH), Val(DISS),
                  Val(INT), nothing, Val(false), Val(true))
end

# `F` at a point as launches 1 to 3 left it in `du`.
@inline function stored_rates(du, I)
    T = eltype(du)
    o, sd = state_offset(du, I)
    return SVector{NC,T}(@ntuple 10 v -> (@inbounds du[o + (v - 1) * sd])),
           SVector{NC,T}(@ntuple 10 v -> (@inbounds du[o + (NC + v - 1) * sd]))
end

# A workgroup of the box for the launch whose fourth axis is the component.
component_workgroup(::Nothing) = nothing
component_workgroup(wg) = (wg[1], wg[2], wg[3], 1, wg[4])

"""
    split_rhs!(du, p, t, at)

[`rhs!`](@ref) on a brick as the launches of `split.jl`, in their order. `du` is the
fused kernel's to roundoff: the arithmetic is the same, and a compiler fuses
multiply-adds differently in different kernels. `at` is the bound matter adapter or
`nothing`.
"""
function split_rhs!(du, p::GHProblem, t, at)
    d, work, Hwork, origins, spacings, bg, damping, γ2, ε_KO, interior, tt, tw, t_f, rate,
    trail, fitp, vG, vq, vH, vD, vI, _, mat, vM = gh_rhs_kernel_args(p, du, t, at)
    coef, wg = p.split.work, p.workgroupsize
    map_blocks!(gh_split_coefficients!, p.U, d, coef, work, origins, spacings, ε_KO, tt,
                vG, vq, vD; workgroupsize=wg)
    map_blocks!(gh_split_source!, p.U, d, work, Hwork, origins, spacings, damping, γ2, tt,
                vG, vq, vH, mat, vM; workgroupsize=wg)
    # Not `map_blocks!`, whose range is a block's box: the component is an axis of its own
    # before the block, which stays last, so that the CPU launches by owner.
    backend = get_backend(work)
    TreeAMR.launch_by_owner!(gh_split_pi!, backend, d, coef, work, origins, spacings,
                             ε_KO, tt, vG, vq, vD;
                             ndrange=(size(d, 1), size(d, 2), size(d, 3), NC, size(d, 5)),
                             workgroupsize=component_workgroup(wg))
    synchronize(backend)
    interior === nothing ||
        map_blocks!(gh_split_layer!, p.U, d, work, Hwork, origins, spacings, bg, damping,
                    γ2, ε_KO, interior, tt, tw, t_f, rate, trail, fitp, vG, vq, vH, vD, vI;
                    workgroupsize=wg)
    return nothing
end
