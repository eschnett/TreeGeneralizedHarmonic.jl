# Variants of the ball's kernel, one change each (added 2026-12-30), for
# `bench/ball_rhs_lab.jl extra=bench/ball_rhs_variants.jl`.
using TreeAMR: chart_map, chart_jacobian, chart_hessian
using Base.Cartesian: @ntuple, @nexprs

# --- the shells -------------------------------------------------------------------

# The thirteen-patch ball's map without a closure and without a run-time index into a
# tuple: `x`, `J` and `H` of TreeMultiPatch's `shell_position`, `shell_jacobian` and
# `shell_hessian`, term for term.
@inline pick(t, i) = ifelse(i == 1, t[1], ifelse(i == 2, t[2], t[3]))
@inline function lean_parts(b, ξ0, p)
    P = TMP.full_patch(b, p)
    ξ = TMP.full_point(b, ξ0, p)
    f = b.full
    n, Lc = f.roots[1], f.Lc
    k, s, prof = lean_profile(f, P, ξ)
    fa = @ntuple 3 j -> ifelse(j == k, s * Lc, Lc * (2 * ξ[j] / n - 1))
    return fa, k, 2Lc / n, prof
end
@inline function lean_profile(b, p, ξ)
    k, s, outer = TMP.ball_shell(b, p)
    ξk = pick(ξ, k)
    outer || return k, s, TMP.blended_profile(ξk, b.roots[2], b.Rm, zero(ξk))
    return k, s, TMP.outer_profile(b, ξk, typeof(ξk))
end
@inline function lean_map(b, ξ, p)
    f, k, a, prof = lean_parts(b, ξ, p)
    nf = sqrt(f[1]^2 + f[2]^2 + f[3]^2)
    return @ntuple 3 i -> prof[1] * f[i] + (prof[4] / nf) * f[i]
end
@inline function lean_G(f, k, a, prof)
    A, A′, _, B, B′, _ = prof
    q = inv(sqrt(f[1]^2 + f[2]^2 + f[3]^2))
    q3 = q * q * q
    dq = @ntuple 3 e -> ifelse(e == k, zero(q), -a * f[e] * q3)
    G = A + B * q
    dG = @ntuple 3 e -> ifelse(e == k, A′ + B′ * q, zero(q)) + B * dq[e]
    return q, q3, dq, G, dG
end
@inline fd(e, i, k, a) = ifelse((e != k) & (i == e), a, zero(a))
@inline function lean_jacobian(b, ξ, p)
    f, k, a, prof = lean_parts(b, ξ, p)
    _, _, _, G, dG = lean_G(f, k, a, prof)
    return @ntuple 3 i -> (@ntuple 3 e -> dG[e] * f[i] + G * fd(e, i, k, a))
end
@inline function ddG(e, b, f, k, a, q, q3, q5, dq, A″, B, B′, B″)
    z = zero(q)
    ddq = ifelse((e == k) | (b == k), z,
                 a^2 * (3 * (f[e] * f[b]) * q5 - ifelse(e == b, q3, z)))
    return ifelse((e == k) & (b == k), A″ + B″ * q, z) + ifelse(e == k, B′ * dq[b], z) +
           ifelse(b == k, B′ * dq[e], z) + B * ddq
end
@inline function lean_hessian(l, ξ, p)
    f, k, a, prof = lean_parts(l, ξ, p)
    _, _, A″, B, B′, B″ = prof
    q, q3, dq, _, dG = lean_G(f, k, a, prof)
    q5 = q3 * q^2
    D11 = ddG(1, 1, f, k, a, q, q3, q5, dq, A″, B, B′, B″)
    D12 = ddG(1, 2, f, k, a, q, q3, q5, dq, A″, B, B′, B″)
    D13 = ddG(1, 3, f, k, a, q, q3, q5, dq, A″, B, B′, B″)
    D22 = ddG(2, 2, f, k, a, q, q3, q5, dq, A″, B, B′, B″)
    D23 = ddG(2, 3, f, k, a, q, q3, q5, dq, A″, B, B′, B″)
    D33 = ddG(3, 3, f, k, a, q, q3, q5, dq, A″, B, B′, B″)
    D = ((D11, D12, D13), (D12, D22, D23), (D13, D23, D33))
    return @ntuple 3 i -> (@ntuple 3 e -> (@ntuple 3 c ->
        D[e][c] * f[i] + dG[e] * fd(c, i, k, a) + dG[c] * fd(e, i, k, a)))
end

struct AtlasMap end
struct LeanMap end
struct LateAtlasMap end # the atlas's Hessian after the source
struct LateLeanMap end  # and the lean one
struct NoMap end        # the ablation: a constant map, the chain rule's arithmetic kept
@inline geometry(::AtlasMap, l, ξ, p) =
    (chart_map(l, ξ, p), chart_jacobian(l, ξ, p), chart_hessian(l, ξ, p))
@inline geometry(::LeanMap, l, ξ, p) =
    (lean_map(l, ξ, p), lean_jacobian(l, ξ, p), lean_hessian(l, ξ, p))
# `gh_shell_head` takes a Hessian to evaluate late from the tree that has it.
struct LeanHessian{L,X}
    layout::L
    ξ::X
    p::Int
end
if isdefined(TGH, :LateHessian)
    @inline TGH.hessian_values(H::LeanHessian) = lean_hessian(H.layout, H.ξ, H.p)
    @inline geometry(::LateAtlasMap, l, ξ, p) =
        (chart_map(l, ξ, p), chart_jacobian(l, ξ, p), TGH.LateHessian(l, ξ, p))
    @inline geometry(::LateLeanMap, l, ξ, p) =
        (lean_map(l, ξ, p), lean_jacobian(l, ξ, p), LeanHessian(l, ξ, p))
end
@inline function geometry(::NoMap, l, ξ, p)
    o, z = one(ξ[1]), zero(ξ[1])
    c = ξ[1] * oftype(o, 1//1024)
    H1 = ((c, z, z), (z, c, z), (z, z, c))
    return ξ, ((o, c, z), (z, o, c), (c, z, o)), (H1, H1, H1)
end

@inline function lab_shell_point!(du, work, Hwork, origins, spacings, patches, layout,
                                  damping, γ2, ε_KO, t, I, map, ::Val{G}, ::Val{q},
                                  ::Val{HASH}, ::Val{DISS}) where {G,q,HASH,DISS}
    b = I[4]
    T = eltype(du)
    inv_h = inv(spacings[b])
    st, sv, sb = TGH.work_strides(work)
    var = 1 + (b - 1) * sb + (I[1] + G[1] - 1) * st[1] + (I[2] + G[2] - 1) * st[2] +
          (I[3] + G[3] - 1) * st[3]
    ξ = TGH.point_position(origins, spacings, b, I)
    x, J, H = geometry(map, layout, ξ, Int(patches[b]))
    K = TGH._inv3(J)
    γ0 = TGH.damping_rate(damping, t, x)
    εi = TGH.dissipation_rate(ε_KO, t, x) * inv_h
    εh = (εi * TGH._norm3(K[1]), εi * TGH._norm3(K[2]), εi * TGH._norm3(K[3]))
    o, sd = TGH.state_offset(du, I)
    TGH.gh_shell_store!(du, o, sd, T, work, Hwork, (I[1], I[2], I[3]), b, x, t, var, st,
                        sv, inv_h, γ0, γ2, εh, K, H, Val(q), Val(HASH), Val(DISS))
    return nothing
end

@kernel function lab_shell!(du, @Const(work), Hwork, @Const(origins), @Const(spacings),
                            @Const(corigins), @Const(cspacings), @Const(patches), layout,
                            bg, damping, γ2, ε_KO, interior, t, tw, t_f, rate, trail,
                            fitp, ::Val{G}, ::Val{q}, ::Val{HASH}, ::Val{DISS},
                            ::Val{INT}, ::Val{W}, mat, hm, map) where {G,q,HASH,DISS,INT,W}
    I = @index(Global, NTuple)
    lab_shell_point!(du, work, Hwork, origins, spacings, patches, layout, damping, γ2,
                     ε_KO, t, I, map, Val(G), Val(q), Val(HASH), Val(DISS))
end

# --- the cube ---------------------------------------------------------------------

# The evolved region first: a point outside every hole's layer stores `F` as each
# component is finished, the kernel of a mesh without a hole; the rest is the package's.
@inline function lab_cube_point!(du, work, Hwork, origins, spacings, bg, damping, γ2,
                                 ε_KO, interior, t, tw, t_f, rate, trail, fitp, I,
                                 ::Val{G}, ::Val{q}, ::Val{HASH}, ::Val{DISS},
                                 ::Val{INT}) where {G,q,HASH,DISS,INT}
    x = TGH.point_position(origins, spacings, I[4], I)
    if TGH.outside_all(interior, t, x)
        TGH.gh_rhs_point!(du, work, Hwork, origins, spacings, bg, damping, γ2, ε_KO,
                          nothing, t, tw, t_f, rate, trail, fitp, I, Val(G), Val(q),
                          Val(HASH), Val(DISS), Val(:none))
    else
        TGH.gh_rhs_point!(du, work, Hwork, origins, spacings, bg, damping, γ2, ε_KO,
                          interior, t, tw, t_f, rate, trail, fitp, I, Val(G), Val(q),
                          Val(HASH), Val(DISS), Val(INT))
    end
    return nothing
end
@kernel function lab_cube!(du, @Const(work), Hwork, @Const(origins), @Const(spacings),
                           bg, damping, γ2, ε_KO, interior, t, tw, t_f, rate, trail,
                           fitp, ::Val{G}, ::Val{q}, ::Val{HASH}, ::Val{DISS},
                           ::Val{INT}, ::Val{W}, mat, hm) where {G,q,HASH,DISS,INT,W}
    I = @index(Global, NTuple)
    lab_cube_point!(du, work, Hwork, origins, spacings, bg, damping, γ2, ε_KO, interior,
                    t, tw, t_f, rate, trail, fitp, I, Val(G), Val(q), Val(HASH),
                    Val(DISS), Val(INT))
end

# Both, branching per block as the package's kernel does.
@kernel function lab_both!(du, @Const(work), Hwork, @Const(origins), @Const(spacings),
                           @Const(corigins), @Const(cspacings), @Const(patches), layout,
                           bg, damping, γ2, ε_KO, interior, t, tw, t_f, rate, trail,
                           fitp, ::Val{G}, ::Val{q}, ::Val{HASH}, ::Val{DISS},
                           ::Val{INT}, ::Val{W}, mat, hm, map) where {G,q,HASH,DISS,INT,W}
    I = @index(Global, NTuple)
    if patches[I[4]] == 1
        lab_cube_point!(du, work, Hwork, corigins, cspacings, bg, damping, γ2, ε_KO,
                        interior, t, tw, t_f, rate, trail, fitp, I, Val(G), Val(q),
                        Val(HASH), Val(DISS), Val(INT))
    else
        lab_shell_point!(du, work, Hwork, origins, spacings, patches, layout, damping,
                         γ2, ε_KO, t, I, map, Val(G), Val(q), Val(HASH), Val(DISS))
    end
end

# The largest difference of a variant's `du` from the package's, over a range.
function against(label, ref, du, U, r)
    wanted(label) || return nothing
    a = Array(lastview(TGH.statearray(du, U), r))
    b = lastview(ref, r)
    @printf("#   %-42s %s, largest difference %.2g of %.3g\n", label,
            isequal(a, b) ? "bit for bit" : "not bit for bit", maximum(abs, a .- b),
            maximum(abs, b))
    return nothing
end

push!(EXTRA_ROWS, function (e)
    U = e.p.U
    # The rows before have written `du` with other kernels: the package's, once more.
    TGH.gh_ball_rhs_kernel!(BACKEND)(e.balla...; ndrange=(e.N + 1, e.N + 1, e.N + 1, e.nb))
    sync()
    ref = Array(TGH.statearray(e.du, U))
    row1(l, k, a, r; kw...) = (row(l, k, a, e.N, length(r); kw...);
                               against(l, ref, e.du, U, r))
    all = 1:e.nb
    row1("shells alone, atlas map", lab_shell!, (e.balls..., AtlasMap()), e.s)
    row1("shells alone, lean map", lab_shell!, (e.balls..., LeanMap()), e.s)
    if isdefined(TGH, :LateHessian)
        row1("shells alone, atlas map, late Hessian", lab_shell!, (e.balls..., LateAtlasMap()), e.s)
        row1("shells alone, lean map, late Hessian", lab_shell!, (e.balls..., LateLeanMap()), e.s)
    end
    row1("shells alone, constant map (ablation)", lab_shell!, (e.balls..., NoMap()), e.s)
    row1("cube alone, evolved first", lab_cube!, e.brickc, e.c)
    row1("both, lean map, evolved first", lab_both!, (e.balla..., LeanMap()), all)
    if DEVICE
        inl = Base.invokelatest(() -> CUDA.CUDABackend(; always_inline=true))
        row1("inlined: ball all", TGH.gh_ball_rhs_kernel!, e.balla, all; backend=inl)
        row1("inlined: shells alone, lean map", lab_shell!, (e.balls..., LeanMap()), e.s;
             backend=inl)
        n = e.N + 1
        for wg in ((n, 1, 1, 1), (n, 5, 1, 1), (n, 10, 1, 1))
            row1("wg$(wg[2]) both, lean map, evolved first", lab_both!,
                 (e.balla..., LeanMap()), all; wg=wg)
        end
    end
end)
