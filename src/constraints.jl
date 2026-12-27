# The two constraint monitors, and the masked norms a run is judged by.
#
# `CODE.md`, "Analysis quantities": a run is judged by what it records,
# and the first two rows of that table are the constraints.
#
#   * the **gauge constraint** `C_a = Γ_a + H_a`, from the state and its
#     first derivatives — one stencil pass, a small fraction of a
#     right-hand side;
#   * the **ADM Hamiltonian and momentum constraints** `ℋ`, `ℳ_i`, from
#     the covariant Einstein tensor projected on the foliation normal,
#     with *every* second derivative of `g_ab` present: the spatial ones
#     from the same compact and tensor-product stencils the right-hand
#     side uses, and the `∂_t∂_i` and `∂_t∂_t` blocks **reconstructed from
#     the reduced evolution equations**, so that the monitor measures the
#     discrete dynamics and not a second, independent scheme (GHSO2's
#     construction, `notes/methods-ghso2.md`, "Diagnostics").
#
# The two are not independent: modulo the evolution equations the ADM
# constraints are combinations of `C_a` and its derivatives
# (`notes/methods-ghso2.md`, "Constraint damping"), which is why one
# damping term services both sectors. They fail differently all the same —
# `C_a` sees first derivatives, `ℋ` and `ℳ_i` see second ones — and both
# are in the record.
#
# Three things about this file are decisions rather than transcription,
# and each is stated where it is made:
#
#   * **which `∂_t g`**. The evolution relation `∂_t g = β^i ∂_i g +
#     (α/√γ)Π` without the Kreiss–Oliger term, and `∂_tΠ` from
#     `gh_node_rhs_expanded` — the reduced equation with its source and
#     its constraint damping, also without the dissipation. The
#     dissipation is `O(h^{q+1})`, one order below what these monitors
#     measure, and carrying it would mean differencing it as well.
#   * **the mask**. Every kernel here takes a mask and writes **zero**
#     where it says the point is not evolved, and the norms below divide
#     by the evolved volume rather than by the domain's. Step 4 has only
#     the trivial mask [`AllPoints`](@ref); step 5's interior is what it
#     exists for (`CLAUDE.md`, "The interior is masked in every norm").
#   * **the cost**. The ADM kernel holds a hundred second derivatives and
#     the full four-dimensional Ricci tensor at once, which is the
#     opposite of the right-hand side's streaming order and deliberately
#     so: it runs once per chunk, not once per stage. On a device it will
#     spill, and that is the right trade for a diagnostic; `CODE.md`'s
#     register budget is a statement about `gh_rhs_kernel!`.

"""
    AllPoints()

The trivial mask: every point is an evolved point.

Every norm and monitor in this package takes a mask, because from step 5
on there is a region — the damping layer and the frozen core inside the
horizon — that is *not* a numerical solution and must not be reported as
one (`CODE.md`, "The interior: a pointwise damping layer"). Until that
region exists the mask is this, and it is a type rather than a `nothing`
so that [`is_evolved`](@ref) is a plain dispatch and the kernels have no
branch on a missing argument.

It is `isbits` and empty, so it costs a kernel argument and nothing else.
"""
struct AllPoints end

"""
    is_evolved(mask, x) -> Bool

Whether the point at position `x` is evolved by the unmodified equations
— the predicate every masked norm, monitor and (from step 6) refinement
indicator asks.

`AllPoints` says yes everywhere. Step 5's interior says `r ≥ r_1`, with
`r` the distance to the hole's analytic center: a function of position
and time and of nothing about blocks, levels or ghost widths
(`CODE.md`).
"""
@inline is_evolved(::AllPoints, x) = true

# `dg[a, b, c] = ∂_c g_ab`, SpacetimeMetrics' derivative index order —
# the derivative axis *last*. `_dg4` builds GHSO2's, axis first; this is
# the transpose, and it exists because `gauge_constraint_at_node` is the
# one ported function that speaks SpacetimeMetrics' order, being fed
# straight from `dmetric` in its original home (`pointwise.jl`'s header).
# Written once, next to the conversion it mirrors.
@inline function _dg4_last(∂ₜg::SVector{NC,T},
                           ∂h::NTuple{3,SVector{NC,T}}) where {T}
    dt4 = _sym4(∂ₜg)
    dx4 = _sym4(∂h[1]); dy4 = _sym4(∂h[2]); dz4 = _sym4(∂h[3])
    return SArray{Tuple{4,4,4},T}(
        (c == 1 ? dt4[a,b] : c == 2 ? dx4[a,b] : c == 3 ? dy4[a,b] : dz4[a,b])
        for a in 1:4, b in 1:4, c in 1:4)
end

# `ddg[μ, ν, a, b] = ∂_μ∂_ν g_ab` from the ten packed second derivatives,
# which are indexed by the symmetric **pair** `(μν)` in exactly the order
# `_pack10` indexes `(ab)`: `(tt, tx, ty, tz, xx, xy, xz, yy, yz, zz)`.
# One packing convention, used on both index pairs.
@inline function _ddg4(dd::NTuple{NC,SVector{NC,T}}) where {T}
    m = ntuple(n -> _sym4(dd[n]), Val(NC))
    return SArray{Tuple{4,4,4,4},T}(
        m[_pairindex(μ, ν)][a, b]
        for μ in 1:4, ν in 1:4, a in 1:4, b in 1:4)
end

"""
    adm_constraints_at_node(g4, gu4, α, β, dg, ddg) -> (ℋ, ℳ::SVector{3})

The ADM Hamiltonian and momentum constraints at one point, as the
projections of the four-dimensional Einstein tensor on the foliation
normal `n^μ = (1, −β^i)/α`:

    ℋ   = 2 G_μν n^μ n^ν            = R³ + K² − K_ij K^ij
    ℳ_i = −G_μν n^μ γ^ν_i           = D_j(K^j_i − δ^j_i K)

Both vanish in vacuum. `dg[a, b, c] = ∂_a g_bc` and
`ddg[a, b, c, d] = ∂_a∂_b g_cd` are **GHSO2's** derivative index order,
derivative axes first, and their `t` slices are the ones the caller
reconstructed from the evolution equations — this function does not know
where they came from, which is what lets `test/constraints_tests.jl`
check it against a background's analytic derivatives with no mesh in
sight.

The Ricci tensor is the textbook one,

    R_ab = ∂_c Γ^c_ab − ∂_b Γ^c_ca + Γ^c_cd Γ^d_ab − Γ^c_bd Γ^d_ca ,

written out rather than reduced through the generalized-harmonic
identity `R_ab = −½ g^cd ∂_c∂_d g_ab + ∇_(a Γ_b) + …`. The reduced form
would be cheaper and is exactly what the evolution equations already
encode, so a monitor built on it would be checking the right-hand side
against itself; this one is an independent assembly, and the price is the
four-dimensional contraction. `CODE.md` prices the whole kernel at about
one right-hand-side evaluation, GHSO2 measured two, and the cadence is
per chunk.

`α`, `β` and `g4` come from [`metric_quantities`](@ref); nothing here is
recomputed from `h`.
"""
@inline function adm_constraints_at_node(g4::SMatrix{4,4,T},
                                         gu4::SMatrix{4,4,T}, α::T,
                                         β::SVector{3,T},
                                         dg::SArray{Tuple{4,4,4},T},
                                         ddg::SArray{Tuple{4,4,4,4},T}) where {T}
    # ∂_e g^{ab} = −g^{ac}(∂_e g_cd) g^{db}, the exact identity.
    dgu = ntuple(Val(4)) do e
        de = SMatrix{4,4,T}(dg[e, a, b] for a in 1:4, b in 1:4)
        -(gu4 * de) * gu4
    end

    # Γ_{a,bc} = ½(∂_b g_ac + ∂_c g_ab − ∂_a g_bc) and Γ^a_{bc}, exactly as
    # `gh_node_source` writes them.
    Γlll = SArray{Tuple{4,4,4},T}(
        (dg[b,a,c] + dg[c,a,b] - dg[a,b,c]) / 2 for a in 1:4, b in 1:4, c in 1:4)
    Γ4 = SArray{Tuple{4,4,4},T}(
        sum(gu4[a,x] * Γlll[x,b,c] for x in 1:4) for a in 1:4, b in 1:4, c in 1:4)
    # Γ^c_{cd}, the trace that is ∂_d ln√|g|.
    Γtr = SVector{4,T}(sum(Γ4[c,c,d] for c in 1:4) for d in 1:4)

    # ∂_e Γ_{a,bc} = ½(∂_e∂_b g_ac + ∂_e∂_c g_ab − ∂_e∂_a g_bc), contracted
    # immediately into the only two combinations the Ricci tensor needs:
    #   A_ab = ∂_c Γ^c_{ab},   B_ab = ∂_b Γ^c_{ca}.
    A = SMatrix{4,4,T}(
        sum(dgu[c][c,d] * Γlll[d,a,b] for c in 1:4, d in 1:4) +
        sum(gu4[c,d] * (ddg[c,a,d,b] + ddg[c,b,d,a] - ddg[c,d,a,b]) / 2
            for c in 1:4, d in 1:4)
        for a in 1:4, b in 1:4)
    B = SMatrix{4,4,T}(
        sum(dgu[b][c,d] * Γlll[d,c,a] for c in 1:4, d in 1:4) +
        sum(gu4[c,d] * (ddg[b,c,d,a] + ddg[b,a,d,c] - ddg[b,d,c,a]) / 2
            for c in 1:4, d in 1:4)
        for a in 1:4, b in 1:4)

    R = SMatrix{4,4,T}(
        A[a,b] - B[a,b] + sum(Γtr[d] * Γ4[d,a,b] for d in 1:4) -
        sum(Γ4[c,b,d] * Γ4[d,c,a] for c in 1:4, d in 1:4)
        for a in 1:4, b in 1:4)
    Rs = sum(gu4[a,b] * R[a,b] for a in 1:4, b in 1:4)

    # n^μ = (1, −β^i)/α, the future-pointing unit normal; n·n = −1, so
    # 2 G_μν n^μ n^ν = 2 R_μν n^μ n^ν + R.
    n = SVector{4,T}(one(T), -β[1], -β[2], -β[3]) / α
    Rnn = sum(R[a,b] * n[a] * n[b] for a in 1:4, b in 1:4)
    ℋ = 2 * Rnn + Rs
    # n_i = 0 for a spatial index, so γ^ν_i = δ^ν_i there; the `g` term is
    # written out anyway rather than dropped, because it is the definition
    # and costs four multiplies.
    ℳ = SVector{3,T}(
        -sum(n[a] * (R[a, i+1] - g4[a, i+1] * Rs / 2) for a in 1:4)
        for i in 1:3)
    return ℋ, ℳ
end

"""
    gh_constraint_kernel!(diag, work, Hwork, origins, spacings, mask, t,
                          ::Val{G}, ::Val{q}, ::Val{HASH})

The gauge constraint `C_a = Γ_a + H_a` at one owned point, written into
the `diag` field set's four `DIAG_CGH` slots, together with the mask
indicator in `DIAG_MASK`.

It needs the state and its **first** derivatives only, so it is one
stencil pass and a pointwise contraction — the cheap monitor, and the one
that can run at every chunk without thinking about it. `∂_t g` comes from
the first evolution equation `β^i ∂_i g + (α/√γ)Π`, which is what makes
this a statement about the evolved state rather than about a slice of it.

`C_a` is stored **lowered**, as `CODE.md`'s table names it and as the
Gundlach–Pretorius damping term uses it;
[`gauge_constraint_at_node`](@ref) returns the contravariant `C^μ` and is
fed `dg[a, b, c] = ∂_c g_ab`, SpacetimeMetrics' index order, because it is
the one ported function written against `dmetric`.
"""
@kernel function gh_constraint_kernel!(diag, @Const(work), Hwork,
                                       @Const(origins), @Const(spacings), mask, t,
                                       ::Val{G}, ::Val{q},
                                       ::Val{HASH}) where {G,q,HASH}
    I = @index(Global, NTuple)
    gh_constraint_point!(diag, work, Hwork, origins, spacings, mask, t, I, Val(G),
                         Val(q), Val(HASH))
end

# [`gh_constraint_kernel!`](@ref) at one point `I = (i1, i2, i3, block)` of a
# block whose spacing is physical: the brick's, and the ball's cube (holes in
# the cube, added 2026-11-30), whose blocks get their physical corners and
# spacings and so the brick's bits.
@inline function gh_constraint_point!(diag, work, Hwork, origins, spacings, mask, t,
                                      I, ::Val{G}, ::Val{q},
                                      ::Val{HASH}) where {G,q,HASH}
    b = I[4]
    inner = (I[1], I[2], I[3])
    T = eltype(diag)
    x = point_position(origins, spacings, b, I)

    # A masked point writes zeros and reads nothing (amended with the port to
    # TreeAMR 0.3): the frozen core's data need not be a metric, and since
    # closed blocks TreeAMR projects a reflecting wall plane onto each
    # variable's parity at every fill, which in the core at an octant's
    # corner leaves `g^{tt}` positive — `metric_quantities`' `sqrt` would
    # throw rather than give the `NaN` a multiplication by a zero `keep`
    # would. **A branch, not a multiplication by zero (fixed in step 5)**:
    # `0 · NaN = NaN`, `CLAUDE.md`'s trap, met here rather than in the
    # right-hand side; every masked slot in this file is written through a
    # branch for that reason.
    if !is_evolved(mask, x)
        _gauge_masked!(diag, inner, b, T)
    else
        inv_h = inv(spacings[b])
        w1 = derivative_weights(T, Val(q), Val(1))
        st, sv, sb = work_strides(work)
        var = 1 + (b - 1) * sb +
              (I[1] + G[1] - 1) * st[1] + (I[2] + G[2] - 1) * st[2] +
              (I[3] + G[3] - 1) * st[3]

        hv = SVector{NC,T}(ntuple(v -> (@inbounds work[var + (v - 1) * sv]),
                                  Val(NC)))
        Πv = SVector{NC,T}(ntuple(v -> (@inbounds work[var + (NC + v - 1) * sv]),
                                  Val(NC)))
        ∂h = ntuple(Val(3)) do d
            inv_h * SVector{NC,T}(ntuple(Val(NC)) do v
                axis_stencil(w1, work, var + (v - 1) * sv, st[d])
            end)
        end
        _gauge_constraint_store!(diag, Hwork, inner, b, T, x, t, hv, Πv, ∂h,
                                 Val(HASH))
    end
    return nothing
end

@inline function _gauge_masked!(diag, inner, b, ::Type{T}) where {T}
    ntuple(Val(4)) do a
        diag[inner..., DIAG_CGH + a - 1, b] = zero(T)
        nothing
    end
    diag[inner..., DIAG_MASK, b] = zero(T)
    return nothing
end

# `C_a` at an evolved point from the state and its physical first derivatives,
# however they were formed — the brick's stencils, or a shell's through the
# chain rule — at the point's physical position `x`.
@inline function _gauge_constraint_store!(diag, Hwork, inner, b, ::Type{T}, x, t,
                                          hv, Πv, ∂h, ::Val{HASH}) where {T,HASH}
    g4, gu4, α, β, _, sqrtγ = metric_quantities(_sym4(hv))
    ∂ₜh = β[1]*∂h[1] + β[2]*∂h[2] + β[3]*∂h[3] + (α / sqrtγ) * Πv
    # At the point's position and time, for a source that reads them (step B1).
    Hl, _ = gauge_source(T, Hwork, inner, b, Val(HASH), x, t, hv, ∂ₜh, ∂h)
    Cl = g4 * gauge_constraint_at_node(g4, _dg4_last(∂ₜh, ∂h), gu4 * Hl)
    ntuple(Val(4)) do a
        diag[inner..., DIAG_CGH + a - 1, b] = Cl[a]
        nothing
    end
    diag[inner..., DIAG_MASK, b] = one(T)
    return nothing
end

"""
    gh_error_kernel!(diag, work, origins, spacings, bg, interior, mask, t,
                     r_shell_lo, r_shell_hi, ::Val{G})

The three error rows of `CODE.md`'s analysis table, in one launch over the
owned points:

  * `DIAG_ERR` — `‖u − u_exact‖` at the point, zero where the mask says the
    point is not evolved, with the mask indicator beside it in `DIAG_MASK`
    so that [`masked_norms`](@ref) divides by the *evolved* volume;
  * `DIAG_RES` — the same magnitude, nonzero only in the damping layer
    `r_0 ≤ r < r_1`: `CODE.md`'s "interior residual, the layer's own
    health", read in L∞;
  * `DIAG_DRIFT` — `|h_tt − h_tt,exact|` at the evolved points of the shell
    `r_shell_lo ≤ r ≤ r_shell_hi`, which the driver sets to a band around
    the horizon. **Evolved points only (amended in step 8f)**: on an oblate
    tracked horizon the band from `r_h,min` to `r_h,max` reaches below the
    offset surface near the equator, where the drift would read the layer;
    for a sphere, and for the static tracked hole, every point of the band
    is evolved and nothing changes. Its L∞ against time is the *gauge drift* GHSO2 measured at
    `≈ 0.14/M` on the excised hole (`notes/methods-ghso2.md`), and `h_tt`
    is the component that carries it: the lapse is read off `g_tt`.

It reads the point and nothing else — no stencil, no ghosts — so it is as
cheap as the speed kernel and can run at every chunk. The analytic solution
is one forward-mode dual pass through the background per point, which is
the expensive part and the reason this is a per-chunk quantity rather than
a per-step one.

`interior === nothing` is no hole: the residual and the drift slots are
written zero, which is what a case without an interior should report.

**For the `:fitted` variant (step 8e) the residual is the layer's distance
from its target**, `‖u − u_fit‖` read from the cache `tw` at `t_f`, and the
analytic solution is evaluated only at the points the error and the drift
rows read — the fitted interior has no analytic one, and harmonic Kerr's is
singular inside the offset surface **(proposed in step 8e)**.
"""
@kernel function gh_error_kernel!(diag, @Const(work), @Const(origins),
                                  @Const(spacings), bg, interior, mask, t,
                                  r_shell_lo, r_shell_hi, tw, t_f,
                                  ::Val{G}) where {G}
    I = @index(Global, NTuple)
    b = I[4]
    inner = ntuple(d -> I[d], Val(3))
    c = ntuple(d -> I[d] + G[d], Val(3))
    T = eltype(diag)

    x = point_position(origins, spacings, b, I)
    if interior_variant(interior) === :fitted
        # The fitted layer (step 8e) has no analytic interior to be measured
        # against — harmonic Kerr's is singular on a disk inside the offset
        # surface — so the analytic solution is evaluated only where a row
        # reads it (the evolved points and the horizon shell), and the
        # residual is the layer's distance from its *target*, the cache.
        keep = is_evolved(mask, x)
        r = interior_radius(interior, t, x)
        inshell = (r_shell_lo ≤ r) & (r ≤ r_shell_hi) & keep
        e = zero(T)
        d1 = zero(T)
        # Names of their own: a variable a closure captures and that is
        # assigned twice in one function is boxed, and the analytic branch
        # below captures `vals`.
        if keep | inshell
            va = state_tuple(bg, t, x)
            e = sqrt(_fold(ntuple(Val(2 * NC)) do v
                d = work[c..., v, b] - va[v]
                d * d
            end))
            d1 = abs(work[c..., 1, b] - va[1])
        end
        lay = in_layer(interior, t, x)
        ef = zero(T)
        if lay
            ef = sqrt(_fold(ntuple(Val(2 * NC)) do v
                d = work[c..., v, b] - _cached_target(tw, inner, b, v, t, t_f)
                d * d
            end))
        end
        diag[inner..., DIAG_MASK, b] = keep ? one(T) : zero(T)
        diag[inner..., DIAG_ERR, b] = keep ? e : zero(T)
        diag[inner..., DIAG_RES, b] = lay ? ef : zero(T)
        diag[inner..., DIAG_DRIFT, b] = inshell ? d1 : zero(T)
    elseif interior isa HoleInteriors
        # Several holes (step B3): no reference — a superposition is not a
        # solution, and the background is only the data — so the error and the
        # drift are zero, and the residual is the acting hole's layer's distance
        # from its own target (`acting_interior`). Names of their own, for the
        # reason the branch above gives.
        ih = acting_interior(interior, t, x)
        kh = is_evolved(mask, x)
        lh = in_layer(ih, t, x)
        rh = zero(T)
        if lh
            vhole = case_state_tuple(layer_target(ih, bg), ih, t, x)
            rh = sqrt(_fold(ntuple(Val(2 * NC)) do v
                d = work[c..., v, b] - vhole[v]
                d * d
            end))
        end
        diag[inner..., DIAG_MASK, b] = kh ? one(T) : zero(T)
        diag[inner..., DIAG_ERR, b] = zero(T)
        diag[inner..., DIAG_RES, b] = lh ? rh : zero(T)
        diag[inner..., DIAG_DRIFT, b] = zero(T)
    else
    vals = case_state_tuple(bg, interior, t, x)
    # A fold rather than an accumulator: a kernel body may not close over a
    # mutated local, and the summation order of a norm is part of it.
    e² = _fold(ntuple(Val(2 * NC)) do v
        d = work[c..., v, b] - vals[v]
        d * d
    end)
    e = sqrt(e²)

    keep = is_evolved(mask, x)
    diag[inner..., DIAG_MASK, b] = keep ? one(T) : zero(T)
    diag[inner..., DIAG_ERR, b] = keep ? e : zero(T)
    diag[inner..., DIAG_RES, b] = in_layer(interior, t, x) ? e : zero(T)
    r = interior_radius(interior, t, x)
    inshell = (r_shell_lo ≤ r) & (r ≤ r_shell_hi) & keep
    diag[inner..., DIAG_DRIFT, b] =
        inshell ? abs(work[c..., 1, b] - vals[1]) : zero(T)
    end
end

"""
    adm_constraint_kernel!(diag, work, Hwork, origins, spacings, damping, γ2, mask,
                           t, ::Val{G}, ::Val{q}, ::Val{HASH}, mat, ::Val{HASMATTER})

The ADM Hamiltonian and momentum constraints at one owned point, written
into `DIAG_HAM` and the three `DIAG_MOM` slots, with the mask indicator in
`DIAG_MASK`.

All hundred second derivatives of `g_ab` are formed here, which is what
makes this the expensive monitor:

  * `∂_i∂_j g` from the right-hand side's own stencils — compact on the
    diagonal, the tensor product of two first derivatives off it;
  * `∂_i∂_t g` by differentiating the first evolution equation,
    `∂_i(β^j ∂_j g + φ Π)` with `φ = α/√γ`, whose coefficient derivatives
    are [`metric_derivatives_along`](@ref)'s closed forms;
  * `∂_t∂_t g` by differentiating it again in time, with `∂_tΠ` from
    [`gh_node_rhs_expanded`](@ref) — **the reduced equation**, source and
    constraint damping included.

That last substitution is `CODE.md`'s "`∂_tt g` from the reduced equation
(GHSO2's construction, consistent with the discrete dynamics)": the
monitor is a statement about the scheme that is running, not about a
different one. What it leaves out is the Kreiss–Oliger term, in both time
derivatives (recorded in step 4): it is `O(h^{q+1})`, one order below the
truncation error these monitors converge at, and carrying it would mean
differencing the dissipation operator as well.

**With matter** (`HASMATTER`, added 2026-11-09; GH-3, `CODE.md`, "What this
package takes (GH-3)") the bound adapter `mat` is asked for `(ρ, S_i, S_ij)` at
the point: `∂_tΠ` gains the right-hand side's own [`matter_source`](@ref), so the
reconstructed `∂_t∂_t g` is the matter run's, and the two constraints become the
matter's, `ℋ − 16πρ` and `ℳ_i − 8πS_i`. Without it the kernel is the vacuum one.
"""
@kernel function adm_constraint_kernel!(diag, @Const(work), Hwork,
                                        @Const(origins), @Const(spacings),
                                        damping, γ2, mask, t, ::Val{G},
                                        ::Val{q}, ::Val{HASH}, mat,
                                        ::Val{HASMATTER}) where {G,q,HASH,HASMATTER}
    I = @index(Global, NTuple)
    adm_constraint_point!(diag, work, Hwork, origins, spacings, damping, γ2, mask, t,
                          I, Val(G), Val(q), Val(HASH), mat, Val(HASMATTER))
end

# [`adm_constraint_kernel!`](@ref) at one point of a block whose spacing is
# physical, the brick's or the ball's cube's, as [`gh_constraint_point!`](@ref).
@inline function adm_constraint_point!(diag, work, Hwork, origins, spacings, damping,
                                       γ2, mask, t, I, ::Val{G}, ::Val{q},
                                       ::Val{HASH}, mat,
                                       ::Val{HASMATTER}) where {G,q,HASH,HASMATTER}
    b = I[4]
    inner = (I[1], I[2], I[3])
    T = eltype(diag)
    x = point_position(origins, spacings, b, I)

    # A masked point writes zeros and reads nothing, as in
    # `gh_constraint_point!` (amended with the port to TreeAMR 0.3).
    if !is_evolved(mask, x)
        _adm_masked!(diag, inner, b, T)
    else
        γ0 = damping_rate(damping, t, x)
        inv_h = inv(spacings[b])
        inv_h² = inv_h * inv_h
        w1 = derivative_weights(T, Val(q), Val(1))
        w2 = derivative_weights(T, Val(q), Val(2))
        st, sv, sb = work_strides(work)
        var = 1 + (b - 1) * sb +
              (I[1] + G[1] - 1) * st[1] + (I[2] + G[2] - 1) * st[2] +
              (I[3] + G[3] - 1) * st[3]

        hv = SVector{NC,T}(ntuple(v -> (@inbounds work[var + (v - 1) * sv]),
                                  Val(NC)))
        Πv = SVector{NC,T}(ntuple(v -> (@inbounds work[var + (NC + v - 1) * sv]),
                                  Val(NC)))
        ∂h = ntuple(Val(3)) do d
            inv_h * SVector{NC,T}(ntuple(Val(NC)) do v
                axis_stencil(w1, work, var + (v - 1) * sv, st[d])
            end)
        end
        ∂Π = ntuple(Val(3)) do d
            inv_h * SVector{NC,T}(ntuple(Val(NC)) do v
                axis_stencil(w1, work, var + (NC + v - 1) * sv, st[d])
            end)
        end
        # The six spatial second derivatives, packed `(xx, xy, xz, yy, yz, zz)`.
        ∂∂h = ntuple(Val(6)) do n
            d1 = n == 1 ? 1 : n == 2 ? 1 : n == 3 ? 1 : n == 4 ? 2 : n == 5 ? 2 : 3
            d2 = n == 1 ? 1 : n == 2 ? 2 : n == 3 ? 3 : n == 4 ? 2 : n == 5 ? 3 : 3
            inv_h² * SVector{NC,T}(ntuple(Val(NC)) do v
                d1 == d2 ? axis_stencil(w2, work, var + (v - 1) * sv, st[d1]) :
                mixed_stencil(w1, work, var + (v - 1) * sv, st[d1], st[d2])
            end)
        end

        _adm_constraint_store!(diag, Hwork, inner, b, T, x, t, γ0, γ2, hv, Πv, ∂h, ∂Π,
                               ∂∂h, mat, Val(HASH), Val(HASMATTER))
    end
    return nothing
end

@inline function _adm_masked!(diag, inner, b, ::Type{T}) where {T}
    diag[inner..., DIAG_HAM, b] = zero(T)
    ntuple(Val(3)) do i
        diag[inner..., DIAG_MOM + i - 1, b] = zero(T)
        nothing
    end
    diag[inner..., DIAG_MASK, b] = zero(T)
    return nothing
end

# `ℋ` and `ℳ_i` at an evolved point from the state and its physical first and
# second derivatives, however they were formed, at the point's physical position.
@inline function _adm_constraint_store!(diag, Hwork, inner, b, ::Type{T}, x, t, γ0, γ2,
                                        hv, Πv, ∂h, ∂Π, ∂∂h, mat, ::Val{HASH},
                                        ::Val{HASMATTER}) where {T,HASH,HASMATTER}
    g4, gu4, α, β, γu, sqrtγ = metric_quantities(_sym4(hv))
    # The algebraic source's gradient needs `∂_t g`, which the first
    # evolution equation gives without the source (added 2026-10-02).
    ∂ₜh₀ = β[1]*∂h[1] + β[2]*∂h[2] + β[3]*∂h[3] + (α / sqrtγ) * Πv
    Hl, dHl = gauge_source(T, Hwork, inner, b, Val(HASH), x, t, hv, ∂ₜh₀, ∂h)
    ∂ₜh, ∂ₜΠ₀ = gh_node_rhs_expanded(hv, Πv, ∂h, ∂Π, ∂∂h, Hl, dHl, γ0, γ2)
    # The matter at the point, and its term in `∂ₜΠ` (GH-3; each name assigned
    # once, since the closures below capture some of them).
    m = _monitor_matter(mat, inner, b, Val(HASMATTER))
    ∂ₜΠ = _with_matter_source(∂ₜΠ₀, m, g4, α, β, γu, sqrtγ)

    φ = α / sqrtγ
    # ∂_i∂_t g: the first evolution equation differentiated along x^i.
    ∂ᵢ∂ₜh = ntuple(Val(3)) do i
        dα, dβ, dsqrtγ, _ = metric_derivatives_along(gu4, α, β, γu, sqrtγ, ∂h[i])
        dφ = (dα - φ * dsqrtγ) / sqrtγ
        acc = dφ * Πv + φ * ∂Π[i]
        acc + (dβ[1] * ∂h[1] + dβ[2] * ∂h[2] + dβ[3] * ∂h[3]) +
        (β[1] * ∂∂h[_pairindex3(i, 1)] + β[2] * ∂∂h[_pairindex3(i, 2)] +
         β[3] * ∂∂h[_pairindex3(i, 3)])
    end
    # ∂_t∂_t g: the same equation differentiated along t, with ∂_tΠ from
    # the reduced equation.
    dαt, dβt, dsqrtγt, _ = metric_derivatives_along(gu4, α, β, γu, sqrtγ, ∂ₜh)
    dφt = (dαt - φ * dsqrtγt) / sqrtγ
    ∂ₜ∂ₜh = dφt * Πv + φ * ∂ₜΠ +
            (dβt[1] * ∂h[1] + dβt[2] * ∂h[2] + dβt[3] * ∂h[3]) +
            (β[1] * ∂ᵢ∂ₜh[1] + β[2] * ∂ᵢ∂ₜh[2] + β[3] * ∂ᵢ∂ₜh[3])

    dd = (∂ₜ∂ₜh, ∂ᵢ∂ₜh[1], ∂ᵢ∂ₜh[2], ∂ᵢ∂ₜh[3],
          ∂∂h[1], ∂∂h[2], ∂∂h[3], ∂∂h[4], ∂∂h[5], ∂∂h[6])
    ℋ₀, ℳ₀ = adm_constraints_at_node(g4, gu4, α, β, _dg4(∂ₜh, ∂h), _ddg4(dd))
    ℋ, ℳ = _with_matter_constraints(ℋ₀, ℳ₀, m)

    diag[inner..., DIAG_HAM, b] = ℋ
    ntuple(Val(3)) do i
        diag[inner..., DIAG_MOM + i - 1, b] = ℳ[i]
        nothing
    end
    diag[inner..., DIAG_MASK, b] = one(T)
    return nothing
end

# --- on the ball ---------------------------------------------------------------------
#
# The two monitors on TreeMultiPatch's ball (holes in the cube, added 2026-11-30):
# the cube's blocks run the brick's point functions with their physical corners
# and spacings, so that they are the brick kernels' bits; a shell's block takes
# the same stencils along its logical axes and turns them into physical
# derivatives through the map, as the right-hand side's shells do
# (`gh_shell_head`):
#
#     ∂_i f    = K^a_i D_a f ,
#     ∂_i∂_j f = K^a_i K^b_j (D_a D_b f − K^c_k H^k_ab D_c f) ,
#
# with `K^a_i = ∂ξ^a/∂x^i` and `H^k_ab = ∂²x^k/∂ξ^a∂ξ^b` ([`shell_geometry`](@ref)).
# From there on the algebra is the brick's, at the point's physical position.

# The pair `(d1, d2)` of slot `n` of `(xx, xy, xz, yy, yz, zz)`.
@inline _pair3(n) = n == 1 ? (1, 1) : n == 2 ? (1, 2) : n == 3 ? (1, 3) :
                    n == 4 ? (2, 2) : n == 5 ? (2, 3) : (3, 3)

# The logical gradient of the ten components starting at `base`.
@inline function _logical_gradient(::Type{T}, w1, work, base, st, sv,
                                   inv_h) where {T}
    return ntuple(Val(3)) do a
        inv_h * SVector{NC,T}(ntuple(Val(NC)) do v
            axis_stencil(w1, work, base + (v - 1) * sv, st[a])
        end)
    end
end

# `∂_i f = K^a_i D_a f`.
@inline _physical_gradient(K, D) =
    ntuple(i -> (K[1][i] * D[1] + K[2][i] * D[2]) + K[3][i] * D[3], Val(3))

# `K^a_i K^b_j E_ab` summed over `b`, for one `a`.
@inline _kke(K, E, i, j, a) =
    K[a][i] * ((K[1][j] * E[_pairindex3(a, 1)] + K[2][j] * E[_pairindex3(a, 2)]) +
               K[3][j] * E[_pairindex3(a, 3)])

# The six physical second derivatives from the logical ones `DD` (packed as
# `_pair3`) and the logical gradient `D`.
@inline function _physical_hessian(K, H, D, DD)
    E = ntuple(Val(6)) do n
        a, b = _pair3(n)
        L1 = (K[1][1] * H[1][a][b] + K[1][2] * H[2][a][b]) + K[1][3] * H[3][a][b]
        L2 = (K[2][1] * H[1][a][b] + K[2][2] * H[2][a][b]) + K[2][3] * H[3][a][b]
        L3 = (K[3][1] * H[1][a][b] + K[3][2] * H[2][a][b]) + K[3][3] * H[3][a][b]
        DD[n] - ((L1 * D[1] + L2 * D[2]) + L3 * D[3])
    end
    return ntuple(Val(6)) do m
        i, j = _pair3(m)
        (_kke(K, E, i, j, 1) + _kke(K, E, i, j, 2)) + _kke(K, E, i, j, 3)
    end
end

# A shell's point: its linear index into the working array, its logical and
# physical positions, and its patch.
@inline function _shell_point(work, origins, spacings, patches, layout, I, ::Val{G}) where {G}
    b = I[4]
    st, sv, sb = work_strides(work)
    var = 1 + (b - 1) * sb +
          (I[1] + G[1] - 1) * st[1] + (I[2] + G[2] - 1) * st[2] +
          (I[3] + G[3] - 1) * st[3]
    ξ = point_position(origins, spacings, b, I)
    p = Int(patches[b])
    return var, st, sv, ξ, p, TreeAMR.chart_map(layout, ξ, p)
end

# `C_a` at one point of a shell's block.
@inline function gh_shell_constraint_point!(diag, work, Hwork, origins, spacings,
                                            patches, layout, mask, t, I, ::Val{G},
                                            ::Val{q}, ::Val{HASH}) where {G,q,HASH}
    b = I[4]
    inner = (I[1], I[2], I[3])
    T = eltype(diag)
    var, st, sv, ξ, p, x = _shell_point(work, origins, spacings, patches, layout, I,
                                        Val(G))
    if !is_evolved(mask, x)
        _gauge_masked!(diag, inner, b, T)
    else
        inv_h = inv(spacings[b])
        w1 = derivative_weights(T, Val(q), Val(1))
        K = _inv3(TreeAMR.chart_jacobian(layout, ξ, p))
        hv = SVector{NC,T}(ntuple(v -> (@inbounds work[var + (v - 1) * sv]), Val(NC)))
        Πv = SVector{NC,T}(ntuple(v -> (@inbounds work[var + (NC + v - 1) * sv]),
                                  Val(NC)))
        ∂h = _physical_gradient(K, _logical_gradient(T, w1, work, var, st, sv, inv_h))
        _gauge_constraint_store!(diag, Hwork, inner, b, T, x, t, hv, Πv, ∂h,
                                 Val(HASH))
    end
    return nothing
end

# `ℋ` and `ℳ_i` at one point of a shell's block.
@inline function adm_shell_constraint_point!(diag, work, Hwork, origins, spacings,
                                             patches, layout, damping, γ2, mask, t, I,
                                             ::Val{G}, ::Val{q}, ::Val{HASH}, mat,
                                             ::Val{HASMATTER}) where {G,q,HASH,
                                                                     HASMATTER}
    b = I[4]
    inner = (I[1], I[2], I[3])
    T = eltype(diag)
    var, st, sv, ξ, p, x = _shell_point(work, origins, spacings, patches, layout, I,
                                        Val(G))
    if !is_evolved(mask, x)
        _adm_masked!(diag, inner, b, T)
    else
        γ0 = damping_rate(damping, t, x)
        inv_h = inv(spacings[b])
        inv_h² = inv_h * inv_h
        w1 = derivative_weights(T, Val(q), Val(1))
        w2 = derivative_weights(T, Val(q), Val(2))
        K, H = shell_geometry(layout, ξ, p)
        hv = SVector{NC,T}(ntuple(v -> (@inbounds work[var + (v - 1) * sv]), Val(NC)))
        Πv = SVector{NC,T}(ntuple(v -> (@inbounds work[var + (NC + v - 1) * sv]),
                                  Val(NC)))
        Dh = _logical_gradient(T, w1, work, var, st, sv, inv_h)
        DΠ = _logical_gradient(T, w1, work, var + NC * sv, st, sv, inv_h)
        DDh = ntuple(Val(6)) do n
            d1, d2 = _pair3(n)
            inv_h² * SVector{NC,T}(ntuple(Val(NC)) do v
                d1 == d2 ? axis_stencil(w2, work, var + (v - 1) * sv, st[d1]) :
                mixed_stencil(w1, work, var + (v - 1) * sv, st[d1], st[d2])
            end)
        end
        _adm_constraint_store!(diag, Hwork, inner, b, T, x, t, γ0, γ2, hv, Πv,
                               _physical_gradient(K, Dh), _physical_gradient(K, DΠ),
                               _physical_hessian(K, H, Dh, DDh), mat, Val(HASH),
                               Val(HASMATTER))
    end
    return nothing
end

"""
    gh_ball_constraint_kernel!(diag, work, Hwork, corigins, cspacings, patches, layout,
                               mask, t, ::Val{G}, ::Val{q}, ::Val{HASH})

[`gh_constraint_kernel!`](@ref) on the ball, the branch per block on its patch as
in [`gh_ball_rhs_kernel!`](@ref): the cube's blocks run the brick's point function
with their physical corners and spacings, a shell's block its own with the chain
rule. `corigins` and `cspacings` are [`BallGeometry`](@ref)'s, the cube's entries
physical and the shells' logical.
"""
@kernel function gh_ball_constraint_kernel!(diag, @Const(work), Hwork,
                                            @Const(corigins), @Const(cspacings),
                                            @Const(patches), layout, mask, t,
                                            ::Val{G}, ::Val{q},
                                            ::Val{HASH}) where {G,q,HASH}
    I = @index(Global, NTuple)
    if patches[I[4]] == 1
        gh_constraint_point!(diag, work, Hwork, corigins, cspacings, mask, t, I,
                             Val(G), Val(q), Val(HASH))
    else
        gh_shell_constraint_point!(diag, work, Hwork, corigins, cspacings, patches,
                                   layout, mask, t, I, Val(G), Val(q), Val(HASH))
    end
end

"""
    adm_ball_constraint_kernel!(diag, work, Hwork, corigins, cspacings, patches,
                                layout, damping, γ2, mask, t, ::Val{G}, ::Val{q},
                                ::Val{HASH}, mat, ::Val{HASMATTER})

[`adm_constraint_kernel!`](@ref) on the ball, as
[`gh_ball_constraint_kernel!`](@ref) is the gauge constraint's.
"""
@kernel function adm_ball_constraint_kernel!(diag, @Const(work), Hwork,
                                             @Const(corigins), @Const(cspacings),
                                             @Const(patches), layout, damping, γ2,
                                             mask, t, ::Val{G}, ::Val{q},
                                             ::Val{HASH}, mat,
                                             ::Val{HASMATTER}) where {G,q,HASH,
                                                                     HASMATTER}
    I = @index(Global, NTuple)
    if patches[I[4]] == 1
        adm_constraint_point!(diag, work, Hwork, corigins, cspacings, damping, γ2,
                              mask, t, I, Val(G), Val(q), Val(HASH), mat,
                              Val(HASMATTER))
    else
        adm_shell_constraint_point!(diag, work, Hwork, corigins, cspacings, patches,
                                    layout, damping, γ2, mask, t, I, Val(G), Val(q),
                                    Val(HASH), mat, Val(HASMATTER))
    end
end

# The state → working array → ghosts preamble both monitors share. It is
# the right-hand side's first two steps, with that call's `t` in the hook
# (`CLAUDE.md`, "Hooks depend on time"): a monitor evaluated against stale
# ghosts reports the boundary, not the constraint.
function _prepare_monitor!(p::GHProblem, u, t)
    scatter!(p.U, u)
    if p.hasdirichlet
        fill_ghosts!(p.U, p.schedule; boundary=gh_boundary(p, t))
    else
        fill_ghosts!(p.U, p.schedule)
    end
    return nothing
end

"""
    gh_constraint!(p::GHProblem, u, t; mask = interior_mask(p.interior, t))

Evaluate the gauge constraint `C_a` of the state `u` at time `t` into
`p.diag`, and return `p`.

Scatter, fill the ghosts with this `t`'s hook, launch
[`gh_constraint_kernel!`](@ref) — the right-hand side's own preamble, for
the same reason: the stencils reach `q/2` points past the owned range and
a monitor run on unfilled ghosts measures whatever was left there.

[`constraint_norms`](@ref) is what turns the field into the numbers the
record holds.

On the ball (holes in the cube, added 2026-11-30) it launches
[`gh_ball_constraint_kernel!`](@ref): the cube's blocks are the brick's, and a
shell's takes its derivatives through the map's chain rule.
"""
function gh_constraint!(p::GHProblem{T}, u, t;
                        mask=interior_mask(p.interior, T(t))) where {T}
    _prepare_monitor!(p, u, t)
    g = p.ball
    if g === nothing
        map_blocks!(gh_constraint_kernel!, p.U, p.diag.work, p.U.work,
                    gauge_work(p.Hsrc, t), p.origins, p.spacings, mask,
                    eltype(p.U.work)(t), p.valG, p.valq, p.valH)
    else
        map_blocks!(gh_ball_constraint_kernel!, p.U, p.diag.work, p.U.work,
                    gauge_work(p.Hsrc, t), g.corigins, g.cspacings, g.patches,
                    g.layout, mask, eltype(p.U.work)(t), p.valG, p.valq, p.valH)
    end
    return p
end

"""
    adm_constraint!(p::GHProblem, u, t; mask = interior_mask(p.interior, t),
                    matter = nothing)

Evaluate the ADM Hamiltonian and momentum constraints of the state `u` at
time `t` into `p.diag`, and return `p`.

The expensive monitor — every second derivative of the metric, and the
four-dimensional Ricci tensor — so `CODE.md` runs it every `k`-th chunk
where the gauge constraint runs at every one.

`matter` is [`gh_rhs!`](@ref)'s (GH-3, added 2026-11-09): `nothing` for vacuum,
or a matter adapter, with which the constraints written are `ℋ − 16πρ` and
`ℳ_i − 8πS_i` and `∂ₜΠ` carries the matter's term. It needs the matter at the
point only, so the owned vertices the adapter answers for suffice.

On the ball (holes in the cube, added 2026-11-30) it launches
[`adm_ball_constraint_kernel!`](@ref), as [`gh_constraint!`](@ref) does.
"""
function adm_constraint!(p::GHProblem{T}, u, t;
                         mask=interior_mask(p.interior, T(t)),
                         matter=nothing) where {T}
    _prepare_monitor!(p, u, t)
    at = bind_matter(matter, p.U)
    g = p.ball
    if g === nothing
        map_blocks!(adm_constraint_kernel!, p.U, p.diag.work, p.U.work,
                    gauge_work(p.Hsrc, t), p.origins, p.spacings, p.case.γ0,
                    p.case.γ2, mask, eltype(p.U.work)(t), p.valG, p.valq, p.valH,
                    at, has_matter(at))
    else
        map_blocks!(adm_ball_constraint_kernel!, p.U, p.diag.work, p.U.work,
                    gauge_work(p.Hsrc, t), g.corigins, g.cspacings, g.patches,
                    g.layout, p.case.γ0, p.case.γ2, mask, eltype(p.U.work)(t),
                    p.valG, p.valq, p.valH, at, has_matter(at))
    end
    return p
end

# The ADM monitor's matter (GH-3, added 2026-11-09): the adapter's answer at the
# point, or `nothing`; then its term in `∂ₜΠ` and its subtraction from the two
# constraints, each the identity for `nothing` — no `+ 0`, which would turn a
# `−0.0` into `+0.0` and make the vacuum monitor differ from before in a bit.
@inline _monitor_matter(mat, inner, b, ::Val{true}) = mat(inner, b)
@inline _monitor_matter(mat, inner, b, ::Val{false}) = nothing
@inline _with_matter_source(∂ₜΠ, ::Nothing, g4, α, β, γu, sqrtγ) = ∂ₜΠ
@inline _with_matter_source(∂ₜΠ, m, g4, α, β, γu, sqrtγ) =
    ∂ₜΠ + matter_source(g4, α, β, γu, sqrtγ, m.ρ, m.S, m.Sij)
@inline _with_matter_constraints(ℋ, ℳ, ::Nothing) = (ℋ, ℳ)
@inline function _with_matter_constraints(ℋ::T, ℳ, m) where {T}
    c = 8 * T(π)
    return ℋ - 2 * (c * m.ρ), ℳ - SVector{3,T}(c * m.S[1], c * m.S[2], c * m.S[3])
end

"""
    gh_error!(p::GHProblem, u, t; mask = interior_mask(p.interior, t),
              shell = (0, -1))

Evaluate the error against the analytic solution, the interior residual
and the gauge drift of the state `u` at time `t` into `p.diag`, and return
`p`.

No stencil and no ghosts — [`gh_error_kernel!`](@ref) reads the point —
so this needs the scatter and nothing else. `shell` is the band of radii
the drift is measured over, `(lo, hi)`; the default is empty, and the
driver passes a band around the horizon.

The mask defaults to the problem's own interior at this `t`, which is
`CODE.md`'s rule that the modified region is never reported as a numerical
solution; [`AllPoints`](@ref) is how a test asks for the unmasked number
and sees how much larger it is.

**On the ball** (holes in the cube, added 2026-12-01) the same kernel runs on
every patch: it reads the point and no stencil, and the problem's positions
are physical there ([`BallCorners`](@ref)), so the mask, the layer and the
drift's shell are the brick's. [`ball_error!`](@ref) is the unmasked error of
step B5, every point and no interior.
"""
function gh_error!(p::GHProblem{T}, u, t; mask=interior_mask(p.interior, T(t)),
                   shell=(zero(T), -one(T))) where {T}
    scatter!(p.U, u)
    map_blocks!(gh_error_kernel!, p.U, p.diag.work, p.U.work, p.origins,
                p.spacings, data_background(p.case), p.interior, mask, T(t),
                T(shell[1]), T(shell[2]), target_work(p.target), p.t_target,
                p.valG)
    return p
end

"""
    error_norms(p::GHProblem) -> NamedTuple

The three error rows of the analysis record, from whatever
[`gh_error!`](@ref) last wrote into `p.diag`: `err_l2` and `err_linf`
(masked, over the evolved region), `residual` (the layer's L∞) and `drift`
(the horizon shell's L∞ of `|h_tt − h_tt,exact|`).

The residual and the drift are L∞ only, as `CODE.md`'s table asks: an L2
over a region the mask excludes would have to be divided by that region's
own volume, and the number those rows are read for is the worst point.

One fold over `DIAG_MASK:DIAG_DRIFT` (amended 2026-10-23: seven reductions
until then). The residual and the drift live where the mask is zero, so the
fold reads every owned point and does not gate on it, as the reductions did.
"""
function error_norms(p::GHProblem{T}) where {T}
    # A case of several holes has no exact solution to measure an error
    # against (step B3; `CODE.md`, "A case without a background").
    p.interior isa HoleInteriors && throw(ArgumentError(
        "this problem's case has several holes, and its background is the data — a " *
        "superposition, which is not a solution — so there is no error to measure: " *
        "judge it by its constraints, its self-convergence and its horizons. The " *
        "layers' residual against their targets is the record's `residual`."))
    return _error_rows(diag_norms(p, DIAG_MASK:DIAG_DRIFT))
end

function _error_rows(r)
    err = slot_norms(r, DIAG_ERR)
    return (err_l2=err.l2, err_linf=err.linf,
            residual=slot_norms(r, DIAG_RES).linf,
            drift=slot_norms(r, DIAG_DRIFT).linf)
end

"""
    masked_counts(p::GHProblem) -> Vector

How many points of each block the mask counted, from the indicator the
constraint kernels wrote into `DIAG_MASK` — one value per block, the
per-block half of TreeAMR's reductions, and so over MPI one per block of
*this rank*, as `block_mapreduce` is (noted 2026-10-19). The norms read the
volume those points cover, [`evolved_volume`](@ref), which is global,
instead.
"""
masked_counts(p::GHProblem{T}) where {T} =
    block_mapreduce(identity, +, zero(T), p.diag; vars=DIAG_MASK, primaries=true)

"""
    evolved_volume(p::GHProblem; weighting = :volume, at_level = nothing) -> T

The volume of the points the mask counted: each point's `DIAG_MASK` times
its cell volume `h³` (or times one, `weighting = :points`), summed over the
mesh by TreeAMR's `mesh_fold`.

It is the denominator of every masked norm and the same for all of them,
so [`diag_norms`](@ref) carries it in the same sweep as the norms it
divides (amended 2026-10-23: [`constraint_norms`](@ref) took it once and
handed it to eight further reductions).
"""
function evolved_volume(p::GHProblem{T}; weighting::Symbol=:volume,
                        at_level=nothing) where {T}
    return diag_norms(p, DIAG_MASK:DIAG_MASK; weighting=weighting,
                      at_level=at_level).volume
end

# The fold behind every masked norm (added 2026-10-23, TreeAMR 0.2.6's
# `mesh_fold`): over `NV` contiguous `diag` slots, of which the `M`-th is
# `DIAG_MASK`, it sums the evolved points (`n`), their weight (`vol`), each
# slot's square times the weight, and each slot's largest magnitude. The
# weight is per point — the cell volume `h³` (`VOL`) or one — and zero for a
# block of another level than `level` (`-1` keeps every level), which is
# today's `_norm_weight` moved from the block to the point; the same norm
# through `mesh_mapreduce`, which scaled a block's sum by its `h³` after the
# fact, differs in the last place. The masked points hold exact zeros, as
# they did for the reductions, so the slots are read at every owned point and
# a `NaN` there still reaches the maximum. `isbits`, so a device takes it as
# a kernel argument.
struct SlotNorms{NV,VOL,M}
    level::Int
end

@inline (f::SlotNorms{NV,VOL,M})(acc, p) where {NV,VOL,M} =
    TreeAMR.combine(acc, _slot_point(Val(NV), Val(M), f.level < 0 || p.level == f.level,
                                     p, VOL ? p.h^3 : one(p.h)))

# The same fold on the ball (holes in the cube, added 2026-11-30): the weight is
# the point's physical cell volume `√g h³`, with `p.x` logical and `p.tag` the
# patch, as [`ball_norms`](@ref) weighs it.
struct BallSlotNorms{NV,VOL,M,L}
    level::Int
    layout::L
end

@inline (f::BallSlotNorms{NV,VOL,M})(acc, p) where {NV,VOL,M} =
    TreeAMR.combine(acc, _slot_point(Val(NV), Val(M), f.level < 0 || p.level == f.level,
                                     p, VOL ? TreeMultiPatch.volume_element(
                                         f.layout, p.x, Int(p.tag)) * p.h^3 :
                                            one(p.h)))

# One point's contribution with weight `w`; zeros where `keep` is false.
@inline function _slot_point(::Val{NV}, ::Val{M}, keep::Bool, p, w) where {NV,M}
    z = zero(p.h)
    m = p.u[M]
    return (n=Sum(keep ? m : z), vol=Sum(keep ? m * w : z),
            s2=ntuple(i -> Sum(keep ? p.u[i] * p.u[i] * w : z), Val(NV)),
            mx=ntuple(i -> Max(keep ? abs(p.u[i]) : z), Val(NV)))
end

_slot_init(::Type{T}, ::Val{NV}) where {T,NV} =
    (n=Sum(zero(T)), vol=Sum(zero(T)), s2=ntuple(_ -> Sum(zero(T)), Val(NV)),
     mx=ntuple(_ -> Max(zero(T)), Val(NV)))

_weighting_is_volume(weighting::Symbol) =
    weighting === :volume ? true : weighting === :points ? false :
    throw(ArgumentError(
        "a norm is weighted by :volume (each point by its cell volume h³) or " *
        "by :points (each point by one), got :$weighting"))

"""
    diag_norms(p::GHProblem, slots::UnitRange; weighting = :volume,
               at_level = nothing) -> NamedTuple

Every masked norm of the `diag` slots `slots` from **one** sweep and one
collective (added 2026-10-23): TreeAMR's `mesh_fold` over the slots and
`DIAG_MASK` together, returning the evolved point count `points`, the
evolved `volume` (by `weighting`), and per slot the sum of squares and the
peak, which [`slot_norms`](@ref) turns into `(l2, linf)`.

It reads `diag` and launches no monitor, so it reports what the monitors
last wrote, and since the monitors write disjoint slots — `C_a`, then `ℋ`
and `ℳ_i`, then the error, the residual and the drift — one fold after all
of them is what [`record_norms`](@ref) is. `at_level = ℓ` keeps the points
of refinement level `ℓ` alone, the `L∞` included.

On the ball (holes in the cube, added 2026-11-30) the volume weight is the
point's physical one, `√g h³` ([`ball_norms`](@ref)'s), so the norms and the
evolved volume are physical on every patch.
"""
function diag_norms(p::GHProblem{T}, slots::UnitRange{Int}; weighting::Symbol=:volume,
                    at_level=nothing) where {T}
    lo = min(first(slots), DIAG_MASK)
    hi = max(last(slots), DIAG_MASK)
    return _diag_norms(p, Val(hi - lo + 1), Val(_weighting_is_volume(weighting)),
                       Val(DIAG_MASK - lo + 1), lo,
                       at_level === nothing ? -1 : Int(at_level))
end

function _diag_norms(p::GHProblem{T}, ::Val{NV}, ::Val{VOL}, ::Val{M}, lo::Int,
                     level::Int) where {T,NV,VOL,M}
    g = p.ball
    r = if g === nothing
        mesh_fold(SlotNorms{NV,VOL,M}(level), TreeAMR.combine, _slot_init(T, Val(NV)),
                  p.diag; vars=lo:(lo + NV - 1), primaries=true)
    else
        forest = p.diag.forest
        mesh_fold(BallSlotNorms{NV,VOL,M,typeof(g.layout)}(level, g.layout),
                  TreeAMR.combine, _slot_init(T, Val(NV)), p.diag;
                  vars=lo:(lo + NV - 1), tag=k -> Int32(patch(forest, k)),
                  primaries=true)
    end
    return (first=lo, points=r.n.value, volume=r.vol.value,
            s2=SVector{NV,T}(map(s -> s.value, r.s2)),
            mx=SVector{NV,T}(map(m -> m.value, r.mx)))
end

"""
    slot_norms(r, v; volume = r.volume) -> (l2, linf)

The L2 and L∞ of `diag` slot `v` from a [`diag_norms`](@ref) result `r`:
the L2 divided by the evolved volume, zero where nothing is evolved.
"""
function slot_norms(r, v::Integer; volume=r.volume)
    i = v - r.first + 1
    1 ≤ i ≤ length(r.s2) || throw(ArgumentError(
        "diag slot $v is not among the folded slots $(r.first):" *
        "$(r.first + length(r.s2) - 1)"))
    l2 = iszero(volume) ? zero(volume) : sqrt(r.s2[i] / volume)
    return (l2=l2, linf=r.mx[i])
end

"""
    masked_norms(p::GHProblem, v::Integer; weighting = :volume,
                 at_level = nothing, volume = nothing) -> (l2, linf)

The volume-weighted L2 and L∞ norms of `diag` variable `v` over the
**evolved** points — the mask's own definition of which those are.

`CODE.md`, "Analysis quantities": the norms are TreeAMR's `mesh_fold`
(amended 2026-10-23; `mesh_mapreduce` from 2026-10-01, and this package's
own left-to-right combination before that) — each block one sequential fold
in index order on its owner's thread, the blocks combined on the host, and
over MPI gathered from every rank and folded in rank order (TreeAMR's M7) —
so they do not depend on the thread count, and are promised to roundoff
across rank counts and backends. The L2 is normalized by the evolved volume
rather than by the domain's, so that masking a region out does not make the
number look smaller than it is; where nothing is masked that is TreeAMR's
`volume_weighted_norm`, which `test/constraints_tests.jl` asserts rather
than assumes. The volume comes from the same sweep unless `volume` is
given.

The masked points hold exactly zero — the kernels wrote it there — so the
maximum is over the evolved points too, and `NaN` from a blown-up run
still propagates.

`weighting = :points` (added 2026-10-02) gives every evolved point the
weight one instead of its cell volume, and divides by the number of evolved
points — the norm a robust-stability test on a nested hierarchy reads, where
the volume weight would be the coarsest level's. `at_level = ℓ` reduces over
the blocks of refinement level `ℓ` alone, `L∞` included; the volume is then
that level's evolved volume (or point count).
"""
function masked_norms(p::GHProblem{T}, v::Integer; weighting::Symbol=:volume,
                      at_level=nothing, volume=nothing) where {T}
    r = diag_norms(p, v:v; weighting=weighting, at_level=at_level)
    return slot_norms(r, v; volume=volume === nothing ? r.volume : T(volume))
end

"""
    constraint_norms(p::GHProblem) -> NamedTuple

The constraint norms of whatever is currently in `p.diag`, as the analysis
record holds them: `gauge_l2` and `gauge_linf` per component of `C_a`
(four each), `ham_l2`, `ham_linf` for `ℋ`, and `mom_l2`, `mom_linf` per
component of `ℳ_i` (three each).

`weighting` and `at_level` are [`masked_norms`](@ref)'s (added 2026-10-02).
One fold over `DIAG_CGH:DIAG_MASK` (amended 2026-10-23: seventeen
reductions until then).

It reads the `diag` field set and launches nothing, so the caller decides
which monitors ran: [`gh_constraint!`](@ref) alone leaves the ADM slots
holding whatever the last ADM pass wrote, which is why the record names
them separately and `CODE.md` gives them different cadences.
"""
function constraint_norms(p::GHProblem{T}; weighting::Symbol=:volume,
                          at_level=nothing) where {T}
    return _constraint_rows(diag_norms(p, DIAG_CGH:DIAG_MASK; weighting=weighting,
                                       at_level=at_level))
end

function _constraint_rows(r)
    nrm(v) = slot_norms(r, v)
    gauge = ntuple(a -> nrm(DIAG_CGH + a - 1), Val(4))
    ham = nrm(DIAG_HAM)
    mom = ntuple(i -> nrm(DIAG_MOM + i - 1), Val(3))
    T = typeof(ham.l2)
    return (gauge_l2=SVector{4,T}(ntuple(a -> gauge[a].l2, Val(4))),
            gauge_linf=SVector{4,T}(ntuple(a -> gauge[a].linf, Val(4))),
            ham_l2=ham.l2, ham_linf=ham.linf,
            mom_l2=SVector{3,T}(ntuple(i -> mom[i].l2, Val(3))),
            mom_linf=SVector{3,T}(ntuple(i -> mom[i].linf, Val(3))))
end

"""
    record_norms(p::GHProblem) -> NamedTuple

[`constraint_norms`](@ref)' fields and [`error_norms`](@ref)' together,
from **one** fold over `DIAG_CGH:DIAG_DRIFT` (added 2026-10-23): what the
driver's analysis row reads once [`gh_constraint!`](@ref), the ADM pass on
its cadence and [`gh_error!`](@ref) have run. The three monitors write
disjoint slots, and the same `DIAG_MASK` for the same mask, so the one sweep
sees each monitor's own numbers; the `ℋ` and `ℳ_i` fields are the last ADM
pass's, which the driver reads only on the chunks the pass ran.
"""
function record_norms(p::GHProblem{T}) where {T}
    r = diag_norms(p, DIAG_CGH:DIAG_DRIFT)
    return (; _constraint_rows(r)..., _error_rows(r)...)
end

"""
    level_constraint_norms(p::GHProblem; weighting = :points) -> Vector

[`constraint_norms`](@ref) once per refinement level present in the mesh,
coarsest first, each as a `NamedTuple` with its `level` and its evolved
`points` (added 2026-10-02): where a growing mode lives, by level. Like
`constraint_norms` it reads `diag` and launches no monitor. One fold for
all the levels (amended 2026-10-23), binned by the point's level: 2:1
balance makes the levels present one contiguous range.
"""
function level_constraint_norms(p::GHProblem{T}; weighting::Symbol=:points) where {T}
    levels = sort!(unique(level.(p.U.forest.leaves)))
    lmin, lmax = first(levels), last(levels)
    lmax - lmin + 1 == length(levels) || throw(ArgumentError(
        "the levels present, $levels, are not one contiguous range, which 2:1 " *
        "balance promises; the per-level fold bins them as one"))
    bins = _level_norms(p, Val(DIAG_MASK - DIAG_CGH + 1),
                        Val(_weighting_is_volume(weighting)), lmin,
                        Val(lmax - lmin + 1))
    return map(enumerate(levels)) do (i, ℓ)
        (; level=ℓ, points=bins[i].points, _constraint_rows(bins[i])...)
    end
end

# One `SlotNorms` bin per level `lmin + k − 1`, `k ∈ 1:L`.
struct LevelSlotNorms{NV,VOL,M,L}
    lmin::Int
end

@inline (f::LevelSlotNorms{NV,VOL,M,L})(acc, p) where {NV,VOL,M,L} =
    addto(acc, p.level - f.lmin + 1,
          _slot_point(Val(NV), Val(M), true, p, VOL ? p.h^3 : one(p.h)))

function _level_norms(p::GHProblem{T}, ::Val{NV}, ::Val{VOL}, lmin::Int,
                      ::Val{L}) where {T,NV,VOL,L}
    M = DIAG_MASK - DIAG_CGH + 1
    init = ntuple(_ -> _slot_init(T, Val(NV)), Val(L))
    r = mesh_fold(LevelSlotNorms{NV,VOL,M,L}(lmin), TreeAMR.combine, init, p.diag;
                  vars=DIAG_CGH:DIAG_MASK, primaries=true)
    return map(r) do b
        (first=DIAG_CGH, points=b.n.value, volume=b.vol.value,
         s2=SVector{NV,T}(map(s -> s.value, b.s2)),
         mx=SVector{NV,T}(map(m -> m.value, b.mx)))
    end
end
