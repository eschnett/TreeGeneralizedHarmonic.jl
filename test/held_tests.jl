# Step I2: a held interior (`CODE.md`, "A held interior").
#
# The smoothed Kerr-Schild hole held in place by its own residual, `∂_t u = F_h(u) −
# S(x)` with `S = F(u_s)` inside the ball, nothing clamped or driven. What has to
# hold before a run means anything: the smoothed hole is Kerr-Schild outside its
# ball; the fixed field — `ΔH`, its gradient and `S` — is exactly zero there and is
# `F` of the reference inside; on the grid the data start at rest, the discrete
# kind to roundoff and the continuum kind at the scheme's order; outside the ball
# the right-hand side is the case's without the field; the rules refuse a ball
# that reaches the horizon or that the mesh does not resolve; a moving ball's
# refill moves the field; and a restart refuses a changed ball by name.
#
# Priced as `PLAN.md` asks: one host-side testset of point evaluations, and the
# held kernel at `q = 4` only, on one block of the octant `[0, 2]³` at `h = 1/16`
# and `1/32` (32³ and 64³ points), plus one evolution of one chunk at `h = 1/8`.

using LinearAlgebra: det
using SpacetimeMetrics: KerrSchild, dmetric, metric
using StaticArrays: SMatrix, SVector
using TreeGeneralizedHarmonic: NC, DIAG_CGH, gauge_constraint_at_node, pack_g, pack_sym

@testset "Step I2: a held interior" begin
    T = Float64
    src = KerrSchildSource(T; M=1)
    bg = SmoothedKerrSchild(T; M=1, ε=1)
    ks = KerrSchild(one(T), zero(T))
    damping = GaussianDamping(T; near=1, far=T(1 // 10), width=3, center=(0, 0, 0))
    o = SVector{3,T}(0, 0, 0)
    tup(m, x; kind=:continuum, correction=true, ε=one(T), r_S=ε) =
        held_tuple(m, src, damping, zero(T), zero(T), x, o, ε, r_S, Val(kind),
                   correction)
    dirs = [SVector{3,T}(d...) / sqrt(sum(abs2, d))
            for d in ((3, 1, -2), (-2, 2, 1), (1, -3, 2), (1, 1, 1), (0, 0, 1))]

    @testset "the smoothed hole is Kerr-Schild outside ε and a metric inside" begin
        # Guards the reference: a smoothed hole that is not Kerr-Schild outside its
        # ball changes the exterior, and one that is not Lorentzian inside has no
        # lapse for the kernel's square root.
        for n in dirs, r in (T(1), T(5 // 4), T(3 // 2), T(3))
            p = SVector{4,T}(0, (r * n)...)
            @test metric(bg, p) ≈ metric(ks, p) rtol = 1e-13
        end
        for n in dirs, r in (T(0), T(1 // 4), T(1 // 2), T(9 // 10))
            g = metric(bg, SVector{4,T}(0, (r * n)...))
            γ = g[2:4, 2:4]
            @test det(γ) > 0
            @test g[1, 1] - g[1, 2:4]' * (γ \ g[1, 2:4]) < 0     # −α² < 0
        end
    end

    @testset "the fixed field is zero outside ε and F of the reference inside" begin
        # Guards the field: a nonzero value outside the ball changes the exterior's
        # equations, an `h` row that is not zero holds the reference with a fake
        # `∂_t h`, and a wrong `S` holds something that is not the reference.
        for n in dirs, r in (T(1), T(101 // 100), T(6 // 5), T(17 // 10))
            @test all(iszero, tup(bg, Tuple(r * n)))
            @test all(iszero, tup(bg, Tuple(r * n); kind=:discrete, r_S=T(5 // 4)))
        end
        sh = 0.0
        for n in dirs, r in (T(0), T(1 // 4), T(1 // 2), T(9 // 10))
            v = tup(bg, Tuple(r * n))
            sh = max(sh, maximum(abs, v[21:30]))
            # ΔH is there (it falls to zero at ε, smoothly), and S is not vacuum's.
            @test maximum(abs, v[1:4]) > (r ≤ 1 // 2 ? 1e-2 : 1e-4)
            @test maximum(abs, v[31:40]) > 1e-2
            @test all(iszero, tup(bg, Tuple(r * n); kind=:none)[21:40])
        end
        @test sh ≤ 1e-12                                       # ∂_t h_s = 0
        # On a solution — Kerr-Schild itself, where `−Γ` is the algebraic source —
        # the same chain gives `ΔH = 0` and `S = F(u) = 0` to roundoff.
        for n in dirs, r in (T(7 // 10), T(6 // 5))
            v = tup(ks, Tuple(r * n); ε=T(19 // 10))
            @test maximum(abs, v) ≤ 1e-11
        end
        # The exact `∂_i Π` against central differences of `background_state`.
        x = (T(31 // 100), -T(22 // 100), T(47 // 100))
        s = held_state_derivatives(bg, zero(T), x)
        δ = T(1e-5)
        for j in 1:3
            xp = ntuple(d -> x[d] + (d == j) * δ, 3)
            xm = ntuple(d -> x[d] - (d == j) * δ, 3)
            fd = (background_state(bg, zero(T), xp)[2] -
                  background_state(bg, zero(T), xm)[2]) / 2δ
            @test maximum(abs, fd - s.∂Π[j]) ≤ 1e-7 * maximum(abs, s.∂Π[j])
        end
        # `C_a = 0` with `ΔH`, pointwise at the reference's exact derivatives; not
        # without it — the gauge mismatch `ΔH` corrects.
        cmax, cmax0 = 0.0, 0.0
        for n in dirs, r in (T(1 // 4), T(1 // 2), T(9 // 10))
            xr = r * n
            g, dg = dmetric(bg, SVector{4,T}(0, xr...))
            h = pack_g(g)
            ∂ₜh = pack_sym(SMatrix{4,4,T}(dg[a, b, 1] for a in 1:4, b in 1:4))
            ∂h = ntuple(i -> pack_sym(SMatrix{4,4,T}(dg[a, b, i + 1]
                                                     for a in 1:4, b in 1:4)), 3)
            Hk, _ = algebraic_gauge_source(src, h, ∂ₜh, ∂h)
            ΔH = SVector{4,T}(tup(bg, Tuple(xr))[1:4])
            cmax = max(cmax, maximum(abs, gauge_constraint_at_node(g, dg,
                                                                   inv(g) * (Hk + ΔH))))
            cmax0 = max(cmax0, maximum(abs, gauge_constraint_at_node(g, dg, inv(g) * Hk)))
        end
        @test cmax ≤ 1e-12
        @test cmax0 > 1
        @info "the fixed field, host-side (step I2)" max_S_h = sh max_C_with_ΔH = cmax max_C_without = cmax0
    end

    @testset "on the grid the data start at rest: discrete to roundoff, continuum at order 4" begin
        # Guards the hold itself: a discrete `S` that is not the kernel's own `F_h`
        # leaves the reference moving at the grid's truncation error, and a continuum
        # `S` that is not `F` leaves it moving at `O(1)` whatever `h` is.
        fd = held_fixture(T; N=32, kind=:discrete)
        du = similar(fd.u)
        gh_rhs!(du, fd.u, fd.p, zero(T))
        r_d = held_band_max(statearray(du, fd.U), fd.U, 0, T(9 // 10))
        @test r_d ≤ 1e-11
        res, cin, cout = T[], T[], T[]
        for N in (32, 64)
            f = held_fixture(T; N=N)
            du = similar(f.u)
            gh_rhs!(du, f.u, f.p, zero(T))
            push!(res, held_band_max(statearray(du, f.U), f.U, 0, T(9 // 10)))
            gh_constraint!(f.p, f.u, zero(T))
            push!(cin, held_band_max(f.p.diag.work, f.U, 0, T(9 // 10);
                                     vars=DIAG_CGH:(DIAG_CGH + 3)))
        end
        order = log2(res[1] / res[2])
        corder = log2(cin[1] / cin[2])
        @test order ≥ 3.5
        @test corder ≥ 3.5
        # Without `ΔH` the mesh's `C_a` in the ball is the gauge mismatch, `O(1)`.
        f0 = held_fixture(T; N=32, correction=false)
        gh_constraint!(f0.p, f0.u, zero(T))
        c0 = held_band_max(f0.p.diag.work, f0.U, 0, T(9 // 10); vars=DIAG_CGH:(DIAG_CGH + 3))
        @test c0 > 10 * cin[1]
        @info "the held data on the grid at t = 0 (step I2)" discrete = r_d continuum = res order C_in = cin C_order = corder C_without_ΔH = c0
    end

    @testset "outside the ball the right-hand side is the case's without the field" begin
        # Guards the claim that the exterior is the baseline's: a fixed field read
        # outside the ball, or a held kernel that computes the exterior otherwise,
        # changes what the screen compares against the layer.
        for W in (nothing, 1)
            f = held_fixture(T; N=32, simd_width=W)
            g = held_fixture(T; N=32, held=false, simd_width=W)
            @test f.u == g.u
            du, dg = similar(f.u), similar(g.u)
            gh_rhs!(du, f.u, f.p, zero(T))
            gh_rhs!(dg, g.u, g.p, zero(T))
            D = statearray(du, f.U) .- statearray(dg, g.U)
            d = held_band_max(D, f.U, one(T), T(Inf))
            # Two kernel specialisations: roundoff of the terms that cancel into `du`
            # (`CLAUDE.md`, "Two spellings of one expression are not bit-identical").
            @test d ≤ 1e-12
            @info "held against unheld outside the ball (step I2)" simd_width = W max_difference = d
        end
    end

    @testset "the fixed field on SIMD lanes is the scalar kernel's" begin
        # Guards the lanes' branch: a group with some lanes in the ball reads the
        # field for all of them, and a group with none takes the closed form alone.
        f = held_fixture(T; N=32)
        g = held_fixture(T; N=32, simd_width=1)
        du, dg = similar(f.u), similar(g.u)
        gh_rhs!(du, f.u, f.p, zero(T))
        gh_rhs!(dg, g.u, g.p, zero(T))
        @test maximum(abs, du - dg) ≤ 1e-10
    end

    @testset "the rules refuse a ball near the horizon, an unresolved one and a wrong case" begin
        # Guards the margins: a fixed field read near the horizon subtracts the
        # grid's truncation error of Kerr-Schild there (the discrete kind) or holds
        # data the stencils do not resolve.
        @test held_fixture(T; N=16).p isa GHProblem              # h = 1/8: 1 ≤ 2 − 8h
        @test_throws "not far enough inside the horizon" held_fixture(T; N=16,
                                                                     kind=:discrete)
        @test_throws "not far enough inside the horizon" held_fixture(T; N=32,
                                                                     center=(T(3 // 5), 0, 0))
        f = held_fixture(T; N=16)
        tight = HeldInterior(T; ε_cells=16)
        case = kerr_schild_case(T; smoothing=1, halfwidth=2, chunk=T(1 // 8),
                                octant=:reflecting, gauge_source=:algebraic,
                                interior=tight)
        @test_throws "not resolved" GHProblem(f.U, f.p.schedule, case; q=4)
        @test_throws "smoothed Kerr-Schild" kerr_schild_case(T; halfwidth=2,
                                                             chunk=T(1 // 8),
                                                             octant=:reflecting,
                                                             gauge_source=:algebraic,
                                                             interior=HeldInterior(T))
        @test_throws "no layer" kerr_schild_case(T; smoothing=1, halfwidth=2, r_0=1,
                                                 r_1=T(3 // 2), chunk=T(1 // 8),
                                                 octant=:reflecting,
                                                 gauge_source=:algebraic,
                                                 interior=HeldInterior(T))
        @test_throws "ε = 2.0" kerr_schild_case(T; smoothing=1, halfwidth=2,
                                                chunk=T(1 // 8), octant=:reflecting,
                                                gauge_source=:algebraic,
                                                interior=HeldInterior(T; ε=2))
        g = held_fixture(T; N=32)
        guarded = kerr_schild_case(T; smoothing=1, halfwidth=2, chunk=T(1 // 8),
                                   octant=:reflecting, gauge_source=:algebraic,
                                   interior=HeldInterior(T),
                                   bounds=held_bounds(T; r_gate=T(8 // 5)))
        @test_throws "gate is too close" GHProblem(g.U, g.p.schedule, guarded; q=4)
    end

    @testset "a moving ball's refill moves its field" begin
        # Guards Q7's mechanism: a refill that leaves the field or the ball behind
        # holds the reference where the ball no longer is.
        v = (T(1 // 20), zero(T), zero(T))
        int = HeldInterior(T; center=(zero(T), zero(T), zero(T)), velocity=v)
        case = kerr_schild_case(T; smoothing=1, halfwidth=2, chunk=T(1 // 8),
                                octant=:reflecting, gauge_source=:algebraic,
                                interior=int)
        f = held_fixture(T; N=32)
        p = GHProblem(f.U, f.p.schedule, case; q=4)
        @test held_moving(p.interior)
        @test p.Hsrc.refills == 1 && p.Hsrc.ball[1] == 0
        F0 = Array(p.Hsrc.fs.work)
        held_refill!(p, T(2))
        @test p.Hsrc.refills == 2
        @test p.Hsrc.ball[1] == T(1 // 10)
        F1 = Array(p.Hsrc.fs.work)
        # A point inside the new ball and outside the old: `(1.05, 0, 0)` at
        # `h = 1/16` is not a grid point; `(17/16, 0, 0)` is index 18 along x.
        @test all(iszero, F0[18, 1, 1, :, 1]) && any(!iszero, F1[18, 1, 1, 1:20, 1])
    end

    @testset "a held run records its ball, and a restart refuses a changed one" begin
        # Guards the recipe: the fixed field is rebuilt from the case at every
        # problem, not stored, so a restart with another ball would hold another
        # reference while looking like the same run.
        case = held_fixture(T; N=16).case
        forest = gh_forest(T, case; N=16, roots=1)
        pre = joinpath(mktempdir(), "held")
        ops = Operators(prolongation=6, restriction=6)
        out = evolve!(T, case; forest=forest, q=4, ops=ops, t_end=T(1 // 8),
                      cfl=T(1 // 2), checkpoint_path_prefix=pre,
                      checkpoint_every_chunks=1, checkpoint_sync_to_disk=false)
        r = out.records[end]
        @test out.finished && r.finite
        @test r.held_refills == 1 && r.held_r_S == 1 && r.held_center == (0.0, 0.0, 0.0)
        @test r.variant === :none
        @test r.residual == r.err_linf                         # ‖δ‖_∞, in the ball
        f1 = latest_checkpoint(pre)
        other(int; s=1) = kerr_schild_case(T; smoothing=s, halfwidth=2, chunk=T(1 // 8),
                                           octant=:reflecting, gauge_source=:algebraic,
                                           interior=int)
        go(c) = evolve!(T, c; q=4, ops=ops, t_end=T(1 // 4), cfl=T(1 // 2),
                        restart_file=f1)
        @test_throws "`held_kind`" go(other(HeldInterior(T; kind=:none)))
        @test_throws "`held_correction`" go(other(HeldInterior(T; correction=false)))
        @test_throws "`held_center`" go(other(HeldInterior(T; center=(T(1 // 16), 0, 0))))
        @test_throws "`held_eps`" go(other(HeldInterior(T); s=T(9 // 8)))
    end
end
