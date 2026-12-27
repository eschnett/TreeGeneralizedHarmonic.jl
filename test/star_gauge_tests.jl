# Gauges for a star (for TreeGRRMHD's moving star): one background's data made
# consistent with a source it is not stationary in (`momentum = :gauge`), and a
# background's own source evaluated in the kernel (`BackgroundGaugeSource`), on a brick
# and on the ball. `CODE.md`, "A gauge the background is not stationary in".
#
# On the brick the background is shifted Minkowski: static, non-harmonic, with a
# sampled source to compare against, and no hole. On the ball it is a static star in
# isotropic coordinates, the use this is for, and a boosted Kerr-Schild hole outside
# it, which moves and is an exact solution under its own source.

using StaticArrays: SMatrix, SVector
import SpacetimeMetrics as SM_SG
const GH_SG = TreeGeneralizedHarmonic

# A static star in isotropic coordinates: Schwarzschild's isotropic `ψ = 1 + a`,
# `α = (1 − a)/(1 + a)`, `a = M/2s`, with the radius softened to `s = √(r² + R²)`, so
# that it is smooth everywhere, as a TOV star's metric is up to its surface. It has no
# shift and `Γ_a ≠ 0`, and it is not a vacuum: a test of `C_a`, not of an evolution.
struct IsotropicStar{T} <: SM_SG.AbstractMetric
    M::T
    R::T
end
function SM_SG.metric(m::IsotropicStar, x::AbstractVector)
    a = m.M / (2 * sqrt(x[2]^2 + x[3]^2 + x[4]^2 + m.R^2))
    α = (1 - a) / (1 + a)
    ψ4 = (1 + a)^4
    z = zero(ψ4)
    return SMatrix{4,4}(-α^2, z, z, z, z, ψ4, z, z, z, z, ψ4, z, z, z, z, ψ4)
end

@testset verbose = true "Gauges for a star" begin
    T = Float64
    q = 4
    bg = SM_SG.ShiftedMinkowski(T(1 // 2), T(2))
    mk(; kw...) = GHCase(T, bg; box=ntuple(_ -> (-T(2), T(2)), Val(3)),
                         periodic=(false, true, true), ε_KO=T(1 // 2), γ0=one(T),
                         γ2=zero(T), kw...)
    # The case's exact (or gauge-consistent) data on `N³` points.
    function start(case, N)
        _, U, p = gh_setup(T, case; N=N, roots=1, q=q)
        u = statevector(U)
        GH_SG.initial_state!(u, p, zero(T))
        return U, p, u
    end
    gauge_linf(p, u, t) = (gh_constraint!(p, u, T(t));
                           maximum(constraint_norms(p).gauge_linf))

    @testset "the background's own source in the kernel is the sampled source" begin
        # Guards the source's value, its gradient and their order in the kernel: a
        # transposed `∂_a H_b` or a sign is a source term the sampled run does not
        # have. The same data under the sampled `Hsrc` and under
        # `BackgroundGaugeSource`, to `t = 1/2`, differ only in how the kernel
        # spells the source (`Val(true)` against `Val(:algebraic)`).
        s = mk()
        a = mk(gauge_source=BackgroundGaugeSource(T, bg))   # check_gauge_source passes
        _, ps, us = start(s, 8)
        _, pa, ua = start(a, 8)
        @test ps.valH === Val(true) && pa.valH === Val(:algebraic)
        dt = T(1 // 2) / 8 / 4
        vs = gh_solve(ps, us, (zero(T), T(1 // 2)); dt)
        va = gh_solve(pa, ua, (zero(T), T(1 // 2)); dt)
        d = maximum(abs, va - vs) / maximum(abs, vs)
        @info "sampled against the kernel's background source at t = 1/2" d
        @test d < 1e-12
        # A roll-on from it before its `t_0` is the source itself, bit for bit
        # (`effective_source` hands the kernel `from`).
        r = mk(gauge_source=RolledGaugeSource(BackgroundGaugeSource(T, bg),
                                              DampedHarmonicSource(T; σ_r=Inf);
                                              σ_g=one(T), t_0=one(T)))
        _, pr, ur = start(r, 8)
        vr = gh_solve(pr, ur, (zero(T), T(1 // 2)); dt)
        @test vr == va
    end

    @testset "H ≡ 0 on non-harmonic data starts with C_a at truncation, and only with :gauge" begin
        # Guards the gauge-consistent `Π` for one background, written by the
        # initial data and by the Dirichlet hook. Without it the background's own
        # momentum under `H = 0` violates `C_a` by `Γ_a`, at the size of the data;
        # with it `C_a` is the scheme's discretisation and converges at `q`.
        @test_throws ArgumentError mk(gauge_source=ZeroGaugeSource(T))  # not exact
        @test_throws "momentum = :gauge" mk(momentum=:gauge)            # no source
        c = mk(gauge_source=ZeroGaugeSource(T), momentum=:gauge)
        C = map((8, 16)) do N
            _, p, u = start(c, N)
            gauge_linf(p, u, 0)
        end
        # The background's own momentum, read under `H = 0`.
        _, p0, _ = start(c, 8)
        _, _, ub = start(mk(), 8)
        Cb = gauge_linf(p0, ub, 0)
        @info "C_a at t = 0 under H = 0" C Cb rate = log2(C[1] / C[2])
        @test Cb > 30 * C[1]            # measured 63
        @test abs(log2(C[1] / C[2]) - q) < 1 // 2   # measured 3.76
        # The error's reference is the data, not the background's own momentum.
        _, pe, ue = start(c, 8)
        gh_error!(pe, ue, zero(T))
        @test error_norms(pe).err_linf < 1e-13
        # Refused where the background's own momentum would come back in.
        @test_throws "without an interior" mk(gauge_source=ZeroGaugeSource(T),
                                              momentum=:gauge, interior=:damped,
                                              r_0=T(1 // 4), r_1=T(1 // 2))
        # Run to t = 1/2. Inside |x| ≤ 1/2, which nothing from the faces at ±2 has
        # reached (the characteristic speeds are 1 + |β| ≲ 3/2), C_a stays at the
        # data's truncation. At the faces it does not: the hook writes the data
        # frozen, while H = 0 moves the metric there, so the faces inject C_a at the
        # size of Γ_a (measured 0.16 at t = 1/2). Frozen faces need data the gauge
        # keeps.
        U, p, u = start(c, 16)
        u1 = gh_solve(p, u, (zero(T), T(1 // 2)); dt=T(1 // 64))
        @test all(isfinite, u1)
        inner(t, r) = (gh_constraint!(p, u1, T(t));
                       maximum(b -> maximum(CartesianIndices(interiorview(p.diag, b, 1))) do I
                               abs(coordinates(p.diag, b, Tuple(I))[1]) ≤ r || return 0.0
                               maximum(a -> abs(interiorview(p.diag, b,
                                   GH_SG.DIAG_CGH + a - 1)[I]), 1:4)
                           end, 1:nblocks(p.diag)))
        Cin = inner(1 // 2, 1 // 2)
        Cface = gauge_linf(p, u1, 1 // 2)
        @info "C_a at t = 1/2 under H = 0" Cin Cface
        @test Cin < 2 * C[2]
        @test Cface > 100 * Cin
    end

    @tier :gate @testset "a blend to the background's source: its gradient, and C_a at t = 1/2 at the blend's truncation" begin
        # Guards the blend (`BlendedGaugeSource`): its weight's gradient, which a
        # wrong sign or a missing `x/r` turns into a source term, and its purpose.
        # The weight's gradient against centred differences, across the blend.
        b = BlendedGaugeSource(ZeroGaugeSource(T), BackgroundGaugeSource(T, bg);
                               r_0=T(3 // 4), r_1=T(3 // 2))
        for x in (SVector(T(0.9), T(0.3), -T(0.2)), SVector(-T(0.5), T(0.8), T(0.6)))
            w, dw = blend_weight(b, x, T)
            ε = T(1e-6)
            fd = map(1:3) do i
                e = SVector(ntuple(j -> j == i ? ε : zero(T), 3))
                (blend_weight(b, x + e, T)[1] - blend_weight(b, x - e, T)[1]) / 2ε
            end
            @test 0 < w < 1
            @test maximum(abs, SVector(dw[2], dw[3], dw[4]) - fd) < 1e-8
            @test dw[1] == 0
        end
        @test blend_weight(b, SVector(T(0.1), T(0), T(0)), T) == (0, zero(SVector{4,T}))
        @test blend_weight(b, SVector(T(2), T(0), T(0)), T)[1] == 1
        # The source's spatial gradient against centred differences of its value:
        # neither end reads the state, so `∂_i H_b` is `∂_i` at fixed `h`.
        x0 = SVector(T(0.9), T(0.3), -T(0.2))
        h0 = zero(SVector{10,T})   # read by neither end
        Hsrc(x) = GH_SG.algebraic_gauge_source(b, x, zero(T), h0,
                                                                  nothing, nothing)
        _, dH = Hsrc(x0)
        fdH = map(1:3) do i
            e = SVector(ntuple(j -> j == i ? T(1e-5) : zero(T), 3))
            (Hsrc(x0 + e)[1] - Hsrc(x0 - e)[1]) / T(2e-5)
        end
        @test maximum(i -> maximum(abs, dH[i + 1, :] - fdH[i]), 1:3) < 1e-7
        # Evolved: `H ≡ 0` inside `r_0`, the background's own source beyond `r_1`,
        # inside the faces at `x = ±2` (`y, z` periodic, where `r ≥ 2` too, so `w`
        # is constant across the seams). At `t = 1/2` the largest `C_a` is in the
        # blend, at its truncation (it converges at 2.6 to `N = 32`: 8.6·10⁻³ and
        # 1.4·10⁻³), where without the blend the faces reach 0.16 (the testset
        # above). Later the interior's gauge waves still reflect off the frozen
        # faces: measured to `t = 8` the faces' `C_a` is 3–5 times smaller than
        # without the blend, not at truncation (this background's `Γ_a` is 0.2, a
        # star's at its faces `M/L²`).
        c = mk(gauge_source=b, momentum=:gauge)
        C0 = map((8, 16)) do N
            _, p, u = start(c, N)
            gauge_linf(p, u, 0)
        end
        U, p, u = start(c, 16)
        u1 = gh_solve(p, u, (zero(T), T(1 // 2)); dt=T(1 // 64))
        @test all(isfinite, u1)
        C1 = gauge_linf(p, u1, 1 // 2)
        @info "C_a under the blend" C0 rate = log2(C0[1] / C0[2]) C1
        @test log2(C0[1] / C0[2]) > q - 1   # measured 3.76
        @test C1 < 0.16 / 10                # measured 8.6·10⁻³
    end

    # The small ball of `ball_tests.jl`: the cube `[−1, 1]³`, the outer sphere at 4.
    layout = GH_SG.TreeMultiPatch.ThirteenPatchBall{T}(1, 5 // 2, 4, (2, 1, 1))
    mkball(b; kw...) = ball_case(T, b; layout=layout, ε_KO=T(1 // 2), γ0=one(T),
                                 γ2=zero(T), kw...)
    function ball_start(case, N, t=zero(T); kw...)
        p = ball_problem(T, case, layout; N=N, q=q, kw...)
        u = statevector(p.U)
        GH_SG.initial_state!(u, p, t)
        return p, u
    end
    # The largest `C_a` over the copies of every point, on the blocks that `keep`s.
    function ball_Ca(p, u, t; keep=_ -> true, inside=false)
        gh_constraint!(p, u, T(t))
        C = Array(p.diag.work)[:, :, :, GH_SG.DIAG_CGH:(GH_SG.DIAG_CGH + 3), :]
        pat = block_patches(p.U.forest)
        r = inside ? (2:p.U.forest.N) : (1:(p.U.forest.N + 1))
        return maximum(abs, C[r, r, r, :, keep.(pat)])
    end
    # The entries of a state-shaped vector at the outer sphere's points.
    at_sphere(p, u) = begin
        a, w = statearray(u, p.U), p.ball.walls
        [a[I[1], I[2], I[3], v, I[4]] for v in 1:20, I in CartesianIndices(w) if w[I] != 0]
    end

    @testset "on the ball H ≡ 0 on an isotropic star starts with C_a at truncation" begin
        # Guards the ball's paths of `momentum = :gauge`: the data through the atlas,
        # and the outer sphere's hook, which prescribes the sphere's points at every
        # fill. A hook that writes the background's own momentum there leaves `C_a` at
        # `Γ_a` on the sphere at every resolution. `C_a` over every copy of every
        # point, the sphere's included.
        star = IsotropicStar{T}(1 // 10, 1)
        @test_throws ArgumentError mkball(star; gauge_source=ZeroGaugeSource(T))
        c = mkball(star; gauge_source=ZeroGaugeSource(T), momentum=:gauge)
        Ns = (8, 12)
        C = map(N -> (r = ball_start(c, N; frozen=true); ball_Ca(r..., 0)), Ns)
        rate = log(C[1] / C[2]) / log(Ns[2] / Ns[1])
        p, u = ball_start(c, 8; frozen=true)
        _, ub = ball_start(mkball(star), 8)
        Cb = ball_Ca(p, ub, 0)
        @info "C_a at t = 0 under H = 0 on the ball" C rate Cb
        @test abs(rate - q) < 1 // 4        # measured 4.01
        @test Cb > 100 * C[1]               # measured 390
        # The sphere holds the data, the live one as the frozen one: at rest its rate
        # is zero, though `∂_t g_ta ≠ 0` for the evolved star.
        du = similar(u)
        for frozen in (true, false)
            pf, uf = ball_start(c, 8; frozen=frozen)
            GH_SG.rhs!(du, GH_SG.prepare!(pf, uf, zero(T)), zero(T))
            @test all(isfinite, du)
            @test maximum(abs, at_sphere(pf, du)) < 1e-13
            @test maximum(abs, du) > 1e-3
        end
        ball_error!(p, u, zero(T))
        @test ball_norms(p, GH_SG.DIAG_ERR).linf < 1e-13

        # From the star's slice at the vertices (GH-9): its own ADM variables, read
        # from another problem on the same forest. `C_a` is roundoff off the blocks'
        # faces, and nowhere worse than the exact data's.
        ps = GHProblem(p.U.forest, c; q=q, layout=layout, frozen=true)
        us = similar(u)
        GH_SG.initial_state!(us, ps, GH_SG.ADMMetric(GH_SG.prepare!(p, u, zero(T))),
                             zero(T))
        Cs, Csf = ball_Ca(ps, us, 0; inside=true), ball_Ca(ps, us, 0)
        dΠ = maximum(abs, us - u)
        @info "the same from its 3+1 slice" Cs Csf dΠ
        @test Cs < 1e-13
        @test Csf ≤ C[1] * (1 + 1e-9)
        @test dΠ < 1e-4
    end

    # A background that moves: a spinning Kerr-Schild hole boosted, its centre outside
    # the ball, so smooth and a vacuum on every patch. It is an exact solution under
    # its own source, and neither harmonic nor static, which is what the sampled
    # source refuses.
    moving = SM_SG.boost(SM_SG.translate(SM_SG.KerrSchild(one(T), T(1 // 2)),
                                         SVector{4,T}(0, 9, 4, -3)),
                         SVector{3,T}(1 // 10, 0, 1 // 5))

    @tier :gate @testset "a boosted background moves over the ball under its own source" begin
        # Guards the source's dependence on time, its position through the atlas, and
        # the live sphere's rate: `∂_t u` is the solution's motion everywhere, to order
        # four, the sphere's points included.
        @test_throws "neither harmonic nor static" mkball(moving)
        c = mkball(moving; gauge_source=BackgroundGaugeSource(T, moving))
        t = T(1 // 3)
        Ns = (8, 12)
        rows = map(Ns) do N
            p, u = ball_start(c, N, t)
            du = similar(u)
            GH_SG.rhs!(du, GH_SG.prepare!(p, u, t), t)
            δ = T(1e-4)
            up, um = similar(u), similar(u)
            GH_SG.initial_state!(up, p, t + δ)
            GH_SG.initial_state!(um, p, t - δ)
            ex = (up - um) / 2δ
            (; err=maximum(abs, du - ex), sphere=maximum(abs, at_sphere(p, du - ex)),
             scale=maximum(abs, ex), Ca=ball_Ca(p, u, t))
        end
        order(f) = log(f(rows[1]) / f(rows[2])) / log(Ns[2] / Ns[1])
        order_err, order_Ca = order(r -> r.err), order(r -> r.Ca)
        @info "boosted, its own source" rows order_err order_Ca
        @test rows[1].scale > 1e-2
        @test all(r -> r.sphere < 1e-9, rows)
        @test order_err > q - 1 // 2       # measured 3.71
        @test order_Ca > q - 1 // 2        # measured 3.71
    end

    @tier :gate @testset "a boosted background under H ≡ 0 keeps C_a at truncation until the sphere is heard" begin
        # Guards the gauge-consistent data at `t ≠ 0`, its rate on the live sphere, and
        # an evolution from it. The sphere holds the moving background, which `H = 0`
        # does not keep, so it injects `C_a` at the size of `Γ_a`, at every resolution,
        # as a brick's faces do. The cube is out of its reach at `t = 1/4` (its corners
        # are at 1.73 and the sphere is at 4), and its `C_a` converges at `q`: what
        # arrives there is the inner shells' truncation, larger than the cube's own.
        c = mkball(moving; gauge_source=ZeroGaugeSource(T), momentum=:gauge)
        t1 = T(1 // 4)
        Ns = (8, 12)
        rows = map(Ns) do N
            p, u = ball_start(c, N)
            C0 = ball_Ca(p, u, 0)
            nst = ceil(Int, t1 / gh_dt(p, u; cfl=T(1 // 4)))
            u1 = gh_solve(p, u, (zero(T), t1); dt=t1 / nst)
            @test all(isfinite, u1)
            ue = similar(u)
            GH_SG.initial_state!(ue, p, t1)
            (; C0, cube=ball_Ca(p, u1, t1; keep=(==(1))),
             outer=ball_Ca(p, u1, t1; keep=(>(7))),
             sphere=maximum(abs, at_sphere(p, u1 - ue)))
        end
        rate = log(rows[1].cube / rows[2].cube) / log(Ns[2] / Ns[1])
        @info "boosted under H = 0 on the ball" rows rate
        @test all(r -> r.cube < r.C0 / 10, rows)
        @test abs(rate - q) < 1 // 2        # measured 3.73
        @test all(r -> r.outer > 100 * r.C0, rows)   # measured 0.048 and 0.079
        # The sphere's points followed the data's motion (`ball_wall_rates!`).
        @test all(r -> r.sphere < 1e-10, rows)
    end
end
