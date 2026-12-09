# Every state is unified (decided 2026-12-01; `CODE.md`, "Every state is
# unified"): every copy of a shared point holds the value the fill would give
# it, after every step, on every kind of face this package evolves across. The
# right-hand side unifies `du`, every other writer unifies what it wrote, and a
# step is a pointwise linear combination, so the check is exact.

using SpacetimeMetrics: Minkowski
const TMP_U = TreeGeneralizedHarmonic.TreeMultiPatch
const IRK_U = TreeGeneralizedHarmonic.IRK

# `nsteps` steps of the package's integrator from `u` at `t0`, the invariant
# checked on the initial state and after every step; returns the final state.
function unified_steps(p, u, dt, nsteps; t0=zero(dt))
    D = TreeGeneralizedHarmonic
    ok = [D.state_unified(p, u)]
    integ = D.gh_integrator(p, u, (t0, t0 + nsteps * dt); dt=dt)
    for _ in 1:nsteps
        IRK_U.step!(integ)
        push!(ok, D.state_unified(p, integ.u))
    end
    return ok, integ.u
end

# A spinning harmonic hole of mass one moving at `1/5`, centred outside the
# domain: an exact vacuum solution with no symmetry that lines up with the mesh's.
unified_hole_outside(::Type{T}) where {T} =
    TreeGeneralizedHarmonic.hole_on_line(T, 1, 1 // 2,
        TreeGeneralizedHarmonic.HoleCenter(T, (9, 4, -3), (0, 0, 1 // 5)); harmonic=true)

@testset verbose = true "Every state is unified" begin
    T = Float64
    D = TreeGeneralizedHarmonic

    # Guards the check itself: a copy of one shared point moved by one ulp is
    # caught, so a check that always said yes would fail here.
    @testset "state_unified sees one copy one ulp off" begin
        layout = TMP_U.ThirteenPatchBall{T}(1, 5 // 2, 4, (2, 1, 1))
        case = ball_case(T, unified_hole_outside(T); layout=layout, ε_KO=T(1 // 2),
                         γ0=one(T), γ2=zero(T))
        p = ball_problem(T, case, layout; N=8, q=4)
        u = statevector(p.U)
        D.initial_state!(u, p, zero(T))
        @test D.state_unified(p, u)
        @test D.state_deviation(p, u) == 0
        # The cube's corner point `(1, 1, 1)` of local block 1 is on the cube's
        # faces, so it has copies on other blocks.
        a = statearray(u, p.U)
        x = a[1, 1, 1, 1, 1]
        a[1, 1, 1, 1, 1] = nextfloat(x)
        u′ = copy(u)
        @test !D.state_unified(p, u)
        # The check unifies in place and restores: it leaves `u` bit for bit.
        @test isequal(u, u′)
        @test 0 < D.state_deviation(p, u) <= 2 * eps(abs(x))
    end

    # Guards the coarse-fine faces and the evolved Dirichlet walls of a brick:
    # without the unify the coarse copy of a point on a coarse-fine face is
    # integrated with the coarse stencil while the fine primary is what the fill
    # gives, and the two part by the coarse grid's truncation error.
    @testset "a refined brick stays unified" begin
        case = GHCase(T, unified_hole_outside(T); box=ntuple(_ -> (-one(T), one(T)), 3),
                      periodic=(false, false, false), ε_KO=T(1 // 2), γ0=one(T),
                      γ2=zero(T))
        forest = gh_forest(T, case; N=8, roots=2, refined=true)
        U = FieldSet{T}(forest, 20; G=3, centering=vertexcentered(3))
        p = GHProblem(U, GhostSchedule(U, Operators(prolongation=6, restriction=6)),
                      case; q=4)
        u = statevector(U)
        D.initial_state!(u, p, zero(T))
        ok, _ = unified_steps(p, u, D.gh_dt(p, u; cfl=T(1 // 4)), 4)
        @test all(ok)
    end

    # Guards the reflecting faces: an odd variable on a mirror plane is zero
    # after the unify's parity projection, and stays so.
    @tier :gate @testset "an octant stays unified" begin
        bg = TeukolskyWave(T; amplitude=1e-3, width=2)
        case = GHCase(T, bg; box=ntuple(_ -> (zero(T), T(2)), 3),
                      periodic=(false, false, false),
                      reflecting=ntuple(_ -> (true, false), 3), ε_KO=T(1 // 2),
                      γ0=one(T), γ2=zero(T))
        forest = gh_forest(T, case; N=8, roots=2, refined=true)
        U = FieldSet{T}(forest, 20; G=3, centering=vertexcentered(3),
                        parity=state_parity(forest))
        p = GHProblem(U, GhostSchedule(U, Operators(prolongation=6, restriction=6)),
                      case; q=4)
        u = statevector(U)
        D.initial_state!(u, p, T(3 // 10))
        ok, _ = unified_steps(p, u, D.gh_dt(p, u; cfl=T(1 // 4)), 4; t0=T(3 // 10))
        @test all(ok)
    end

    # Guards the ball's kinked glues, where the copies of a point are evolved by
    # different stencils and their mean is the canonical value, and its outer
    # sphere, which the hook prescribes: its `du` is the hook's rate, so the state
    # there follows the data — exactly, for a frozen sphere — instead of the
    # scheme's own `du`, which drifted from the hook while the fill overwrote it
    # only in the working array.
    @tier :gate @testset "the ball stays unified, and its sphere follows the hook (frozen = $frozen)" for frozen in (true, false)
        layout = TMP_U.ThirteenPatchBall{T}(1, 5 // 2, 4, (2, 1, 1))
        case = ball_case(T, unified_hole_outside(T); layout=layout, ε_KO=T(1 // 2),
                         γ0=one(T), γ2=zero(T))
        p = ball_problem(T, case, layout; N=8, q=4, frozen=frozen)
        u = statevector(p.U)
        D.initial_state!(u, p, zero(T))
        dt = D.gh_dt(p, u; cfl=T(1 // 4))
        ok, u1 = unified_steps(p, u, dt, 4)
        @test all(ok)
        # Against the fill at the end, which writes the hook's value at the sphere
        # and changes nothing else: a frozen sphere's state is its data at `t = 0`
        # to rounding (the fill takes the primary's hook value where the state
        # holds the copies' mean); a live one is the hook's to RK4's error in time.
        w = Array(p.ball.walls) .!= 0
        @test count(w) > 0
        s = statearray(D.settle!(p, copy(u1), 4dt), p.U)
        a = statearray(u1, p.U)
        on = [maximum(abs(a[I[1], I[2], I[3], v, I[4]] - s[I[1], I[2], I[3], v, I[4]])
                      for v in 1:20) for I in CartesianIndices(w) if w[I]]
        off = [maximum(abs(a[I[1], I[2], I[3], v, I[4]] - s[I[1], I[2], I[3], v, I[4]])
                       for v in 1:20) for I in CartesianIndices(w) if !w[I]]
        @test all(iszero, off)
        @test maximum(on) < (frozen ? 1e-15 : 1e-10)
    end

    # Guards the reduced ball's turns (TreeAMR's M21), which a unify carries out
    # as a fill does.
    @tier :gate @testset "the reduced ball stays unified: $s" for s in (:half, :quarter)
        layout = TMP_U.ThirteenPatchBall(1, 5 // 2, 4, (2, 1, 1); symmetry=s)
        bg = TeukolskyWave(T; amplitude=1e-3, width=2)
        case = ball_case(T, bg; layout=layout, ε_KO=T(1 // 2), γ0=one(T), γ2=zero(T))
        p = ball_problem(T, case, layout; N=8, q=4)
        u = statevector(p.U)
        D.initial_state!(u, p, T(3 // 10))
        ok, _ = unified_steps(p, u, D.gh_dt(p, u; cfl=T(1 // 4)), 4; t0=T(3 // 10))
        @test all(ok)
    end

    # Guards a TreeAMR 0.3.1 bug: on a ball reduced by a mirror, `unify!` was not
    # idempotent where the mirror plane meets a glued face — an odd variable there
    # was halved by every call instead of zeroed (`xz` and `yz` under the `z`
    # mirror, at rounding's size on this wave), so no state was exactly unified
    # there. Reported to TreeAMR on 2026-12-01 and fixed in its 0.3.3 (88b09df);
    # a `@test_broken` until 2026-12-06, when the tests came to require TreeAMR
    # 0.3.4 for its shared test code.
    @tier :gate @testset "the reduced ball stays unified across a mirror" begin
        layout = TMP_U.ThirteenPatchBall(1, 5 // 2, 4, (2, 1, 1); symmetry=:half_bitant)
        bg = TeukolskyWave(T; amplitude=1e-3, width=2)
        case = ball_case(T, bg; layout=layout, ε_KO=T(1 // 2), γ0=one(T), γ2=zero(T))
        p = ball_problem(T, case, layout; N=8, q=4)
        u = statevector(p.U)
        D.initial_state!(u, p, T(3 // 10))
        ok, _ = unified_steps(p, u, D.gh_dt(p, u; cfl=T(1 // 4)), 4; t0=T(3 // 10))
        @test all(ok)
    end
end
