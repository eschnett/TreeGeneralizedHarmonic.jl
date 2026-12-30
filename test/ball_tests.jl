# The cube and the shells (step B5): the state on TreeMultiPatch's
# thirteen-patch ball, interpolated across its glues, every block holding its
# closed box (TreeAMR 0.3). `CODE.md`, "The cube and the shells".

# TreeMultiPatch and IMEXRungeKutta through the package's own bindings, as
# `stepping_tests.jl` takes the integrator: both are dependencies of the package
# and not of the test environment.
using ForwardDiff: ForwardDiff
using SpacetimeMetrics: Minkowski
import SpacetimeMetrics as SM_B5
using StaticArrays: SMatrix, SVector
using TreeGeneralizedHarmonic: _background_state, background_state, gh_rhs_kernel!,
                               gh_rhs_kernel_args
const TMP_B5 = TreeGeneralizedHarmonic.TreeMultiPatch
const IRK_B5 = TreeGeneralizedHarmonic.IRK

# The small ball every testset runs on: the cube `[−1, 1]³` of two roots a side,
# one root along the radius in each shell, the middle sphere at `5/2` (its
# corner ghosts at `N = 8` reach `√3 (1 + 6/16) = 2.38`) and the outer one at `4`.
ball_layout_b5(T) = TMP_B5.ThirteenPatchBall{T}(1, 5 // 2, 4, (2, 1, 1))

using KernelAbstractions: @index, @kernel

# What a consumer does with GH-1's adapter on the ball (GH-11): one `map_blocks!`
# over the owned vertices of a 16-variable set of its own, every patch.
@kernel function ball_adm_kernel!(mw, at, ::Val{GM}) where {GM}
    i, j, k, b = @index(Global, NTuple)
    a = at((i, j, k), b)
    I = (i + GM, j + GM, k + GM)
    mw[I..., 1, b] = a.α
    mw[I..., 2, b] = a.β[1]
    mw[I..., 3, b] = a.β[2]
    mw[I..., 4, b] = a.β[3]
    mw[I..., 5, b] = a.γ[1, 1]
    mw[I..., 6, b] = a.γ[1, 2]
    mw[I..., 7, b] = a.γ[1, 3]
    mw[I..., 8, b] = a.γ[2, 2]
    mw[I..., 9, b] = a.γ[2, 3]
    mw[I..., 10, b] = a.γ[3, 3]
    mw[I..., 11, b] = a.K[1, 1]
    mw[I..., 12, b] = a.K[1, 2]
    mw[I..., 13, b] = a.K[1, 3]
    mw[I..., 14, b] = a.K[2, 2]
    mw[I..., 15, b] = a.K[2, 3]
    mw[I..., 16, b] = a.K[3, 3]
end

# GH-1's adapter on the ball against the analytic metric, at every owned vertex of
# every block: the largest error of `α`, `β`, `γ` over all patches, and the largest
# error and scale of `K` on each patch. The groups of copies of a glued vertex by
# their physical position, each member's metric with its patch.
function ball_adm_errors(p, at, bg, t)
    T = eltype(p.U.work)
    D = TreeGeneralizedHarmonic
    pat = block_patches(p.U.forest)
    N = p.U.forest.N
    errm = zero(T)
    errK, scaleK = zeros(T, 13), zeros(T, 13)
    copies = Dict{NTuple{3,Float64},Vector{Any}}()
    for b in 1:nblocks(p.U), k in 1:(N + 1), j in 1:(N + 1), i in 1:(N + 1)
        a = at((i, j, k), b)
        x = D.point_position(p.origins, p.spacings, b, (i, j, k))
        pt = SVector{4,T}(t, x...)
        α, β, γ = SM_B5.adm_decompose(bg, pt)
        Kx = SM_B5.ExtrinsicCurvature(bg, pt)
        errm = max(errm, abs(a.α - α), maximum(abs, a.β - β), maximum(abs, a.γ - γ))
        q = pat[b]
        errK[q] = max(errK[q], maximum(abs, a.K - Kx))
        scaleK[q] = max(scaleK[q], maximum(abs, Kx))
        push!(get!(copies, round.(x; digits=9), Any[]), (q, a))
    end
    return (; errm, errK, scaleK, copies)
end

# The entries of a state on the ball with their patch: `f(patch, value)` for
# every copy of every point of every block's closed box. A point on a glued face
# has a copy on each patch holding it, evolved by that patch's own stencils, so
# every copy is read, not only the primary.
function foreach_point(f, p, u)
    a = statearray(u, p.U)
    pat = block_patches(p.U.forest)
    for b in 1:nblocks(p.U), v in 1:p.U.nvars,
        I in CartesianIndices(size(a)[1:3])
        f(pat[b], a[Tuple(I)..., v, b])
    end
    return nothing
end

@testset verbose = true "The cube and the shells" begin
    T = Float64

    # Guards the integrator's partition on the ball: each block's closed box is
    # one contiguous range of the state (TreeAMR 0.3 has no appendix), so each
    # thread owns its blocks' boxes, exactly once, and runs them.
    @testset "the partition gives each block's closed box to its owner" begin
        layout = TMP_B5.ThirteenPatchBall{T}(1, 5 // 2, 4, (2, 1, 1))
        forest = TMP_B5.layout_forest(T, layout; N=8)
        fs = FieldSet{T}(forest, 20; G=3, centering=vertexcentered(3),
                         glue=:interpolate)
        u = statevector(fs)
        L = (forest.N + 1)^3 * fs.nvars
        @test length(u) == L * nblocks(fs)
        part = state_partition(fs, u)
        @test length(part) == Threads.nthreads()
        @test sort(reduce(vcat, collect.(part))) == 1:length(u)
        chunks = TreeAMR.threadchunks(nblocks(fs))
        for (c, r) in enumerate(chunks)
            @test part[c] == (first(r) - 1) * L + 1:last(r) * L
        end
        # That `map_blocks!` runs chunk `c` on thread `c` is TreeAMR's claim,
        # checked by its own tests: a kernel cannot name its thread, being
        # device code under KernelAbstractions 0.10.

        # IMEXRungeKutta takes it, and its stage arithmetic by owner is the
        # broadcast's to the bit.
        u .= range(-1, 1; length=length(u))
        f!(du, u, p, t) = (du .= -u .+ sin(t); nothing)
        run(partition) = (integ = IRK_B5.init(IRK_B5.IMEXProblem(f!, nothing, copy(u),
                                                                 (zero(T), one(T)), nothing),
                                              IRK_B5.RK4(); dt=T(1 // 8),
                                              partition=partition);
                          IRK_B5.solve!(integ); integ.u)
        @test isequal(run(part), run(nothing))
    end

    # Guards the plumbing of a run on the ball: the positions through the atlas,
    # the hook on the outer sphere, every copy of a glued point in the
    # right-hand side and the integrator, and the time step. Flat space is `h = Π = 0` in Cartesian
    # components on every patch, and every operator here is linear in a state
    # that is zero, so anything but exact zeros is a term that does not vanish.
    @testset "Minkowski stays Minkowski on every patch, every copy included" begin
        layout = ball_layout_b5(T)
        case = ball_case(T, Minkowski(); layout=layout, ε_KO=T(1 // 2), γ0=one(T),
                         γ2=zero(T))
        p = ball_problem(T, case, layout; N=8, q=4)
        @test p.ball isa BallGeometry
        u = statevector(p.U)
        u .= NaN
        TreeGeneralizedHarmonic.initial_state!(u, p, zero(T))
        @test all(iszero, u)
        du = similar(u)
        du .= NaN
        gh_rhs!(du, u, p, zero(T))
        @test all(iszero, du)
        dt = gh_dt(p, u; cfl=T(1 // 4))
        # The shells' logical spacing over their logical speed binds, not the
        # cube's spacing `1/8`, beside the cube's corners.
        @test 0 < dt_spacing(p) < T(1 // 8)
        @test dt ≈ dt_spacing(p) / (4 * sqrt(T(3)))
        u1 = gh_solve(p, u, (zero(T), 10dt); dt=dt)
        worst = zeros(T, 13)
        foreach_point((q, v) -> (worst[q] = max(worst[q], abs(v))), p, u1)
        @test all(iszero, worst)
    end

    # Guards GH-11's constructor on a forest of patches (added 2026-12-18): a script
    # builds the forest from the layout itself and asks for the problem on it, which
    # must be `ball_problem`'s — the set interpolated across the glues, the
    # schedule with the atlas and the glue's order — and refuse the forest without
    # its layout, whose positions are logical, by name.
    @testset "GHProblem on a forest of patches is ball_problem's, and needs the layout" begin
        layout = ball_layout_b5(T)
        case = ball_case(T, Minkowski(); layout=layout, ε_KO=T(1 // 2), γ0=one(T),
                         γ2=zero(T))
        forest = TMP_B5.layout_forest(T, layout; N=8)
        p = GHProblem(forest, case; q=4, layout=layout)
        pb = ball_problem(T, case, layout; N=8, q=4)
        @test typeof(p) === typeof(pb) && p.U.forest === forest
        @test p.U.glue === :interpolate && p.ball isa BallGeometry
        @test p.schedule.operators == pb.schedule.operators
        @test p.ball.hmin == pb.ball.hmin
        @test_throws "only the atlas knows" GHProblem(TMP_B5.layout_forest(T, layout; N=8),
                                                      case; q=4)
    end

    # The constraint monitors on the ball (holes in the cube): a spinning harmonic
    # hole of mass one, boosted at `1/5` and centred at `(9, 4, −3)`, outside the
    # ball of radius 4 — an exact vacuum solution in harmonic coordinates, so
    # `C_a`, `ℋ` and `ℳ_i` vanish and what the monitors report is their
    # truncation error; smooth on every patch, and no symmetry of it lines up
    # with the ball's.
    hole_outside_b4(N) = begin
        layout = ball_layout_b5(T)
        line = TreeGeneralizedHarmonic.HoleCenter(T, (9, 4, -3), (0, 0, 1 // 5))
        bg = TreeGeneralizedHarmonic.hole_on_line(T, 1, 1 // 2, line; harmonic=true)
        case = ball_case(T, bg; layout=layout, ε_KO=T(1 // 2), γ0=one(T), γ2=zero(T))
        p = ball_problem(T, case, layout; N=N, q=4)
        u = statevector(p.U)
        fill_exact!(p.U, case, T(1 // 3); layout=layout)
        gather!(u, p.U)
        (; p, u, layout)
    end

    # Guards the per-block branch of the monitors' ball kernels: the cube's blocks
    # must be the brick kernels' bits — `gh_constraint_kernel!` and
    # `adm_constraint_kernel!` launched on the same working array with the cube's
    # physical corners and spacings.
    @testset "the cube's constraints are the brick kernels' bits" begin
        (; p, u) = hole_outside_b4(8)
        t = T(1 // 3)
        cube = findall(==(1), block_patches(p.U.forest))
        D = TreeGeneralizedHarmonic
        dk = similar(p.diag.work)
        gh_constraint!(p, u, t)
        dk .= NaN
        map_blocks!(D.gh_constraint_kernel!, p.U, dk, p.U.work, D.gauge_work(p.Hsrc, t),
                    p.ball.corigins, p.ball.cspacings, AllPoints(), t, p.valG, p.valq,
                    p.valH)
        s = [D.DIAG_CGH:(D.DIAG_CGH + 3); D.DIAG_MASK]
        @test isequal(p.diag.work[:, :, :, s, cube], dk[:, :, :, s, cube])
        adm_constraint!(p, u, t)
        dk .= NaN
        map_blocks!(D.adm_constraint_kernel!, p.U, dk, p.U.work, D.gauge_work(p.Hsrc, t),
                    p.ball.corigins, p.ball.cspacings, p.case.γ0, p.case.γ2, AllPoints(),
                    t, p.valG, p.valq, p.valH, nothing, Val(false))
        s = [D.DIAG_HAM; D.DIAG_MOM:(D.DIAG_MOM + 2); D.DIAG_MASK]
        @test isequal(p.diag.work[:, :, :, s, cube], dk[:, :, :, s, cube])
    end

    # Guards GH-1's adapter on the ball (GH-11, added 2026-12-18): a cube block
    # answers as the brick's adapter does, at the cube's physical spacing, and a
    # shell block's `K` takes the chain rule of its map — without it a shell's `K`
    # is a logical derivative, off by the map's Jacobian, which looks like a
    # metric. On the hole outside the ball, unified, at `N = 8`: the metric is the
    # analytic one to roundoff at every owned vertex, `K` the analytic one to its
    # truncation on every patch, the copies of a glued vertex hold one metric
    # exactly and one `K` to truncation, and a consumer's kernel reads the host's
    # metric bit for bit and its `K` to roundoff (two call sites; TreeAMR 0.4's
    # CPU is a device).
    @testset "ADMMetric on the ball: the cube's blocks are the brick's, the shells' K takes the map's chain rule" begin
        D = TreeGeneralizedHarmonic
        t = T(1 // 3)
        (; p, u) = hole_outside_b4(8)
        D.unify_state!(u, p)
        G = 3
        M = FieldSet{T}(p.U.forest, 16; G=G, centering=vertexcentered(3),
                        glue=:interpolate)
        at = ADMMetric(D.prepare!(p, u, t))(M)
        @test at isa D.BoundBallADMMetric
        pat = block_patches(p.U.forest)
        N = p.U.forest.N
        # The brick's `adm_vars` at the cube's physical spacing, to rounding: the
        # same function inlined at another call site, which rounds alike on the
        # M3 (the contract's fields bit for bit, `γu` to 8.7e−19) and not on
        # Symmetry's Zen nodes (gate job 644053; `CLAUDE.md`, "Two spellings…").
        dm, dK, sK = zero(T), zero(T), zero(T)
        for b in findall(==(1), pat), k in 1:(N + 1), j in 1:(N + 1), i in 1:(N + 1)
            a = at((i, j, k), b)
            r = adm_vars(p.U.work, (i + G, j + G, k + G), b, inv(p.ball.cspacings[b]),
                         Val(4))
            dm = max(dm, abs(a.α - r.α), maximum(abs, a.β - r.β),
                     maximum(abs, a.γ - r.γ), abs(a.sqrtγ - r.sqrtγ),
                     maximum(abs, a.γu - r.γu))
            dK = max(dK, maximum(abs, a.K - r.K))
            sK = max(sK, maximum(abs, r.K))
        end
        @test dm <= 8eps(T)
        @test dK <= 256eps(T) * sK
        (; errm, errK, scaleK, copies) = ball_adm_errors(p, at, p.case.background, t)
        @test errm < 64eps(T)
        # Measured at N = 8: `K` off by 2.8e−6 of its scale in the cube and at most
        # 1.4e−3 in the shells; without the chain rule 0.86–2.2 in every shell.
        @test all(errK ./ scaleK .< 1 // 100)
        glued = filter(c -> length(unique(first.(c))) > 1, collect(values(copies)))
        @test length(glued) > 100
        @test all(c -> all(m -> isequal((m[2].α, m[2].β, m[2].γ),
                                        (c[1][2].α, c[1][2].β, c[1][2].γ)), c), glued)
        dKg = maximum(c -> maximum(m -> maximum(abs, m[2].K - c[1][2].K), c), glued)
        @test dKg < maximum(errK) * 2
        mw = fill!(similar(M.work), T(NaN))
        map_blocks!(ball_adm_kernel!, M, mw, at, Val(G))
        msame, dK, sK = true, zero(T), zero(T)
        for b in 1:nblocks(M), k in 1:(N + 1), j in 1:(N + 1), i in 1:(N + 1)
            a = at((i, j, k), b)
            v = mw[i + G, j + G, k + G, :, b]
            msame &= v[1:10] == [a.α; a.β; a.γ[1, 1]; a.γ[1, 2]; a.γ[1, 3];
                                 a.γ[2, 2]; a.γ[2, 3]; a.γ[3, 3]]
            dK = max(dK, maximum(abs, v[11:16] - [a.K[1, 1], a.K[1, 2], a.K[1, 3],
                                                  a.K[2, 2], a.K[2, 3], a.K[3, 3]]))
            sK = max(sK, maximum(abs, a.K))
        end
        @test msame
        @test dK <= 256eps(T) * sK
        @info "ADMMetric on the ball, N = 8 (GH-11)" errm relK = errK ./ scaleK dKg dK / (eps(T) * sK)
    end

    # Guards the shells' chain rule in the adapter by its order: `K` against the
    # analytic one falls at order four from `N = 8` to `16` on every patch, as the
    # monitors' do (the testset below).
    @tier :gate @testset "ADMMetric's K on the ball converges at order 4 on every patch" begin
        D = TreeGeneralizedHarmonic
        t = T(1 // 3)
        errs = map((8, 16)) do N
            (; p, u) = hole_outside_b4(N)
            D.unify_state!(u, p)
            M = FieldSet{T}(p.U.forest, 16; G=3, centering=vertexcentered(3),
                            glue=:interpolate)
            at = ADMMetric(D.prepare!(p, u, t))(M)
            ball_adm_errors(p, at, p.case.background, t).errK
        end
        order = log2.(errs[1] ./ errs[2])
        @info "ADMMetric's K on the ball: order by patch (GH-11)" order errs
        @test all(order .> 3.5)
    end

    # Guards the shells' chain rule in the monitors — the inverse Jacobian in
    # every first derivative, and the Hessian's term in every second one — and
    # the masked fold on the ball: on every patch `C_a`, `ℋ` and `ℳ_i` of an exact
    # solution fall at order four, every copy of a glued point included; the
    # record's norms are `ball_norms`' (each point weighted by `√g h³`); and a
    # mask that cuts the inner shells zeroes exactly the points it excludes.
    # A missing Hessian term leaves an `ℋ` that does not converge.
    @tier :gate @testset "the constraints of a moving hole converge at order 4 on every patch" begin
        D = TreeGeneralizedHarmonic
        t = T(1 // 3)
        errs = map((8, 16)) do N
            (; p, u) = hole_outside_b4(N)
            gh_constraint!(p, u, t)
            ca = [maximum(a -> ball_norms(p, D.DIAG_CGH + a - 1; patches=q:q).linf, 1:4)
                  for q in 1:13]
            adm_constraint!(p, u, t)
            ham = [ball_norms(p, D.DIAG_HAM; patches=q:q).linf for q in 1:13]
            mom = [maximum(i -> ball_norms(p, D.DIAG_MOM + i - 1; patches=q:q).linf, 1:3)
                   for q in 1:13]
            @test constraint_norms(p).ham_l2 ≈ ball_norms(p, D.DIAG_HAM).l2 rtol = 1e-14
            # The mask: the sphere `r < 2` about the origin, the cube and half the
            # inner shells.
            m = D.InteriorMask{T}(SVector{3,T}(0, 0, 0), T(2))
            adm_constraint!(p, u, t; mask=m)
            wrong = 0
            for b in 1:nblocks(p.U), I in CartesianIndices((N + 1, N + 1, N + 1))
                x = D.point_position(p.origins, p.spacings, b, (Tuple(I)..., b))
                kept = sqrt(sum(abs2, x)) ≥ 2
                d = p.diag.work[Tuple(I)..., :, b]
                ok = d[D.DIAG_MASK] == kept &&
                     (kept || all(iszero, d[[D.DIAG_HAM; D.DIAG_MOM:(D.DIAG_MOM + 2)]]))
                wrong += !ok
            end
            @test wrong == 0
            @test isapprox(evolved_volume(p), 4 * T(π) * (4^3 - 2^3) / 3;
                           rtol=N == 8 ? 0.15 : 0.08)
            (; ca, ham, mom)
        end
        for k in (:ca, :ham, :mom)
            order = log2.(errs[1][k] ./ errs[2][k])
            @info "constraint $k on the ball: L∞ by patch at N = 16, and the order" errs[2][k] order
            @test all(>(3.5), order)
            @test all(<(1e-5), errs[2][k])
        end
    end

    # Guards the error monitor on the ball (holes in the cube): the brick's
    # pointwise kernel at the problem's physical positions on every patch. Without
    # a mask it is step B5's `ball_error!`, and both are the error at TreeAMR's
    # logical position mapped once through the atlas — a cube corner that is
    # already physical, mapped again, is off by the cube's origin; with a mask it
    # zeroes exactly the points the mask excludes, as on a brick; and the
    # indicator, which takes second differences with no chain rule, still refuses
    # a ball.
    @testset "the error monitor on a ball is ball_error!'s, masked as on a brick" begin
        D = TreeGeneralizedHarmonic
        (; p, u, layout) = hole_outside_b4(8)
        # The state is the solution at `t = 1/3`, measured at `t = 0`: an error at
        # every point.
        ball_error!(p, u, zero(T))
        e0 = copy(p.diag.work[:, :, :, D.DIAG_ERR, :])
        gh_error!(p, u, zero(T); mask=AllPoints())
        @test p.diag.work[:, :, :, D.DIAG_ERR, :] ≈ e0 rtol = 1e-14
        @test all(>(0), e0)
        corners = D.block_corners(p.U.forest, T)
        hs = D.block_spacings(p.U.forest, T)
        pats = block_patches(p.U.forest)
        a = statearray(u, p.U)
        worst = zero(T)
        for b in 1:nblocks(p.U), I in ((1, 1, 1), (5, 3, 9), (9, 9, 9))
            ξ = D.point_position(corners, hs, b, (I..., b))
            ex = D.state_tuple(p.case.background, zero(T),
                               TreeAMR.chart_map(layout, ξ, Int(pats[b])))
            e = sqrt(sum(v -> (a[I..., v, b] - ex[v])^2, 1:20))
            worst = max(worst, abs(e - e0[I..., b]) / e)
        end
        @test worst < 1e-12
        @test error_norms(p).err_l2 ≈ ball_norms(p, D.DIAG_ERR).l2 rtol = 1e-14
        e1 = copy(p.diag.work[:, :, :, D.DIAG_ERR, :])
        m = D.InteriorMask{T}(SVector{3,T}(0, 0, 0), T(2))
        gh_error!(p, u, zero(T); mask=m)
        wrong = 0
        for b in 1:nblocks(p.U), I in CartesianIndices((9, 9, 9))
            x = D.point_position(p.origins, p.spacings, b, (Tuple(I)..., b))
            kept = sqrt(sum(abs2, x)) ≥ 2
            d = p.diag.work[Tuple(I)..., :, b]
            wrong += !(d[D.DIAG_MASK] == kept &&
                       d[D.DIAG_ERR] == (kept ? e1[Tuple(I)..., b] : 0))
        end
        @test wrong == 0
        @test_throws ArgumentError D.gh_indicator!(p, u, zero(T))
    end

    # Guards `evolve!` on the ball (holes in the cube): the run is the
    # integrator's on the ball's schedule, chunk by chunk, at the step the ball's
    # spacing gives, and its record is the ball's monitors — the error and the
    # constraints on every patch, `h` the cube's physical spacing. A brick's
    # schedule, a field set copied across its glues, or a step from the forest's
    # logical spacings would each be another run; a checkpoint is refused.
    @tier :gate @testset "evolve! on the ball is gh_solve's run, with the ball's record" begin
        D = TreeGeneralizedHarmonic
        layout = ball_layout_b5(T)
        line = D.HoleCenter(T, (9, 4, -3), (0, 0, 1 // 5))
        bg = D.hole_on_line(T, 1, 1 // 2, line; harmonic=true)
        case = ball_case(T, bg; layout=layout, ε_KO=T(1 // 2), γ0=one(T), γ2=zero(T))
        ops = Operators(prolongation=6, restriction=6, glue=6)
        forest = TMP_B5.layout_forest(T, layout; N=8)
        res = evolve!(T, case; forest=forest, layout=layout, q=4, ops=ops,
                      t_end=T(1 // 4), chunk=T(1 // 8))
        @test length(res.records) == 3
        @test all(r -> r.finite, res.records)
        p = ball_problem(T, case, layout; N=8, q=4)
        @test res.records[end].h == minimum(Array(p.ball.cspacings)[findall(
            ==(1), Array(p.ball.patches))])
        u = statevector(p.U)
        fill_exact!(p.U, case, zero(T); layout=layout)
        gather!(u, p.U)
        @test res.records[1].err_linf == 0
        t = zero(T)
        for r in res.records[2:end]
            @test r.dt ≤ T(1 // 4) * D.dt_spacing(p) / r.λ
            u = gh_solve(p, u, (t, T(r.t)); dt=T(r.dt))
            t = T(r.t)
        end
        @test isequal(res.u, u)
        gh_error!(p, u, t)
        @test res.records[end].err_l2 ≈ error_norms(p).err_l2 rtol = 1e-14
        @test 0 < res.records[end].err_linf < 1e-4
        gh_constraint!(p, u, t)
        @test res.records[end].gauge_linf == maximum(constraint_norms(p).gauge_linf)
        @test_throws ArgumentError evolve!(T, case; forest=forest, layout=layout, q=4,
                                           ops=ops, t_end=T(1 // 4), chunk=T(1 // 8),
                                           checkpoint_path_prefix=tempname())
    end

    # Guards the norms on the ball: each point counted once, at the lowest
    # patch's copy across a glue (`primaries = true`), and weighted by its physical volume `√g h³`; a constant
    # is its own norm, and the volume is the ball's to the first order a point
    # sum without face weights has.
    @tier :gate @testset "the norms weigh each point by √g h³ and count it once" begin
        layout = ball_layout_b5(T)
        case = ball_case(T, Minkowski(); layout=layout, ε_KO=T(1 // 2), γ0=one(T),
                         γ2=zero(T))
        for N in (8, 16)
            p = ball_problem(T, case, layout; N=N, q=4)
            p.diag.work .= 1
            r = ball_norms(p, TreeGeneralizedHarmonic.DIAG_ERR)
            @test r.l2 ≈ 1
            @test r.linf == 1
            @test isapprox(r.volume, 4 * T(π) * 4^3 / 3; rtol=N == 8 ? 0.15 : 0.08)
            u = statevector(p.U)
            TreeGeneralizedHarmonic.initial_state!(u, p, zero(T))
            ball_error!(p, u, zero(T))
            @test ball_norms(p, TreeGeneralizedHarmonic.DIAG_ERR).linf == 0
        end
    end

    # Guards the refinement rule on the ball: TreeAMR's regrid! keeps the blocks on
    # a kinked glue and those the glue stencils read at their level, and refuses a
    # change 2:1 balance would carry into one, so no flag may ask for one. The rule
    # is TreeAMR's own (`kept_blocks`, 0.3.12): every shell block, and the cube's
    # blocks within reach of its glued faces, are kept; the cube's middle is not.
    # A brick's flags pass unchanged, and a ball's need the rule.
    @testset "refine_flags keeps the blocks TreeAMR's regrid! keeps" begin
        layout = TMP_B5.ThirteenPatchBall{T}(2, 4, 6, (8, 1, 1))
        p = ball_problem(T, ball_case(T, Minkowski(); layout=layout, ε_KO=T(1 // 2),
                                      γ0=one(T), γ2=zero(T)), layout; N=8, q=4)
        forest = p.U.forest
        kept = kept_blocks(forest, p.U => p.schedule)
        cube = [patch(forest, k) == 1 for k in forest.leaves]
        @test all(kept[.!cube])
        # The cube's 8³ roots at `N = 8`: the stencils read its second ring, so the
        # 4³ in the middle are free (`CODE.md`, "The cube and the shells").
        @test count(.!kept) == 64
        flags = fill(Refine, nblocks(p.U))
        @test count(==(Refine), TreeGeneralizedHarmonic.freeze_glue_flags(forest, flags,
                                                                          kept)) == 64
        @test_throws "kept_blocks" TreeGeneralizedHarmonic.freeze_glue_flags(forest, flags)
        brick = Forest{T}((2, 2, 2); N=8)
        bflags = fill(Refine, nleaves(brick))
        @test TreeGeneralizedHarmonic.freeze_glue_flags(brick, bflags) === bflags
    end

    # Guards step H5's ball (added 2026-12-14): a ball reduced by the half turn
    # about `z` and the mirror in `z` must refine across both, since an orbiting
    # pair's refinement reaches the mirror plane always and the seam twice an orbit.
    # TreeAMR's regrid! keeps nothing on a turned face or a mirror plane; a rule of
    # this package's that froze every face of the cube refused such a mesh.
    @testset "a reduced ball refines across its mirror plane and its seam" begin
        D = TreeGeneralizedHarmonic
        layout = TMP_B5.ThirteenPatchBall(T(5), T(10), T(12), (10, 4, 1);
                                          symmetry=:half_bitant)
        p = ball_problem(T, ball_case(T, Minkowski(); layout=layout, ε_KO=T(1 // 2),
                                      γ0=one(T), γ2=zero(T)), layout; N=8, q=4)
        forest = p.U.forest
        kept = kept_blocks(forest, p.U => p.schedule)
        range = blockrange(forest)
        # The cube's blocks on the plane z = 0 or the seam x = 0, by their physical
        # boxes: every one touches a face of the reduced cube, which a rule that
        # froze the cube's faces kept; TreeAMR keeps only those its glue to the
        # shells reaches.
        onplane = map(eachindex(kept)) do b
            k = forest.leaves[range[b]]
            patch(forest, k) == 1 || return false
            box = D.leaf_box(T, forest, k, layout)[1]
            near(d) = min(abs(box[d][1]), abs(box[d][2])) < 1e-12
            near(1) || near(3)
        end
        free = onplane .& .!kept
        @test count(onplane) == 90 && count(free) == 56
        flags = [free[b] ? Refine : Keep for b in eachindex(kept)]
        old = Set(forest.leaves[range[findall(free)]])
        @test regrid!(forest, p.U => p.schedule; flags=flags, buffer=0)
        @test old ⊆ Set(parentkey(k) for k in forest.leaves if level(k) == 1)
    end

    # Guards the layer's spacing about a hole outside a reduced ball's kept part
    # (added 2026-12-14 for step H5): an orbiting hole spends half its time where
    # only its image is, and the spacing its layer is stated in must be read about
    # the image, the mesh being the symmetry's own; the full ball's at the hole
    # itself is the same number.
    @testset "a hole outside a reduced ball's kept part takes its image's spacing" begin
        D = TreeGeneralizedHarmonic
        red = TMP_B5.ThirteenPatchBall(T(5), T(10), T(12), (10, 4, 1);
                                       symmetry=:half_bitant)
        full = TMP_B5.ThirteenPatchBall{T}(5, 10, 12, (10, 4, 1))
        fr = TMP_B5.layout_forest(T, red; N=8)
        ff = TMP_B5.layout_forest(T, full; N=8)
        maps = D._symmetry_maps(T, red)
        @test isempty(D._symmetry_maps(T, full))
        @test any(R -> R ≈ SMatrix{3,3,T}(-1, 0, 0, 0, -1, 0, 0, 0, 1), maps)   # the half turn
        outside = 0
        for c in (SVector{3,T}(-2, 1 // 2, 1 // 4), SVector{3,T}(2, -1 // 2, 1 // 4))
            h, n = D._annulus_spacing(fr, T, c, T(1 // 2), T(1); ball=red)
            outside += n == 0
            hf, nf = D._annulus_spacing(ff, T, c, T(1 // 2), T(1); ball=full)
            @test nf > 0
            if n == 0                 # outside the kept part: its image is inside
                found = [D._annulus_spacing(fr, T, R * c, T(1 // 2), T(1); ball=red)
                         for R in maps]
                @test any(x -> x[2] > 0 && x[1] == hf, found)
            else
                @test h == hf
            end
        end
        @test outside == 1            # the two are each other's image: one is kept
    end

    # Guards the level bounds on the ball: a cube block is measured at its
    # physical extent and its floor's level at the cube's physical root spacing
    # (the logical one, twice it here, would ask for a level more), the outer
    # boundary caps no cube block, and a shell's block keeps its level.
    @testset "the level bounds on a ball are the cube's, at its physical extents" begin
        D = TreeGeneralizedHarmonic
        layout = TMP_B5.ThirteenPatchBall(2, 4, 6, (8, 1, 1))
        forest = TMP_B5.layout_forest(T, layout; N=8)
        case = with_refinement(harmonic_kerr_case(T; halfwidth=6, r_0=T(1 // 4),
                                                  r_1=T(3 // 4), margin=8,
                                                  chunk=T(1 // 4)),
                               Refinement(T; refine_tol=T(2 // 5),
                                          coarsen_tol=T(1 // 10), maxlevel_cap=2,
                                          floor_margin=T(1 // 4), ceiling_cells=1))
        lb = level_bounds(case, forest, zero(T), 3; layout=layout)
        # h ≤ (r_h − r_1)/m = 1/32 against the cube's root spacing 1/16.
        @test lb.floor_level == 1
        @test D.level_bounds(case, forest, zero(T), 3).floor_level == 2
        o, s = TMP_B5.affine_map(layout, 1)
        nfloor = 0
        for k in forest.leaves
            flo, cap = block_level_bounds(lb, k)
            if patch(forest, k) != 1
                @test (flo, cap) == (level(k), level(k))
                continue
            end
            @test cap == 2
            ξ = block_extent(T, forest, k)
            ext = ntuple(d -> (o[d] + s * ξ[d][1], o[d] + s * ξ[d][2]), 3)
            near = sqrt(sum(d -> max(ext[d][1], zero(T), -ext[d][2])^2, 1:3))
            far = sqrt(sum(d -> max(abs(ext[d][1]), abs(ext[d][2]))^2, 1:3))
            meets = near ≤ 1 + T(1 // 4) && far ≥ T(3 // 4)
            @test flo == (meets ? 1 : 0)
            nfloor += meets
        end
        @test nfloor > 0
    end

    # Guards the tracked geometry on the ball (added 2026-12-02): its offset and
    # ramp are stated in the cube's physical spacing, where the hole is, not in
    # the forest's logical one — which is half of it here and would build a layer
    # half as deep as asked, or refuse one that fits. And the writers that run
    # before a problem exists place the points where a problem does.
    @tier :gate @testset "a tracked geometry on the ball is measured in the cube's physical cells" begin
        D = TreeGeneralizedHarmonic
        layout = TMP_B5.ThirteenPatchBall(2, 4, 6, (8, 1, 1))
        forest = TMP_B5.layout_forest(T, layout; N=8)
        spec = FittedSpec(T; variant=:fitted, margin=4, n_L=8)
        case = harmonic_kerr_case(T; halfwidth=6, interior=spec, chunk=T(1 // 8),
                                  horizon=Horizon(T; every=1, N=12, spin=false))
        @test D.check_ball_run(case; initial_data=nothing) === nothing
        # The cube's root spacing is 2·2/(8·8) = 1/16; logically 1/8.
        @test D.physical_min_spacing(T, forest, layout) == T(1 // 16)
        @test D.physical_min_spacing(T, forest, nothing) ==
              minimum_spacing(T, forest) != T(1 // 16)
        @test D.physical_leaf_spacing(T, forest, layout, (T(1 // 2), T(1 // 10), 0)) ==
              T(1 // 16)
        @test D.physical_leaf_spacing(T, forest, layout, (T(3), 0, 0)) === nothing
        tr = D.seed_track(case, zero(T))
        g = D.fitted_interior(spec, tr, forest, 3; t=zero(T), ball=layout)
        @test (g.h, g.offset, g.thickness) == (T(1 // 16), T(4 // 16), T(8 // 16))
        # A problem needs a built interior: the sphere's case, on the same ball.
        p = ball_problem(T, harmonic_kerr_case(T; halfwidth=6, r_0=T(1 // 4),
                                               r_1=T(3 // 4), margin=4,
                                               chunk=T(1 // 8)), layout; N=8, q=4)
        o, h = D.state_positions(p.U, layout, D.CPU())
        @test isequal(Array(o.corners), Array(p.origins.corners))
        @test isequal(Array(h), Array(p.spacings))
    end

    # Guards the outer sphere's reach (added 2026-12-08): the sphere's data are
    # not the solution, and what they get wrong travels in at the speed of light,
    # so a run whose sphere can reach a hole before it ends is refused before
    # anything is filled — a run that is not measuring the sphere and lets it in
    # measures it anyway. The harmonic hole of mass 1 at the centre of the ball
    # (2, 4, 6) has its horizon at 1 and its region out to 2, so the front from
    # R = 6 reaches it at t = 4; a hole moving outward reaches it sooner, and a
    # case without a hole has nothing to reach.
    @testset "a run whose outer sphere reaches a hole is refused" begin
        D = TreeGeneralizedHarmonic
        layout = TMP_B5.ThirteenPatchBall(2, 4, 6, (8, 1, 1))
        case = harmonic_kerr_case(T; halfwidth=6, r_0=T(1 // 4), r_1=T(3 // 4),
                                  margin=4, chunk=T(1 // 8))
        @test D.check_ball_reach(case, layout, 4) === nothing
        @test_throws ArgumentError D.check_ball_reach(case, layout, T(41 // 10))
        msg = try
            D.check_ball_reach(case, layout, 5)
        catch e
            sprint(showerror, e)
        end
        @test occursin("causal_boundary = false", msg) && occursin("R ≥ 7", msg)
        moving = harmonic_kerr_case(T; halfwidth=6, r_0=T(1 // 4), r_1=T(3 // 4),
                                    margin=4, chunk=T(1 // 8), v=T(1 // 5))
        @test_throws ArgumentError D.check_ball_reach(moving, layout, T(7 // 2))
        @test D.check_ball_reach(moving, layout, T(3)) === nothing
        wave = ball_case(T, TeukolskyWave(T; amplitude=1e-6, width=2); layout=layout,
                         ε_KO=T(1 // 2), γ0=one(T), γ2=zero(T))
        @test D.check_ball_reach(wave, layout, 100) === nothing
        ops = Operators(prolongation=6, restriction=6, glue=6)
        forest = TMP_B5.layout_forest(T, layout; N=8)
        @test_throws ArgumentError evolve!(T, case; forest=forest, layout=layout, q=4,
                                           ops=ops, t_end=5, chunk=T(1 // 8))
    end
    # Guards what evolve! on the ball still refuses (step B4's acceptance): the
    # common horizon and the handover, which are not built through the atlas. A
    # common find would read the shells as a brick's, so each is refused by name,
    # before anything is filled. Data solved elsewhere and a pair's data that take
    # `Π` from `C_a = 0` run there (added 2026-12-10).
    @testset "evolve! on the ball refuses what is not built there, by name" begin
        D = TreeGeneralizedHarmonic
        unit = TrackedSpec(T; r_0=T(3 // 5), r_1=T(7 // 5), margin=4)
        holes = head_on_holes(T; d=6, masses=(1, 1), interior=unit)
        hor = Horizon(T; every=1, N=12, spin=false)
        pair = binary_case(T; holes=holes, halfwidth=12, chunk=T(1 // 10), horizon=hor)
        @test D.check_ball_run(pair; initial_data=nothing) === nothing
        @test_throws "common_horizon" D.check_ball_run(
            pair; initial_data=nothing, common_horizon=CommonHorizon(T; d_c=10, N=12))
        @test_throws "handover = 1" D.check_ball_run(pair; initial_data=nothing, handover=1)
        @test D.check_ball_run(pair; initial_data=:xcts) === nothing
        gauged = binary_case(T; holes=holes, halfwidth=12, chunk=T(1 // 10), horizon=hor,
                             momentum=:gauge)
        @test D.check_ball_run(gauged; initial_data=nothing) === nothing
    end

    # Guards the sphere of a pair whose data take `Π` from `C_a = 0` (added
    # 2026-12-10, for the solved harmonic pair on the ball): the hook writes the
    # data's own rule at `t = 0` at the ghost's physical position, the brick's
    # faces' (`dirichlet`), whatever the time. The superposition's own `Π` there
    # would hold data that violate the gauge the interior keeps.
    @testset "a pair's sphere holds the gauge-consistent data the brick's faces do" begin
        D = TreeGeneralizedHarmonic
        unit = TrackedSpec(T; r_0=T(3 // 5), r_1=T(7 // 5), margin=4)
        holes = head_on_holes(T; d=6, masses=(1, 1), interior=unit)
        hor = Horizon(T; every=1, N=12, spin=false)
        gauged = binary_case(T; holes=holes, halfwidth=12, chunk=T(1 // 10), horizon=hor,
                             momentum=:gauge)
        layout = TMP_B5.ThirteenPatchBall(5, 9, 12, (2, 1, 1))
        hook = D.ball_dirichlet(layout, gauged, T(1 // 3)).g.f.f
        src = D.holes_data_source(T, gauged)
        for (ξ, q) in (((0.5, 0.3, 1.7), 9), ((1.0, 1.2, 0.4), 13), ((0.0, 2.0, 2.0), 10))
            x = TreeAMR.chart_map(layout, ξ, q)
            v = hook(ξ, q, (0, 0, 0))
            @test isequal(v, D.gauge_state_tuple(gauged.background, src, nothing, zero(T), x))
            @test !isequal(v, D.state_tuple(gauged.background, zero(T), x))
        end
    end

    # Guards a run on the ball started from data solved elsewhere (added
    # 2026-12-10, the solved pair on the ball): the data metric must reach the
    # fill through the atlas, the find and the fit at `t = 0` — a hole 2 %
    # heavier is another start — and the start written by `t_end = 0` must be
    # continued, on a host without the data, as the run that never stopped. A
    # restart that differed would start another run from the same data.
    # The full tier's: 240 s at one thread here (three runs of a fitted hole on
    # 1280 blocks), over the gate's ten minutes for its file bounds-checked
    # (`CODE.md`, "The suite's tiers").
    @tier :full @testset "a run on the ball from other data continues from its t = 0 checkpoint" begin
        D = TreeGeneralizedHarmonic
        layout = TMP_B5.ThirteenPatchBall(2, 4, 6, (8, 1, 1))
        forest = TMP_B5.layout_forest(T, layout; N=8)
        chunk = T(1 // 20)
        case = harmonic_kerr_case(T; halfwidth=6, chunk=chunk,
                                  interior=FittedSpec(T; variant=:fitted, margin=4,
                                                      n_L=6),
                                  horizon=Horizon(T; every=1, N=12, spin=false))
        ops = Operators(prolongation=4, restriction=4, glue=4)
        heavy = SM_B5.Harmonic(T(51 // 50), zero(T))
        common = (layout=layout, q=2, ops=ops, chunk=chunk)
        ref = evolve!(T, case; forest=deepcopy(forest), common..., t_end=chunk,
                      initial_data=heavy)
        pre = joinpath(mktempdir(), "run")
        ckw = (checkpoint_path_prefix=pre, checkpoint_every_chunks=1,
               checkpoint_sync_to_disk=false)
        start = evolve!(T, case; forest=deepcopy(forest), common..., t_end=zero(T),
                        initial_data=heavy, ckw...)
        @test start.nsteps == 0 && length(start.checkpoints_written) == 1
        # The heavier hole's horizon, not the case's: the data reached the fill
        # through the atlas and the find (the case's own is `M_irr = 1`).
        @test start.records[1].horizon_success === true
        @test isapprox(start.records[1].M_irr, 51 // 50; atol=1 // 500)
        out = evolve!(T, case; common..., t_end=chunk, ckw...,
                      restart_file=only(start.checkpoints_written))
        @test isequal(out.u, ref.u)
        @test isequal(out.records, ref.records)
    end

    # Guards the tracked hole in the cube end to end (added 2026-12-02): the finds
    # interpolate through the atlas, the track follows them, the fit samples the
    # state through the atlas at the cube's physical spacing, and the `:fitted`
    # initial data are placed at the physical positions — a logical position or
    # spacing anywhere on that path loses the track or refuses the layer. And the
    # track, the fits and the finder's seed cross a restart: a chain of one-chunk
    # jobs is the run bit for bit. Harmonic Kerr at rest at `h = 1/24` in the
    # cube (margin 6, the smallest the finder's footprint allows there), two
    # chunks of three steps; `jobs/ball-tracked.toml` runs it to `M/2`.
    @tier :full @testset "a tracked hole in the cube is found and fitted through the atlas" begin
        D = TreeGeneralizedHarmonic
        layout = TMP_B5.ThirteenPatchBall(2, 4, 6, (8, 1, 1))
        forest = TMP_B5.layout_forest(T, layout; N=12)
        chunk = T(1 // 96)
        case = harmonic_kerr_case(T; halfwidth=6, chunk=chunk,
                                  interior=FittedSpec(T; variant=:fitted, margin=6,
                                                      n_L=8),
                                  horizon=Horizon(T; every=1, N=12, spin=false))
        ops = Operators(prolongation=6, restriction=6, glue=6)
        common = (layout=layout, q=4, ops=ops, chunk=chunk, t_end=2chunk,
                  fit_initial_depth=T(8 // 24))
        ref = evolve!(T, case; forest=deepcopy(forest), common...)
        @test length(ref.records) == 3
        for r in ref.records
            @test r.horizon_success === true
            @test r.fit_valid === true
            @test abs(r.r_mean - 1) < 1e-4
            @test abs(r.M_irr - 1) < 1e-4
            @test r.track_offset < 1e-3
            @test r.layer_h == T(1 // 24)
            @test r.err_linf < 1e-2
        end
        pre = joinpath(mktempdir(), "run")
        ck = (checkpoint_path_prefix=pre, max_walltime_seconds=1e-9,
              checkpoint_sync_to_disk=false)
        out = evolve!(T, case; forest=deepcopy(forest), common..., ck...)
        jobs = 1
        while !out.finished
            out = evolve!(T, case; common..., restart_file=latest_checkpoint(pre), ck...)
            jobs += 1
        end
        @test jobs == 2
        @test isequal(out.u, ref.u)
        @test isequal(out.records, ref.records)
    end

    # Guards the indicator on the ball: on the cube's blocks it is the brick's
    # kernel at the cube's physical positions, bit for bit, and on the shells'
    # it is zero, so that `τ_max`, the marks and the centroid are the cube's. And
    # the marks are TreeAMR's own: a mark never asks to move a block `regrid!`
    # keeps (whose flag it would drop silently, as it did when the marks kept a
    # fixed ring of blocks and the glue stencils read one more), and `regrid!`
    # refines exactly what they ask for.
    @tier :gate @testset "the indicator on a ball is the brick's in the cube, and regrid! takes its marks" begin
        D = TreeGeneralizedHarmonic
        # The cube `[−1, 1]³` of eight roots a side: at `N = 8` its two outer
        # rings of blocks are on a glued face or read by the glue's stencils, and
        # the middle `4³` may refine. With the middle sphere at `3` rather than
        # `2` the inner shells' radial spacing is twice as wide, their stencils
        # reach twice as deep into the cube, and no block of it may refine.
        layout = TMP_B5.ThirteenPatchBall{T}(1, 2, 4, (8, 1, 1))
        bg = TeukolskyWave(T; amplitude=T(1 // 100), width=T(1 // 4))
        case = with_refinement(ball_case(T, bg; layout=layout, ε_KO=T(1 // 2),
                                         γ0=one(T), γ2=zero(T)),
                               Refinement(T; refine_tol=T(2 // 5),
                                          coarsen_tol=T(1 // 10), maxlevel_cap=1,
                                          floor_margin=zero(T), ceiling_cells=1))
        p = ball_problem(T, case, layout; N=8, q=4)
        u = statevector(p.U)
        fill_exact!(p.U, case, zero(T); layout=layout)
        gather!(u, p.U)
        ind = D.gh_indicator!(p, u, zero(T); buffer=1)
        τ = Array(p.diag.work)[:, :, :, D.DIAG_TAU, :]
        pats = block_patches(p.U.forest)
        @test all(iszero, τ[:, :, :, pats .!= 1])
        @test ind.τ_max == maximum(τ) > case.refinement.refine_tol
        τfs = FieldSet{T}(p.U.forest, D.NDIAG; G=0, centering=p.U.centering,
                          parity=D.even_parity(p.U.forest, D.NDIAG),
                          rotation=D.identity_rotation(p.U.forest, D.NDIAG),
                          halfturn=D.identity_halfturn(p.U.forest, D.NDIAG))
        D.gh_tau!(τfs, p.U, p.ball.corigins, p.ball.cspacings, AllPoints();
                  scale=ind.scale, ε=case.refinement.ε)
        τb = Array(τfs.work)[:, :, :, D.DIAG_TAU, :]
        @test isequal(τ[:, :, :, pats .== 1], τb[:, :, :, pats .== 1])
        # The reference amplitude is the cube's alone, every point of its closed
        # boxes (no mask without an interior).
        a = statearray(u, p.U)
        @test ind.scale == maximum(abs, a[:, :, :, 1:10, pats .== 1])
        # The centroid is physical: the wave is centred on the cube's middle.
        @test ind.centroid !== nothing && maximum(abs, ind.centroid) < T(1 // 8)
        forest = p.U.forest
        kept = D.glue_kept(p.U, p.schedule)
        # TreeAMR's answer, which GH-7's `flags` keeps (2026-12-18).
        @test kept == kept_blocks(forest, (p.U => p.schedule,))
        @test D.flags(p, u, zero(T); buffer=1) == ind.flags
        read = Set(TreeAMR.glue_read_leaves(forest, (p.U => p.schedule,)))
        @test all(kept[collect(read)])
        @test count(.!kept) == 64
        @test all(==(Keep), ind.flags[kept])
        asked = findall(==(Refine), ind.flags)
        @test !isempty(asked)
        old = copy(forest.leaves)
        U2 = FieldSet{T}(forest, 1; G=3, centering=vertexcentered(3), glue=:interpolate)
        sch = GhostSchedule(U2, Operators(prolongation=6, restriction=6, glue=6);
                            atlas=layout)
        @test regrid!(forest, U2 => sch; flags=ind.flags, buffer=0)
        refined = Set(parentkey(k) for k in forest.leaves if level(k) == 1)
        @test refined == Set(old[asked])
    end

    # Guards GH-7's verbs on the ball (GH-11, added 2026-12-18): one `regrid!` over
    # this package's pairs and another set's, on the indicator's flags, moves both,
    # and this package's state after `rebuild` and `settle!` is its set regridded
    # alone with the sphere's hook as `boundary` and a problem built by hand, bit
    # for bit — the hook the sphere's, the schedule the atlas's, the glue's order
    # carried. And `constraint_norms` of the state is the two monitors and the
    # norms in sequence. A rebuild that dropped the atlas or the sphere's hook
    # changes the state next to the sphere or across a glue.
    @tier :gate @testset "GH-7's verbs regrid the ball beside another set, as evolve! does" begin
        D = TreeGeneralizedHarmonic
        layout = TMP_B5.ThirteenPatchBall{T}(1, 2, 4, (8, 1, 1))
        bg = TeukolskyWave(T; amplitude=T(1 // 100), width=T(1 // 4))
        case = with_refinement(ball_case(T, bg; layout=layout, ε_KO=T(1 // 2),
                                         γ0=one(T), γ2=zero(T)),
                               Refinement(T; refine_tol=T(2 // 5),
                                          coarsen_tol=T(1 // 10), maxlevel_cap=1,
                                          floor_margin=zero(T), ceiling_cells=1))
        t = T(1 // 20)
        forest = TMP_B5.layout_forest(T, layout; N=8)
        forest_ref = deepcopy(forest)
        p = GHProblem(forest, case; q=4, layout=layout)
        other = FieldSet{T}(forest, 3; G=3, centering=cellcentered(3), glue=:interpolate)
        sets = (other, p.U)
        u = statevector(sets)
        view(u, staterange(sets, 1)) .= range(-1, 1; length=length(staterange(sets, 1)))
        useg = view(u, staterange(sets, 2))
        D.initial_state!(useg, p, t)
        u1 = copy(useg)
        c = constraint_norms(p, useg, t)
        gh_constraint!(p, u1, t)
        adm_constraint!(p, u1, t)
        @test isequal(c, constraint_norms(p))
        fl = D.flags(p, useg, t; buffer=1)
        @test count(==(Refine), fl) > 0
        scatter!(other, view(u, staterange(sets, 1)))
        ops_other = Operators(prolongation=6, restriction=6, glue=6)
        @test regrid!(forest, (D.regrid_pairs(p, t)...,
                               other => GhostSchedule(other, ops_other; atlas=layout));
                      flags=fl, buffer=0)
        p2 = D.rebuild(p, t)
        u2 = statevector((other, p.U))
        ug = view(u2, staterange((other, p.U), 2))
        gather!(ug, p.U)
        D.settle!(p2, ug, t)
        @test nblocks(other) == nblocks(p.U) && nleaves(forest) > nleaves(forest_ref)
        @test p2.ball.layout === layout && typeof(p2) === typeof(p)

        # The state's set alone, as `evolve!` regridded it before GH-7.
        pr = GHProblem(forest_ref, case; q=4, layout=layout)
        scatter!(pr.U, u1)
        @test regrid!(forest_ref, pr.U => pr.schedule; flags=fl, buffer=0,
                      boundary=D.ball_dirichlet(layout, case, t))
        @test forest_ref.leaves == forest.leaves
        pr2 = GHProblem(pr.U, GhostSchedule(pr.U, D.gh_operators(4; layout=layout);
                                            atlas=layout), case; q=4, t=t,
                        layout=layout)
        ur = statevector(pr.U)
        gather!(ur, pr.U)
        D.settle!(pr2, ur, t)
        @test isequal(ug, ur)
    end

    # The Teukolsky wave on the ball at `t = 3/10`, amplitude `10⁻⁶` (so that its
    # `O(a²)` violation of the equations is far below the truncation error) and
    # width `2`, sixteen of the cube's spacings at `N = 8`, and the problem of it
    # at `N` and SIMD width `W`. At width `1` the cube's glued faces are
    # pre-asymptotic at `N = 8 … 20`: their ghosts, interpolated in the inner
    # shells, converge at 4.1–5.8 there on their way to 6 (`CODE.md`, "The cube
    # and the shells").
    teukolsky_b5(N, W; layout=ball_layout_b5(T), t=T(3 // 10)) = begin
        bg = TeukolskyWave(T; amplitude=1e-6, width=2)
        case = ball_case(T, bg; layout=layout, ε_KO=T(1 // 2), γ0=one(T), γ2=zero(T))
        p = ball_problem(T, case, layout; N=N, q=4, simd_width=W)
        u = statevector(p.U)
        fill_exact!(p.U, case, t; layout=layout)
        gather!(u, p.U)
        (; p, u, bg, layout)
    end

    # Guards the per-block branch of the ball's kernel: the cube's blocks must be
    # the brick kernel's bits — `gh_rhs_kernel!` launched on the same working
    # array with the cube's physical corners and spacings — on one point at a
    # time and on the CPU's lanes. A second call site that the compiler
    # contracted differently would show here, in the last bit.
    @tier_each (W == 1 ? :quick : :gate) @testset "the cube's blocks are the brick kernel's bits (W = $W)" for W in
        (1, 4)
        (; p, u) = teukolsky_b5(8, W)
        t = T(3 // 10)
        du = similar(u)
        TreeGeneralizedHarmonic.prepare!(p, u, t)
        # The ball's launch alone: `rhs!` then unifies `du`, which gives a point
        # on the cube's face shared with a shell the copies' mean.
        TreeGeneralizedHarmonic.ball_rhs!(du, p, t, nothing)
        dk = similar(u)
        dk .= NaN
        args = gh_rhs_kernel_args(p, dk, t)
        map_blocks!(gh_rhs_kernel!, p.U, args[1:3]..., p.ball.corigins,
                    p.ball.cspacings, args[6:end]...)
        cube = findall(==(1), block_patches(p.U.forest))
        @test isequal(statearray(du, p.U)[:, :, :, :, cube],
                      statearray(dk, p.U)[:, :, :, :, cube])
    end

    # Guards the shells' kernel on the CPU's lanes: the map is evaluated per
    # lane and packed, and the chain rule runs on `Vec`s, which must be the
    # scalar kernel's numbers to roundoff (`CODE.md`, "The right-hand side on a
    # CPU").
    @tier :gate @testset "the shells' lanes are the scalar kernel" begin
        a = teukolsky_b5(8, 1)
        b = teukolsky_b5(8, 4)
        t = T(3 // 10)
        da, db = similar(a.u), similar(b.u)
        gh_rhs!(da, a.u, a.p, t)
        gh_rhs!(db, b.u, b.p, t)
        @test maximum(abs, da .- db) ≤ 1e-13 * maximum(abs, da)
    end

    # The right-hand side's error on each patch against the wave's own rate at
    # `t`, relative to the largest rate, at `N = 8` and `16`.
    # The run's layout gets a name of its own: assigned to the argument's name, it
    # was a `Core.Box` in the closure below, which a kernel refuses (TreeAMR 0.4,
    # whose CPU is a device too).
    teukolsky_rhs_errors(t, layout) = map((8, 16)) do N
            res = teukolsky_b5(N, nothing; layout=layout, t=t)
            (; p, u, bg) = res
            lay = res.layout
            du = similar(u)
            gh_rhs!(du, u, p, t)
            rate(ξ, q) = begin
                x = TreeAMR.chart_map(lay, ξ, q)
                _, _, _, ∂ₜh = _background_state(bg, t, x)
                ∂ₜΠ = ForwardDiff.derivative(t) do τ
                    SVector(background_state(bg, τ, (x[1] + 0τ, x[2] + 0τ,
                                                     x[3] + 0τ))[2])
                end
                (Tuple(∂ₜh)..., Tuple(∂ₜΠ)...)
            end
            fill_by_coordinates!(WithPatch(AllVariables(rate)), p.U)
            ex = statevector(p.U)
            gather!(ex, p.U)
            worst = zeros(T, 13)
            foreach_point((q, v) -> (worst[q] = max(worst[q], abs(v))), p, du .- ex)
            worst ./ maximum(abs, ex)
        end

    # Guards the shells' chain rule, their dissipation along the logical axes,
    # the interpolated ghosts at every kind of glue and the hook: on every patch
    # the right-hand side of the Teukolsky wave is its time derivative, `∂_t g`
    # from `dmetric` and `∂_t Π` by a dual in `t`, to a truncation error that
    # falls at order four — every copy of the points on a glue and beside a
    # patch corner included. A wrong term of the chain rule leaves an error
    # that does not converge; a ghost interpolated at too low an order, one
    # that converges at order two.
    @tier :gate @testset "the right-hand side of the Teukolsky wave converges at order 4" begin
        errs = teukolsky_rhs_errors(T(3 // 10), ball_layout_b5(T))
        order = log2.(errs[1] ./ errs[2])
        @info "Teukolsky right-hand side on the ball: error by patch at N = 8, 16, " *
              "relative to the largest ∂ₜu, and the order" errs order
        @test all(>(3.7), order)
        @test all(<(1e-4), errs[2])
    end

    # Guards the outer shells' graded radius (TreeMultiPatch 0.1.4, added
    # 2026-12-13): the map's Hessian enters every point of a second-order system,
    # so a profile whose second derivative jumped at the knee would leave an
    # error there that does not shrink with the spacing. The wave sits on the
    # knee at `t = 6`, and the outer shells, which hold it, must converge at
    # order four.
    @tier :gate @testset "the Teukolsky wave's right-hand side converges across a graded radius" begin
        graded = TMP_B5.ThirteenPatchBall{T}(1, 5 // 2, 12, (2, 1, 4); grading=(6, 1))
        errs = teukolsky_rhs_errors(T(6), graded)
        order = log2.(errs[1][8:13] ./ errs[2][8:13])
        @info "Teukolsky right-hand side on a graded ball at the knee: error by " *
              "outer shell at N = 8, 16, relative to the largest ∂ₜu, and the order" errs order
        @test all(>(3.7), order)
        # The wave is where the radial spacing is twice the uniform one: its
        # error is larger than at `t = 3/10` on the small ball (`1.6·10⁻⁴` at
        # `N = 16`), and falls `14×` with the spacing.
        @test all(<(2.5e-4), errs[2])
    end

    # Guards the gauge source on the ball (added 2026-12-02): a sampled source
    # must be sampled where the state's data are, at every copy's physical
    # position through the atlas, and an algebraic one evaluated from the shells'
    # physical derivatives. On every patch the right-hand side of a Kerr-Schild
    # hole outside the ball is then its time derivative to a truncation error of
    # order four — zero for the hole at rest with the sampled source, the motion
    # of the hole moving at `c/5` with the algebraic one. A source sampled at the
    # logical positions is a wrong `H_a` on every patch, cube included, and does
    # not converge.
    @tier :gate @testset "a gauge source on the ball holds a Kerr-Schild hole on every patch" begin
        D = TreeGeneralizedHarmonic
        t = T(1 // 3)
        layout = ball_layout_b5(T)
        for (v, src) in ((0, nothing),
                         (1 // 5, KerrSchildSource(T; M=1, spin=(0, 0, 1 // 2),
                                                   velocity=(0, 0, 1 // 5))))
            line = D.HoleCenter(T, (9, 4, -3), (0, 0, v))
            bg = D.hole_on_line(T, 1, 1 // 2, line)
            case = ball_case(T, bg; layout=layout, ε_KO=T(1 // 2), γ0=one(T),
                             γ2=zero(T), gauge_source=src)
            errs = map((8, 16)) do N
                p = ball_problem(T, case, layout; N=N, q=4)
                @test (p.valH === Val(true)) == (src === nothing)
                u = statevector(p.U)
                fill_exact!(p.U, case, t; layout=layout)
                gather!(u, p.U)
                du = similar(u)
                gh_rhs!(du, u, p, t)
                rate(ξ, q) = begin
                    x = TreeAMR.chart_map(layout, ξ, q)
                    _, _, _, ∂ₜh = _background_state(bg, t, x)
                    ∂ₜΠ = ForwardDiff.derivative(t) do τ
                        SVector(background_state(bg, τ, (x[1] + 0τ, x[2] + 0τ,
                                                         x[3] + 0τ))[2])
                    end
                    (Tuple(∂ₜh)..., Tuple(∂ₜΠ)...)
                end
                fill_by_coordinates!(WithPatch(AllVariables(rate)), p.U)
                ex = statevector(p.U)
                gather!(ex, p.U)
                worst = zeros(T, 13)
                foreach_point((q, e) -> (worst[q] = max(worst[q], abs(e))), p, du .- ex)
                worst
            end
            order = log2.(errs[1] ./ errs[2])
            @info "a Kerr-Schild hole outside the ball, v = $v, " *
                  "$(src === nothing ? "sampled" : "algebraic") source: ∂ₜu's error " *
                  "by patch at N = 8, 16, and the order" errs order
            @test all(>(3.5), order)
            @test all(<(2e-5), errs[2])
        end
    end

    # Guards the outer sphere's frozen hook (`CODE.md`, "The outer boundary and
    # the wave zone", option 1): its plane and the ghosts beyond hold the data
    # at `t = 0` whatever the time of the fill, through the atlas, while the
    # live hook holds the wave at that time.
    @tier :gate @testset "the frozen sphere holds the data at t = 0" begin
        layout = ball_layout_b5(T)
        bg = TeukolskyWave(T; amplitude=1e-3, width=2)
        case = ball_case(T, bg; layout=layout, ε_KO=T(1 // 2), γ0=one(T), γ2=zero(T))
        G = 3
        N = 8
        t = T(3)
        for frozen in (true, false)
            p = ball_problem(T, case, layout; N=N, q=4, frozen=frozen)
            u = statevector(p.U)
            TreeGeneralizedHarmonic.initial_state!(u, p, zero(T))
            TreeGeneralizedHarmonic.prepare!(p, u, t)
            forest = p.U.forest
            og, sp = block_origins(forest, T), block_spacings(forest, T)
            worst0, worstt = zero(T), zero(T)
            for b in 1:nblocks(p.U)
                q = patch(forest, blockkey(p.U, b))
                q ≥ 8 || continue
                k = TMP_B5.radial_dimension(layout, q)
                ext = block_extent(T, forest, blockkey(p.U, b))
                ext[k][2] == layout.roots[3] || continue
                # The sphere's plane and the ghosts beyond it, along the radius.
                for j in (G + N + 1):(G + N + 1 + G), i2 in (G + 1):(G + N),
                    i3 in (G + 1):(G + N)
                    I = k == 1 ? (j, i2, i3) : k == 2 ? (i2, j, i3) : (i2, i3, j)
                    ξ = ntuple(d -> og[b][d] + (I[d] - G - 1) * sp[b], Val(3))
                    x = TreeAMR.chart_map(layout, ξ, q)
                    e0 = state_tuple(bg, zero(T), x)
                    et = state_tuple(bg, t, x)
                    for v in 1:20
                        worst0 = max(worst0, abs(p.U.work[I..., v, b] - e0[v]))
                        worstt = max(worstt, abs(p.U.work[I..., v, b] - et[v]))
                    end
                end
            end
            if frozen
                @test worst0 ≤ 1e-16
                @test worstt > 1e-6
            else
                @test worstt ≤ 1e-16
                @test worst0 > 1e-6
            end
        end
    end
end
