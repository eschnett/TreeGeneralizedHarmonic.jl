# The ball reduced by a symmetry (step B4 on the ball): TreeMultiPatch's
# `SymmetricBall` under TreeAMR's M21, the patches' own mirror faces and the
# turns about `z` as glue entries. `CODE.md`, "The ball reduced by a symmetry".

using SpacetimeMetrics: Minkowski
const TMP_B4 = TreeGeneralizedHarmonic.TreeMultiPatch

# The seven reductions, and the rule for ties between shells their full ball
# needs: a quarter turn keeps only `:turn`, every other symmetry `:mirror`
# (TreeMultiPatch's `CODE.md`, "Ties between shells").
const B4_SYMMETRIES = (:bitant, :quadrant, :octant, :quarter, :half, :quarter_bitant,
                       :half_bitant)
b4_ties(s) = s in (:quarter, :quarter_bitant) ? :turn : :mirror

# Step B5's small ball, `[−1, 1]³` of two roots a side, the middle sphere at `5/2`
# and the outer one at `4`, whole or reduced.
b4_layout(s) = s === nothing ?
    TMP_B4.ThirteenPatchBall(1, 5 // 2, 4, (2, 1, 1)) :
    TMP_B4.ThirteenPatchBall(1, 5 // 2, 4, (2, 1, 1); symmetry=s)
b4_full(ties) = TMP_B4.ThirteenPatchBall(1, 5 // 2, 4, (2, 1, 1); ties=ties)

# For every block of the reduced problem `pr`, the block of the full problem `pf`
# that holds the same points: the full patch it is cut from, at its logical
# origin shifted by the cut's offset. Uniform meshes, so the levels agree.
function b4_matching_blocks(pr, pf)
    T = Float64
    lr, lf = pr.ball.layout, pf.ball.layout
    or, of = block_origins(pr.U.forest, T), block_origins(pf.U.forest, T)
    pr_, pf_ = block_patches(pr.U.forest), block_patches(pf.U.forest)
    return map(1:nblocks(pr.U)) do b
        p = Int(pr_[b])
        P = TMP_B4.full_patch(lr, p)
        ξ = TMP_B4.full_point(lr, or[b], p)
        hits = findall(c -> pf_[c] == P && all(d -> abs(of[c][d] - ξ[d]) < 1e-12, 1:3),
                       1:nblocks(pf.U))
        length(hits) == 1 || error("block $b of patch $p has $(length(hits)) matches")
        only(hits)
    end
end

# The largest difference between the reduced state and the full one's
# restriction, over every point of every block's closed box, every copy of a
# shared point included.
function b4_difference(pr, ur, pf, uf, match)
    ar, af = statearray(ur, pr.U), statearray(uf, pf.U)
    return maximum(b -> maximum(abs, ar[:, :, :, :, b] .- af[:, :, :, :, match[b]]),
                   1:nblocks(pr.U))
end

@testset verbose = true "The ball reduced by a symmetry" begin
    T = Float64
    B = TreeGeneralizedHarmonic

    # Guards the half turn's map: the state's components under the half turn
    # about `z` are the quarter turn's map applied twice — `h_tx`, `h_ty`,
    # `h_xz`, `h_yz` negated, every component its own image — and the map is
    # its own inverse.
    @testset "the half turn is the quarter turn twice" begin
        q = [B._component_rotation(c, 1, 2) for c in 1:10]
        h = [B._component_halfturn(c, 1, 2) for c in 1:10]
        @test h == [sign(q[c]) * q[abs(q[c])] for c in 1:10]
        @test abs.(h) == 1:10
        @test findall(<(0), h) == [2, 3, 7, 9]   # tx, ty, xz, yz
    end

    # Guards the declarations on a reduced forest: its mirrors are the patches'
    # own faces, which `forest.reflecting` does not show, and its turn is a glue
    # entry, which `forest.rotating` does not; TreeAMR refuses a state without
    # the maps, so each reduction must find its own and no other.
    @testset "each reduction declares its own maps: $s" for s in B4_SYMMETRIES
        forest = TMP_B4.layout_forest(T, b4_layout(s); N=8)
        mirrors = s in (:bitant, :quadrant, :octant, :quarter_bitant, :half_bitant)
        @test (state_parity(forest) !== nothing) == mirrors
        @test (state_rotation(forest) !== nothing) == (s in (:quarter, :quarter_bitant))
        @test (state_halfturn(forest) !== nothing) == (s in (:half, :half_bitant))
        @test (identity_halfturn(forest, 3) !== nothing) == (s in (:half, :half_bitant))
        full = TMP_B4.layout_forest(T, b4_layout(nothing); N=8)
        @test state_parity(full) === state_rotation(full) === state_halfturn(full) ===
              nothing
    end

    # Guards the plumbing of a run on a reduced ball — the mirrored and turned
    # ghosts, the axis's projection, every field set's declarations — as step
    # B5's flat-space test does on the full ball: anything but exact zeros is a
    # term that does not vanish. The gate tier's (2026-12-06): the quick tier
    # keeps the claim on the full ball (`ball_tests.jl`) and the mirrors on the
    # brick's octant (`reflection_tests.jl`, `unified_tests.jl`).
    @tier :gate @testset "Minkowski stays Minkowski on the reduced ball: $s" for s in
        B4_SYMMETRIES
        layout = b4_layout(s)
        case = ball_case(T, Minkowski(); layout=layout, ε_KO=T(1 // 2), γ0=one(T),
                         γ2=zero(T))
        p = ball_problem(T, case, layout; N=8, q=4)
        u = statevector(p.U)
        B.initial_state!(u, p, zero(T))
        @test all(iszero, u)
        u1 = gh_solve(p, u, (zero(T), T(1 // 16)); dt=T(1 // 64))
        @test all(iszero, u1)
    end

    # Guards the reduction itself: the Teukolsky wave (`l = 2`, `m = 0`, even)
    # has every symmetry of the ball, so a run of the reduced ball must be the
    # full ball's run restricted, point for point and copy for copy, to rounding
    # — the mirrors' parities, the turns' component maps, the cut faces' ghosts,
    # the axis's projection and the shells' ties all enter. The full ball takes
    # the tie rule its reduction keeps. Sixteen steps at `N = 8`, the amplitude
    # `10⁻³` so that a wrong sign is far above rounding.
    @tier :gate @testset "the reduced ball is the full ball restricted" begin
        bg = TeukolskyWave(T; amplitude=1e-3, width=2)
        t0 = T(3 // 10)
        fulls = Dict(map((:mirror, :turn)) do ties
            layout = b4_full(ties)
            case = ball_case(T, bg; layout=layout, ε_KO=T(1 // 2), γ0=one(T),
                             γ2=zero(T))
            p = ball_problem(T, case, layout; N=8, q=4)
            u = statevector(p.U)
            fill_exact!(p.U, case, t0; layout=layout)
            gather!(u, p.U)
            dt = gh_dt(p, u; cfl=T(1 // 4))
            u1 = gh_solve(p, u, (t0, t0 + 16dt); dt=dt)
            B.settle!(p, u1, t0 + 16dt)
            ties => (; p, u, u1, dt)
        end)
        diffs = Dict{Symbol,NTuple{2,T}}()
        for s in B4_SYMMETRIES
            f = fulls[b4_ties(s)]
            layout = b4_layout(s)
            case = ball_case(T, bg; layout=layout, ε_KO=T(1 // 2), γ0=one(T),
                             γ2=zero(T))
            p = ball_problem(T, case, layout; N=8, q=4)
            u = statevector(p.U)
            fill_exact!(p.U, case, t0; layout=layout)
            gather!(u, p.U)
            match = b4_matching_blocks(p, f.p)
            d0 = b4_difference(p, u, f.p, f.u, match)
            u1 = gh_solve(p, u, (t0, t0 + 16f.dt); dt=f.dt)
            B.settle!(p, u1, t0 + 16f.dt)
            d1 = b4_difference(p, u1, f.p, f.u1, match)
            diffs[s] = (d0, d1)
            @test d0 ≤ 1e-14
            @test d1 ≤ 1e-12
        end
        @info "The reduced balls against the full ball's restriction: the largest " *
              "difference at t = 3/10 and sixteen steps later" diffs
    end
end
