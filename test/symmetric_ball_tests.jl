# The ball reduced by a symmetry (step B4 on the ball): TreeMultiPatch's
# `SymmetricBall` under TreeAMR's M21, the patches' own mirror faces and the
# turns about `z` as glue entries. `CODE.md`, "The ball reduced by a symmetry".

using SpacetimeMetrics: Minkowski
using StaticArrays: SVector
using Random: Xoshiro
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

# A pair on a reduced ball against the same pair on the full ball (step B4's
# part 2): the ball `(5, 10, 12)` of roots `(10, 1, 1)` at `N = 8`, uniform, the
# cube at `h = 1/8` — the brick suite's pair resolution at `q = 2` — two unit
# Kerr-Schild holes with that suite's tracked layer, one chunk of `2M/15`, which is
# sixteen steps at the ball's `dt = M/120` (`PLAN.md`, step B4). One chunk, because
# a find between chunks would feed the full ball's own asymmetry into its tracks:
# its interpolation stencils are not mirror-symmetric on the grid, so it finds its
# second hole `8·10⁻⁵` off the first one's image in `M_irr` at `t = 0` already, and
# the next chunk's layers sit that far off, where the reduced ball's are exact
# images (measured 2026-12-09). Returns
# both runs, the largest difference of the reduced state from the full ball's
# restriction at every point of the reduced ball outside `r_1` of both holes and
# inside it, and the image map.
function b4_pair_against_full(symmetry, holes)
    T = Float64
    q = 2
    pair = binary_case(T; holes=holes, halfwidth=12, chunk=T(2 // 15),
                       horizon=Horizon(T; every=1, N=12, spin=false), symmetry=symmetry)
    ops = Operators(prolongation=q + 2, restriction=q + 2, glue=q + 2)
    full = TMP_B4.ThirteenPatchBall(5, 10, 12, (10, 1, 1))
    red = TMP_B4.ThirteenPatchBall(5, 10, 12, (10, 1, 1); symmetry=symmetry)
    run(lay) = evolve!(T, pair; forest=TMP_B4.layout_forest(T, lay; N=8), layout=lay,
                       q=q, ops=ops, t_end=T(2 // 15))
    rr, rf = run(red), run(full)
    mk(l) = ball_problem(T, ball_case(T, Minkowski(); layout=l, ε_KO=T(1 // 2),
                                      γ0=one(T), γ2=zero(T)), l; N=8, q=q)
    pr, pf = mk(red), mk(full)
    match = b4_matching_blocks(pr, pf)
    ar, af = statearray(rr.u, pr.U), statearray(rf.u, pf.U)
    o = TreeGeneralizedHarmonic.state_positions(pr.U, red, TreeGeneralizedHarmonic.CPU())
    G = pr.U.G
    n = size(ar, 1) - 2G[1]
    out = inside = 0.0
    for b in 1:nblocks(pr.U), k in 1:n, j in 1:n, i in 1:n
        x = TreeGeneralizedHarmonic.point_position(o[1], o[2], b, (i - 1, j - 1, k - 1))
        r = minimum(h -> sqrt(sum(abs2, SVector{3}(x) - h.center)), holes)
        d = maximum(abs, view(ar, i + G[1], j + G[2], k + G[3], :, b) .-
                         view(af, i + G[1], j + G[2], k + G[3], :, match[b]))
        r > 7 // 5 ? (out = max(out, d)) : (inside = max(inside, d))
    end
    images = TreeGeneralizedHarmonic.hole_images(pair.holes, red)
    return (; rr, rf, out, inside, images)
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

    # Guards the holes on a reduced ball (step B4's part 2, added 2026-12-08): on
    # uniform meshes the reduced run is the full ball's restriction — the head-on
    # pair along `z` on the octant, whose mirror in `z` carries each hole onto the
    # other, and a pair in circular motion in `z = 0` on the half turn's bitant.
    # The image hole is never found: its track is its hole's image to the bit,
    # and both holes' finds are the full ball's. Outside the layers the state is
    # the full ball's to roundoff; inside them a moving target's rate is a
    # centred difference, whose roundoff it amplifies (`ε^{2/3}`, as the
    # quadrant's against the box in `boosted_tests.jl`). An image track built
    # from its own find, a shape imaged with the wrong signs, or a layer
    # measured at the wrong hole would each show here as a difference at the
    # truncation error's size. Measured 2026-12-09 over sixteen steps: the octant
    # `6.4·10⁻¹⁵` outside `r_1` and `2.8·10⁻¹⁰` inside; the half turn's orbiting
    # pair `1.3·10⁻¹²` and `9.3·10⁻¹⁰`, the layers' difference leaking out a
    # stencil a stage while both holes move.
    @tier :full @testset "holes on a reduced ball are the full ball's restriction" begin
        T = Float64
        unit = TrackedSpec(T; r_0=T(3 // 5), r_1=T(7 // 5), margin=4)
        v, r = T(1 // 5), T(3)
        hole(c, w, a) = HoleSpec(T; mass=1, center=c, velocity=w, acceleration=a,
                                 interior=unit)
        cases = (:octant => head_on_holes(T; d=6, masses=(1, 1), axis=3, interior=unit),
                 :half_bitant => (hole((-r, 0, 0), (0, -v, 0), (v^2 / r, 0, 0)),
                                  hole((r, 0, 0), (0, v, 0), (-v^2 / r, 0, 0))))
        diffs = Dict{Symbol,Any}()
        for (s, holes) in cases
            res = b4_pair_against_full(s, holes)
            diffs[s] = (out=res.out, inside=res.inside)
            @test res.images !== nothing && res.images[1] === nothing
            B, (A, R) = 2, res.images[2]
            @test A == 1
            @test res.rr.nsteps == res.rf.nsteps ≥ 16
            for (x, y) in zip(res.rr.records, res.rf.records)
                @test x.finite && all(h -> h.success === true, x.holes)
                # The image's track is the hole's carried by the group, bit for bit.
                @test SVector{3}(x.holes[B].track_center) ==
                      R * SVector{3}(x.holes[A].track_center)
                @test x.holes[B].M_irr == x.holes[A].M_irr
                # And the hole's find is the full ball's, to the finder's tolerance.
                @test x.holes[A].M_irr ≈ y.holes[A].M_irr rtol = 1e-10
                @test all(abs.(x.holes[A].track_center .- y.holes[A].track_center) .<
                          1e-12)
            end
            @test res.out < 1e-11
            @test res.inside < 1e-8
        end
        @info "Holes on a reduced ball against the full ball: the largest difference " *
              "outside r_1 and inside it" diffs
    end

    # Guards a pair's restart on a reduced ball (step B4's part 2, added
    # 2026-12-08): the image hole's track is rebuilt from the group on every
    # restart and its hole's track and offsets come from the checkpoint, so a
    # chain of one-chunk jobs is the run bit for bit — state, records and tracks
    # — and the recipe, which records the layout with its mirrors and turn,
    # refuses a restart on the full ball.
    @tier :full @testset "a pair on a reduced ball restarts bit for bit" begin
        T = Float64
        q = 2
        unit = TrackedSpec(T; r_0=T(3 // 5), r_1=T(7 // 5), margin=4)
        pair = binary_case(T; holes=head_on_holes(T; d=6, masses=(1, 1), axis=3,
                                                  interior=unit),
                           halfwidth=12, chunk=T(1 // 40),
                           horizon=Horizon(T; every=1, N=12, spin=false), symmetry=:octant)
        red = TMP_B4.ThirteenPatchBall(5, 10, 12, (10, 1, 1); symmetry=:octant)
        common = (layout=red, q=q, ops=Operators(prolongation=q + 2, restriction=q + 2,
                                                 glue=q + 2),
                  t_end=T(1 // 20), checkpoint_sync_to_disk=false)
        a = evolve!(T, pair; forest=TMP_B4.layout_forest(T, red; N=8), common...)
        pre = joinpath(mktempdir(), "pair")
        ck = (checkpoint_path_prefix=pre, max_walltime_seconds=1e-9)
        b = evolve!(T, pair; forest=TMP_B4.layout_forest(T, red; N=8), common..., ck...)
        jobs = 1
        while !b.finished
            b = evolve!(T, pair; common..., ck..., restart_file=latest_checkpoint(pre))
            jobs += 1
        end
        @test jobs == 2
        @test isequal(a.u, b.u) && isequal(a.records, b.records)
        # A track holds vectors, which `isequal` of the struct compares by identity.
        @test all(A -> all(f -> isequal(getfield(a.track[A], f), getfield(b.track[A], f)),
                           fieldnames(typeof(a.track[A]))), 1:2)
        full = TMP_B4.ThirteenPatchBall(5, 10, 12, (10, 1, 1))
        @test_throws ArgumentError evolve!(T, pair; common..., layout=full, ck...,
                                           restart_file=latest_checkpoint(pre))
    end

    # Guards the noise on a reduced ball (step B4's part 2, added 2026-12-08): a
    # point on a mirror plane or on the turn's cut holds itself and its image as
    # one number, so a draw there is a mode the symmetric problem does not have
    # — the noise leaves those planes alone, and everywhere else it is the full
    # ball's noise at the same physical position, a function of the seed and
    # the position alone.
    @testset "the noise leaves a reduced ball's mirror and seam planes alone" begin
        D = TreeGeneralizedHarmonic
        T = Float64
        red, full = b4_layout(:half_bitant), b4_full(:mirror)
        mk(l) = ball_problem(T, ball_case(T, Minkowski(); layout=l, ε_KO=T(1 // 2),
                                          γ0=one(T), γ2=zero(T)), l; N=8, q=4)
        pr, pf = mk(red), mk(full)
        add_noise!(pr.U, Xoshiro(3); amplitude=1e-6, layout=red)
        add_noise!(pf.U, Xoshiro(3); amplitude=1e-6, layout=full)
        match = b4_matching_blocks(pr, pf)
        on = off = same = 0
        for b in 1:nblocks(pr.U)
            P = Int(D.patch(pr.U.forest, blockkey(pr.U, b)))
            w, wf = interiorview(pr.U, b, 2), interiorview(pf.U, match[b], 2)
            for I in CartesianIndices(w)
                ξ = coordinates(pr.U, b, Tuple(I) .+ pr.U.G)
                x = TreeAMR.chart_map(red, ξ, P)
                if abs(x[1]) < 1e-12 || abs(x[3]) < 1e-12
                    on += w[I] == 0
                else
                    off += w[I] != 0
                    same += w[I] == wf[I]
                end
            end
        end
        nb = sum(b -> length(interiorview(pr.U, b, 2)), 1:nblocks(pr.U))
        @test on > 0 && off > 0 && on + off == nb
        @test same == off
    end

    # Guards which pairs a reduction may hold (step B4's part 2, added
    # 2026-12-08): a reduced run is the restriction of a full ball its group maps
    # onto itself, so every generator must carry each hole onto a hole of the
    # same mass, spin and interior, moving with it, the spin along `z` the axial
    # vector it is. A pair the group does not hold would run as another pair's
    # restriction, finite and wrong: refused by name, at `binary_case` and on the
    # reduced layout.
    @testset "a reduction holds only a pair its group maps onto itself" begin
        D = TreeGeneralizedHarmonic
        T = Float64
        unit = TrackedSpec(T; r_0=T(3 // 5), r_1=T(7 // 5), margin=4)
        hor = Horizon(T; every=1, N=12, spin=false)
        hole(c, v; mass=1, spin=0) = HoleSpec(T; mass=mass, spin=(0, 0, spin), center=c,
                                             velocity=v, interior=unit)
        # Head-on along z, equal masses: the octant's three mirrors hold it, the
        # mirror in z carrying each hole onto the other.
        zpair = (hole((0, 0, -3), (0, 0, 0)), hole((0, 0, 3), (0, 0, 0)))
        @test D.holes_symmetry(zpair, :octant) == [[1, 2], [1, 2], [2, 1]]
        @test binary_case(T; holes=zpair, halfwidth=12, chunk=T(1 // 10), horizon=hor,
                          symmetry=:octant) isa GHCase
        # Unequal masses: no mirror in z.
        heavy = (hole((0, 0, -3), (0, 0, 0); mass=2), hole((0, 0, 3), (0, 0, 0)))
        @test_throws "the mirror in z carries hole 1" D.holes_symmetry(heavy, :octant)
        @test D.holes_symmetry(heavy, :quadrant) == [[1, 2], [1, 2]]
        # A pair in circular motion in z = 0: the half turn carries each onto the
        # other, velocity with it; a mirror in x reverses one hole's motion.
        orbit = (hole((-3, 0, 0), (0, -1 // 5, 0)), hole((3, 0, 0), (0, 1 // 5, 0)))
        @test D.holes_symmetry(orbit, :half_bitant) == [[1, 2], [2, 1]]
        @test_throws "the mirror in x" D.holes_symmetry(orbit, :octant)
        @test_throws "the quarter turn" D.holes_symmetry(orbit, :quarter_bitant)
        # Equal spins along z: the half turn and the mirror in z keep them, a
        # mirror in x or y turns them over.
        spun = (hole((-3, 0, 0), (0, -1 // 5, 0); spin=1 // 2),
                hole((3, 0, 0), (0, 1 // 5, 0); spin=1 // 2))
        @test D.holes_symmetry(spun, :half_bitant) == [[1, 2], [2, 1]]
        @test_throws "spin" D.holes_symmetry(spun, :quadrant)
        @test_throws "symmetry = :octant does not hold" binary_case(
            T; holes=orbit, halfwidth=12, chunk=T(1 // 10), horizon=hor,
            symmetry=:octant)
        # The layout's group, as evolve! checks it before it fills anything
        # (`check_ball_symmetry`; an `evolve!` call here would compile the driver
        # for a refusal).
        layout = TMP_B4.ThirteenPatchBall(5, 10, 12, (10, 1, 1); symmetry=:octant)
        case = binary_case(T; holes=orbit, halfwidth=12, chunk=T(1 // 10), horizon=hor)
        @test_throws "does not hold this pair" D.check_ball_symmetry(case, layout)
        @test D.check_ball_symmetry(case, TMP_B4.ThirteenPatchBall(5, 10, 12, (10, 1, 1);
                                                                   symmetry=:half_bitant)) ===
              nothing
        # A single hole off the axes is moved by every mirror.
        one = kerr_schild_case(T; M=1, halfwidth=12, chunk=T(1 // 10), x0=2,
                               r_0=T(3 // 5), r_1=T(7 // 5), margin=4)
        @test_throws "does not hold this hole" D.check_ball_symmetry(one, layout)
    end
end
