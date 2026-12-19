# The verbs a script that owns the time loop calls (GH-4, added 2026-11-09).
#
# `CODE.md`, "The verbs (GH-4)": TreeGRRMHD's coupled run is a script that builds one
# IMEXRungeKutta integrator over a state vector of several field sets — this
# package's and the matter's — and calls each package's `prepare!`, `rhs!`,
# limiters and speed on its own segment of it. What has to hold is that those verbs
# are this package's run: the script's integrator, over a segment at an offset in a
# longer vector, is `gh_solve`'s bit for bit, and nothing the verbs do reaches
# outside their segment.
#
# The star and its matter adapter are `helpers/plummer_star.jl`'s, as for
# `matter_tests.jl`, so that no metric type is compiled twice when the two files
# share a process (its `EinsteinTensor` costs 75 s).

using KernelAbstractions: CPU
using Random: Xoshiro
using TreeGeneralizedHarmonic: NC, _pairindex, ceilint
const GHV = TreeGeneralizedHarmonic

# The script's four callbacks, as TreeGRRMHD's step-11 sketch writes them, with a
# stand-in for the other package: a second field set whose right-hand side is zero
# and which has no limiter, so that its segment must come out with the bits it went
# in with. `p.s` is the two segments, this package's second, so that its segment
# starts at an offset.
function verbs_f_exp!(du, u, p, t)
    GHV.prepare!(p.gh, view(u, p.s[2]), t)
    GHV.rhs!(view(du, p.s[2]), p.gh, t; matter=p.matter)
    fill!(view(du, p.s[1]), zero(eltype(du)))
    return nothing
end
verbs_stage_limit!(u, _, p, t) = GHV.stage_limit!(view(u, p.s[2]), p.gh, t)
verbs_step_limit!(u, _, p, t) = GHV.step_limit!(view(u, p.s[2]), p.gh, t)

# Guards GH-4's verbs as a script calls them: `prepare!` and `rhs!` on a segment
# view at an offset in a longer state vector (the scatter's source, the kernel's
# `du` and its SIMD stores through a pointer into the view), the matter reaching
# `rhs!`, and the limiters and the speed on the segment. A verb that wrote outside
# its segment, or a kernel that read a view's parent at the wrong offset, changes
# bits here; a split of `gh_rhs!` that is not its two halves changes them too.
#
# On the star with its matter in the gate tier, and on the gauge wave without
# matter in the quick tier (2026-12-06): the star's `EinsteinTensor` costs 75 s to
# compile, and everything here but the matter reaching `rhs!` is the same claim
# without it.
@tier_each (star ? :gate : :quick) @testset "A script over two sets, calling the verbs on this package's segment, is gh_solve's run: $(star ? "a star with its matter" : "the gauge wave")" for
    star in (false, true)

    T = Float64
    q = 4
    IRK = GHV.IRK
    case = star ? star_case(T; λ=T(3 // 10), ε_KO=T(1 // 2)) :
           gauge_wave_case(T; A=T(1 // 20), d=one(T), ε_KO=T(1 // 2), γ0=one(T),
                           γ2=T(-1 // 2))
    forest = gh_forest(T, case; N=8, roots=2)
    fs = FieldSet{T}(forest, 20; G=q ÷ 2 + 1, centering=vertexcentered(3))
    ops = Operators(prolongation=q + 2, restriction=q + 2)
    gh = GHProblem(fs, GhostSchedule(fs, ops), case; q=q)
    matter = star ? SampledMatter(T, forest, case.background) : nothing

    other = FieldSet{T}(forest, 3; G=1, centering=cellcentered(3))
    sets = (other, GHV.evolved_sets(gh)...)
    @test GHV.evolved_sets(gh) === (fs,)
    s = (staterange(sets, 1), staterange(sets, 2))
    @test first(s[2]) > 1
    u = statevector(sets)
    view(u, s[1]) .= rand(Xoshiro(20261109), T, length(s[1]))
    other0 = copy(view(u, s[1]))
    @test GHV.initial_state!(view(u, s[2]), gh, zero(T)) isa SubArray

    # The reference: the same problem on a vector of its own.
    fill_exact!(fs, case, zero(T))
    u0 = statevector(fs)
    gather!(u0, fs)
    GHV.unify_state!(u0, gh)                     # every state is unified
    @test isequal(view(u, s[2]), u0)

    # The two halves on the segment are `gh_rhs!` on its own vector, and `rhs!`
    # writes its segment of `du` only.
    @test GHV.prepare!(gh, view(u, s[2]), zero(T)) === gh
    w = copy(fs.work)
    du = fill!(similar(u), T(NaN))
    GHV.rhs!(view(du, s[2]), gh, zero(T); matter=matter)
    @test all(isnan, view(du, s[1]))
    du0 = similar(u0)
    gh_rhs!(du0, u0, gh, zero(T); matter=matter)
    @test isequal(view(du, s[2]), du0)
    @test isequal(fs.work, w)                    # gh_rhs!'s fill is prepare!'s
    # The metric adapter of a prepared state is `ADMMetric(p, u, t)`'s.
    adm = ADMMetric(GHV.prepare!(gh, view(u, s[2]), zero(T)))
    @test adm.work === fs.work && isequal(fs.work, w)

    # The speed of the segment, and the step count a script makes of it.
    λ = max_speed(gh, view(u, s[2]), zero(T))
    @test λ == max_speed(gh, u0, zero(T))
    t_end = T(1 // 2)
    nsteps = ceilint(t_end * λ / (T(1 // 4) * minimum_spacing(T, forest)))
    dt = t_end / nsteps

    p = (; gh, matter, s)
    integ = IRK.init(IRK.IMEXProblem(verbs_f_exp!, nothing, u, (zero(T), t_end), p),
                     IRK.RK4(); dt=dt, stage_limiter=verbs_stage_limit!,
                     step_limiter=verbs_step_limit!, alias_u0=true)
    IRK.solve!(integ)
    @test integ.u === u
    ref = gh_solve(gh, u0, (zero(T), t_end); dt=dt, matter=matter)
    @test all(isfinite, ref) && ref != u0
    # `gh_solve` returns a settled state (TreeAMR 0.3's closed blocks).
    @test isequal(TreeGeneralizedHarmonic.settle!(gh, view(u, s[2]), t_end), ref)
    @test isequal(view(u, s[1]), other0)
end

@testset "GHProblem on a given forest is the problem of its own field set and schedule" begin
    # Guards the constructor a script calls on the forest it shares with another
    # package's sets (GH-11, added 2026-12-18): its state's set and schedule are the
    # ones a caller would build — twenty vertex variables, `G = q/2 + 1`, the
    # interface-order rule's operators — so the problem is the field-set form's
    # bit for bit, and its set lives on the caller's forest, which a regrid of that
    # forest then moves. The gauge wave of the first testset; nothing is evolved.
    T = Float64
    q = 4
    case = gauge_wave_case(T; A=T(1 // 20), d=one(T), ε_KO=T(1 // 2), γ0=one(T),
                           γ2=T(-1 // 2))
    forest = gh_forest(T, case; N=8, roots=2)
    p = GHProblem(forest, case; q=q)
    @test p.U.forest === forest && p.U.nvars == 2NC && all(==(q ÷ 2 + 1), p.U.G)
    @test p.schedule.operators == Operators(prolongation=q + 2, restriction=q + 2)
    fs = FieldSet{T}(forest, 2NC; G=q ÷ 2 + 1, centering=vertexcentered(3))
    pr = GHProblem(fs, GhostSchedule(fs, Operators(prolongation=q + 2,
                                                   restriction=q + 2)), case; q=q)
    @test typeof(p) === typeof(pr)
    u = statevector(p.U)
    ur = statevector(fs)
    GHV.initial_state!(u, p, zero(T))
    GHV.initial_state!(ur, pr, zero(T))
    @test isequal(u, ur)
    du, dur = similar(u), similar(ur)
    gh_rhs!(du, u, p, zero(T))
    gh_rhs!(dur, ur, pr, zero(T))
    @test isequal(du, dur)
end

@testset "On a segment, the limiters, the speed and the initial state are a vector of its own's" begin
    # Guards the integrator-free limiters where they write: the range projection
    # (a kernel over `statearray` of the segment, and a fold over `diag`) and the
    # `:pasted` variant's paste, on planted failures in a segment at an offset;
    # `step_limit!` being `stage_limit!`; the speed's refusal of a non-finite
    # evolved value in the segment; and `initial_state!` through the problem's own
    # core rule and limiter. The hole fixture at `q = 2`, which the suite has
    # compiled already; nothing is evolved.
    T = Float64
    q = 2
    G = q ÷ 2 + 1
    ops = Operators(prolongation=q + 2, restriction=q + 2)
    case0 = hole_fixture(T; q=q, variant=:pasted)
    forest = hole_fixture_forest(T, case0; N=8)
    r_gate = default_gate(case0.interior, forest, q)
    case = with_bounds(case0, default_bounds(T; M=1, r_gate=r_gate))
    int = case.interior
    U = FieldSet{T}(forest, 2NC; G=G, centering=vertexcentered(3))
    p = GHProblem(U, GhostSchedule(U, ops), case; q=q)

    other = FieldSet{T}(forest, 3; G=1, centering=cellcentered(3))
    sets = (other, U)
    s = staterange(sets, 2)
    u = statevector(sets)
    view(u, staterange(sets, 1)) .= rand(Xoshiro(4), T, length(staterange(sets, 1)))
    other0 = copy(view(u, staterange(sets, 1)))
    useg = view(u, s)
    GHV.initial_state!(useg, p, zero(T))

    # The reference, as `evolve!` makes it: the exact state through the problem's
    # core rule, then the limiter of a vector of its own.
    fill_exact!(U, case, zero(T); interior=p.interior)
    u1 = statevector(U)
    gather!(u1, U)
    gh_limiter!(u1, nothing, p, zero(T))
    @test isequal(useg, u1)
    exact = copy(u1)

    # Planted: a `γ` with a negative eigenvalue inside the gate, and a value off
    # the exact state in the paste's ball, in both vectors.
    N = forest.N
    pts = [(b, i, j, k) for b in 1:nblocks(U), k in 1:N, j in 1:N, i in 1:N]
    rad(pt) = sqrt(sum(abs2, coordinates(U, pt[1], (pt[2] + G, pt[3] + G, pt[4] + G))))
    pick(lo, hi) = pts[findfirst(pt -> lo < rad(pt) < hi, pts)]
    gate = pick((int.r_0 + r_gate) / 2, r_gate)
    ball = pick(r_gate, int.r_1)
    evolved = pick(int.r_1 + 1 // 2, int.r_1 + 1)
    xx, tt = _pairindex(2, 2), _pairindex(1, 1)
    for v in (useg, u1)
        A = statearray(v, U)
        A[gate[2:4]..., xx, gate[1]] = T(-3 // 2)              # γ_xx = −1/2
        A[ball[2:4]..., NC + tt, ball[1]] += T(1 // 10)
    end
    GHV.stage_limit!(useg, p, zero(T))
    gh_limiter!(u1, nothing, p, zero(T))
    @test isequal(useg, u1)
    @test statearray(useg, U)[gate[2:4]..., xx, gate[1]] != T(-3 // 2)
    @test statearray(useg, U)[ball[2:4]..., NC + tt, ball[1]] ≈
          statearray(exact, U)[ball[2:4]..., NC + tt, ball[1]]
    @test isequal(view(u, staterange(sets, 1)), other0)
    for v in (useg, u1)
        statearray(v, U)[ball[2:4]..., NC + tt, ball[1]] += T(1 // 10)
    end
    GHV.step_limit!(useg, p, zero(T))
    GHV.stage_limit!(u1, p, zero(T))
    @test isequal(useg, u1)

    # The speed of the segment is the vector's, and a non-finite value at an
    # evolved point of the segment is refused before a step is made of it.
    @test max_speed(p, useg, zero(T)) == max_speed(p, u1, zero(T))
    statearray(useg, U)[evolved[2:4]..., tt, evolved[1]] = T(NaN)
    @test_throws ArgumentError max_speed(p, useg, zero(T))
    @test isequal(view(u, staterange(sets, 1)), other0)
end

@testset "GH-7's verbs on a segment are the standalone calls, and a regrid through them moves every set" begin
    # Guards GH-7 (added 2026-12-18): `flags` and `constraint_norms` on a segment at
    # an offset in a two-set state vector are the indicator and the monitors on a
    # vector of their own; `regrid_pairs` concatenated with another set's pair is one
    # `regrid!` that moves both, the state's set exactly as `evolve!`'s regrid of it
    # alone does; and `rebuild` carries every setting of the problem over onto the
    # new mesh. A verb that read its segment at the wrong offset, a hook other than
    # the right-hand side's, or a rebuild that dropped a setting changes bits or
    # types here. The adaptive hole fixture at `q = 2` on `checkpoint_tests.jl`'s
    # mesh, whose box holds the refinement's floor and ceiling; nothing is evolved,
    # and the flags of the regrid are made by hand so that the mesh moves whatever
    # the indicator says.
    T = Float64
    q = 2
    ops = Operators(prolongation=q + 2, restriction=q + 2)
    case = adaptive_hole_fixture(T)
    forest = gh_forest(T, case; N=8, roots=4)
    refine!(forest, filter(forest.leaves) do k
        ext = block_extent(T, forest, k)
        all(d -> -T(5 // 2) ≤ ext[d][1] && ext[d][2] ≤ T(5 // 2), 1:3)
    end)
    balance!(forest)
    forest_ref = deepcopy(forest)
    U = FieldSet{T}(forest, 2NC; G=q ÷ 2 + 1, centering=vertexcentered(3))
    p = GHProblem(U, GhostSchedule(U, ops), case; q=q)
    # Two ghost layers, which the fourth-order prolongation of its regrid needs.
    other = FieldSet{T}(forest, 3; G=2, centering=cellcentered(3))
    sets = (other, U)
    s = staterange(sets, 2)
    u = statevector(sets)
    view(u, staterange(sets, 1)) .= rand(Xoshiro(7), T, length(staterange(sets, 1)))
    useg = view(u, s)
    GHV.initial_state!(useg, p, zero(T))
    u1 = copy(useg)
    t = T(1 // 20)

    # The indicator's flags and the constraints, on the segment and on a vector of
    # their own.
    fl = GHV.flags(p, useg, t; buffer=1)
    @test fl == gh_indicator!(p, u1, t; buffer=1).flags
    c = constraint_norms(p, useg, t)
    gh_constraint!(p, u1, t)
    adm_constraint!(p, u1, t)
    @test isequal(c, constraint_norms(p))

    # The pairs: the state's set with its schedule and the right-hand side's hook.
    pairs = GHV.regrid_pairs(p, t)
    @test length(pairs) == 1 && first(only(pairs)) === U &&
          last(only(pairs))[1] === p.schedule

    # One `regrid!` over both packages' sets, on flags made by hand: a root block
    # in a corner, far from the hole, refined, every other block kept.
    far = findfirst(b -> level(blockkey(U, b)) == 0 &&
                         all(d -> block_extent(T, forest, blockkey(U, b))[d][1] ≥
                                  T(5 // 2), 1:3), 1:nblocks(U))
    hand = [b == far ? Refine : Keep for b in 1:nblocks(U)]
    scatter!(U, useg)
    scatter!(other, view(u, staterange(sets, 1)))
    @test regrid!(forest, (pairs..., other => GhostSchedule(other, ops)); flags=hand,
                  buffer=0)
    p2 = GHV.rebuild(p, t)
    sets2 = (other, U)
    u2 = statevector(sets2)
    gather!(view(u2, staterange(sets2, 1)), other)
    gather!(view(u2, staterange(sets2, 2)), U)
    GHV.settle!(p2, view(u2, staterange(sets2, 2)), t)
    @test nleaves(forest) > nleaves(forest_ref) && nblocks(other) == nblocks(U)

    # The reference: the state's set alone, regridded as `evolve!` did before
    # GH-7, with the hook as a keyword and the problem built by hand.
    Ur = FieldSet{T}(forest_ref, 2NC; G=q ÷ 2 + 1, centering=vertexcentered(3))
    pr = GHProblem(Ur, GhostSchedule(Ur, ops), case; q=q)
    scatter!(Ur, u1)
    @test regrid!(forest_ref, Ur => pr.schedule; flags=hand, buffer=0,
                  boundary=dirichlet(case, t))
    @test forest_ref.leaves == forest.leaves
    pr2 = GHProblem(Ur, GhostSchedule(Ur, ops), case; q=q, t=t)
    ur = statevector(Ur)
    gather!(ur, Ur)
    GHV.settle!(pr2, ur, t)
    @test isequal(view(u2, staterange(sets2, 2)), ur)

    # What `rebuild` carries over, and what it makes anew.
    @test typeof(p2) === typeof(p)
    @test p2.U === U && p2.case === p.case && p2.interior === p.interior
    @test p2.accounting === p.accounting && p2.valsimd === p.valsimd
    @test p2.schedule !== p.schedule && p2.schedule.operators == p.schedule.operators
    @test nblocks(p2.diag) == nblocks(U) && p2.t_target == p.t_target
end
