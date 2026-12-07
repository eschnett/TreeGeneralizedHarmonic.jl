# The suite, or the test files named as arguments, each after the helper files:
#
#     julia --project=test test/runtests.jl evolution_tests driver_tests
#
# Every test file runs on its own after the helpers (2026-12-06; TreeAMR's
# TESTING.md): what more than one file uses is in `helpers/`, and each file
# states its own `using`s beyond `helpers/common.jl`'s.
#
# The suite is expected to pass, with identical numbers, at any thread
# count; CI runs it at one and at four. `Pkg.test` does not inherit `-t`,
# so the thread count has to be passed explicitly — see `CLAUDE.md`.
# The tier (added 2026-11-06): `full` by default, `quick` on GitHub CI,
# `mpi` for CI's MPI job. See `tiers.jl`.
const TEST_HELPERS = ["helpers/common.jl", "tiers.jl", "helpers/pointwise_backgrounds.jl",
                      "helpers/evolution_cases.jl", "helpers/plummer_star.jl"]
foreach(f -> include(joinpath(@__DIR__, f)), TEST_HELPERS)

if !isempty(ARGS)
    names = [replace(basename(a), r"\.jl$" => "") for a in ARGS]
    @info "Running $(join(names, ", ")) in the $TEST_TIER tier on " *
          "$(Threads.nthreads()) thread(s)"
    @testset verbose = true "TreeGeneralizedHarmonic.jl" begin
        for name in names
            t = @elapsed include(joinpath(@__DIR__, name * ".jl"))
            @info "$name: $(round(Int, t)) s"
        end
    end
    exit()
end

@info "Running the $TEST_TIER tier of the tests on $(Threads.nthreads()) thread(s)"

# The MPI test's `mpiexec` job, started now where the machine has room for
# it beside the suite, so that its compilation overlaps the files below
# rather than following them, and run to its end now where it has not, while
# this process is small (amended 2026-10-30); `mpi_tests.jl` collects it
# (added 2026-10-19). See `mpi_jobs.jl`.
include("mpi_jobs.jl")
TEST_TIER === :mpi || start_mpi_job!()

# `verbose = true` so that the per-testset times are printed even when
# everything passes (added in step 1). The suite's cost is now compilation
# of `SpacetimeMetrics`' dual passes, and which testset pays it is a thing
# a reader of the CI log should be able to see without a failure first.
if TEST_TIER === :mpi
    # CI's MPI job (added 2026-11-06): the comparison alone, on a runner of its
    # own, beside the cells that run the rest.
    @testset verbose = true "TreeGeneralizedHarmonic.jl" begin
        include("mpi_tests.jl")
    end
else
    @testset verbose = true "TreeGeneralizedHarmonic.jl" begin
        include("precision_tests.jl")
        include("prerequisite_tests.jl")
        include("pointwise_tests.jl")
        include("pointwise_identity_tests.jl")
        include("stencils_tests.jl")
        include("gauge_tests.jl")
        include("initialdata_tests.jl")
        include("evolution_tests.jl")
        include("admvars_tests.jl")     # 2026-11-05: the vertex metric for TreeGRRMHD
        include("convergence_tests.jl")
        include("noise_tests.jl")
        # The integrator itself (added 2026-09-26): the ownership partition, owner
        # against broadcast, and the swap `evolve!` refills a moving hole's
        # target through, which no run in the suite reaches.
        include("stepping_tests.jl")
        # Step B5's cube and shells (added 2026-11-25): after the integrator's
        # file, whose partition it extends to the state's appendix.
        include("teukolsky_tests.jl")
        include("ball_tests.jl")
        include("symmetric_ball_tests.jl")  # step B4: the ball reduced by a symmetry
        include("unified_tests.jl")     # 2026-12-01: every state is unified
        # The kernel on SIMD lanes (added 2026-10-05).
        include("simd_tests.jl")
        # The matter term, GH-3 of the coupling contract with TreeGRRMHD (added
        # 2026-11-09).
        include("matter_tests.jl")
        # The verbs a script calls, GH-4 (added 2026-11-09): after `matter_tests.jl`,
        # whose star and matter adapter it compiles again otherwise.
        include("verbs_tests.jl")
        # The initial state from sampled 3+1 data, GH-9 (added 2026-11-30): beside
        # the verbs, whose three-argument `initial_state!` it is compared with.
        include("initial_state_tests.jl")
        # Step 4's four. `threading_tests.jl` is last because it starts a
        # subprocess, and a failure anywhere above is cheaper to read than a
        # diff of two long outputs.
        include("constraints_tests.jl")
        include("interface_tests.jl")
        # Step 5's two. `interior_tests.jl` is the algebra, the predicates and
        # one right-hand-side evaluation; `driver_tests.jl` is the runs, and
        # it comes after every other run file for the same reason
        # `threading_tests.jl` comes last — a hole is the suite's most
        # expensive thing, and a failure above it is cheaper to read.
        include("interior_tests.jl")
        include("driver_tests.jl")
        # Step 6's. After `driver_tests.jl` because its last testset is a run
        # through `evolve!` with the regrid branch on, and a failure in the
        # driver itself is cheaper to read than one in the loop that drives it.
        include("refinement_tests.jl")
        # Step 7's. After `driver_tests.jl` and `refinement_tests.jl` because
        # it finds the horizon of both of their meshes — the fixture's frozen
        # hierarchy and the one the indicator chose — and because a failure in
        # either is cheaper to read than one in the analysis on top of them.
        include("horizon_tests.jl")
        include("bounds_tests.jl")      # step 8b: the range projection, and its control
        include("tracking_tests.jl")    # step 8d: the tracked geometry, and its runs
        include("fit_tests.jl")         # step 8e: the fitted target (shares 8d's run)
        include("moving_tests.jl")      # step 8: the moving hole's floor, seed and cycle
        include("checkpoint_tests.jl")  # 2026-10-01: chains of restarts are the run
        include("reflection_tests.jl")  # 2026-10-02: the octant is the mirrored box
        include("rotation_tests.jl")    # 2026-10-04: the rotating octant is the box
        include("gauge_source_tests.jl")  # 2026-10-02: the algebraic Kerr-Schild source
        include("boosted_tests.jl")     # 2026-10-20: a moving hole on the quadrant
        include("tracked_target_tests.jl")  # step B2: the tracked analytic target
        include("holes_tests.jl")       # step B3: several holes in one case
        include("harmonic_holes_tests.jl")  # step H4: two harmonic holes, no source
        include("common_horizon_tests.jl")  # step B7: the common horizon of a pair
        include("simwatch_tests.jl")    # 2026-10-02: SimWatch status files
        include("type_tests.jl")
        include("threading_tests.jl")
        # 2026-10-19: a run over MPI is the serial run at every rank count. Last,
        # because its job was started at the top and has had the suite to finish.
        include("mpi_tests.jl")
    end
end

isempty(FULL_TIER_SKIPPED) ||
    @info "the $TEST_TIER tier left out $(length(FULL_TIER_SKIPPED)) testsets " *
          "that evolve a hole (TREEGH_TEST_TIER=full runs them):\n  " *
          join(FULL_TIER_SKIPPED, "\n  ")
