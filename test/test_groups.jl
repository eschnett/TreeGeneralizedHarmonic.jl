# The test files and the tier of each ("The suite's tiers, and where each runs"
# in CODE.md, TreeAMR's TESTING.md for the rules). Every test file runs on its
# own after the helper files, so any split of them over processes is a correct
# one: the weights below only balance it. The split itself is the shared
# module's (`suite_plan` in TreeAMR's `test/shared/TreeTests.jl`).

# The helper files every test process includes, in this order: the packages
# every file uses, the pointwise tests' backgrounds, the runs and fixtures the
# evolution files share, and the Plummer star. None of them computes anything
# when it is included.
const TEST_HELPERS = ["helpers/common.jl", "helpers/pointwise_backgrounds.jl",
                      "helpers/evolution_cases.jl", "helpers/plummer_star.jl"]

# Every test file in the order a single process runs them, each a `testfile`:
# its seconds alone in a process at one thread, the first tier that runs it,
# and whether it starts subprocesses of its own. A file in the quick tier may
# still leave testsets to a later tier (`@tier`, `@tier_each`). A file's
# seconds are those of the running tier, since the two tiers weigh the files
# very differently (most hole evolutions are the gate's): `seconds(quick,
# gate)`. The quick ones are the laptop's (an Apple M-series, no forced bounds
# checks), the gate ones the gate's bounds-checked run on Trillium (one process
# a file, 2026-12-06; the MPI comparison's from the gate's own MPI run); both
# need refreshing only when the groups come out badly unbalanced.
seconds(quick, gate) = tier_runs(:gate) ? gate : quick

const TEST_FILES = [testfile("precision_tests", seconds(1, 1)),
                    testfile("prerequisite_tests", seconds(5, 139)),
                    testfile("pointwise_tests", seconds(45, 129)),
                    testfile("pointwise_identity_tests", seconds(17, 86)),
                    testfile("stencils_tests", seconds(6, 10)),
                    testfile("gauge_tests", seconds(11, 15)),
                    testfile("initialdata_tests", seconds(11, 14)),
                    testfile("evolution_tests", seconds(28, 88)),
                    testfile("admvars_tests", seconds(14, 19)),
                    testfile("convergence_tests", seconds(30, 53)),
                    testfile("noise_tests", seconds(15, 21)),
                    testfile("stepping_tests", seconds(13, 63)),
                    testfile("teukolsky_tests", seconds(3, 107)),
                    # The quick seconds measured 2026-12-09 on the laptop; the gate's
                    # estimated with the holes in the cube moved to it (2026-12-09),
                    # for the next gate to measure.
                    testfile("ball_tests", seconds(110, 550)),
                    testfile("symmetric_ball_tests", seconds(15, 250)),
                    testfile("unified_tests", seconds(16, 103)),
                    testfile("simd_tests", seconds(29, 226)),
                    # The quick seconds the laptop's; the gate's an estimate.
                    testfile("split_tests", seconds(30, 120)),
                    testfile("matter_tests", seconds(156, 218), :gate),
                    testfile("verbs_tests", seconds(62, 150)),
                    testfile("initial_state_tests", seconds(15, 20)),
                    testfile("constraints_tests", seconds(48, 199)),
                    testfile("interface_tests", seconds(30, 83)),
                    testfile("interior_tests", seconds(38, 255)),
                    testfile("driver_tests", seconds(62, 421)),
                    testfile("refinement_tests", seconds(14, 147)),
                    testfile("horizon_tests", seconds(21, 398)),
                    testfile("bounds_tests", seconds(15, 158)),
                    testfile("tracking_tests", seconds(22, 431)),
                    testfile("fit_tests", seconds(21, 461)),
                    testfile("moving_tests", seconds(6, 183)),
                    testfile("checkpoint_tests", seconds(39, 498)),
                    testfile("reflection_tests", seconds(27, 258)),
                    testfile("rotation_tests", seconds(8, 11)),
                    testfile("gauge_source_tests", seconds(41, 413)),
                    # The laptop's; the gate's an estimate, for the next gate to measure.
                    testfile("star_gauge_tests", seconds(60, 250)),
                    testfile("boosted_tests", seconds(22, 214)),
                    testfile("tracked_target_tests", seconds(9, 293)),
                    testfile("holes_tests", seconds(12, 476)),
                    testfile("harmonic_holes_tests", seconds(16, 477)),
                    testfile("common_horizon_tests", seconds(27, 222)),
                    # Step B6; the gate's seconds an estimate, for the next gate to measure.
                    testfile("extraction_tests", seconds(145, 250)),
                    testfile("simwatch_tests", seconds(3, 5)),
                    testfile("type_tests", seconds(37, 393), :gate),
                    testfile("threading_tests", seconds(25, 38); spawns=true),
                    testfile("mpi_tests", seconds(81, 360); spawns=true)]

# The cores set aside for the process that runs the two spawning files, where
# it runs beside the groups: the thread-independence test's subprocess of up to
# four threads, or the MPI comparison's ranks (three in the gate tier, two in the
# quick), while the test process itself only waits.
const SPAWNING_CORES = 4

# A group lighter than this is not worth a process of its own, which pays the
# shared compilation again (loading the package and the helpers, and the kernels
# most files evaluate).
const GROUP_SECONDS = 60
