# Rank-count independence (added 2026-10-19, on TreeAMR's M7).
#
# The claim extends the thread one: **a run distributed over MPI is the
# serial run** — its state, its mesh, its step, chunk and regrid counts, every
# speed and every maximum, the horizon's numbers, the track and the fits, bit
# for bit at any rank count — **and its sums agree to roundoff**, exactly at
# one rank. TreeAMR makes the exchange, the regrid, the interpolation and its
# own reductions so; what can break it here is this package's, and each
# failure mode is one a serial suite cannot see:
#
#   * a number combined on the host from per-block values — the refinement
#     centroid, the firing count, the initial data's finiteness — that is a
#     rank's own over a distributed forest;
#   * a flag vector that must be the whole forest's — the travelling
#     margin's — handed one rank's blocks;
#   * a host analysis — the find, the track, the fit — that runs on rank 0
#     while the other ranks miss one of its collective steps, and hang;
#   * a decision taken from a rank's own clock or file system — when to
#     checkpoint, when to stop, whether a file exists — that sends some ranks
#     into a collective and the others past it;
#   * a run state that differs between ranks, which TreeAMR's checkpoint
#     refuses on every rank;
#   * a rank with no blocks, on which a reduction, a launch, the noise or a
#     check reads a block that is not there;
#   * a checkpoint that does not restart at another rank count, or restarts
#     into another run, or a rotation that leaves part files behind.
#
# Every line of the workload that is not a sum is compared with `==`; a
# line of sums is compared number by number to roundoff, and its text
# exactly.
#
# The quick tier runs the claim at its cheapest (added 2026-12-06): the gauge
# wave's two cases at one and two ranks, which reach an empty rank, the
# reductions, the noise and the exchange, and compile no hole. The gate tier
# runs every case but the two holes at one, two and three ranks, the ball
# included (the Teukolsky wave on the half turn's ball, added 2026-12-09), and the
# full tier the two holes too, on a brick and on the ball's octant; each replaces the quick tier's testset rather than
# repeating it, since its first two cases are the same. In the gate the test
# runs once, in its own run under the site's MPI (`jobs/gate.toml`).

include("mpi_jobs.jl")

# The numbers in a line, and the line with each of them replaced by `#`,
# so that two lines of sums are the same line exactly when their skeletons
# are equal and their numbers agree.
const MPI_NUMBER = r"[-+]?(?:\d+\.\d*(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+|\d+|NaN|Inf)"

mpi_skeleton(line) = replace(line, MPI_NUMBER => "#")
mpi_numbers(line) = [parse(Float64, m.match) for m in eachmatch(MPI_NUMBER, line)]

# Roundoff: the sums are L2 norms and a centroid, each a total over the mesh
# that a partition reassociates once per rank boundary — a few ulp of the
# total. The norms are of order one or below and the centroid's coordinates
# a few `M`, so `rtol` is a few thousand ulp and `atol` covers a centroid
# coordinate whose exact value is zero.
mpi_agree(a, b) = isapprox(a, b; rtol=1e-12, atol=1e-13)

# The comparison itself, on the files' lines: `files[0]` the serial run's,
# `files[n]` the run's at `n` ranks.
function mpi_compare(files, mode)
    serial = files[0]
    if mode === :quick
        # Both cases ran, with a row per chunk and their results.
        @test count(startswith("noise "), serial) ≥ 3
        @test count(startswith("wave "), serial) ≥ 3
    else
        # Every case ran, the serial run included, and is what it claims to
        # be: the adaptive hole went through the initial-data cycle, the
        # tracked hole regridded and found its horizon and fitted at every
        # row, the wall-clock stop stopped after one chunk with its
        # checkpoint, and the restarted hole finished.
        @test length(serial) ≥ (mode === :full ? 60 : 50)
        adapt = only(filter(l -> startswith(l, "adapt nsteps="), serial))
        @test !occursin("passes=0", adapt)
        @test !occursin("regrids=0", only(filter(l -> startswith(l, "tracked nsteps="),
                                                 serial)))
        tracked = filter(l -> startswith(l, "tracked row="), serial)
        @test length(tracked) ≥ 2
        @test all(l -> occursin("horizon_success=true", l), tracked[2:end])
        @test all(l -> occursin("fit_valid=true", l), tracked[2:end])
        @test count(l -> startswith(l, "hole finished=true"), serial) == 2
        # Two holes (step B3): both found at both rows, in the full tier.
        if mode === :full
            pair = filter(l -> startswith(l, "pair row="), serial)
            @test length(pair) == 2 &&
                  all(l -> occursin("horizon_success=true", l), pair)
            # And on the ball's octant (added 2026-12-09), found through the atlas.
            bpair = filter(l -> startswith(l, "ballpair row="), serial)
            @test length(bpair) == 2 &&
                  all(l -> occursin("horizon_success=true", l), bpair)
        end
        # The ball (added 2026-12-09): both chunks ran, with the wave's error.
        ball = filter(l -> startswith(l, "ball row="), serial)
        @test length(ball) == 3 && all(l -> occursin("finite=true", l), ball)
        # The extraction (step B6): nine samples over the two jobs, eight files.
        @test occursin(" rows=9 ", only(filter(startswith("extraction rows="), serial)))
        @test count(startswith("extraction file="), serial) == 8
        stop = only(filter(startswith("stop "), serial))
        @test occursin("finished=false", stop) && occursin("written=1", stop)
    end

    for n in 1:mpi_ranks(mode)
        lines = files[n]
        @test length(lines) == length(serial)
        if mode !== :quick
            @test only(filter(startswith("rotation "), lines)) ==
                  "rotation indexes=1 stale=0"
            @test only(filter(startswith("refusal "), lines)) == "refusal agreed=true"
            # The part files of the last checkpoint kept: one per rank, the
            # rotation's I/O processes, and none serially or at one rank.
            @test only(filter(startswith("# rotation parts="), lines)) ==
                  "# rotation parts=$(n == 1 ? 0 : n)"
        end
        for (a, b) in zip(serial, lines)
            startswith(a, "#") && (@test startswith(b, "#"); continue)
            if startswith(a, "~")
                ok = mpi_skeleton(a) == mpi_skeleton(b) &&
                     all(map(mpi_agree, mpi_numbers(a), mpi_numbers(b)))
                # At one rank nothing is reassociated, and the sums are the
                # serial bits too.
                n == 1 && (ok &= a == b)
            else
                ok = a == b
            end
            @test ok
            ok || @info "a line differs at $n rank(s)" serial = a distributed = b
        end
    end
    return nothing
end

# The workload in `mode`, or a skipped test where its three processes do not
# fit the core budget.
function mpi_testset_body(mode)
    if mpi_runnable()
        mpi_compare(finish_mpi_workload(launch_mpi_workload(mode)), mode)
    else
        @info "the MPI workload is skipped: it asks for three cores, and the core " *
              "budget is $(core_budget()) (TREEGH_TEST_MPI=1 runs it anyway)"
        @test_skip "a distributed run is the serial run"
    end
    return nothing
end

tier_runs(:gate) ||
    @testset "A distributed gauge wave is the serial one, at one and two ranks" begin
        mpi_testset_body(:quick)
    end

@tier :gate @testset "A distributed run is the serial run, at every rank count" begin
    mpi_testset_body(tier_runs(:full) ? :full : :gate)
end
