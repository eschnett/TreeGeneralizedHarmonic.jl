# The `mpiexec` job of the MPI test (added 2026-10-19), as a helper rather
# than a test: `mpi_tests.jl` includes it. TreeIOHDF5's `test/mpi_jobs.jl`
# is the pattern.
#
# The job runs `mpi_workload.jl` under `mpiexec` and is compilation-bound —
# the ranks compiling the driver, and in the gate tier the finder and the fit
# too. It starts in `mpi_tests.jl`, which is a file that spawns
# (`test/test_groups.jl`): the suite runs it in a process of its own, beside
# the groups where the core budget has room for its ranks and after them where
# it has not (`suite_plan`, TreeAMR's TESTING.md). Until 2026-12-06 the job
# started at the top of a one-process suite and was collected at its end, and
# where the machine had less than 24 GB it was skipped; the core budget
# decides now, not the machine.

using MPI: MPI

const MPI_WORKLOAD = joinpath(@__DIR__, "mpi_workload.jl")

# The ranks of a workload: three for the whole of it, two for the quick
# tier's part (`mpi_workload.jl`).
mpi_ranks(mode) = mode === :quick ? 2 : 3

# Whether the job may run: its single-threaded ranks, three in the gate tier
# and two in the quick, must fit the core budget, the test process only
# waiting for them; three cores either way, which is the default budget. `TREEGH_TEST_MPI=1` or `0`
# decides it by hand — `0` for a runner whose memory cannot hold three
# processes of about 3 GB (a 7 GB macOS runner, CI's scheduled run).
function mpi_runnable()
    choice = get(ENV, "TREEGH_TEST_MPI", "")
    choice == "1" && return true
    choice == "0" && return false
    return core_budget() >= 3
end

# The workload under `mpiexec -n $n`, started and not waited for. The
# command is built from `MPI.mpiexec()` with its environment set on it:
# interpolating `mpiexec()` into a larger command drops the library paths
# it carries (TreeAMR's finding). The *active* project, not `test/`: under
# `Pkg.test` the tests run in a sandbox.
function launch_mpi_workload(mode; timeout=3600)
    out = mktempdir()
    n = mpi_ranks(mode)
    mpi = MPI.mpiexec()
    project = Base.active_project()
    cmd = `$mpi -n $n $(Base.julia_cmd()) --threads=1 --project=$project
           $MPI_WORKLOAD $out $mode`
    err = IOBuffer()
    proc = run(pipeline(setenv(cmd, mpi.env); stdout=devnull, stderr=err); wait=false)
    atexit(() -> process_running(proc) && kill(proc))
    return (; proc, out, n, err, start=time(), timeout)
end

# The job's files of lines, `n0.txt` to `n$n.txt`, with the deadline from
# its start: a rank waiting for a message never sent would otherwise hang
# the suite.
function finish_mpi_workload(job)
    (; proc, out, n, err, start, timeout) = job
    left = max(1.0, timeout - (time() - start))
    if timedwait(() -> process_exited(proc), left) !== :ok
        kill(proc)
        error("the MPI workload did not finish in $timeout s; its stderr:\n" *
              String(take!(err)))
    end
    success(proc) || error("the MPI workload failed; its stderr:\n" *
                           String(take!(err)))
    @info "the MPI workload at $n ranks ran for $(round(Int, time() - start)) s"
    return Dict(k => readlines(joinpath(out, "n$k.txt")) for k in 0:n)
end
