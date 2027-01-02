# The device a script runs on, from its `backend=` option (added 2026-12-13,
# for Frontier): `cpu`, `cuda` (an H200 on Symmetry) or `amdgpu` (an MI250X
# GCD on Frontier). Neither device package is a dependency of this package, so
# a device run is made from an environment that has one (SimLaunch's
# `env = "cuda"` or `"amdgpu"`), and the package is loaded here, when it is
# asked for. Every script that takes `backend=` includes this file rather than
# spelling out its own copy:
#
#     include(joinpath(@__DIR__, "..", "bench", "script_backend.jl"))
#     backend = script_backend(opt("backend", "cpu"); mpi = use_mpi)
#
# Over MPI each rank takes the device of its place among its node's ranks
# (TreeAMR's `test/mpi_device_workload.jl`). On Frontier `srun
# --gpu-bind=closest` shows each rank its own GCD only, so that is its first.
# A script that runs over MPI has loaded MPI before it calls this.

import TreeGeneralizedHarmonic

const SCRIPT_DEVICE_PACKAGES = Dict("cuda" => :CUDA, "amdgpu" => :AMDGPU)

"""
    script_backend(name; mpi = false)

The KernelAbstractions backend of a script's `backend=` option: the CPU, or
the device package's backend after loading it into `Main`. With `mpi`, each
rank first selects the device of its place among its node's ranks.
"""
function script_backend(name::AbstractString; mpi::Bool=false)
    name == "cpu" && return TreeGeneralizedHarmonic.CPU()
    haskey(SCRIPT_DEVICE_PACKAGES, name) ||
        throw(ArgumentError("backend=$name: this script runs on `cpu`, `cuda` or " *
                            "`amdgpu`, the last two from an environment with that package"))
    pkg = SCRIPT_DEVICE_PACKAGES[name]
    Core.eval(Main, :(using $pkg))
    # The package was loaded in this call, so what it defines is reached in the
    # newest world only.
    return Base.invokelatest(_script_device_backend, pkg, mpi)
end

function _script_device_backend(pkg::Symbol, mpi::Bool)
    D = getfield(Main, pkg)
    if mpi
        M = getfield(Main, :MPI)
        node = M.Comm_split_type(M.COMM_WORLD, M.COMM_TYPE_SHARED, M.Comm_rank(M.COMM_WORLD))
        r = M.Comm_rank(node)
        M.free(node)
        devs = collect(D.devices())
        # CUDA numbers its devices from 0; AMDGPU's `device!` takes a device.
        pkg === :CUDA ? D.device!(r % length(devs)) : D.device!(devs[r % length(devs) + 1])
    end
    return pkg === :CUDA ? D.CUDABackend() : D.ROCBackend()
end

"""
    script_device_memory(backend)

The device's memory as `(free, total)` in bytes, or `nothing` on the CPU or
where the device package has no such call.
"""
function script_device_memory(backend)
    backend isa TreeGeneralizedHarmonic.CPU && return nothing
    try
        if isdefined(Main, :CUDA)
            return Base.invokelatest(() -> getfield(Main, :CUDA).memory_info())
        elseif isdefined(Main, :AMDGPU)
            return Base.invokelatest(() -> getfield(Main, :AMDGPU).info())
        end
    catch
    end
    return nothing
end

"""
    script_device_reclaim(backend)

Return the device's cached memory to the driver, between runs of a scan.
"""
function script_device_reclaim(backend)
    backend isa TreeGeneralizedHarmonic.CPU && return nothing
    if isdefined(Main, :CUDA)
        Base.invokelatest(() -> getfield(Main, :CUDA).reclaim())
    elseif isdefined(Main, :AMDGPU)
        Base.invokelatest(() -> getfield(Main, :AMDGPU).reclaim())
    end
    return nothing
end
