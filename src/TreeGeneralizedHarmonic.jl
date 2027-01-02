"""
    TreeGeneralizedHarmonic

The vacuum Einstein equations in the generalized harmonic formulation —
second order in space, first order in time — on
[TreeAMR](https://github.com/eschnett/TreeAMR.jl)'s octree of uniform
blocks:

    ∂ₜh_ab = β^i ∂_i h_ab + (α/√γ) Π_ab
    ∂ₜΠ_ab = (the second-order reduction of  R_ab = 0,  expanded)

with `h_ab = g_ab − η_ab` the offset metric and

    Π_ab = (√γ/α)(∂ₜ − β^i ∂_i) g_ab = √γ n^μ ∂_μ g_ab

the **densitised, Lie-advected momentum** — the derivative along the unit
normal, weighted by `√γ`, and *not* `∂ₜ h_ab`, which is the first line.
`α`, `β^i` and `√γ` are read off `h` pointwise. A prescribed gauge source
`H_a` and the usual constraint damping close the system; see "The
equations" in `CODE.md`.

TreeAMR supplies the mesh and its operations and deliberately contains no
physics, so this package is where the physics lives.
[TreeWave](https://github.com/eschnett/TreeWave.jl) shows the same mesh
under the scalar wave equation and
[TreeHydro](https://github.com/eschnett/TreeHydro.jl) under a conservative
finite-volume scheme; this one is general relativity, and the first step
toward a production code. The formulation and the pointwise algebra are
inherited from `GeneralizedHarmonicSecondOrder2`, where they were
validated on SBP-SAT spectral elements; the documents that record them are
copied verbatim into `notes/`.

The proof of concept is a single **boosted, spinning black hole** crossing
an adaptively refined box, with no excision: inside the horizon the
right-hand side is modified by two smooth profiles of the distance to the
hole's analytic center — a relaxation toward the analytic solution in a
layer, and a switch-off around the singularity — both functions of
position and time and of nothing about blocks, levels or ghost widths.

Every driver takes the floating-point type it computes in as a leading
positional argument (default `Float64`) and the KernelAbstractions
`backend` it runs on as a keyword (default `CPU()`), so the same study
runs at `Float32` on a device as at `Float64` on the host. No device
package is a dependency of this one.

See `CODE.md` in the package root for the design document — what is here,
why, and every measured number — and `PLAN.md` for the work breakdown.
"""
module TreeGeneralizedHarmonic

using TreeAMR
# Loads TreeAMR's HDF5 extension, which implements its `save_checkpoint` and
# `load_checkpoint`; nothing here calls HDF5 itself. A hard dependency
# (decided 2026-10-01), so that a run can always be checkpointed.
using HDF5
import TreeMultiPatch

import SpacetimeMetrics
using AbstractSphericalHarmonics: EquiangularGrid, SphereGrid, ash_evaluate,
                                  ash_grid_size, ash_lmax, ash_phis, ash_point_coord,
                                  ash_resample, ash_thetas, ash_transform
using ApparentHorizonFinder: ADMVars, find_horizon, horizon_grid,
                             horizon_points
import Adapt
import KernelAbstractions
using KernelAbstractions: @Const, @index, @kernel
using KernelAbstractions: Backend, CPU, allocate, get_backend, synchronize
using KorzynskiSpin: horizon_spin
using LinearAlgebra: Symmetric, UpperTriangular, cond, det, dot, eigvals, qr, tr
using Dates: Dates, DateTime
using Random: Xoshiro
using TOML: TOML
import IMEXRungeKutta as IRK
using SpacetimeMetrics: AbstractMetric, GaugeWave, Harmonic, KerrSchild,
                        Minkowski, ShiftedMinkowski, dmetric, gauge_source_grad
using StaticArrays: SArray, SMatrix, SVector
# SIMD lanes for the right-hand-side kernel on the CPU (added 2026-10-05): `W`
# neighbouring points along the first axis evaluated as one `Vec{W,T}`.
using SIMD: Vec, vifelse, vload, vstore
using Base.Cartesian: @nexprs, @ntuple

# Devices
export hostcopy

# Pointwise algebra
export pack_g, pack_sym
export metric_quantities, metric_derivatives, metric_derivatives_along
export adm_from_metric, adm_vars_from_state, adm_vars, gauge_constraint_at_node
export ADMMetric
export gh_node_rhs, gh_node_source, gh_node_rhs_expanded
export gh_node_source_lean, metric_divergences, matter_source

# Stencils
export derivative_weights, dissipation_weights, dissipation_rank
export apply_stencil, apply_mixed_stencil

# Gauge sources
export isharmonic, isstatic, sample_gauge_source!
export KerrSchildSource, algebraic_gauge_source, gauge_source, check_gauge_source
# Step B1: more algebraic sources, and the momentum that satisfies C_a = 0.
export AlgebraicGaugeSource, TrackedHole, CompositeKerrSchildSource, composite_weights
export DampedHarmonicSource, RolledGaugeSource, rollon_weight, effective_source
export BackgroundGaugeSource, BlendedGaugeSource
export ZeroGaugeSource, with_rollon_time
export gauge_consistent_momentum, convert_source, gauge_scale, tracked_hole

# Cases, backgrounds and initial data
export GHCase, with_interior, with_refinement, with_horizon, with_dissipation
export horizon_dissipation
export gh_forest, hole_forest
export minkowski_case, minkowski_octant_case, gauge_wave_case, shifted_minkowski_case
export hole_case, kerr_schild_case, harmonic_kerr_case
export TeukolskyWave, teukolsky_abc
export BallGeometry, ball_geometry, ball_error!, ball_norms, ball_state_callback
export shell_geometry, dt_spacing, ball_case, ball_problem
export background_state, state_tuple, case_state_tuple, state_callback, data_background
export fill_exact!, add_noise!, with_background, BlendedMetric, blend_weight

# Gauge and constraint damping, as a function of position
export ConstantDamping, GaussianDamping, damping_rate, damping_bounds
export HorizonDissipation, dissipation_rate, has_dissipation, dissipation_bounds

# The interior: the damping layer and the frozen core
export HoleCenter, center_at, Interior, with_ρ_max, with_variant, interior_variant, layer_target
export interior_profiles, is_frozen, in_layer, core_position, smoothstep
export InteriorMask, ShellMask, interior_mask
export horizon_min_radius, horizon_max_radius, singular_radius, hole_mass
export hole_velocity
export layer_spacing, check_interior_radii, layer_mask, shell_mask
export geometry_radii, layer_radii

# The tracked geometry (step 8d): the real harmonics, the kernel argument, its
# masks and its checks — and, in `tracking.jl`, the track it is built from
export real_harmonic_index, real_from_complex, complex_from_real
export shape_series, shape_bounds, shape_sample_directions
export analytic_horizon_radius, FittedSpec, TrackedSpec, layer_cells
export FittedInterior, shape_radius, interior_point, fitted_geometry
export ShapeMask, ShapeBand, geometry_spacing
export HorizonTrack, TrackLostError, seed_track, update_track, track_center
export TrackLine, TRACK_FIT_FINDS, track_state, track_position, seeded_track
export fit_track_quadratic, find_count, find_interval, tracked_interior
export real_shape, analytic_shape, fitted_interior, surface_shift
export axis_dispersion, margin_efolds

# Several holes in one case (step B3): the hole, the superposed data, the
# composite interior and its masks, the per-hole profiles, and the builders that
# feed them from the tracks
export HoleSpec, scaled_spec, initial_line, hole_metric, kerr_schild_on_line
export hole_chart, hole_on_line, superposed_holes, holes_data_source
export SuperposedMetric, superposed_kerr_schild, HolesSpec, HoleInteriors
export layer_coordinate, acting_interior, outside_all, HolesMask, AnyMask
export HolesDamping, holes_damping, holes_center, HolesDissipation
export binary_case, head_on_holes, orbiting_holes, orbit_frequency, holes_source,
    check_holes_source, holes_forest
export seed_tracks, holes_interior, holes_source_at, holes_seed_source_at, holes_case_at
export with_case, gauge_consistent_state

# The fitted target (step 8e): the fit's variables, the solid harmonics, the
# samplers, the fit, its sweep and its evaluator
export fit_variables, state_from_fit, real_solid_harmonics, fit_directions
export state_sampler, analytic_sampler, StateSampler, AnalyticSampler
export FitParams, InteriorFit, solve_fit, build_fit, fit_sweep, fit_row_weights
export fit_variables_at, fit_state, fit_residual, fit_valid
export derive_target_bounds, target_cache, fill_target!, refill_target

# The range projection (step 8b): the third and last writer of the state,
# and the validity monitor
export StateBounds, default_bounds, default_gate, check_bounds_gate
export bounds_project, sym_eigen3, state_validity, with_bounds
export BoundsAccounting, take_chunk!, apply_bounds!, gh_stage_limiter!
export validity_rows, validity_and_nonfinite, evolved_nonfinite

# Boundaries: the Dirichlet hook, and the parities of the reflecting faces
export dirichlet, has_outer_face, state_parity, even_parity, state_rotation,
       identity_rotation, state_halfturn, identity_halfturn

# Evolution
export GHProblem, gh_rhs!, gh_dt, max_speed, convergence_rate
export default_simd_width, default_workgroupsize, default_split_rhs
export gh_step_limiter!, paste_interior!

# The time integrator (IMEXRungeKutta's RK4 by block owner, 2026-09-26)
export state_partition, gh_limiter!, gh_integrator, gh_solve, ProblemRef

# The verbs a script that owns the time loop calls (GH-4 of the coupling contract
# with TreeGRRMHD, 2026-11-09): public, not exported, because TreeGRRMHD's verbs
# have the same names and a script loads both packages. `max_speed` is exported
# above; its method `max_speed(p, u, t)` is the speed for `Δt`.
public prepare!, settle!, rhs!, stage_limit!, step_limit!, initial_state!, evolved_sets,
    unify_state!, state_unified, state_deviation
# GH-7's verbs, the regrid and the constraints of a segment (added 2026-12-18), with
# TreeGRRMHD's names; `constraint_norms` is exported above, and this adds a method.
public flags, regrid_pairs, rebuild

# Constraints and the masks their norms take
export AllPoints, is_evolved, adm_constraints_at_node
export gh_constraint!, adm_constraint!, gh_error!
export masked_counts, evolved_volume, masked_norms, constraint_norms, error_norms
export diag_norms, slot_norms, record_norms
export level_constraint_norms

# Refinement: the masked Löhner indicator, its marks and its bounds
export Refinement, lohner, cell_tau, field_scales, field_scale
export gh_tau!, tau_max, gh_indicator!, indicator_flags, refine_flags
export LevelBounds, level_bounds, block_level_bounds, horizon_floor_level
export refinement_buffer, refinement_centroid

# The horizon: TreeAMR's interpolation with the guard, the ADM provider, the
# find (the stopgap `locate_block`/`interpolate`/`interpolate_grad` went
# upstream on 2026-09-26, TreeAMR 0.1.3's M11)
export Horizon, gh_interpolate, gh_interpolate_grad, UnevolvedRegion
export GHADMProvider, gh_adm_provider, find_gh_horizon, horizon_radii
# The common horizon of several holes (step B7)
export CommonHorizon

# Gravitational-wave extraction, through GravitationalWaveExtraction (step B6)
export GHMetricProvider, gh_metric_provider, Extraction, shell_radii

# The driver
export evolve!, check_cfl, forest_levels, horizon_shell, default_relaxation_rate
export fill_fitted_initial!, adapt_fitted_initial_data!
export discrete_gradient_momentum!

# Checkpoint and restart (2026-10-01, on TreeAMR 0.1.4's M9a)
export latest_checkpoint

# SimWatch status files (2026-10-02)
export SimWatchWriter, simwatch_update!, simwatch_finish!, simwatch_document,
    simwatch_history!
export write_simwatch

include("precision.jl")
include("device.jl")
# Running over MPI (2026-10-19): the cross-rank agreements and the analysis
# on rank 0. Generic; what it calls of the files below is resolved at run time.
include("distributed.jl")
include("pointwise.jl")
include("stencils.jl")
include("interior.jl")
# After `interior.jl` (the gate is a radius about the interior's center, and
# its check reads `layer_spacing`) and before `initialdata.jl`, whose
# `GHCase` carries a `StateBounds`. The kernels here read `evolution.jl`'s
# `diag` slots and `point_position`, which are resolved when they compile.
include("bounds.jl")
include("gauge.jl")
include("teukolsky.jl")   # step B5: the Teukolsky wave
# After `interior.jl` and `gauge.jl`, whose layers and profiles it composes, and
# before `initialdata.jl`, whose `GHCase` holds the holes (added in step B3).
include("holes.jl")
include("initialdata.jl")
include("boundaries.jl")
# Before `evolution.jl`, whose kernel evaluates `W` points at a time through it
# (added 2026-10-05).
include("lanes.jl")
include("evolution.jl")
include("split.jl")        # 2027-01-01: the right-hand side as several kernels
include("ball.jl")         # step B5: the cube and the shells
include("admvars.jl")      # 2026-11-05: the vertex metric in ADM variables
# After `evolution.jl` and `bounds.jl`: the integrator couples `gh_rhs!` to
# the two limiters (added 2026-09-26, replacing OrdinaryDiffEq's RK4).
include("stepping.jl")
include("constraints.jl")
# After `constraints.jl` and before `driver.jl`: the indicator dispatches on
# `GHCase` and `GHProblem` and reuses the monitors' scatter-and-fill
# preamble, and the driver is what calls it.
include("refinement.jl")
# After `evolution.jl` (it reads a `GHProblem`'s field set, `q` and
# interior) and before `driver.jl`, which calls it once every `k`-th chunk.
include("horizon.jl")
# After `horizon.jl` (the track is updated from a find, and its geometry's
# leakage is read through TreeAMR's `locate_point`) and before `driver.jl`, which
# builds a geometry from it once per chunk (added in step 8d).
include("tracking.jl")
# After `tracking.jl` (a fit is built on a tracked geometry) and before
# `driver.jl`, which will build one per chunk in step 8e-ii (added in step
# 8e): the fitted target, its samplers and its evaluator.
include("fit.jl")
# After `horizon.jl`, whose interpolation the provider uses, and before
# `checkpoint.jl` and `driver.jl`, which carry the extraction (step B6).
include("extraction.jl")
# After `fit.jl` and `tracking.jl`, whose structs the run state holds, and
# before `driver.jl`, which writes and reads it (added 2026-10-01).
include("checkpoint.jl")
# After `horizon.jl` and `holes.jl` (it locates a surface and reads the holes'
# geometry) and before `driver.jl`, which attempts it at every row (step B7).
include("common.jl")
include("driver.jl")
# SimWatch status files (2026-10-02): host-side, for run scripts.
include("simwatch.jl")

# The lanes' vector builtins, made known to the CPU kernel's compiler each time the
# package is loaded (`lanes.jl`, `register_lane_builtins!`; added 2026-12-16). A
# failure leaves the scalar kernel, not a package that does not load.
function __init__()
    LANE_BUILTINS[] = try
        register_lane_builtins!()
    catch
        false
    end
    return nothing
end

end
