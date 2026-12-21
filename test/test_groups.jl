# The CPU jobs of CI run the test suite in groups, one group per job (`BREEZE_TEST_GROUP=<n>`), so that
# each job finishes well inside the time limit. Without `BREEZE_TEST_GROUP` (locally, and on the GPU
# jobs) every file runs.
#
# Every test file is in exactly one group: `runtests.jl` refuses to run a group otherwise, and
# `julia test/test_groups.jl` (a job of CI) checks it. Add a new test file to the group with the
# least time; the time of each file is in the logs of CI, column "time (s)".

const TEST_GROUPS = Dict(
    "1" => [
        "acoustic_moisture_pressure",
        "adiabatic_balance_set",
        "aerosol_activation",
        "balance_adiabatically",
        "boundary_conditions",
        "bulk_flux_gustiness",
        "closure_implicit_coefficients",
        "closure_kernel_arguments",
        "cloud_microphysics_2M",
        "diagnostics",
        "distributed/open_boundary_seams",
        "distributed/tracer_transport",
        "dynamics",
        "geostrophic_subsidence_forcings",
        "implicit_vertical_advection",
        "instantaneous_precipitation",
        "kinematic_driver",
        "lagrangian_particles",
        "liquid_ice_potential_temperature",
        "mean_solar_zenith_angle",
        "microphysics_relaxation",
        "moist_static_stability",
        "multi_region_atmosphere_model",
        "number_concentration",
        "numerical_radiation_column_round_trip",
        "open_boundary_momentum",
        "p3_condensation",
        "p3_implicit_condensation",
        "p3_lookup_table_reader",
        "p3_number_relaxation_conditioning",
        "p3_process_rate_diagnostics",
        "p3_reference_trace_regressions",
        "parcel_microphysics_coupling",
        "predicted_particle_properties_empirical_parameters",
        "predicted_particle_properties_processes",
        "quality_assurance",
        "reference_states",
        "saturation_adjustment",
        "static_energy_phase_changes",
        "stochastic_rounding",
        "terrain_divergence_damping",
        "terrain_following_latlon",
        "tke_closure_configurations",
        "unit_tests",
        "utils",
        "yin_yang_atmosphere_model",
    ],
    "2" => [
        "acoustic_substepping_components",
        "acoustic_substepping_stability",
        "advection_schemes",
        "anelastic_pressure_solver_analytic",
        "anelastic_pressure_solver_nonhydrostatic",
        "approximate_radiation_updates",
        "atmosphere_model_callbacks",
        "cloud_microphysics_1M_anelastic_saturation",
        "cloud_microphysics_1M_mixed_phase_positivity",
        "cloud_microphysics_1M_warm_ice_deposition",
        "compressible_saturation_adjustment",
        "datetime_clock",
        "dcmip2016_kessler",
        "distributed/acoustic_wave",
        "distributed/bomex",
        "doctests",
        "forcing_and_boundary_conditions",
        "gray_radiative_transfer",
        "kessler_forcing_stability",
        "microphysics_saturation_density",
        "moist_state_conversion",
        "numerical_radiation_rrtmgp_comparison",
        "numerical_radiation_storage",
        "overlying_atmosphere_column",
        "p3_reference_process_routing",
        "p3_subgrid_microphysics",
        "p3_subgrid_supersaturation",
        "per_column_coefficients",
        "per_column_p3_coefficients",
        "piecewise_linear_stretching",
        "post_loop_scalar_tendencies",
        "predicted_particle_properties_integrals",
        "predicted_particle_properties_positivity",
        "runge_kutta_stage_times",
        "sedimentation_thermodynamics",
        "specific_forcing",
        "terrain_following_metrics",
        "terrain_following_reference_state",
        "terrain_following_split_explicit",
        "tke_closure",
        "tke_physics",
        "yin_yang_seam_fluxes",
        "yin_yang_tke_closure",
        "yin_yang_velocity_halos",
    ],
    "3" => [
        "acoustic_substepping_open_boundaries",
        "all_sky_radiative_transfer",
        "atmosphere_model_construction",
        "bulk_microphysics_positivity",
        "cell_advection_timescale",
        "checkpointing",
        "clear_sky_radiative_transfer",
        "cloud_microphysics_1M",
        "distributed/terrain_seams",
        "ecckd_clear_sky_pair",
        "ecckd_radiative_transfer",
        "ecckd_spectral_columns",
        "latitude_longitude_grid",
        "moist_air_buoyancy",
        "multirate_infinitesimal_step",
        "numerical_radiation_all_sky",
        "numerical_radiation_gray_column",
        "numerical_radiation_overlying_atmosphere",
        "output_writers",
        "parcel_dynamics",
        "polynomial_bulk_coefficients",
        "predicted_particle_properties_freezing",
        "predicted_particle_properties_integration",
        "predicted_particle_properties_negligible_cloud",
        "radiation_scheduling",
        "radiation_windows",
        "radiative_surface_properties",
        "reactant/1m_microphysics",
        "reactant/advection_diffusion_ad",
        "reactant/centered_compilation",
        "reactant/correctness",
        "reactant/kernel_math_functions",
        "reactant/kessler_sedimentation_substeps",
        "reactant/lat_lon_compilation",
        "reactant/moisture_initialization",
        "reactant/p3_microphysics",
        "reactant/radiation_schedule",
        "reactant/split_explicit_traced_time_step",
        "reactant/surface_flux_time_series",
        "reactant/tke_closure_gradient",
        "reactant/unit",
        "reactant/weno5",
        "reactant/weno5_bounds01",
        "set_atmosphere_model",
        "set_to_mean_precipitating_microphysics",
        "single_column_mode",
        "solar_zenith_angle",
        "solvers",
        "species_borrowing_roundoff",
        "substepper_rest_state",
        "substepper_structural",
        "temperature_forcing",
        "tke_energy_budget",
        "tracer_dynamics",
        "turbulence_closures",
        "vertical_diffusion",
        "wall_fluxes",
        "yin_yang_conservation",
    ],
    "4" => [
        "held_suarez_forcing",
        "hydrostatic_baroclinic_wave",
        "hydrostatic_captured_time_steps",
        "hydrostatic_closure_budgets",
        "hydrostatic_closure_column_equivalence",
        "hydrostatic_closure_restart",
        "hydrostatic_dynamics",
        "hydrostatic_energy_flux",
        "hydrostatic_energy_ledger",
        "hydrostatic_fct_cancellation",
        "hydrostatic_float64_ledger",
        "hydrostatic_forcing_time_order",
        "hydrostatic_fused_tracer_kernels",
        "hydrostatic_height_coordinate",
        "hydrostatic_held_suarez",
        "hydrostatic_hyperdiffusion",
        "hydrostatic_moist",
        "hydrostatic_moist_column_physics_dispatch",
        "hydrostatic_moist_convex_stages",
        "hydrostatic_moist_turbulence",
        "hydrostatic_moist_walls_and_poles",
        "hydrostatic_pressure_gradient_reference",
        "hydrostatic_pressure_level_aiva",
        "hydrostatic_pressure_level_moist",
        "hydrostatic_rayleigh_sponge",
        "hydrostatic_restart",
        "hydrostatic_spectral_dynamics",
        "hydrostatic_spectral_sigma_one_moment",
        "hydrostatic_split_explicit",
        "hydrostatic_split_explicit_stability",
        "hydrostatic_surface_heating_smoke",
        "hydrostatic_surface_precipitation_flux",
        "hydrostatic_surface_vapor",
        "hydrostatic_tracer_convergence",
        "hydrostatic_vertical_diffusion",
        "hydrostatic_yin_yang_conservation",
        "hydrostatic_yin_yang_convex_fixer",
        "hydrostatic_yin_yang_gravity_wave",
        "hydrostatic_yin_yang_hyperdiffusion",
        "hydrostatic_yin_yang_mixed_phase",
        "hydrostatic_yin_yang_rest",
        "hydrostatic_yin_yang_signed_conservation",
        "hydrostatic_yin_yang_solid_body",
        "pressure_level_discretization",
        "sisl_derivative_skip",
        "sisl_nesc_top_levels",
        "uses_scalar_tendencies",
    ],
)

# The files that are not tests: the setup of other tests, and the MPI scripts launched by `distributed/`.
const NOT_TEST_FILES = ("setup", "per_column_setup", "hydrostatic_test_utils", "hydrostatic_moist_utils",
                        "hydrostatic_yin_yang_utils", "reactant/weno_compilation_setup",
                        "reactant/microphysics_compilation_setup")
is_test_file(name) = !(name in NOT_TEST_FILES) && !startswith(name, "mpi/")

# The names of the test files under `dir`, as `ParallelTestRunner.find_tests` names them.
function test_file_names(dir)
    names = String[]
    for (root, _, files) in walkdir(dir), file in files
        endswith(file, ".jl") && file != "runtests.jl" && file != "test_groups.jl" || continue
        name = replace(joinpath(relpath(root, dir), file[1:end-3]), '\\' => '/')
        name = startswith(name, "./") ? name[3:end] : name
        is_test_file(name) && push!(names, name)
    end
    return sort!(names)
end

# Throw when a test file is in no group or in several, or when a group lists a file that does not exist.
function check_test_groups(dir, groups = TEST_GROUPS)
    names = test_file_names(dir)
    membership = Dict(name => String[] for name in names)
    unknown = String[]
    for (group, tests) in groups, test in tests
        haskey(membership, test) ? push!(membership[test], group) : push!(unknown, "$test (group $group)")
    end
    nowhere = [name for name in names if isempty(membership[name])]
    several = ["$name (groups $(join(sort(membership[name]), ", ")))" for name in names if length(membership[name]) > 1]
    problems = String[]
    isempty(nowhere) || push!(problems, "in no group of test/test_groups.jl: " * join(nowhere, ", "))
    isempty(several) || push!(problems, "in several groups of test/test_groups.jl: " * join(several, ", "))
    isempty(unknown) || push!(problems, "listed in test/test_groups.jl but not a test file: " * join(unknown, ", "))
    isempty(problems) || error(join(problems, "\n"))
    return groups
end

if abspath(PROGRAM_FILE) == @__FILE__
    check_test_groups(@__DIR__)
    for group in sort!(collect(keys(TEST_GROUPS)))
        println("group $group: $(length(TEST_GROUPS[group])) test files")
    end
end
