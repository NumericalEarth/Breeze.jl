#####
##### The column diagnostics of the state, with the vertical mass flux of the spectral mass flux divergence
#####

# The vertical mass flux of continuity from the spectral mass flux divergence D, as
# `_compute_vertical_mass_flux!` of HydrostaticDynamics does from the finite-volume one
@kernel function _compute_spectral_vertical_mass_flux!(ρw, w, grid, B, ρ, D)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)

    ΣD = zero(grid)
    for k in 1:Nz
        @inbounds ΣD += D[i, k]
    end

    @inbounds begin
        ρw[i, j, 1] = zero(grid)
        w[i, j, 1] = zero(grid)

        for k in 1:Nz-1
            ΔB = B[i, j, k] - B[i, j, k+1]
            ρw[i, j, k+1] = ρw[i, j, k] - D[i, k] + ΔB * ΣD
            w[i, j, k+1] = 2 * ρw[i, j, k+1] / (ρ[i, j, k] + ρ[i, j, k+1])
        end

        ρw[i, j, Nz+1] = zero(grid)
        w[i, j, Nz+1] = zero(grid)
    end
end

function AtmosphereModels.compute_auxiliary_dynamics_variables!(model::DrySpectralHydrostaticModel)
    grid = model.grid
    arch = grid.architecture
    dynamics = model.dynamics
    u, v, w = model.velocities
    θ = flux_carried_value(model.formulation)
    cᵖᵈ = model.thermodynamic_constants.dry_air.heat_capacity
    transport = spectral_transport(model)

    validate_dry_state(model)
    check_transport(transport, model.timestepper)

    rediagnose_layer_density!(grid, model, θ)

    launch!(arch, grid, :xy, _compute_geopotential!,
            dynamics.geopotential, grid, dynamics.surface_geopotential,
            θ, dynamics.exner_function, dynamics.interface_exner_function, cᵖᵈ)
    compute_reference_geopotential!(dynamics.pressure_gradient_reference, grid, dynamics, cᵖᵈ)

    compute_spectral_derivatives!(transport, model)

    D = mass_flux_divergence(dynamics.discretization)
    launch!(arch, grid, :xy, _compute_spectral_vertical_mass_flux!,
            dynamics.vertical_mass_flux, w, grid, dynamics.surface_pressure_coefficient, dynamics.density, D)
    set_transport_mass_flux!(transport, model)

    fill_scalar_halos!(grid, (dynamics.geopotential, dynamics.vertical_mass_flux, w))

    compute_hydrostatic_heights!(dynamics.height_coordinate, grid, dynamics, θ, model.thermodynamic_constants)

    return nothing
end

# Moist air: the column diagnostics of `MoistHydrostaticModel` (the density potential temperature θᵨ, the
# geopotential and the depths integrated with it, the fall speed of rain), with the vertical mass flux
# of the spectral mass flux divergence. The potential temperature that the spectral flux carries is the
# liquid-ice one; the geopotential whose gradient is taken is that of θᵨ.
AtmosphereModels.compute_auxiliary_dynamics_variables!(model::MoistSpectralHydrostaticModel) =
    AtmosphereModels.compute_auxiliary_dynamics_variables!(model, true)

# Whether the `update_state!`s without tendencies may leave out the derivative block below (the spectral derivatives,
# the vertical mass flux and `w`, `set_transport_mass_flux!`, their halos). Decided by the types of the transport and
# of the stepper alone: `false` unless a stepper says otherwise for its transport (the SISL stepper with the
# semi-Lagrangian transport and a microphysics that does not read `w`, `steppers/sisl_time_stepping.jl`).
defers_transport_derivatives(transport, timestepper) = false

function AtmosphereModels.compute_auxiliary_dynamics_variables!(model::MoistSpectralHydrostaticModel, compute_tendencies)
    grid = model.grid
    arch = grid.architecture
    dynamics = model.dynamics
    constants = model.thermodynamic_constants
    u, v, w = model.velocities
    χ = flux_carried_value(model.formulation)
    θᵨ = dynamics.moisture.density_potential_temperature
    cᵖᵈ = constants.dry_air.heat_capacity
    g = constants.gravitational_acceleration
    water = hydrostatic_water_fields(model.microphysics, model.microphysical_fields)
    transport = spectral_transport(model)

    check_transport(transport, model.timestepper)

    # θᵨ and the density of a state that did not change since its last diagnosis are left as they are
    # (the check of this `update_state!`, see `compute_auxiliary_thermodynamic_variables!` of moist
    # `HydrostaticDynamics`)
    changed = diagnosis_flag(dynamics.density_stamp)
    generation = last_diagnosis_check(grid, dynamics.density_stamp)
    compute_density_potential_temperature!(θᵨ, model; changed, generation = diagnostics_check(grid, dynamics.density_stamp))
    diagnostics_done!(dynamics.density_stamp)

    # On a pressure-level grid the density is diagnosed with θᵨ, and θᵨ is computed again from the new state
    rediagnose_layer_density!(grid, model, θᵨ, carried_microphysical_densities(model.microphysics, model.microphysical_fields),
                              cell_density_potential_temperature(θᵨ, model); generation)

    launch!(arch, grid, :xy, _compute_geopotential!,
            dynamics.geopotential, grid, dynamics.surface_geopotential,
            θᵨ, dynamics.exner_function, dynamics.interface_exner_function, cᵖᵈ)
    compute_reference_geopotential!(dynamics.pressure_gradient_reference, grid, dynamics, cᵖᵈ)

    # The derivative block. Under SISL with a microphysics that does not read `w`, nothing reads D, ∇Φ, ∇Π, W, ρw or `w`
    # between an `update_state!` without tendencies and the next one with them, which computes them again
    # (STEP_PHYSICS_INVENTORY, "Spectral-derivative readers"). The first step and a restart call it with tendencies.
    derivatives = compute_tendencies || !defers_transport_derivatives(transport, model.timestepper)

    if derivatives
        compute_spectral_derivatives!(transport, model)

        D = mass_flux_divergence(dynamics.discretization)
        launch!(arch, grid, :xy, _compute_spectral_vertical_mass_flux!,
                dynamics.vertical_mass_flux, w, grid, dynamics.surface_pressure_coefficient, dynamics.density, D)
        set_transport_mass_flux!(transport, model)
    end

    isnothing(water.wʳ) ||
        launch!(arch, grid, :xyz, _compute_rain_sedimentation_velocity!,
                water.wʳ, grid, model.microphysics, dynamics.density, water.ρqʳ,
                θᵨ, dynamics.interface_exner_function, dynamics.pressure, model.temperature,
                water.qᵛ, water.qˡ, water.qⁱ, constants, cᵖᵈ, g)

    fill_scalar_halos!(grid, (χ, θᵨ, dynamics.geopotential, water_mass_fractions(model)...))
    derivatives && fill_scalar_halos!(grid, (dynamics.vertical_mass_flux, w))

    # The halos that `update_state!` leaves to the fill of the diagnosed fields on a pressure-level grid
    # (`HydrostaticEquations.deferred_halo_fields`: the Exner function and the tracers)
    deferred = HydrostaticEquations.deferred_halo_fields(grid, model)
    isempty(deferred) || fill_scalar_halos!(grid, deferred, Oceananigans.Models.boundary_condition_args(model)...)

    compute_hydrostatic_heights!(dynamics.height_coordinate, grid, dynamics, θᵨ, constants)

    return nothing
end
