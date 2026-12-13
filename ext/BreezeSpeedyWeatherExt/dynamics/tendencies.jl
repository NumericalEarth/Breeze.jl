#####
##### Tendencies: Breeze has computed the column terms (vertical advection, forcings, physics); the
##### finite-volume horizontal terms vanish on the column grid, and the spectral ones are added here.
#####

@kernel function _add_spectral_tendencies!(Gpˢ, Gρθ, Gu, Gv, grid, u, v, θ, ζ, f, D, Fθ, Eˣ, Eʸ, Πˣ, Πʸ, cᵖᵈ, g)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)

    ΣD = zero(grid)
    @inbounds for k in 1:Nz
        ΣD += D[i, k]
        ζᵃ = ζ[i, k] + f[i, 1]
        Gρθ[i, j, k] -= Fθ[i, k]
        Gu[i, j, k] += ζᵃ * v[i, j, k] - Eˣ[i, k] - cᵖᵈ * θ[i, j, k] * Πˣ[i, k]
        Gv[i, j, k] += - ζᵃ * u[i, j, k] - Eʸ[i, k] - cᵖᵈ * θ[i, j, k] * Πʸ[i, k]
    end

    @inbounds Gpˢ[i, j, 1] = - g * ΣD
end

# The spectral tendencies of the surface pressure, of the thermodynamic density and of the velocities,
# with the transport of the Eulerian scheme: `θᵖ` is the potential temperature of the pressure-gradient
# force, θ in dry air and θᵨ in moist air
add_spectral_dynamics_tendencies!(transport::EulerianSpectralTransport, model, θᵖ) =
    add_spectral_dynamics_tendencies!(transport, model, θᵖ, model.dynamics.discretization.transform)

# Field by field; the batched transform has its own method, which also takes the flux divergences of the
# transported densities out of their tendencies (`add_spectral_scalar_transport!`)
function add_spectral_dynamics_tendencies!(::EulerianSpectralTransport, model, θᵖ, transform)
    grid = model.grid
    op = model.dynamics.discretization
    G = op.grid_scratch
    Gⁿ = model.timestepper.Gⁿ
    u, v, _ = model.velocities
    Gρχ = Gⁿ[thermodynamic_density_name(model.formulation)]
    cᵖᵈ = model.thermodynamic_constants.dry_air.heat_capacity
    g = model.thermodynamic_constants.gravitational_acceleration

    launch!(grid.architecture, grid, :xy, _add_spectral_tendencies!,
            Gⁿ.pˢ, Gρχ, Gⁿ.u, Gⁿ.v, grid, u, v, θᵖ,
            grid_data(G.ζ), op.coriolis_parameter, grid_data(G.D), grid_data(G.Fθ),
            grid_data(G.Eˣ), grid_data(G.Eʸ), grid_data(G.Πˣ), grid_data(G.Πʸ), cᵖᵈ, g)

    return nothing
end

function AtmosphereModels.compute_dynamics_tendency!(model::DrySpectralHydrostaticModel)
    transport = spectral_transport(model)
    θ = flux_carried_value(model.formulation)

    add_spectral_dynamics_tendencies!(transport, model, θ)
    add_spectral_scalar_transport!(transport, model)
    hold_tendency_mass_flux!(transport, model)

    return nothing
end

#####
##### Moist air: the pressure-gradient force with the density potential temperature, the spectral
##### flux form of the water, and the expansion work with the spectral gradient of the Exner function
#####

# `_add_expansion_work!` of `HydrostaticEquations` with the horizontal advection of the Exner
# function from its spectral gradient: ρ DΠ/Dt = ρ (∂ₜΠ + 𝐕·∇Π) + [ρw⁺ (Πᶠ⁺ - Π) + ρw⁻ (Π - Πᶠ⁻)] / Δz,
# with the whole mass flux of continuity: `ρw` and the part `Wⁱ` that the stages leave to the implicit step
# The gradient of the Exner function at a cell: from the pair of its components on the grid (the batched
# transform has a method for its own derivatives)
@inline exner_gradient(i, k, ∇Π::Tuple) = @inbounds (∇Π[1][i, k], ∇Π[2][i, k])
exner_gradient_fields(op) = (grid_data(op.grid_scratch.Πˣ), grid_data(op.grid_scratch.Πʸ))
# Where `compute_spectral_derivatives!(transport, model)` left ∇Π: the dynamics' operator, unless the transport keeps its own
# (SemiLagrangianTransport: the SISL stepper's operator, transport/semilagrangian_transport.jl)
exner_gradient_fields(transport, model) = exner_gradient_fields(model.dynamics.discretization)

@kernel function _add_spectral_expansion_work!(Gρθ, grid, ρ, u, v, ρw, Wⁱ, Π, Πᶠ, pᶠ, B, Gpˢ, θ, T, qᵛ, qˡ, qⁱ,
                                               ∇Π, constants, κ)
    i, j, k = @index(Global, NTuple)
    Πˣ, Πʸ = exner_gradient(i, k, ∇Π)

    @inbounds begin
        Δz = Δzᶜᶜᶜ(i, j, k, grid)
        ∂ₜp⁻ = B[i, j, k] * Gpˢ[i, j, 1]
        ∂ₜp⁺ = B[i, j, k+1] * Gpˢ[i, j, 1]

        Πᵏ = Π[i, j, k]
        Δp = pᶠ[i, j, k] - pᶠ[i, j, k+1]
        ∂ₜΠ = ((Πᶠ[i, j, k] - Πᵏ) * ∂ₜp⁻ + (Πᵏ - Πᶠ[i, j, k+1]) * ∂ₜp⁺) / Δp

        horizontal = u[i, j, k] * Πˣ + v[i, j, k] * Πʸ
        vertical = (ρw[i, j, k+1] + Wⁱ[i, k+1]) * (Πᶠ[i, j, k+1] - Πᵏ) + (ρw[i, j, k] + Wⁱ[i, k]) * (Πᵏ - Πᶠ[i, j, k])
        ρ_DΠDt = ρ[i, j, k] * (∂ₜΠ + horizontal) + vertical / Δz

        q = MoistureMassFractions(qᵛ[i, j, k], qˡ[i, j, k], qⁱ[i, j, k])
        𝒲 = expansion_work_coefficient(θ[i, j, k], T[i, j, k], q, κ, constants)
        Gρθ[i, j, k] += 𝒲 * ρ_DΠDt / (κ * Πᵏ)
    end
end

function AtmosphereModels.compute_dynamics_tendency!(model::MoistSpectralHydrostaticModel)
    grid = model.grid
    arch = grid.architecture
    dynamics = model.dynamics
    op = dynamics.discretization
    Gⁿ = model.timestepper.Gⁿ
    u, v, _ = model.velocities
    θ = flux_carried_value(model.formulation)
    Gρχ = Gⁿ[thermodynamic_density_name(model.formulation)]
    θᵨ = dynamics.moisture.density_potential_temperature
    constants = model.thermodynamic_constants
    cᵖᵈ = constants.dry_air.heat_capacity
    g = constants.gravitational_acceleration
    κ = dry_air_gas_constant(constants) / cᵖᵈ
    water = hydrostatic_water_fields(model.microphysics, model.microphysical_fields)
    transport = spectral_transport(model)

    # The kernel of dry air: the flux divergence is that of the liquid-ice potential temperature,
    # and the potential temperature of its pressure-gradient force is θᵨ
    add_spectral_dynamics_tendencies!(transport, model, θᵨ)

    add_spectral_scalar_transport!(transport, model)

    launch!(arch, grid, :xyz, _add_spectral_expansion_work!,
            Gρχ, grid, dynamics.density, u, v, dynamics.vertical_mass_flux, op.implicit_advection.mass_flux,
            dynamics.exner_function, dynamics.interface_exner_function, dynamics.moisture.interface_pressure,
            dynamics.surface_pressure_coefficient, Gⁿ.pˢ, θ, model.temperature, water.qᵛ, water.qˡ, water.qⁱ,
            exner_gradient_fields(transport, model), constants, κ)

    # As `MoistHydrostaticModel`: a time stepper that transports the scalars itself takes the
    # transport out of their tendencies, then the microphysics of the stages
    leave_scalar_transport_to_stages!(model.timestepper, model)
    add_stage_microphysics!(model.microphysics, model)
    hold_tendency_mass_flux!(transport, model)

    return nothing
end
