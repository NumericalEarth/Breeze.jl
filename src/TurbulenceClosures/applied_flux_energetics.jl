using Oceananigans.Grids: znode
using Oceananigans.Operators: Δzᶜᶜᶠ
using Oceananigans.Models: boundary_condition_args
using SpecialFunctions: erfc

using Oceananigans.BoundaryConditions: BoundaryCondition, Flux, Bottom, total_boundary_flux

@inline bottom_boundary_flux(bc::BoundaryCondition{<:Flux}, i, j, grid, c, args...) =
    total_boundary_flux(bc, Bottom(), i, j, 1, grid, c, args...)

@inline bottom_boundary_flux(bc, i, j, grid, c, args...) = zero(grid)

using Breeze.Thermodynamics: isobaric_saturation_adjustment_factor, mixture_heat_capacity, mixture_gas_constant, exner_exponent,
                             VaporEquivalentExponent, DryExponent

@inline exner_exponent_moisture_derivative(::DryExponent, R̂, ĉᵖ, Rᵈ, Rᵛ, cᵖᵈ, cᵖᵛ) = zero(R̂)
@inline exner_exponent_moisture_derivative(::VaporEquivalentExponent, R̂, ĉᵖ, Rᵈ, Rᵛ, cᵖᵈ, cᵖᵛ) =
    R̂ / ĉᵖ * ((Rᵛ - Rᵈ) / R̂ - (cᵖᵛ - cᵖᵈ) / ĉᵖ)

# θ is the potential temperature density over the continuity density (the dry density on `CompressibleDynamics`);
# the mass fractions are the moisture densities over the total density.
@inline function buoyancy_derivativesᶜᶜᶜ(i, j, k, grid, s)
    @inbounds begin
        ρ = s.ρ[i, j, k]
        θ = s.ρθ[i, j, k] / s.ρᵈ[i, j, k]
        qᵛᵉ = s.qᵛᵉ[i, j, k]
        p = s.p[i, j, k]
    end
    q = grid_moisture_fractions(i, j, k, grid, s.microphysics, ρ, qᵛᵉ, s.microphysical_fields)
    G = buoyancy_specific_volume_derivative(s.dynamics, i, j, k, grid, s, ρ)
    b_θ, b_qᵛ, b_qˡ, b_qⁱ = buoyancy_derivatives(θ, p, q, G, s.constants, s.exner_exponent, s.standard_pressure)
    return b_θ, b_qᵛ, b_qˡ, b_qⁱ, θ, q
end

# The derivative G = ∂b/∂ln α of the buoyancy b with the log of the specific volume α at fixed pressure. Anelastic
# b = g (1 - ρ/ρᵣ) gives G = g ρ/ρᵣ = g - b. On `CompressibleDynamics` the buoyancy of a parcel displaced through a
# hydrostatic environment is g (α - αₑ)/αₑ, so G = g: the reference state of its buoyancy force (if any) cancels
# against the reference pressure gradient and does not enter.
@inline function buoyancy_specific_volume_derivative(dynamics, i, j, k, grid, s, ρ)
    g = s.constants.gravitational_acceleration
    b = AtmosphereModels.buoyancy_forceᶜᶜᶜ(i, j, k, grid, s.dynamics, s.T, s.qᵛᵉ,
                                          s.microphysics, s.microphysical_fields, s.constants) / ρ
    return g - b
end

@inline buoyancy_specific_volume_derivative(::CompressibleDynamics, i, j, k, grid, s, ρ) =
    convert(typeof(ρ), s.constants.gravitational_acceleration)

@inline function buoyancy_derivatives(θ, p, q, G, constants, exner_exponent_formulation, pˢᵗ)
    Rᵈ = dry_air_gas_constant(constants)
    Rᵛ = vapor_gas_constant(constants)
    cᵖᵈ = constants.dry_air.heat_capacity
    cᵖᵛ = constants.vapor.heat_capacity
    cˡ = constants.liquid.heat_capacity
    cⁱ = constants.ice.heat_capacity
    ℒˡ₀ = absolute_zero_latent_heat(constants, constants.liquid)
    ℒⁱ₀ = absolute_zero_latent_heat(constants, constants.ice)

    ĉᵖ = vapor_equivalent_heat_capacity(q, constants)
    R̂ = vapor_equivalent_gas_constant(q, constants)
    κ = exner_exponent(exner_exponent_formulation, q, constants)
    κ′ = exner_exponent_moisture_derivative(exner_exponent_formulation, R̂, ĉᵖ, Rᵈ, Rᵛ, cᵖᵈ, cᵖᵛ)
    ln_p = log(p / pˢᵗ)
    Π = (p / pˢᵗ)^κ

    cᵖᵐ = mixture_heat_capacity(q, constants)
    Rᵐ = mixture_gas_constant(q, constants)
    H = ĉᵖ * Π * θ + ℒˡ₀ * q.liquid + ℒⁱ₀ * q.ice # = cᵖᵐ T
    ∂H∂qᵗ = θ * Π * ((cᵖᵛ - cᵖᵈ) + ĉᵖ * ln_p * κ′)

    b_θ = G * ĉᵖ * Π / H
    b_qᵛ = G * ((Rᵛ - Rᵈ) / Rᵐ + ∂H∂qᵗ / H - (cᵖᵛ - cᵖᵈ) / cᵖᵐ)
    b_qˡ = G * (-Rᵈ / Rᵐ + (∂H∂qᵗ + ℒˡ₀) / H - (cˡ - cᵖᵈ) / cᵖᵐ)
    b_qⁱ = G * (-Rᵈ / Rᵐ + (∂H∂qᵗ + ℒⁱ₀) / H - (cⁱ - cᵖᵈ) / cᵖᵐ)

    return b_θ, b_qᵛ, b_qˡ, b_qⁱ
end

@kernel function _compute_buoyancy_derivatives!(cl, grid, s)
    i, j, k = @index(Global, NTuple)
    b_θ, b_qᵛ, b_qˡ, b_qⁱ, θ, q = buoyancy_derivativesᶜᶜᶜ(i, j, k, grid, s)
    constants = s.constants
    κ = exner_exponent(s.exner_exponent, q, constants)
    Π = (@inbounds(s.p[i, j, k]) / s.standard_pressure)^κ
    ĉᵖ = vapor_equivalent_heat_capacity(q, constants)
    λ, _ = condensate_liquid_fraction(s.phase_equilibrium, @inbounds(s.T[i, j, k]))
    @inbounds begin
        cl.b_θ[i, j, k] = b_θ
        cl.b_qᵛ[i, j, k] = b_qᵛ
        cl.b_qˡ[i, j, k] = b_qˡ
        cl.b_qⁱ[i, j, k] = b_qⁱ
        cl.b_qᶜ[i, j, k] = λ * b_qˡ + (1 - λ) * b_qⁱ
        cl.ĉᵖΠ[i, j, k] = ĉᵖ * Π
    end
end

compute_buoyancy_derivatives!(fields, model) = nothing

function compute_buoyancy_derivatives!(fields::SubgridCloudFields{<:AppliedFluxEnergetics}, model)
    grid = model.grid
    cl = fields.cloud
    launch!(grid.architecture, grid, :xyz, _compute_buoyancy_derivatives!, cl, grid, applied_flux_state(model))
    fill_halo_regions!((cl.b_θ, cl.b_qᵛ, cl.b_qˡ, cl.b_qⁱ, cl.b_qᶜ))
    return nothing
end

@inline applied_buoyancy_conversionᶜᶜᶠ(i, j, k, grid, s, cl, Kᶜ) =
    - @inbounds(Kᶜ[i, j, k]) * applied_stratificationᶜᶜᶠ(i, j, k, grid, s, cl)

@inline function current_moisture_fractionsᶜᶜᶜ(i, j, k, grid, s)
    @inbounds begin
        ρ = s.ρ[i, j, k]
        qᵛᵉ = s.ρqᵛᵉ[i, j, k] / ρ
        qᵛᵉₛ = s.qᵛᵉ[i, j, k]
    end
    q = grid_moisture_fractions(i, j, k, grid, s.microphysics, ρ, qᵛᵉₛ, s.microphysical_fields)
    return MoistureMassFractions(q.vapor + (qᵛᵉ - qᵛᵉₛ), q.liquid, q.ice)
end

@inline function applied_stratificationᶜᶜᶠ(i, j, k, grid, s, cl)
    @inbounds begin
        ρ⁺ = s.ρ[i, j, k]
        ρ⁻ = s.ρ[i, j, k-1]
        θ⁺ = s.ρθ[i, j, k] / s.ρᵈ[i, j, k]
        θ⁻ = s.ρθ[i, j, k-1] / s.ρᵈ[i, j, k-1]
        q⁺ = current_moisture_fractionsᶜᶜᶜ(i, j, k, grid, s)
        q⁻ = current_moisture_fractionsᶜᶜᶜ(i, j, k-1, grid, s)
        Δb = (cl.b_θ[i, j, k] + cl.b_θ[i, j, k-1]) / 2 * (θ⁺ - θ⁻) +
             (cl.b_qᵛ[i, j, k] + cl.b_qᵛ[i, j, k-1]) / 2 * (q⁺.vapor - q⁻.vapor) +
             (cl.b_qˡ[i, j, k] + cl.b_qˡ[i, j, k-1]) / 2 * (q⁺.liquid - q⁻.liquid) +
             (cl.b_qⁱ[i, j, k] + cl.b_qⁱ[i, j, k-1]) / 2 * (q⁺.ice - q⁻.ice)
        return Δb / Δzᶜᶜᶠ(i, j, k, grid)
    end
end

@inline function half_cell_weights(i, j, k, grid, ρ)
    zᶜ = znode(i, j, k, grid, Center(), Center(), Center())
    wˡᵒʷ = ℑzᵃᵃᶠ(i, j, k, grid, ρ) * (zᶜ - znode(i, j, k, grid, Center(), Center(), Face()))
    wᵘᵖ = ℑzᵃᵃᶠ(i, j, k + 1, grid, ρ) * (znode(i, j, k + 1, grid, Center(), Center(), Face()) - zᶜ)
    ρΔz = @inbounds ρ[i, j, k] * Δzᶜᶜᶜ(i, j, k, grid)
    return wˡᵒʷ, wᵘᵖ, ρΔz
end

@inline function interior_conversionsᶜᶜᶜ(i, j, k, grid, s, cl, Kᶜ, Kᵘ, u, v)
    Nz = size(grid, 3)
    FT = grid_float_type(grid)
    kˡᵒʷ = max(k, 2)
    kᵘᵖ = min(k + 1, Nz)
    Bˡᵒʷ = ifelse(k > 1, applied_buoyancy_conversionᶜᶜᶠ(i, j, kˡᵒʷ, grid, s, cl, Kᶜ), zero(FT))
    Bᵘᵖ = ifelse(k < Nz, applied_buoyancy_conversionᶜᶜᶠ(i, j, kᵘᵖ, grid, s, cl, Kᶜ), zero(FT))
    Lˡᵒʷ = ifelse(k > 1, latent_conversionᶜᶜᶠ(i, j, kˡᵒʷ, grid, cl, Kᶜ), zero(FT))
    Lᵘᵖ = ifelse(k < Nz, latent_conversionᶜᶜᶠ(i, j, kᵘᵖ, grid, cl, Kᶜ), zero(FT))
    Pˡᵒʷ = ifelse(k > 1, shear_productionᶜᶜᶠ(i, j, kˡᵒʷ, grid, Kᵘ, u, v), zero(FT))
    Pᵘᵖ = ifelse(k < Nz, shear_productionᶜᶜᶠ(i, j, kᵘᵖ, grid, Kᵘ, u, v), zero(FT))
    wˡᵒʷ, wᵘᵖ, ρΔz = half_cell_weights(i, j, k, grid, s.ρ)
    return (wˡᵒʷ * Bˡᵒʷ + wᵘᵖ * Bᵘᵖ) / ρΔz, (wˡᵒʷ * Pˡᵒʷ + wᵘᵖ * Pᵘᵖ) / ρΔz, (wˡᵒʷ * Lˡᵒʷ + wᵘᵖ * Lᵘᵖ) / ρΔz
end

@inline latent_conversionᶜᶜᶠ(i, j, k, grid, cl, Kᶜ) = @inbounds Kᶜ[i, j, k] * cl.ΔN²ᴸ[i, j, k]

# The conversions of the fluxes through the bottom boundary, in the bottom cell; zero above it, where the boundary
# fluxes are not evaluated
@inline function surface_conversionsᶜᶜᶜ(i, j, k, grid, s, cl, u, v, bottom_bcs, bc_args)
    FT = grid_float_type(grid)
    k == 1 || return zero(FT), zero(FT)
    Jᶿ = bottom_boundary_flux(bottom_bcs.ρθ, i, j, grid, s.ρθ, bc_args...)
    Jᵛ = bottom_boundary_flux(bottom_bcs.ρqᵛᵉ, i, j, grid, s.ρqᵛᵉ, bc_args...)
    𝒯ˣ = bottom_boundary_flux(bottom_bcs.ρu, i, j, grid, s.ρu, bc_args...)
    𝒯ʸ = bottom_boundary_flux(bottom_bcs.ρv, i, j, grid, s.ρv, bc_args...)
    h = znode(i, j, 1, grid, Center(), Center(), Center()) - znode(i, j, 1, grid, Center(), Center(), Face())
    @inbounds begin
        ρΔz = s.ρ[i, j, 1] * Δzᶜᶜᶜ(i, j, 1, grid)
        # The flux of ρθ is ρᵈ w′θ′, that of the vapor ρ w′qᵛ′
        Bˢ = h * (cl.b_θ[i, j, 1] * Jᶿ * (s.ρ[i, j, 1] / s.ρᵈ[i, j, 1]) + cl.b_qᵛ[i, j, 1] * Jᵛ) / ρΔz
        Pˢ = -(u[i, j, 1] * 𝒯ˣ + v[i, j, 1] * 𝒯ʸ) / ρΔz
    end
    return Bˢ, Pˢ
end

@kernel function _compute_applied_flux_conversions!(cl, grid, closure, s, Kᶜ, Kᵘ, u, v, e, bottom_bcs, bc_args)
    i, j, k = @index(Global, NTuple)
    closure_ij = getclosure(i, j, closure)
    B, P, Bᴸ = interior_conversionsᶜᶜᶜ(i, j, k, grid, s, cl, Kᶜ, Kᵘ, u, v)
    Bˢ, Pˢ = surface_conversionsᶜᶜᶜ(i, j, k, grid, s, cl, u, v, bottom_bcs, bc_args)
    B = B + Bˢ + Bᴸ
    @inbounds begin
        cl.B[i, j, k] = B
        cl.Bᴸ[i, j, k] = Bᴸ
        cl.P[i, j, k] = P + Pˢ
        cl.Bˢ[i, j, k] = Bˢ
        cl.Pˢ[i, j, k] = Pˢ
    end
    stratification = latent_stratification(closure_ij.static_stability)
    store_latent_buoyancy_production!(stratification, cl, i, j, k, grid, s, Kᶜ)
    # The part of B the stratification takes implicitly in the TKE solve (none by default): out of the sink rate
    Bᴵ = implicit_latent_conversion(stratification, cl, i, j, k)
    @inbounds begin
        cl.Bᴵ[i, j, k] = Bᴵ
        cl.ωᴮ[i, j, k] = -min(0, B - Bᴵ) / applied_flux_buoyancy_sink_tke(i, j, k, grid, closure_ij, e)
    end
end

# The part of the buoyancy conversion of the start of the stage that a stratification takes implicitly in the TKE
# solve, linearised in the TKE (`_take_stable_conversion!`): none by default
@inline implicit_latent_conversion(stratification, cl, i, j, k) = zero(eltype(cl.B))

# The stratification of the latent correction of a static stability: that of its `CondensateFluxFraction`, or `nothing`
@inline latent_stratification(static_stability) = nothing
@inline latent_stratification(ss::SaturationWeightedStaticStability{<:CondensateFluxFraction}) = ss.fraction.stratification

# The part of the buoyancy production of a cell that the condensate flux carries, for a stratification that stores it
@inline store_latent_buoyancy_production!(stratification, cl, i, j, k, grid, s, Kᶜ) = nothing

# `ρ` is the total density, of the mass fractions and of the TKE density; `ρᵈ` the continuity density (the dry
# density on `CompressibleDynamics`), of the potential temperature density and the momentum.
function applied_flux_state(model)
    ρ = total_density(model.dynamics)
    return (ρ = ρ,
            ρᵈ = continuity_density(model.dynamics),
            ρθ = distribution_potential_temperature_density(model),
            ρqᵛᵉ = model.moisture_density,
            qᵛᵉ = AtmosphereModels.specific_prognostic_moisture(model),
            ρu = model.momentum.ρu,
            ρv = model.momentum.ρv,
            T = model.temperature,
            p = dynamics_pressure(model.dynamics),
            standard_pressure = standard_pressure(model.dynamics),
            exner_exponent = AtmosphereModels.liquid_ice_exner_exponent(model.formulation),
            dynamics = model.dynamics,
            formulation = model.formulation,
            microphysics = model.microphysics,
            microphysical_fields = model.microphysical_fields,
            constants = model.thermodynamic_constants,
            phase_equilibrium = condensate_phase_equilibrium(model.microphysics))
end

function applied_flux_bottom_bcs(model)
    ρθ = distribution_potential_temperature_density(model)
    return (ρθ = ρθ.boundary_conditions.bottom,
            ρqᵛᵉ = model.moisture_density.boundary_conditions.bottom,
            ρu = model.momentum.ρu.boundary_conditions.bottom,
            ρv = model.momentum.ρv.boundary_conditions.bottom)
end

compute_applied_flux_conversions!(fields, closure_fields, closure, model, tracers) = nothing

function compute_applied_flux_conversions!(fields::SubgridCloudFields{<:AppliedFluxEnergetics}, closure_fields, closure, model, tracers)
    grid = model.grid
    arch = grid.architecture
    cl = fields.cloud
    s = applied_flux_state(model)
    u, v = model.velocities.u, model.velocities.v
    launch!(arch, grid, :xyz, _compute_applied_flux_conversions!, cl, grid, closure, s, closure_fields.Kᶜ,
            closure_fields.Kᵘ, u, v, tracers[TKE_NAME], applied_flux_bottom_bcs(model), boundary_condition_args(model))
    return nothing
end

@inline tke_shear_productionᶜᶜᶜ(i, j, k, grid, fields, closure_fields, u, v) =
    shear_production(i, j, k, grid, closure_fields.Kᵘ, u, u, v, v)

@inline tke_shear_productionᶜᶜᶜ(i, j, k, grid, fields::SubgridCloudFields{<:AppliedFluxEnergetics}, closure_fields, u, v) =
    @inbounds fields.cloud.P[i, j, k]

@inline explicit_tke_shear_productionᶜᶜᶜ(i, j, k, grid, fields, closure_fields, u, v, injected) =
    tke_shear_productionᶜᶜᶜ(i, j, k, grid, fields, closure_fields, u, v)

@inline explicit_tke_shear_productionᶜᶜᶜ(i, j, k, grid, fields::SubgridCloudFields{<:AppliedFluxEnergetics}, closure_fields, u, v, injected) =
    explicit_shear_conversion(fields.cloud, i, j, k, injected)

@inline explicit_shear_conversion(cl, i, j, k, injected) = @inbounds ifelse(injected, cl.Pˢ[i, j, k], cl.P[i, j, k])

@inline explicit_tke_buoyancy_production(fields, i, j, k, B, injected) = max(zero(B), B)
@inline explicit_tke_buoyancy_production(fields::SubgridCloudFields{<:AppliedFluxEnergetics}, i, j, k, B, injected) =
    explicit_buoyancy_conversion(fields.cloud, i, j, k, B, injected)

solved_conversions_before_tke_solve(fields, closure, model) = false
solved_conversions_before_tke_solve(::SubgridCloudFields{<:AppliedFluxEnergetics}, closure, model) =
    implicit_stage(closure, model) && AtmosphereModels.closure_prognostics_solved_last(model)

AtmosphereModels.solved_after_thermodynamic_variable(::FlavorOfTKEClosure, name) = name === TKE_NAME
AtmosphereModels.solved_before_other_variables(::FlavorOfTKEClosure, name) = name === TKE_NAME

# Whether the stage solves the TKE first, with the conversions of the state of the start of the stage, and then
# momentum and the scalars at the diffusivities of the solved TKE
tke_solved_first(fields, closure, model) = false
tke_solved_first(::SubgridCloudFields{<:AppliedFluxEnergetics}, closure, model) =
    implicit_stage(closure, model) && AtmosphereModels.closure_prognostics_solved_first(model)

@inline function squared_increment(i, j, k, grid, ρu, ρu⁻)
    @inbounds δ = ρu[i, j, k] - ρu⁻[i, j, k]
    return δ * δ
end

@inline function implicit_momentum_dissipationᶜᶜᶜ(i, j, k, grid, s, cl, Δt)
    δ² = ℑxᶜᵃᵃ(i, j, k, grid, squared_increment, s.ρu, cl.ρu⁻) + ℑyᵃᶜᵃ(i, j, k, grid, squared_increment, s.ρv, cl.ρv⁻)
    ρᵢ = @inbounds s.ρᵈ[i, j, k]
    return δ² / (ρᵢ * ρᵢ) / (2 * Δt)
end

@inline function latent_buoyancy_derivativesᶜᶜᶠ(i, j, k, cl)
    @inbounds begin
        bᶜᵛ = (cl.b_qᶜ[i, j, k] + cl.b_qᶜ[i, j, k-1] - cl.b_qᵛ[i, j, k] - cl.b_qᵛ[i, j, k-1]) / 2
        bⁱᵛ = (cl.b_qⁱ[i, j, k] + cl.b_qⁱ[i, j, k-1] - cl.b_qᵛ[i, j, k] - cl.b_qᵛ[i, j, k-1]) / 2
        bˡᵛ = (cl.b_qˡ[i, j, k] + cl.b_qˡ[i, j, k-1] - cl.b_qᵛ[i, j, k] - cl.b_qᵛ[i, j, k-1]) / 2
    end
    return bᶜᵛ, bⁱᵛ, bˡᵛ
end

@inline function solved_latent_conversionᶜᶜᶠ(i, j, k, grid, stratification, s, cl, Kᶜ, qʷ, θʷ)
    @inbounds begin
        θ⁺ = θʷ[i, j, k]
        θ⁻ = θʷ[i, j, k-1]
        qʷ⁺ = qʷ[i, j, k]
        qʷ⁻ = qʷ[i, j, k-1]
        qᶜ⁺ = distributed_condensateᶜᶜᶜ(i, j, k, grid, s)
        qᶜ⁻ = distributed_condensateᶜᶜᶜ(i, j, k-1, grid, s)
        Δz = Δzᶜᶜᶠ(i, j, k, grid)
        ∂z_s = (cl.c_q[i, j, k] * (qʷ⁺ - qʷ⁻) - cl.c_θ[i, j, k] * (θ⁺ - θ⁻)) / Δz
        ∂z_sⁱ = (cl.c_qⁱ[i, j, k] * (qʷ⁺ - qʷ⁻) - cl.c_θⁱ[i, j, k] * (θ⁺ - θ⁻)) / Δz
        ∂z_qᶜ = (qᶜ⁺ - qᶜ⁻) / Δz
        bᶜᵛ, bⁱᵛ, bˡᵛ = latent_buoyancy_derivativesᶜᶜᶠ(i, j, k, cl)
        condensate = bᶜᵛ * solved_condensate_stratification(stratification, cl, i, j, k, ∂z_qᶜ, ∂z_s)
        outside = - bⁱᵛ * cl.ηⁱ[i, j, k] * ∂z_sⁱ - bˡᵛ * cl.ηʷⁱ[i, j, k] * ∂z_s
        return Kᶜ[i, j, k] * (condensate + outside)
    end
end

# The condensate part of the solved latent conversion of a face, over b_qᶜ - b_qᵛ: the share η of the response of the
# distributed condensate over an eddy time times the departure of its gradient from that of the condensate flux
@inline solved_condensate_stratification(stratification, cl, i, j, k, ∂z_qᶜ, ∂z_s) =
    @inbounds cl.η[i, j, k] * ∂z_qᶜ - cl.aᴺ[i, j, k] * ∂z_s

@inline function solved_latent_conversionᶜᶜᶜ(i, j, k, grid, stratification, s, cl, Kᶜ, qʷ, θʷ)
    Nz = size(grid, 3)
    FT = grid_float_type(grid)
    Lˡᵒʷ = ifelse(k > 1, solved_latent_conversionᶜᶜᶠ(i, j, max(k, 2), grid, stratification, s, cl, Kᶜ, qʷ, θʷ), zero(FT))
    Lᵘᵖ = ifelse(k < Nz, solved_latent_conversionᶜᶜᶠ(i, j, min(k + 1, Nz), grid, stratification, s, cl, Kᶜ, qʷ, θʷ), zero(FT))
    wˡᵒʷ, wᵘᵖ, ρΔz = half_cell_weights(i, j, k, grid, s.ρ)
    return (wˡᵒʷ * Lˡᵒʷ + wᵘᵖ * Lᵘᵖ) / ρΔz
end

# The conversions of the solved fluxes, from the state the solves of momentum and of the scalars produced, given to
# the TKE before its solve. The positive part B⁺ of the buoyancy conversion is a source. The negative part B⁻, the
# work of the diffusivities against a stable stratification, is a sink of the TKE that the diffusivities make
# proportional to e, with the rate -B⁻ / e; it is taken in backward Euler, e ← e / (1 - Δt B⁻ / e), so the TKE pays
#
#     e - e / (1 - Δt B⁻ / e) = e x / (e + x),   x = -Δt B⁻ ≥ 0,
#
# which is -Δt B⁻ as Δt → 0 and never more than e, however large -Δt B⁻ / e is. Taken explicitly, the sink would
# overshoot e wherever -Δt B⁻ / e > 1 / (1 + Δt ω) (ω the dissipation rate), and the TKE of a stable layer would flip
# from step to step. What the TKE does not pay of -Δt B⁻ the internal energy pays (`_correct_tke_to_solved_conversions!`),
# so that the energy closes. The sink is the solved conversion's, so the solve itself keeps only the dissipation rate.
# A stratification that transports the distributed water itself has done so before (`closure_before_implicit_solve!`),
# so the buoyancy conversion is that of the fluxes it applied: their work enters with the solved conversions.
@kernel function _give_solved_conversions!(ρe, Lᵉ, cl, grid, closure, s, Kᶜ, Kᵘ, u, v)
    i, j, k = @index(Global, NTuple)
    closure_ij = getclosure(i, j, closure)
    θʷ, qʷ, _ = distributed_water(s, grid)
    Bᵖ, Pᵖ, _ = interior_conversionsᶜᶜᶜ(i, j, k, grid, s, cl, Kᶜ, Kᵘ, u, v)
    Δt = @inbounds cl.stage_time_step[1, 1, 1]
    Dᵘ = implicit_momentum_dissipationᶜᶜᶜ(i, j, k, grid, s, cl, Δt)
    stratification = latent_stratification(closure_ij.static_stability)
    Bᴸⁱ = solved_latent_conversionᶜᶜᶜ(i, j, k, grid, stratification, s, cl, Kᶜ, qʷ, θʷ)
    # With the work of a transport of the distributed water that preceded this solve (`transport_distributed_water!`)
    # The part of the conversion the stratification takes implicitly in the TKE (zero by default): linearised in the
    # TKE that carries the diffusivity, Bᴵ(e) ≈ Bᴵ + J (e - eⁿ), J = ∂Bᴵ/∂e = Bᴵ / (2 ū²) for Bᴵ ∝ Kᶜ ∝ ū
    Bᴵ = implicit_latent_conversionᶜᶜᶜ(i, j, k, grid, stratification, s, cl, Kᶜ, qʷ, θʷ)
    Bˢᵒˡ = with_transport_work(Bᵖ + Bᴸⁱ - Bᴵ, distributed_water_transport_work(stratification, cl, i, j, k))
    Pⁱ = Pᵖ + Dᵘ
    Bⁱ = max(Bˢᵒˡ, zero(Bᵖ))
    x = -Δt * min(Bˢᵒˡ, zero(Bᵖ))
    ℂᴾ = shear_production_fraction(closure_ij.stability_functions)
    active = !inactive_cell(i, j, k, grid)
    J = implicit_conversion_rate(Bᴵ, i, j, k, grid, closure_ij, ρe, s.ρ)
    @inbounds begin
        ρᵢ = s.ρ[i, j, k]
        e = ρe[i, j, k] / ρᵢ
        paid = ifelse(e > 0, e * x / (e + x), zero(e))
        ω = cl.ωᴰ[i, j, k] # the dissipation rate of the evaluation of the closure
        cl.Pⁱ[i, j, k] = Pⁱ
        cl.Bⁱ[i, j, k] = Bⁱ + Bᴵ
        cl.Bᴸⁱ[i, j, k] = Bᴸⁱ
        cl.Bⁱ⁻[i, j, k] = -paid / Δt * active
        cl.ωᴮ[i, j, k] = 0
        cl.Jᴵeⁿ[i, j, k] = J * e * active
        Lᵉ[i, j, k] = (J - ω) * active
        ρe[i, j, k] += ρᵢ * (Δt * (ℂᴾ * Pⁱ + Bⁱ + (Bᴵ - J * e)) - paid) * active
    end
end

# The conversion a stratification takes implicitly in the TKE solve (`_give_solved_conversions!`): none by default
@inline implicit_latent_conversionᶜᶜᶜ(i, j, k, grid, stratification, s, cl, Kᶜ, qʷ, θʷ) = zero(grid_float_type(grid))

# Its rate J = ∂Bᴵ/∂e: Bᴵ is carried by Kᶜ ∝ ū (the turbulent velocity of the faces), so J = Bᴵ / (2 ū²), with ū² the
# half-cell mean of the faces' u² that the buoyancy sink rate divides by (`applied_flux_buoyancy_sink_tke`)
@inline function implicit_conversion_rate(Bᴵ, i, j, k, grid, closure, ρe, ρ)
    ū² = applied_flux_buoyancy_sink_tke(i, j, k, grid, closure, SpecificValue(ρe, ρ))
    turbulent = ū² > 0
    return ifelse(turbulent, Bᴵ / (2 * ifelse(turbulent, ū², one(ū²))), zero(Bᴵ))
end

function give_solved_conversions!(closure_fields, closure, model)
    grid = model.grid
    cl = closure_fields.subgrid_cloud.cloud
    s = applied_flux_state(model)
    fill_halo_regions!((model.momentum.ρu, model.momentum.ρv))
    u = XFaceVelocity(model.momentum.ρu, s.ρᵈ, grid)
    v = YFaceVelocity(model.momentum.ρv, s.ρᵈ, grid)
    launch!(grid.architecture, grid, :xyz, _give_solved_conversions!, model.tracers[TKE_NAME], closure_fields.Lᵉ, cl, grid,
            closure, s, closure_fields.Kᶜ, closure_fields.Kᵘ, u, v)
    return nothing
end

# Not injected: the positive part of B outside its implicit part Bᴵ, and Bᴵ (whose linearisation the solve completes,
# `_take_stable_conversion!`)
@inline explicit_buoyancy_conversion(cl, i, j, k, B, injected) =
    @inbounds ifelse(injected, max(cl.Bˢ[i, j, k], zero(B)), max(B - cl.Bᴵ[i, j, k], zero(B)) + cl.Bᴵ[i, j, k])

@inline stage_state_conversion(cl, i, j, k, injected) =
    @inbounds cl.Pˢ[i, j, k] + cl.Bˢ[i, j, k] + ifelse(injected, zero(cl.Bᴸ[i, j, k]), cl.Bᴸ[i, j, k])

#####
##### The TKE of the buoyancy sink rate
#####

@inline buoyancy_sink_tke(i, j, k, grid, fields, closure, e) = @inbounds max(e[i, j, k], closure.minimum_tke)

@inline buoyancy_sink_tke(i, j, k, grid, ::SubgridCloudFields{<:AppliedFluxEnergetics}, closure, e) =
    applied_flux_buoyancy_sink_tke(i, j, k, grid, closure, e)

@inline squared_turbulent_velocityᶜᶜᶠ(i, j, k, grid, closure, e) = ℑzᵃᵃᶠ(i, j, k, grid, turbulent_velocityᶜᶜᶜ, closure, e)^2

# The buoyancy conversion of a cell is the half-cell sum of those of its faces, -Kᶜ N², whose diffusivities
# Kᶜ = 𝕊ᶜ ℓ u carry the TKE through the turbulent velocity u of the faces. The sink rate ωᴮ = -B⁻ / ū² of the
# evaluation of the closure divides by the same half-cell sum of u², so that ωᴮ = 𝕊ᶜ ℓ N² / u for one face: of the
# order of N wherever the mixing length is the buoyancy length u / N, however small e is. (The vertically implicit
# stages take the solved conversion in backward Euler instead, `_give_solved_conversions!`.)
@inline function applied_flux_buoyancy_sink_tke(i, j, k, grid, closure, e)
    FT = grid_float_type(grid)
    Nz = size(grid, 3)
    zᶜ = znode(i, j, k, grid, Center(), Center(), Center())
    wˡᵒʷ = ifelse(k > 1, zᶜ - znode(i, j, k, grid, Center(), Center(), Face()), zero(FT))
    wᵘᵖ = ifelse(k < Nz, znode(i, j, k + 1, grid, Center(), Center(), Face()) - zᶜ, zero(FT))
    u²ˡᵒʷ = squared_turbulent_velocityᶜᶜᶠ(i, j, max(k, 2), grid, closure, e)
    u²ᵘᵖ = squared_turbulent_velocityᶜᶜᶠ(i, j, min(k + 1, Nz), grid, closure, e)
    w = wˡᵒʷ + wᵘᵖ
    one_level = w == 0
    ū² = (wˡᵒʷ * u²ˡᵒʷ + wᵘᵖ * u²ᵘᵖ) / ifelse(one_level, one(FT), w)
    return ifelse(one_level, turbulent_velocityᶜᶜᶜ(i, j, k, grid, closure, e)^2, ū²)
end

const ImplicitAppliedFluxFields = SubgridCloudFields{<:AppliedFluxEnergetics}

@inline store_dissipation_rate!(fields::SubgridCloudFields{<:AppliedFluxEnergetics}, i, j, k, ω) = @inbounds fields.cloud.ωᴰ[i, j, k] = ω

implicit_stage(closure, model) =
    time_discretization(closure) isa VerticallyImplicitTimeDiscretization && !isnothing(model.timestepper.implicit_solver)

implicit_stage(closure::TKEClosureArray, model) = implicit_stage(first(closure), model)

@inline function squared_combination_increment(i, j, k, grid, ρu, Gρu, ρu⁰, Δt)
    @inbounds δ = ρu[i, j, k] + Δt * Gρu[i, j, k] - ρu⁰[i, j, k]
    return δ * δ
end

# The momentum is per continuity density ρᵈ, the kinetic energy per volume ρ u² / 2 of the total density ρ
@kernel function _stage_combination_kinetic_energy!(K, grid, ρu, ρv, Gρu, Gρv, ρu⁰, ρv⁰, ρ, ρᵈ, Δt, α)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        δ² = ℑxᶜᵃᵃ(i, j, k, grid, squared_combination_increment, ρu, Gρu, ρu⁰, Δt) +
             ℑyᵃᶜᵃ(i, j, k, grid, squared_combination_increment, ρv, Gρv, ρv⁰, Δt)
        K[i, j, k] = α * (1 - α) * δ² / (2 * ρᵈ[i, j, k]) * (ρ[i, j, k] / ρᵈ[i, j, k]) * !inactive_cell(i, j, k, grid)
    end
end

function AtmosphereModels.closure_before_stage_combination!(closure_fields::TKEClosureFields{<:Any, <:Any, <:Any, <:Any, <:Any, <:ImplicitAppliedFluxFields},
                                                             closure::FlavorOfTKEClosure, model, Δt, α)
    implicit_stage(closure, model) || return nothing
    fill!(closure_fields.subgrid_cloud.cloud.stage_time_step, α * Δt)
    grid = model.grid
    U⁰ = model.timestepper.U⁰
    Gⁿ = model.timestepper.Gⁿ
    ρu, ρv = model.momentum.ρu, model.momentum.ρv
    fill_halo_regions!((ρu, ρv, Gⁿ.ρu, Gⁿ.ρv, U⁰.ρu, U⁰.ρv))
    launch!(grid.architecture, grid, :xyz, _stage_combination_kinetic_energy!, closure_fields.subgrid_cloud.cloud.stage_combination,
            grid, ρu, ρv, Gⁿ.ρu, Gⁿ.ρv, U⁰.ρu, U⁰.ρv, total_density(model.dynamics), continuity_density(model.dynamics), Δt, α)
    return nothing
end

function AtmosphereModels.build_closure_stage_storage(::TKEClosureFields{<:Any, <:Any, <:Any, <:Any, <:Any, <:ImplicitAppliedFluxFields},
                                                      closure, grid, stages)
    exchange = ntuple(_ -> CenterField(grid), stages)
    momentum = ntuple(_ -> (ρu = XFaceField(grid), ρv = YFaceField(grid)), stages - 1)
    return (; exchange, recombined_exchange = CenterField(grid), momentum)
end

@kernel function _store_stage_exchange!(x, cl, injected)
    i, j, k = @index(Global, NTuple)
    @inbounds x[i, j, k] = stage_state_conversion(cl, i, j, k, injected) -
                           explicit_shear_conversion(cl, i, j, k, injected) -
                           explicit_buoyancy_conversion(cl, i, j, k, cl.B[i, j, k], injected)
end

@inline weighted_sum(i, j, k, x::Tuple{Any}, b::Tuple{Any}) = @inbounds b[1] * x[1][i, j, k]
@inline weighted_sum(i, j, k, x::Tuple, b::Tuple) =
    @inbounds b[1] * x[1][i, j, k] + weighted_sum(i, j, k, Base.tail(x), Base.tail(b))

@kernel function _recombine_stage_exchange!(X, x, b)
    i, j, k = @index(Global, NTuple)
    @inbounds X[i, j, k] = weighted_sum(i, j, k, x, b)
end

@inline weighted_squared_differences(i, j, k, u, ::Tuple{}, ::Tuple{}) = zero(eltype(u))
@inline function weighted_squared_differences(i, j, k, u, U::Tuple, w::Tuple)
    @inbounds δ = u[i, j, k] - U[1][i, j, k]
    return w[1] * δ * δ + weighted_squared_differences(i, j, k, u, Base.tail(U), Base.tail(w))
end

@inline pairwise_squared_differences(i, j, k, grid, U::Tuple{Any}, w::Tuple{Any}) = zero(grid)
@inline pairwise_squared_differences(i, j, k, grid, U::Tuple, w::Tuple) =
    w[1] * weighted_squared_differences(i, j, k, U[1], Base.tail(U), Base.tail(w)) +
    pairwise_squared_differences(i, j, k, grid, Base.tail(U), Base.tail(w))

@kernel function _stage_recombination_kinetic_energy!(K, grid, ρu, ρv, w, ρ, ρᵈ)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        δ² = ℑxᶜᵃᵃ(i, j, k, grid, pairwise_squared_differences, ρu, w) +
             ℑyᵃᶜᵃ(i, j, k, grid, pairwise_squared_differences, ρv, w)
        K[i, j, k] = δ² / (2 * ρᵈ[i, j, k]) * (ρ[i, j, k] / ρᵈ[i, j, k]) * !inactive_cell(i, j, k, grid)
    end
end

function AtmosphereModels.closure_before_stage_combination!(closure_fields::TKEClosureFields{<:Any, <:Any, <:Any, <:Any, <:Any, <:ImplicitAppliedFluxFields},
                                                             closure::FlavorOfTKEClosure, model, Δt,
                                                             recombination::AtmosphereModels.StageRecombination)
    implicit_stage(closure, model) || return nothing
    fill!(closure_fields.subgrid_cloud.cloud.stage_time_step, Δt)
    grid = model.grid
    arch = grid.architecture
    cl = closure_fields.subgrid_cloud.cloud
    storage = recombination.storage
    i = recombination.stage

    launch!(arch, grid, :xyz, _store_stage_exchange!, storage.exchange[i], cl, solved_conversions_before_tke_solve(closure_fields.subgrid_cloud, closure, model))
    launch!(arch, grid, :xyz, _recombine_stage_exchange!, storage.recombined_exchange,
            storage.exchange[1:i], recombination.tendency_weights)

    ρu, ρv = model.momentum.ρu, model.momentum.ρv
    ρuⁿ, ρvⁿ = recombination.step_start_state.ρu, recombination.step_start_state.ρv
    fill_halo_regions!((ρu, ρv, ρuⁿ, ρvⁿ))
    if i > 1
        parent(storage.momentum[i-1].ρu) .= parent(ρu)
        parent(storage.momentum[i-1].ρv) .= parent(ρv)
    end
    ρus = (ρuⁿ, ntuple(j -> storage.momentum[j].ρu, i - 1)...)
    ρvs = (ρvⁿ, ntuple(j -> storage.momentum[j].ρv, i - 1)...)
    launch!(arch, grid, :xyz, _stage_recombination_kinetic_energy!, cl.stage_combination, grid, ρus, ρvs,
            recombination.state_weights, total_density(model.dynamics), continuity_density(model.dynamics))
    return nothing
end

# A stage that starts from the state of the step alone (`SingleStateRecombination`) recombines nothing: the
# recombined exchange is the stage's own, and the kinetic energy of the recombination of states is zero
function AtmosphereModels.closure_before_stage_combination!(closure_fields::TKEClosureFields{<:Any, <:Any, <:Any, <:Any, <:Any, <:ImplicitAppliedFluxFields},
                                                             closure::FlavorOfTKEClosure, model, Δt,
                                                             recombination::AtmosphereModels.SingleStateRecombination)
    implicit_stage(closure, model) || return nothing
    cl = closure_fields.subgrid_cloud.cloud
    fill!(cl.stage_time_step, Δt)
    grid = model.grid
    injected = solved_conversions_before_tke_solve(closure_fields.subgrid_cloud, closure, model)
    launch!(grid.architecture, grid, :xyz, _store_stage_exchange!, recombination.storage.recombined_exchange, cl, injected)
    fill!(cl.stage_combination, 0)
    return nothing
end

@inline net_stage_conversion(::Nothing, i, j, k, converted, given, solved) = converted - given
@inline net_stage_conversion(X, i, j, k, converted, given, solved) = @inbounds solved + X[i, j, k]

recombined_stage_exchange(::Nothing) = nothing
recombined_stage_exchange(storage) = storage.recombined_exchange

# Of the storage of a tuple of closures, that of the member that keeps a recombined exchange
recombined_stage_exchange(::Tuple{}) = nothing
recombined_stage_exchange(storages::Tuple) = first_recombined_exchange(recombined_stage_exchange(first(storages)), Base.tail(storages))
first_recombined_exchange(::Nothing, storages) = recombined_stage_exchange(storages)
first_recombined_exchange(exchange, storages) = exchange

function AtmosphereModels.closure_before_implicit_solve!(closure_fields::TKEClosureFields{<:Any, <:Any, <:Any, <:Any, <:Any, <:ImplicitAppliedFluxFields},
                                                          closure::FlavorOfTKEClosure, model, name)
    implicit_stage(closure, model) || return nothing
    cl = closure_fields.subgrid_cloud.cloud
    name === :ρu && (interior(cl.ρu⁻) .= interior(model.momentum.ρu); fill_halo_regions!(cl.ρu⁻))
    name === :ρv && (interior(cl.ρv⁻) .= interior(model.momentum.ρv); fill_halo_regions!(cl.ρv⁻))
    pre = closure_fields.subgrid_cloud.presolve
    name ∈ keys(pre) && (parent(pre[name]) .= parent(Oceananigans.prognostic_fields(model)[name]))
    if name === TKE_NAME && solved_conversions_before_tke_solve(closure_fields.subgrid_cloud, closure, model)
        # The TKE is solved last: the distributed water is transported from the state the solves of the scalars and of
        # the thermodynamic variable produced, before the TKE takes the conversions of that state
        transport_distributed_water!(latent_stratification(closure_static_stability(closure)), closure_fields, closure, model,
                                     cl.stage_time_step)
        give_solved_conversions!(closure_fields, closure, model)
    end
    name === TKE_NAME && tke_solved_first(closure_fields.subgrid_cloud, closure, model) &&
        take_stable_conversion!(closure_fields, closure, model)
    return nothing
end

# The TKE solved first in a stage takes the buoyancy conversion of the start of the stage: its positive part in the
# stage tendency, and its negative part B⁻ in backward Euler, as the sink of the solved conversions
# (`_give_solved_conversions!`): the TKE pays e x / (e + x), x = -Δt B⁻. The solve keeps the dissipation rate alone.
# With an implicit part Bᴵ of B (`implicit_latent_conversion`), linearised in the TKE that carries the diffusivity,
# Bᴵ(e) ≈ Bᴵ + J (e - eⁿ), J = Bᴵ / (2 ū²) (Bᴵ ∝ Kᶜ ∝ ū): the tendency gave Bᴵ, the TKE pays J eⁿ here and the solve
# takes J e (Lᵉ = J - ω); the internal energy pays the TKE's gain J (e - eⁿ) beyond Bᴵ (Jᴵeⁿ, with -J e from Lᵉ)
@kernel function _take_stable_conversion!(ρe, Lᵉ, cl, grid, ρ, closure)
    i, j, k = @index(Global, NTuple)
    active = !inactive_cell(i, j, k, grid)
    J = implicit_conversion_rate(@inbounds(cl.Bᴵ[i, j, k]), i, j, k, grid, getclosure(i, j, closure), ρe, ρ)
    @inbounds begin
        Δt = cl.stage_time_step[1, 1, 1]
        x = -Δt * min(cl.B[i, j, k] - cl.Bᴵ[i, j, k], zero(Δt))
        ρᵢ = ρ[i, j, k]
        e = ρe[i, j, k] / ρᵢ
        paid = ifelse(e > 0, e * x / (e + x), zero(e))
        cl.Bⁱ⁻[i, j, k] = -paid / Δt * active
        cl.ωᴮ[i, j, k] = 0
        cl.Jᴵeⁿ[i, j, k] = J * e * active
        Lᵉ[i, j, k] = (J - cl.ωᴰ[i, j, k]) * active
        ρe[i, j, k] -= ρᵢ * (paid + Δt * J * e) * active
    end
end

function take_stable_conversion!(closure_fields, closure, model)
    grid = model.grid
    launch!(grid.architecture, grid, :xyz, _take_stable_conversion!, model.tracers[TKE_NAME], closure_fields.Lᵉ,
            closure_fields.subgrid_cloud.cloud, grid, total_density(model.dynamics), closure)
    return nothing
end

# The diffusivities of the solves of momentum and the scalars are those of the solved TKE: the mixing length and
# the diffusivities Kᵘ, Kᶜ = 𝕊 ℓ √e evaluated again at the TKE the stage just solved for (the static stability and
# the shear of the start of the stage). Their conversions, formed after the solves from the fluxes the solves
# applied, differ from the conversions the TKE took by O(Δt); the internal energy takes the difference
# (`_correct_tke_to_solved_conversions!`), so that the energy closes.
function AtmosphereModels.closure_after_first_solves!(closure_fields::TKEClosureFields{<:Any, <:Any, <:Any, <:Any, <:Any, <:ImplicitAppliedFluxFields},
                                                      closure::FlavorOfTKEClosure, model, Δt)
    tke_solved_first(closure_fields.subgrid_cloud, closure, model) || return nothing
    ρe = model.tracers[TKE_NAME]
    fill_halo_regions!(ρe)
    tracers = NamedTuple{(TKE_NAME,)}((SpecificValue(ρe, total_density(model.dynamics)),))
    compute_mixing_length_and_diffusivities!(closure_fields, closure, model, tracers, :xyz)
    fill_halo_regions!(closure_fields)
    return nothing
end

# The TKE density is per total density ρ, the potential temperature density per continuity density ρᵈ
@kernel function _heat_by_implicit_dissipation!(ρθ, cl, grid, Lᵉ, ρe, ρ, ρᵈ, Δt)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        ρᵢ = ρ[i, j, k]
        e = ρe[i, j, k] / ρᵢ
        ε = (-Lᵉ[i, j, k] - cl.ωᴮ[i, j, k]) * e + cl.Jᴵeⁿ[i, j, k]
        cl.ε[i, j, k] = ε
        ρθ[i, j, k] += Δt * ρᵈ[i, j, k] * ε / cl.ĉᵖΠ[i, j, k] * !inactive_cell(i, j, k, grid)
    end
end

function AtmosphereModels.closure_before_thermodynamic_solve!(closure_fields::TKEClosureFields{<:Any, <:Any, <:Any, <:Any, <:Any, <:ImplicitAppliedFluxFields},
                                                               closure::FlavorOfTKEClosure, model, Δt)
    implicit_stage(closure, model) || return nothing
    fields = closure_fields.subgrid_cloud
    grid = model.grid
    ρθ = distribution_potential_temperature_density(model)
    solved_conversions_before_tke_solve(fields, closure, model) ||
        launch!(grid.architecture, grid, :xyz, _heat_by_implicit_dissipation!, ρθ,
                fields.cloud, grid, closure_fields.Lᵉ, model.tracers[TKE_NAME], total_density(model.dynamics),
                continuity_density(model.dynamics), Δt)
    name = AtmosphereModels.thermodynamic_density_name(model.formulation)
    name ∈ keys(fields.presolve) && (parent(fields.presolve[name]) .= parent(ρθ))
    return nothing
end

# The terms of the stage energy budget, where the subgrid cloud fields store them (`stage_energy_budget`)
@inline store_stage_energy_budget!(::Nothing, cl, i, j, k, Pᵖ, Bᵖ, given, stage_state, shortfall) = nothing

@inline function store_stage_energy_budget!(budget, cl, i, j, k, Pᵖ, Bᵖ, given, stage_state, shortfall)
    @inbounds begin
        budget.Pᵖ[i, j, k] = Pᵖ
        budget.Bᵖ[i, j, k] = Bᵖ
        budget.given[i, j, k] = given
        budget.stage_b_θ[i, j, k] = cl.b_θ[i, j, k]
        budget.stage_b_qᵛ[i, j, k] = cl.b_qᵛ[i, j, k]
        budget.stage_b_qˡ[i, j, k] = cl.b_qˡ[i, j, k]
        budget.stage_b_qⁱ[i, j, k] = cl.b_qⁱ[i, j, k]
        budget.stage_surface[i, j, k] = stage_state
        budget.shortfall[i, j, k] = shortfall
    end
    return nothing
end

@kernel function _correct_tke_to_solved_conversions!(ρe, cl, budget, grid, closure, s, Kᶜ, Kᵘ, u, v, Lᵉ, Δt, X, injected, solved_first)
    i, j, k = @index(Global, NTuple)
    Bᵖ, Pᵖ, _ = interior_conversionsᶜᶜᶜ(i, j, k, grid, s, cl, Kᶜ, Kᵘ, u, v)
    Wᵗ = distributed_water_transport_work(latent_stratification(getclosure(i, j, closure).static_stability), cl, i, j, k)
    @inbounds begin
        ρᵢ = s.ρ[i, j, k]
        e = ρe[i, j, k] / ρᵢ
        Dᵘ = implicit_momentum_dissipationᶜᶜᶜ(i, j, k, grid, s, cl, Δt)
        B = cl.B[i, j, k]
        Pⁱ = ifelse(injected, cl.Pⁱ[i, j, k], zero(e))
        Bⁱ = ifelse(injected, cl.Bⁱ[i, j, k], zero(e))
        Bᴸⁱ = ifelse(injected, cl.Bᴸⁱ[i, j, k], zero(e))
        Pᵉ = explicit_shear_conversion(cl, i, j, k, injected)
        Bᵉ = explicit_buoyancy_conversion(cl, i, j, k, B, injected)
        given = Pᵉ + Pⁱ + Bᵉ + Bⁱ - cl.ωᴮ[i, j, k] * e
        stage_state = stage_state_conversion(cl, i, j, k, injected)
        converted = with_transport_work(Pᵖ + Dᵘ + Bᵖ + Bᴸⁱ + stage_state, Wᵗ)
        # with an implicit conversion (J ≠ 0, `_give_solved_conversions!`) the TKE gained J (e - eⁿ) beyond Bᴵ: the internal
        # energy pays it, -J e of the dissipation of the solve and +J eⁿ here
        ε = (-Lᵉ[i, j, k] - cl.ωᴮ[i, j, k]) * e + ifelse(injected, cl.Jᴵeⁿ[i, j, k], zero(e))
        ℂᴾ = shear_production_fraction(getclosure(i, j, closure).stability_functions)
        cl.Bᴸⁱ[i, j, k] = Bᴸⁱ
        active = !inactive_cell(i, j, k, grid)
        # The negative solved buoyancy conversion B⁻, of which the TKE paid Bⁱ⁻ before its solve: it is not given
        # again, and the internal energy pays what the TKE did not, Bⁱ⁻ - B⁻ ≥ 0
        B⁻ = ifelse(injected, with_transport_work(Bᵖ + Bᴸⁱ, Wᵗ) - Bⁱ, zero(e))
        unpaid = ifelse(injected, cl.Bⁱ⁻[i, j, k] - B⁻, zero(e))
        net = net_stage_conversion(X, i, j, k, converted, given,
                                   with_transport_work(Pᵖ + Dᵘ - Pⁱ + Bᵖ + Bᴸⁱ - Bⁱ + cl.ωᴮ[i, j, k] * e, Wᵗ)) - B⁻
        # Solved first, the TKE keeps what it took of the conversions of the start of the stage; the internal energy
        # takes their difference from the conversions of the solves, net - Bⁱ⁻
        unpaid = ifelse(solved_first, cl.Bⁱ⁻[i, j, k] - net, unpaid)
        net = ifelse(solved_first, zero(net), net)
        ρe⁺ = ρe[i, j, k] + (Δt * ρᵢ * net + cl.stage_combination[i, j, k]) * active
        ρe⁺′ = ifelse(ρe⁺ < 0, min(ρe[i, j, k], zero(ρe⁺)), ρe⁺)
        shortfall = ρe⁺′ - ρe⁺ + Δt * ρᵢ * unpaid * active # energy the TKE did not pay
        ρe[i, j, k] = ρe⁺′
        store_stage_energy_budget!(budget, cl, i, j, k, Pᵖ + Dᵘ, Bᵖ, Pᵉ + Bᵉ + (1 - ℂᴾ) * Pⁱ, stage_state, shortfall)
        heating = ifelse(injected, Δt * ρᵢ * (ε + (1 - ℂᴾ) * Pⁱ - Bᴸⁱ), zero(e))
        cl.ε[i, j, k] = ifelse(injected, ε, cl.ε[i, j, k])
        # heating and shortfall are energies per volume; the potential temperature density is per ρᵈ
        cl.after_solves_ρθ[i, j, k] = (heating - shortfall) * (s.ρᵈ[i, j, k] / ρᵢ) / cl.ĉᵖΠ[i, j, k] * active
    end
end

@kernel function _apply_after_solves_heating!(ρθ, cl)
    i, j, k = @index(Global, NTuple)
    @inbounds ρθ[i, j, k] += cl.after_solves_ρθ[i, j, k]
end

# The vertical transport of the distributed water qʷ = qᵛ + qᶜˡ by a stratification that transports it itself, in
# place of the downgradient fluxes of vapor and cloud liquid of the solves (see `tracer_diffusivity_field`), from the
# state the solves produced; `nothing` for a stratification that does not. It follows the solves of the scalars and of
# the thermodynamic variable: after every solve of a stage that solves the TKE first, and just before the solve of the
# TKE of a stage that solves it last, whose solved conversions then hold the work of the transport. `Δt` is the time
# step of the stage, a number or the stored `stage_time_step` (see `time_step_value`).
transport_distributed_water!(stratification, closure_fields, closure, model, Δt) = nothing

# The time step of a stage inside a kernel, from a number or from the field that stores it
@inline time_step_value(Δt::Number) = Δt
@inline time_step_value(Δt) = @inbounds Δt[1, 1, 1]

# The work of that transport beyond the work of the downgradient fluxes of the solved state, in a cell
@inline distributed_water_transport_work(stratification, cl, i, j, k) = nothing

@inline with_transport_work(conversion, ::Nothing) = conversion
@inline with_transport_work(conversion, work) = conversion + work

function AtmosphereModels.closure_after_implicit_solves!(closure_fields::TKEClosureFields{<:Any, <:Any, <:Any, <:Any, <:Any, <:ImplicitAppliedFluxFields},
                                                          closure::FlavorOfTKEClosure, model, Δt)
    solved_conversions_before_tke_solve(closure_fields.subgrid_cloud, closure, model) ||
        transport_distributed_water!(latent_stratification(closure_static_stability(closure)), closure_fields, closure, model, Δt)
    implicit_stage(closure, model) || return nothing
    grid = model.grid
    cl = closure_fields.subgrid_cloud.cloud
    s = applied_flux_state(model)
    ρ = s.ρ
    fill_halo_regions!((model.momentum.ρu, model.momentum.ρv))
    u = XFaceVelocity(model.momentum.ρu, s.ρᵈ, grid)
    v = YFaceVelocity(model.momentum.ρv, s.ρᵈ, grid)
    launch!(grid.architecture, grid, :xyz, _correct_tke_to_solved_conversions!, model.tracers[TKE_NAME], cl,
            closure_fields.subgrid_cloud.budget, grid, closure, s,
            closure_fields.Kᶜ, closure_fields.Kᵘ, u, v, closure_fields.Lᵉ, Δt,
            recombined_stage_exchange(AtmosphereModels.closure_stage_storage(model.timestepper)),
            solved_conversions_before_tke_solve(closure_fields.subgrid_cloud, closure, model),
            tke_solved_first(closure_fields.subgrid_cloud, closure, model))
    launch!(grid.architecture, grid, :xyz, _apply_after_solves_heating!, s.ρθ, cl)
    return nothing
end

@kernel function _add_dissipative_heating!(Gρθ, grid, closure_fields, ρe, ρ, ρᵈ)
    i, j, k = @index(Global, NTuple)
    cl = closure_fields.subgrid_cloud.cloud
    @inbounds begin
        ρᵢ = ρ[i, j, k]
        e = ρe[i, j, k] / ρᵢ
        ε = (-closure_fields.Lᵉ[i, j, k] - cl.ωᴮ[i, j, k]) * e
        Gρθ[i, j, k] += ρᵈ[i, j, k] * ε / cl.ĉᵖΠ[i, j, k] * !inactive_cell(i, j, k, grid)
    end
end

add_dissipative_heating!(Gⁿ, fields, closure_fields, closure, model) = nothing

function add_dissipative_heating!(Gⁿ, fields::SubgridCloudFields{<:AppliedFluxEnergetics}, closure_fields, closure, model)
    implicit_stage(closure, model) && return nothing
    grid = model.grid
    name = AtmosphereModels.thermodynamic_density_name(model.formulation)
    launch!(grid.architecture, grid, :xyz, _add_dissipative_heating!, Gⁿ[name], grid, closure_fields,
            model.tracers[TKE_NAME], total_density(model.dynamics), continuity_density(model.dynamics))
    return nothing
end

add_shear_production_heating!(Gⁿ, stability_functions, fields, closure_fields, closure, model) = nothing

@kernel function _add_shear_production_heating!(Gρθ, grid, closure, cl, ρ, injected)
    i, j, k = @index(Global, NTuple)
    closure_ij = getclosure(i, j, closure)
    ℂᴾ = shear_production_fraction(closure_ij.stability_functions)
    P = explicit_shear_conversion(cl, i, j, k, injected)
    @inbounds Gρθ[i, j, k] += ρ[i, j, k] * (1 - ℂᴾ) * P / cl.ĉᵖΠ[i, j, k] * !inactive_cell(i, j, k, grid)
end

function add_shear_production_heating!(Gⁿ, ::ColumnStabilityDamping, fields::SubgridCloudFields{<:AppliedFluxEnergetics},
                                       closure_fields, closure, model)
    grid = model.grid
    name = AtmosphereModels.thermodynamic_density_name(model.formulation)
    launch!(grid.architecture, grid, :xyz, _add_shear_production_heating!, Gⁿ[name], grid, closure, fields.cloud,
            continuity_density(model.dynamics), solved_conversions_before_tke_solve(fields, closure, model))
    return nothing
end

@inline function distributed_condensateᶜᶜᶜ(i, j, k, grid, s)
    @inbounds begin
        ρ = s.ρ[i, j, k]
        qᵛᵉ = s.ρqᵛᵉ[i, j, k] / ρ
    end
    q = grid_moisture_fractions(i, j, k, grid, s.microphysics, ρ, qᵛᵉ, s.microphysical_fields)
    return distributed_condensate(cloud_liquid_density(s.microphysical_fields), i, j, k, ρ, q)
end

@inline distributed_condensate(::Nothing, i, j, k, ρ, q) = q.liquid + q.ice
@inline distributed_condensate(ρqᶜˡ, i, j, k, ρ, q) = @inbounds ρqᶜˡ[i, j, k] / ρ

@inline function cell_saturation_linearization(thermodynamics, i, j, k, grid, s, θʷ)
    @inbounds begin
        ρ = s.ρ[i, j, k]
        T = s.T[i, j, k]
        p = s.p[i, j, k]
        qᵛᵉ = s.ρqᵛᵉ[i, j, k] / ρ
    end
    q = grid_moisture_fractions(i, j, k, grid, s.microphysics, ρ, qᵛᵉ, s.microphysical_fields)
    return saturation_linearization(thermodynamics, T, p, q, θʷ, s.exner_exponent, s.standard_pressure)
end

@inline function saturation_linearization(thermodynamics, T, p, q, θʷ, exner_exponent_formulation, pˢᵗ)
    constants = thermodynamics.constants
    equilibrium = thermodynamics.phase_equilibrium
    Rᵈ = dry_air_gas_constant(constants)
    Rᵛ = vapor_gas_constant(constants)
    cᵖᵈ = constants.dry_air.heat_capacity
    cᵖᵛ = constants.vapor.heat_capacity
    Rᵐ = mixture_gas_constant(q, constants)
    cᵖᵐ = mixture_heat_capacity(q, constants)
    ĉᵖ = vapor_equivalent_heat_capacity(q, constants)
    R̂ = vapor_equivalent_gas_constant(q, constants)
    κ = exner_exponent(exner_exponent_formulation, q, constants)
    κ′ = exner_exponent_moisture_derivative(exner_exponent_formulation, R̂, ĉᵖ, Rᵈ, Rᵛ, cᵖᵈ, cᵖᵛ)
    ln_p = log(p / pˢᵗ)
    Π = (p / pˢᵗ)^κ

    qᵛ⁺ = saturation_specific_humidity(T, p / (Rᵐ * T), constants, saturation_surface(equilibrium, T))
    ℒ, log_slope = condensate_latent_heat_and_log_slope(equilibrium, constants, T)
    ∂qᵛ⁺∂T = qᵛ⁺ * log_slope
    B = θʷ * Π * ((cᵖᵛ - cᵖᵈ) + ĉᵖ * ln_p * κ′) - (cᵖᵛ - cᵖᵈ) * T
    D = isobaric_saturation_adjustment_factor(qᵛ⁺, ℒ, log_slope, q, constants)
    v_q = 1 - qᵛ⁺ * (Rᵛ - Rᵈ) / Rᵐ - ∂qᵛ⁺∂T * B / cᵖᵐ
    v_θ = ∂qᵛ⁺∂T * ĉᵖ * Π / cᵖᵐ
    return (; qᵛ⁺, v_q, v_θ, D)
end

@inline function saturated_condensate_coefficients(thermodynamics, i, j, k, grid, s, θʷ)
    lin = cell_saturation_linearization(thermodynamics, i, j, k, grid, s, θʷ)
    return lin.v_q / lin.D, lin.v_θ / lin.D
end

@inline function vapor_excess_coefficients(thermodynamics, i, j, k, grid, s, θʷ)
    lin = cell_saturation_linearization(thermodynamics, i, j, k, grid, s, θʷ)
    return lin.v_q, lin.v_θ
end

@inline function mean_potential_liquid(thermodynamics, i, j, k, grid, s, θʷ, qʷ)
    lin = cell_saturation_linearization(thermodynamics, i, j, k, grid, s, θʷ)
    qᶜ = distributed_condensateᶜᶜᶜ(i, j, k, grid, s)
    return qᶜ + (qʷ - qᶜ - lin.qᵛ⁺) / lin.D
end

@inline function cell_phase_relaxation_rates(i, j, k, grid, s)
    @inbounds begin
        ρ = s.ρ[i, j, k]
        qᵛᵉ = s.qᵛᵉ[i, j, k]
    end
    q = grid_moisture_fractions(i, j, k, grid, s.microphysics, ρ, qᵛᵉ, s.microphysical_fields)
    𝒰 = AtmosphereModels.diagnose_thermodynamic_state(i, j, k, grid, s.formulation, s.dynamics, q)
    return AtmosphereModels.phase_relaxation_rates(i, j, k, grid, s.microphysics, s.microphysical_fields, 𝒰, s.constants)
end

#####
##### The cell thermodynamics that depend on the state alone, stored once per evaluation of the closure fields
#####

# The saturation linearisations and the phase relaxation rates of a cell read the model state and the distributed
# water, which do not change within one evaluation of the closure fields. They are stored at the centers at the start
# of the evaluation, over the columns the evaluation reaches, and every pass of the latent correction and of the
# moments outside the distribution reads them.
@kernel function _store_cell_saturation_thermodynamics!(cl, grid, s)
    i, j, k = @index(Global, NTuple)
    θʷ, _, thermodynamics = distributed_water(s, grid)
    θ = @inbounds θʷ[i, j, k]
    c_q, c_θ = saturated_condensate_coefficients(thermodynamics, i, j, k, grid, s, θ)
    linⁱ = cell_saturation_linearization(ice_saturation_thermodynamics(thermodynamics), i, j, k, grid, s, θ)
    ω = cell_phase_relaxation_rates(i, j, k, grid, s)
    @inbounds begin
        cl.cell_c_q[i, j, k] = c_q
        cl.cell_c_θ[i, j, k] = c_θ
        cl.cell_vⁱ_q[i, j, k] = linⁱ.v_q
        cl.cell_vⁱ_θ[i, j, k] = linⁱ.v_θ
        cl.cell_Dⁱ[i, j, k] = linⁱ.D
        cl.cell_ωˡ[i, j, k] = ω.ωˡ
        cl.cell_ωᵈⁱ[i, j, k] = ω.ωᵈⁱ
        cl.cell_ωʷⁱ[i, j, k] = ω.ωʷⁱ
    end
end

store_cell_saturation_thermodynamics!(fields, model, parameters) = nothing

function store_cell_saturation_thermodynamics!(fields::SubgridCloudFields{<:AppliedFluxEnergetics}, model, parameters)
    grid = model.grid
    launch!(grid.architecture, grid, parameters, _store_cell_saturation_thermodynamics!, fields.cloud, grid,
            applied_flux_state(model))
    return nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The saturated condensate coefficients `(c_q, c_θ)` of cell `(i, j, k)` over the phase of the distributed water, as
`saturated_condensate_coefficients` gives them at the cell's state, read from the subgrid cloud fields `cl`
(stored once per evaluation of the closure fields).
"""
@inline stored_saturated_condensate_coefficients(cl, i, j, k) = @inbounds (cl.cell_c_q[i, j, k], cl.cell_c_θ[i, j, k])

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The saturated condensate coefficients `(c_qⁱ, c_θⁱ)` of cell `(i, j, k)` over ice, as `saturated_condensate_coefficients`
of `ice_saturation_thermodynamics` gives them, read from the subgrid cloud fields `cl`.
"""
@inline function stored_ice_saturated_condensate_coefficients(cl, i, j, k)
    @inbounds Dⁱ = cl.cell_Dⁱ[i, j, k]
    return @inbounds (cl.cell_vⁱ_q[i, j, k] / Dⁱ, cl.cell_vⁱ_θ[i, j, k] / Dⁱ)
end

# The vapor excess coefficients over ice `(vⁱ_q, vⁱ_θ)` of a cell (`vapor_excess_coefficients`), stored
@inline stored_ice_vapor_excess_coefficients(cl, i, j, k) = @inbounds (cl.cell_vⁱ_q[i, j, k], cl.cell_vⁱ_θ[i, j, k])

# The phase relaxation rates `(; ωˡ, ωᵈⁱ, ωʷⁱ)` of a cell (`cell_phase_relaxation_rates`), stored
@inline stored_phase_relaxation_rates(cl, i, j, k) =
    @inbounds (; ωˡ = cl.cell_ωˡ[i, j, k], ωᵈⁱ = cl.cell_ωᵈⁱ[i, j, k], ωʷⁱ = cl.cell_ωʷⁱ[i, j, k])

@inline function condensing_fraction(x)
    FT = typeof(x)
    small = x < convert(FT, 1e-3)
    xˢ = ifelse(small, one(FT), x)
    return ifelse(small, x * (1 / convert(FT, 2) - x * (1 / convert(FT, 6) - x / 24)), 1 + expm1(-xˢ) / xˢ)
end

@inline saturated_response_sharesᶜᶜᶠ(::Val{true}, tₑ, aʷ, i, j, k, grid, s) = (one(tₑ), zero(tₑ), zero(tₑ))

# The rates of the cells of face k computed from the state, or read from the subgrid cloud fields `cl` that store them
@inline saturated_response_sharesᶜᶜᶠ(::Val{false}, tₑ, aʷ, i, j, k, grid, s) =
    saturated_response_shares(tₑ, aʷ, cell_phase_relaxation_rates(i, j, k, grid, s), cell_phase_relaxation_rates(i, j, k-1, grid, s))

@inline saturated_response_sharesᶜᶜᶠ(::Val{true}, tₑ, aʷ, i, j, k, grid, s, cl) = (one(tₑ), zero(tₑ), zero(tₑ))

@inline saturated_response_sharesᶜᶜᶠ(::Val{false}, tₑ, aʷ, i, j, k, grid, s, cl) =
    saturated_response_shares(tₑ, aʷ, stored_phase_relaxation_rates(cl, i, j, k), stored_phase_relaxation_rates(cl, i, j, k-1))

@inline function saturated_response_shares(tₑ, aʷ, above, below)
    ωˡ = (above.ωˡ + below.ωˡ) / 2
    ωⁱ = (above.ωᵈⁱ + below.ωᵈⁱ) / 2
    ωʷⁱ = (above.ωʷⁱ + below.ωʷⁱ) / 2
    ω⁺ = ωˡ + ωⁱ + ωʷⁱ
    ω⁻ = ωⁱ + ωʷⁱ
    FT = typeof(ω⁺)
    η⁺ = condensing_fraction(tₑ * ω⁺)
    η⁻ = condensing_fraction(tₑ * ω⁻)
    share(ω, total, fallback) = ifelse(total > 0, ω / ifelse(total > 0, total, one(FT)), fallback)
    η = share(ωˡ, ω⁺, one(FT)) * η⁺
    ηⁱ = aʷ * share(ωⁱ, ω⁺, zero(FT)) * η⁺ + (1 - aʷ) * share(ωⁱ, ω⁻, zero(FT)) * η⁻
    ηʷⁱ = aʷ * share(ωʷⁱ, ω⁺, zero(FT)) * η⁺ + (1 - aʷ) * share(ωʷⁱ, ω⁻, zero(FT)) * η⁻
    return η, ηⁱ, ηʷⁱ
end

@inline function center_condensate_flux_fraction(i, j, k, cl)
    @inbounds begin
        μ₁ = cl.μ₁[i, j, k]
        μ₂ = cl.μ₂[i, j, k]
        σ₁ = cl.σ₁[i, j, k]
        σ₂ = cl.σ₂[i, j, k]
        q = component_water_cap(cl.qᵗ₁[i, j, k], cl.qᵗ₂[i, j, k])
    end
    return (saturated_share_of_segment(μ₁, μ₂, σ₁, q) + saturated_share_of_segment(μ₁, μ₂, σ₂, q)) / 2
end

# The water that caps the excess of the segment between two components: their mean water. The excess of a parcel is
# at most its water (qᵛ⁺ ≥ 0), so the condensate is the excess clamped to [0, q]: none without water (2026-12-18)
@inline component_water_cap(qᵗ₁, qᵗ₂) = max((qᵗ₁ + qᵗ₂) / 2, zero(qᵗ₁))

# The mean of the derivative of the capped condensate, Φ(μ / σ) - Φ((μ - q) / σ) ∈ [0, 1], between the two means
@inline function saturated_share_of_segment(μ₁, μ₂, σ, q)
    FT = typeof(μ₁)
    Δμ = μ₁ - μ₂
    resolved = abs(Δμ) > sqrt(eps(FT)) * (abs(μ₁) + abs(μ₂) + σ)
    G₁ = component_saturated_excess(μ₁, σ) - component_saturated_excess(μ₁ - q, σ)
    G₂ = component_saturated_excess(μ₂, σ) - component_saturated_excess(μ₂ - q, σ)
    secant = (G₁ - G₂) / ifelse(resolved, Δμ, one(FT))
    μ̄ = (μ₁ + μ₂) / 2
    return ifelse(resolved, secant, component_saturated_fraction(μ̄, σ) - component_saturated_fraction(μ̄ - q, σ))
end

# Without a cap (the share of an excess unbounded above)
@inline function saturated_share_of_segment(μ₁, μ₂, σ)
    FT = typeof(μ₁)
    Δμ = μ₁ - μ₂
    resolved = abs(Δμ) > sqrt(eps(FT)) * (abs(μ₁) + abs(μ₂) + σ)
    secant = (component_saturated_excess(μ₁, σ) - component_saturated_excess(μ₂, σ)) / ifelse(resolved, Δμ, one(FT))
    return ifelse(resolved, secant, component_saturated_fraction((μ₁ + μ₂) / 2, σ))
end

@inline function component_saturated_excess(μ, σ)
    FT = typeof(μ)
    z = standard_score(μ, zero(FT), σ)
    Φ = erfc(-z / sqrt(FT(2))) / 2
    φ = exp(-z * z / 2) / sqrt(2 * FT(π))
    return μ * Φ + σ * φ
end

@inline component_saturated_fraction(μ, σ) = erfc(-standard_score(μ, zero(μ), σ) / sqrt(2 * one(μ))) / 2

# The condensate flux fraction aʷ of face k, the mean of those of the components of its two cells
@inline face_condensate_flux_fraction(stratification, i, j, k, cl) =
    (center_condensate_flux_fraction(i, j, k, cl) + center_condensate_flux_fraction(i, j, k-1, cl)) / 2

@inline function face_eddy_time(i, j, k, grid, closure_ij, closure_fields, velocities, e)
    ℓ = @inbounds closure_fields.ℓᵐ[i, j, k]
    u = ℑzᵃᵃᶠ(i, j, k, grid, turbulent_velocityᶜᶜᶜ, closure_ij, e)
    𝕊ᴰ = dissipation_stability_functionᶜᶜᶠ(i, j, k, grid, closure_ij, velocities, closure_fields.N², e, closure_fields.ℓᵐ)
    return ℓ / (𝕊ᴰ * u)
end

@inline function latent_correctionᶜᶜᶠ(stratification, i, j, k, grid, closure_ij, closure_fields, velocities, s, qʷ, θʷ, e, thermodynamics, cl,
                                      aʷ)
    @inbounds begin
        θ⁺ = θʷ[i, j, k]
        θ⁻ = θʷ[i, j, k-1]
        qʷ⁺ = qʷ[i, j, k]
        qʷ⁻ = qʷ[i, j, k-1]
        Δz = Δzᶜᶜᶠ(i, j, k, grid)
        c_q⁺, c_θ⁺ = stored_saturated_condensate_coefficients(cl, i, j, k)
        c_q⁻, c_θ⁻ = stored_saturated_condensate_coefficients(cl, i, j, k-1)
        c_qⁱ⁺, c_θⁱ⁺ = stored_ice_saturated_condensate_coefficients(cl, i, j, k)
        c_qⁱ⁻, c_θⁱ⁻ = stored_ice_saturated_condensate_coefficients(cl, i, j, k-1)
        c_q = (c_q⁺ + c_q⁻) / 2
        c_θ = (c_θ⁺ + c_θ⁻) / 2
        c_qⁱ = (c_qⁱ⁺ + c_qⁱ⁻) / 2
        c_θⁱ = (c_θⁱ⁺ + c_θⁱ⁻) / 2
        ∂z_s = (c_q * (qʷ⁺ - qʷ⁻) - c_θ * (θ⁺ - θ⁻)) / Δz
        ∂z_sⁱ = (c_qⁱ * (qʷ⁺ - qʷ⁻) - c_θⁱ * (θ⁺ - θ⁻)) / Δz
        Δqᶜ = distributed_condensateᶜᶜᶜ(i, j, k, grid, s) - distributed_condensateᶜᶜᶜ(i, j, k-1, grid, s)
        ∂z_qᶜ = Δqᶜ / Δz
        bᵛ = cl.b_qᵛ[i, j, k] + cl.b_qᵛ[i, j, k-1]
        bᶜᵛ = condensate_buoyancy_derivativeᶜᶜᶠ(i, j, k, cl)
        bⁱᵛ = (cl.b_qⁱ[i, j, k] + cl.b_qⁱ[i, j, k-1] - bᵛ) / 2
        bˡᵛ = (cl.b_qˡ[i, j, k] + cl.b_qˡ[i, j, k-1] - bᵛ) / 2
    end
    tₑ = face_eddy_time(i, j, k, grid, closure_ij, closure_fields, velocities, e)
    instantaneous = Val(AtmosphereModels.instantaneous_phase_relaxation(s.microphysics))
    η, ηⁱ, ηʷⁱ = saturated_response_sharesᶜᶜᶠ(instantaneous, tₑ, aʷ, i, j, k, grid, s, cl)
    ΔN²ᴸ = η * bᶜᵛ * (∂z_qᶜ - aʷ * ∂z_s) - ηⁱ * bⁱᵛ * ∂z_sⁱ - ηʷⁱ * bˡᵛ * ∂z_s
    return (; ΔN²ᴸ, η, ηⁱ, ηʷⁱ, aᴺ = η * aʷ, c_q, c_θ, c_qⁱ, c_θⁱ)
end

@inline function store_latent_correction!(stratification, cl, i, j, k, interior, aʷ, L)
    FT = typeof(L.ΔN²ᴸ)
    @inbounds begin
        cl.aʷ[i, j, k] = ifelse(interior, aʷ, zero(FT))
        cl.aᴺ[i, j, k] = ifelse(interior, L.aᴺ, zero(FT))
        cl.c_θ[i, j, k] = ifelse(interior, L.c_θ, zero(FT))
        cl.c_q[i, j, k] = ifelse(interior, L.c_q, zero(FT))
        cl.c_θⁱ[i, j, k] = ifelse(interior, L.c_θⁱ, zero(FT))
        cl.c_qⁱ[i, j, k] = ifelse(interior, L.c_qⁱ, zero(FT))
        cl.η[i, j, k] = ifelse(interior, L.η, zero(FT))
        cl.ηⁱ[i, j, k] = ifelse(interior, L.ηⁱ, zero(FT))
        cl.ηʷⁱ[i, j, k] = ifelse(interior, L.ηʷⁱ, zero(FT))
        cl.ΔN²ᴸ[i, j, k] = ifelse(interior, L.ΔN²ᴸ, zero(FT))
    end
    return nothing
end

# The latent correction of the faces from the stored components of the distribution, at the static stability and the
# mixing length the closure fields hold
@kernel function _compute_latent_correction!(grid, closure, closure_fields, velocities, s, e)
    i, j, k = @index(Global, NTuple)
    closure_ij = getclosure(i, j, closure)
    cl = closure_fields.subgrid_cloud.cloud
    θʷ, qʷ, thermodynamics = distributed_water(s, grid)
    kₛ = max(k, 2)
    stratification = latent_stratification(closure_ij.static_stability)
    aʷ = face_condensate_flux_fraction(stratification, i, j, kₛ, cl)
    L = latent_correctionᶜᶜᶠ(stratification, i, j, kₛ, grid, closure_ij, closure_fields, velocities, s, qʷ, θʷ, e, thermodynamics,
                             cl, aʷ)
    store_latent_correction!(stratification, cl, i, j, k, k > 1, aʷ, L)
end

@inline function condensate_buoyancy_derivativeᶜᶜᶠ(i, j, k, cl)
    @inbounds begin
        bᵛ = cl.b_qᵛ[i, j, k] + cl.b_qᵛ[i, j, k-1]
        return (cl.b_qᶜ[i, j, k] + cl.b_qᶜ[i, j, k-1] - bᵛ) / 2
    end
end

# The static stability of the mixing length from that of the applied fluxes, N², for the stratification of the latent
# correction: N² itself unless the stratification gives the mixing length its own
@inline condensate_flux_length_stratification(stratification, N², cl, i, j, k) = N²

# The static stability of the applied fluxes with their latent correction, and that of the mixing length
@kernel function _latent_corrected_stability!(N², N²ℓ, grid, closure, cl, s)
    i, j, k = @index(Global, NTuple)
    closure_ij = getclosure(i, j, closure)
    kₛ = max(k, 2)
    @inbounds begin
        N²ᵇ = applied_stratificationᶜᶜᶠ(i, j, kₛ, grid, s, cl)
        N²ᵉ = N²ᵇ - cl.ΔN²ᴸ[i, j, kₛ]
        N²⁰ = N²[i, j, k]
        bᶜᵛ = condensate_buoyancy_derivativeᶜᶜᶠ(i, j, kₛ, cl)
        Δqᶜ = distributed_condensateᶜᶜᶜ(i, j, kₛ, grid, s) - distributed_condensateᶜᶜᶜ(i, j, kₛ-1, grid, s)
        stratification = closure_ij.static_stability.fraction.stratification
        N²⁺ = condensate_flux_stratification(stratification, N²ᵉ, N²ᵇ, bᶜᵛ,
                                             cl.qˡ[i, j, kₛ] - cl.qˡ[i, j, kₛ-1], Δqᶜ, Δzᶜᶜᶠ(i, j, kₛ, grid), N²⁰)
        N²ℓ⁺ = condensate_flux_length_stratification(stratification, N²⁺, cl, i, j, kₛ)
        N²[i, j, k] = ifelse(k > 1, N²⁺, N²⁰)
        N²ℓ[i, j, k] = ifelse(k > 1, N²ℓ⁺, N²⁰)
    end
end

function compute_latent_correction!(fields::SubgridCloudFields{<:AppliedFluxEnergetics}, closure_fields, closure, model, tracers,
                                    parameters)
    grid = model.grid
    launch!(grid.architecture, grid, parameters, _compute_latent_correction!, grid, closure, closure_fields,
            model.velocities, applied_flux_state(model), tracers[TKE_NAME])
    return nothing
end

function applied_flux_stability_pass!(fields::SubgridCloudFields{<:AppliedFluxEnergetics}, closure_fields, closure, model, tracers,
                                      parameters)
    grid = model.grid
    compute_latent_correction!(fields, closure_fields, closure, model, tracers, parameters)
    launch!(grid.architecture, grid, parameters, _latent_corrected_stability!, closure_fields.N², closure_fields.N²ℓ, grid, closure,
            fields.cloud, applied_flux_state(model))
    compute_mixing_length_and_diffusivities!(closure_fields, closure, model, tracers, parameters)
    return nothing
end

@kernel function _draw_latent_conversion!(Gρθ, grid, cl, ρ)
    i, j, k = @index(Global, NTuple)
    @inbounds Gρθ[i, j, k] -= ρ[i, j, k] * cl.Bᴸ[i, j, k] / cl.ĉᵖΠ[i, j, k] * !inactive_cell(i, j, k, grid)
end

draw_latent_conversion!(Gⁿ, fields, closure, model) = nothing

function draw_latent_conversion!(Gⁿ, fields::SubgridCloudFields{<:AppliedFluxEnergetics}, closure, model)
    solved_conversions_before_tke_solve(fields, closure, model) && return nothing
    grid = model.grid
    name = AtmosphereModels.thermodynamic_density_name(model.formulation)
    launch!(grid.architecture, grid, :xyz, _draw_latent_conversion!, Gⁿ[name], grid, fields.cloud, continuity_density(model.dynamics))
    return nothing
end
