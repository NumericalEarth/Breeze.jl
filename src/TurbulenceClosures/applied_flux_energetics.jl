using Oceananigans.BoundaryConditions: BoundaryCondition, Flux, Bottom, total_boundary_flux
using Oceananigans.Grids: znode
using Oceananigans.Models: boundary_condition_args
using Oceananigans.Operators: Δzᶜᶜᶠ

using Breeze.Thermodynamics: isobaric_saturation_adjustment_factor, mixture_heat_capacity, mixture_gas_constant, exner_exponent,
                             VaporEquivalentExponent, DryExponent
using Breeze.TimeSteppers: weighted_sum

using SpecialFunctions: erfc

@inline bottom_boundary_flux(bc::BoundaryCondition{<:Flux}, i, j, grid, c, args...) =
    total_boundary_flux(bc, Bottom(), i, j, 1, grid, c, args...)
@inline bottom_boundary_flux(bc, i, j, grid, c, args...) = zero(grid)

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
    @inbounds begin
        cl.b_θ[i, j, k] = b_θ
        cl.b_qᵛ[i, j, k] = b_qᵛ
        cl.b_qˡ[i, j, k] = b_qˡ
        cl.ĉᵖΠ[i, j, k] = ĉᵖ * Π
    end
    store_cell_value!(cl.b_qⁱ, i, j, k, b_qⁱ)
end

compute_buoyancy_derivatives!(fields, model, parameters = :xyz) = nothing

# Over the columns of `parameters`, those on which the evaluation of the closure fields reads the derivatives: they depend
# on the state of their own cell, whose halos are filled
function compute_buoyancy_derivatives!(fields::SubgridCloudFields{<:AppliedFluxEnergetics}, model, parameters = :xyz)
    grid = model.grid
    s = applied_flux_state(model)
    launch!(grid.architecture, grid, parameters, _compute_buoyancy_derivatives!, fields.cloud, grid, s)
    launch!(grid.architecture, grid, parameters, _store_applied_stratification!, fields.cloud, grid, s)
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

# The stratification N²ᵇ of the applied fluxes at the interior faces. Every pass of the static stability and the conversions of
# both cells beside a face read it. It is stored with the buoyancy derivatives of an evaluation of the closure fields, and
# again for the state that the implicit solves produced
@inline applied_stratificationᶜᶜᶠ(i, j, k, grid, s, cl) = @inbounds cl.N²ᵇ[i, j, k]

@kernel function _store_applied_stratification!(cl, grid, s)
    i, j, k = @index(Global, NTuple)
    @inbounds cl.N²ᵇ[i, j, k] = evaluated_applied_stratificationᶜᶜᶠ(i, j, max(k, 2), grid, s, cl)
end

@inline function evaluated_applied_stratificationᶜᶜᶠ(i, j, k, grid, s, cl)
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

@inline function interior_conversionsᶜᶜᶜ(i, j, k, grid, s, cl, Kᶜ, Kᵘ, shear)
    Nz = size(grid, 3)
    FT = grid_float_type(grid)
    kˡᵒʷ = max(k, 2)
    kᵘᵖ = min(k + 1, Nz)
    Bˡᵒʷ = ifelse(k > 1, applied_buoyancy_conversionᶜᶜᶠ(i, j, kˡᵒʷ, grid, s, cl, Kᶜ), zero(FT))
    Bᵘᵖ = ifelse(k < Nz, applied_buoyancy_conversionᶜᶜᶠ(i, j, kᵘᵖ, grid, s, cl, Kᶜ), zero(FT))
    Lˡᵒʷ = ifelse(k > 1, latent_conversionᶜᶜᶠ(i, j, kˡᵒʷ, grid, cl, Kᶜ), zero(FT))
    Lᵘᵖ = ifelse(k < Nz, latent_conversionᶜᶜᶠ(i, j, kᵘᵖ, grid, cl, Kᶜ), zero(FT))
    Pˡᵒʷ = ifelse(k > 1, shear_productionᶜᶜᶠ(i, j, kˡᵒʷ, grid, Kᵘ, shear), zero(FT))
    Pᵘᵖ = ifelse(k < Nz, shear_productionᶜᶜᶠ(i, j, kᵘᵖ, grid, Kᵘ, shear), zero(FT))
    wˡᵒʷ, wᵘᵖ, ρΔz = half_cell_weights(i, j, k, grid, s.ρ)
    return (wˡᵒʷ * Bˡᵒʷ + wᵘᵖ * Bᵘᵖ) / ρΔz, (wˡᵒʷ * Pˡᵒʷ + wᵘᵖ * Pᵘᵖ) / ρΔz, (wˡᵒʷ * Lˡᵒʷ + wᵘᵖ * Lᵘᵖ) / ρΔz
end

# The shear production is that of the resolved wind: from the S² of the evaluation where that is stored and is the shear of the
# resolved wind alone, else from the velocities
resolved_shear(S², shear, velocities) = velocities
resolved_shear(S²::AbstractArray, ::GridMeanShear, velocities) = S²

@inline shear_productionᶜᶜᶠ(i, j, k, grid, Kᵘ, S²::AbstractArray) = @inbounds Kᵘ[i, j, k] * S²[i, j, k]
@inline shear_productionᶜᶜᶠ(i, j, k, grid, Kᵘ, velocities::NamedTuple) =
    shear_productionᶜᶜᶠ(i, j, k, grid, Kᵘ, velocities.u, velocities.v)

@inline latent_conversionᶜᶜᶠ(i, j, k, grid, cl, Kᶜ) = @inbounds Kᶜ[i, j, k] * cl.ΔN²ᴸ[i, j, k]

# The conversions of the fluxes through the bottom boundary, in the bottom cell
@inline function surface_conversions(i, j, grid, s, cl, u, v, bottom_bcs, bc_args)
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

# One store per column: a kernel over the cells would store from the bottom cell alone, a conditional store that
# Reactant raises to a reduction it cannot differentiate
@kernel function _compute_surface_conversions!(cl, grid, s, u, v, bottom_bcs, bc_args)
    i, j = @index(Global, NTuple)
    Bˢ, Pˢ = surface_conversions(i, j, grid, s, cl, u, v, bottom_bcs, bc_args)
    @inbounds begin
        cl.Bˢ[i, j, 1] = Bˢ
        cl.Pˢ[i, j, 1] = Pˢ
    end
end

@kernel function _compute_applied_flux_conversions!(cl, grid, closure, s, Kᶜ, Kᵘ, shear, e)
    i, j, k = @index(Global, NTuple)
    closure_ij = getclosure(i, j, closure)
    B, P, Bᴸ = interior_conversionsᶜᶜᶜ(i, j, k, grid, s, cl, Kᶜ, Kᵘ, shear)
    Bˢ = ifelse(k == 1, @inbounds(cl.Bˢ[i, j, 1]), zero(B))
    Pˢ = ifelse(k == 1, @inbounds(cl.Pˢ[i, j, 1]), zero(P))
    B = B + Bˢ + Bᴸ
    @inbounds begin
        cl.B[i, j, k] = B
        cl.Bᴸ[i, j, k] = Bᴸ
        cl.P[i, j, k] = P + Pˢ
        cl.ωᴮ[i, j, k] = -min(0, B) / applied_flux_buoyancy_sink_tke(i, j, k, grid, closure_ij, e)
    end
    store_latent_buoyancy_production!(latent_stratification(closure_ij.static_stability), cl, i, j, k, grid, s, Kᶜ)
end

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
            # The distributed water is the vapor and the cloud liquid of a scheme with prognostic cloud liquid (P3,
            # non-equilibrium cloud formation), which condenses over liquid
            phase_equilibrium = microphysics_phase_equilibrium(model.microphysics),
            stored_water = nothing)
end

# The state during an evaluation of the closure fields, which does not change it: with the θʷ and qʷ that the evaluation stored
# at its start, if the distribution stores them
evaluated_state(model, cl) = merge(applied_flux_state(model), (; cl.stored_water))

function applied_flux_bottom_bcs(model)
    ρθ = distribution_potential_temperature_density(model)
    return (ρθ = ρθ.boundary_conditions.bottom,
            ρqᵛᵉ = model.moisture_density.boundary_conditions.bottom,
            ρu = model.momentum.ρu.boundary_conditions.bottom,
            ρv = model.momentum.ρv.boundary_conditions.bottom)
end

compute_applied_flux_conversions!(fields, closure_fields, closure, model, tracers, parameters) = nothing

# Over the columns of `parameters`
function compute_applied_flux_conversions!(fields::SubgridCloudFields{<:AppliedFluxEnergetics}, closure_fields, closure, model, tracers,
                                           parameters)
    grid = model.grid
    arch = grid.architecture
    cl = fields.cloud
    s = applied_flux_state(model)
    u, v = model.velocities.u, model.velocities.v
    launch!(arch, grid, column_kernel_parameters(parameters), _compute_surface_conversions!, cl, grid, s, u, v,
            applied_flux_bottom_bcs(model), boundary_condition_args(model))
    launch!(arch, grid, parameters, _compute_applied_flux_conversions!, cl, grid, closure, s, closure_fields.Kᶜ,
            closure_fields.Kᵘ, resolved_shear(closure_fields.S², closure_shear(closure), (; u, v)), tracers[TKE_NAME])
    return nothing
end

@inline tke_shear_productionᶜᶜᶜ(i, j, k, grid, fields, closure_fields, u, v) =
    shear_production(i, j, k, grid, closure_fields.Kᵘ, u, u, v, v)
@inline tke_shear_productionᶜᶜᶜ(i, j, k, grid, fields::SubgridCloudFields{<:AppliedFluxEnergetics}, closure_fields, u, v) =
    @inbounds fields.cloud.P[i, j, k]

# Only a closure with a subgrid distribution updates its diffusivities with the solved TKE. Otherwise no solve reads
# another's result, and the TKE shares a batch of column solves with the other scalars.
AtmosphereModels.solved_before_other_variables(closure::FlavorOfTKEClosure, name) =
    name === TKE_NAME && !isnothing(subgrid_distribution(closure))

# Whether the stage solves the TKE first, with the conversions of the state of the start of the stage, and then
# momentum and the scalars at the diffusivities of the solved TKE
tke_solved_first(fields, closure, model) = false
tke_solved_first(::SubgridCloudFields{<:AppliedFluxEnergetics}, ::VerticallyImplicitTKEClosure, model) =
    AtmosphereModels.closure_prognostics_solved_first(model)

@inline function squared_increment(i, j, k, grid, ρu, ρu⁻)
    @inbounds δ = ρu[i, j, k] - ρu⁻[i, j, k]
    return δ * δ
end

# A quantity of the x or y faces without the faces on a boundary of the domain, whose momentum is prescribed: its change
# is not an exchange of energy with the flow. A side connected to another rank or region keeps its faces
@inline on_left_boundary(topology, i) = false
@inline on_left_boundary(::Type{<:TwoSided{<:BoundarySide}}, i) = i == 1
@inline on_right_boundary(topology, i, N) = false
@inline on_right_boundary(::Type{<:TwoSided{<:Any, <:BoundarySide}}, i, N) = i == N + 1
@inline on_boundary(topology, i, N) = on_left_boundary(topology, i) | on_right_boundary(topology, i, N)

@inline off_boundary_x_faces(i, j, k, grid, f, args...) = f(i, j, k, grid, args...) * !on_boundary(topology(grid, 1), i, grid.Nx)
@inline off_boundary_y_faces(i, j, k, grid, f, args...) = f(i, j, k, grid, args...) * !on_boundary(topology(grid, 2), j, grid.Ny)

@inline function implicit_momentum_dissipationᶜᶜᶜ(i, j, k, grid, s, (ρu⁻, ρv⁻), Δt)
    δ² = ℑxᶜᵃᵃ(i, j, k, grid, off_boundary_x_faces, squared_increment, s.ρu, ρu⁻) +
         ℑyᵃᶜᵃ(i, j, k, grid, off_boundary_y_faces, squared_increment, s.ρv, ρv⁻)
    ρᵢ = @inbounds s.ρᵈ[i, j, k]
    return δ² / (ρᵢ * ρᵢ) / (2 * Δt)
end

# The conversions of the state of the start of the stage: those of the surface fluxes are in the bottom cell
@inline function stage_state_conversion(cl, i, j, k)
    surface = @inbounds cl.Pˢ[i, j, 1] + cl.Bˢ[i, j, 1]
    return ifelse(k == 1, surface, zero(surface)) + @inbounds cl.Bᴸ[i, j, k]
end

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
# stages take the solved conversion in backward Euler instead, `_take_stable_conversion!`.)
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

const AppliedFluxClosureFields = TKEClosureFields{<:Any, <:Any, <:Any, <:Any, <:Any, <:SubgridCloudFields{<:AppliedFluxEnergetics}}

@inline function squared_combination_increment(i, j, k, grid, ρu, Gρu, ρu⁰, Δt)
    @inbounds δ = ρu[i, j, k] + Δt * Gρu[i, j, k] - ρu⁰[i, j, k]
    return δ * δ
end

# The momentum is per continuity density ρᵈ, the kinetic energy per volume ρ u² / 2 of the total density ρ
@kernel function _stage_combination_kinetic_energy!(K, grid, ρu, ρv, Gρu, Gρv, ρu⁰, ρv⁰, ρ, ρᵈ, Δt, α)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        δ² = ℑxᶜᵃᵃ(i, j, k, grid, off_boundary_x_faces, squared_combination_increment, ρu, Gρu, ρu⁰, Δt) +
             ℑyᵃᶜᵃ(i, j, k, grid, off_boundary_y_faces, squared_combination_increment, ρv, Gρv, ρv⁰, Δt)
        K[i, j, k] = α * (1 - α) * δ² / (2 * ρᵈ[i, j, k]) * (ρ[i, j, k] / ρᵈ[i, j, k]) * !inactive_cell(i, j, k, grid)
    end
end

# The stage combination below compares the momentum with U⁰ at every face that it interpolates from, including the
# periodic images and the faces between ranks, which the `:xyz` stage kernels do not store
function AtmosphereModels.closure_store_initial_state!(closure_fields::AppliedFluxClosureFields,
                                                       closure::VerticallyImplicitTKEClosure, model, U⁰)
    copy_parent!(U⁰.ρu, model.momentum.ρu)
    copy_parent!(U⁰.ρv, model.momentum.ρv)
    return nothing
end

function AtmosphereModels.closure_before_stage_combination!(closure_fields::AppliedFluxClosureFields,
                                                             closure::VerticallyImplicitTKEClosure, model, Δt, α)
    cl = closure_fields.subgrid_cloud.cloud
    @apply_regionally fill!(cl.stage_time_step, α * Δt)
    grid = model.grid
    U⁰ = model.timestepper.U⁰
    Gⁿ = model.timestepper.Gⁿ
    ρu, ρv = model.momentum.ρu, model.momentum.ρv
    # The momentum and U⁰ keep the halos that `update_state!` filled, each at its own time
    fill_halo_regions!((Gⁿ.ρu, Gⁿ.ρv))
    @apply_regionally launch!(grid.architecture, grid, :xyz, _stage_combination_kinetic_energy!, cl.stage_combination,
                              grid, ρu, ρv, Gⁿ.ρu, Gⁿ.ρv, U⁰.ρu, U⁰.ρv,
                              total_density(model.dynamics), continuity_density(model.dynamics), Δt, α)
    return nothing
end

function AtmosphereModels.build_closure_stage_storage(::AppliedFluxClosureFields,
                                                      ::VerticallyImplicitTKEClosure, grid, stages)
    exchange = ntuple(_ -> CenterField(grid), stages)
    momentum = ntuple(_ -> (ρu = XFaceField(grid), ρv = YFaceField(grid)), stages - 1)
    return (; exchange, recombined_exchange = CenterField(grid), momentum)
end

@kernel function _store_stage_exchange!(x, cl)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        B = cl.B[i, j, k]
        x[i, j, k] = stage_state_conversion(cl, i, j, k) - cl.P[i, j, k] - max(B, zero(B))
    end
end

@kernel function _recombine_stage_exchange!(X, x, b)
    i, j, k = @index(Global, NTuple)
    @inbounds X[i, j, k] = weighted_sum(i, j, k, x, b)
end

@inline weighted_squared_differences(i, j, k, u, ::Tuple{}, ::Tuple{}) = zero(eltype(u))
@inline function weighted_squared_differences(i, j, k, u, U::Tuple, w::Tuple)
    @inbounds δ = u[i, j, k] - U[1][i, j, k]
    return w[1] * δ * δ + weighted_squared_differences(i, j, k, u, Base.tail(U), Base.tail(w))
end

@inline pairwise_squared_differences(i, j, k, grid, ::Tuple{}, ::Tuple{}) = zero(grid)
@inline pairwise_squared_differences(i, j, k, grid, U::Tuple, w::Tuple) =
    w[1] * weighted_squared_differences(i, j, k, U[1], Base.tail(U), Base.tail(w)) +
    pairwise_squared_differences(i, j, k, grid, Base.tail(U), Base.tail(w))

@kernel function _stage_recombination_kinetic_energy!(K, grid, ρu, ρv, w, ρ, ρᵈ)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        δ² = ℑxᶜᵃᵃ(i, j, k, grid, off_boundary_x_faces, pairwise_squared_differences, ρu, w) +
             ℑyᵃᶜᵃ(i, j, k, grid, off_boundary_y_faces, pairwise_squared_differences, ρv, w)
        K[i, j, k] = δ² / (2 * ρᵈ[i, j, k]) * (ρ[i, j, k] / ρᵈ[i, j, k]) * !inactive_cell(i, j, k, grid)
    end
end

function AtmosphereModels.closure_before_stage_combination!(closure_fields::AppliedFluxClosureFields,
                                                             closure::VerticallyImplicitTKEClosure, model, Δt,
                                                             recombination::AtmosphereModels.StageRecombination)
    cl = closure_fields.subgrid_cloud.cloud
    @apply_regionally fill!(cl.stage_time_step, Δt)
    grid = model.grid
    arch = grid.architecture
    storage = recombination.storage
    i = recombination.stage

    @apply_regionally launch!(arch, grid, :xyz, _store_stage_exchange!, storage.exchange[i], cl)
    @apply_regionally launch!(arch, grid, :xyz, _recombine_stage_exchange!, storage.recombined_exchange,
                              storage.exchange[1:i], recombination.tendency_weights)

    ρu, ρv = model.momentum.ρu, model.momentum.ρv
    ρuⁿ, ρvⁿ = recombination.step_start_state.ρu, recombination.step_start_state.ρv
    # `update_state!` filled the halos of this state. The state of the start of the step, from which the first stage
    # begins, takes them from there and keeps them.
    if i == 1
        copy_parent!(ρuⁿ, ρu)
        copy_parent!(ρvⁿ, ρv)
    else
        copy_parent!(storage.momentum[i-1].ρu, ρu)
        copy_parent!(storage.momentum[i-1].ρv, ρv)
    end
    ρus = (ρuⁿ, ntuple(j -> storage.momentum[j].ρu, i - 1)...)
    ρvs = (ρvⁿ, ntuple(j -> storage.momentum[j].ρv, i - 1)...)
    @apply_regionally launch!(arch, grid, :xyz, _stage_recombination_kinetic_energy!, cl.stage_combination, grid, ρus, ρvs,
                              recombination.state_weights, total_density(model.dynamics), continuity_density(model.dynamics))
    return nothing
end

# A stage that starts from the state of the step alone (`SingleStateRecombination`) recombines nothing: the
# recombined exchange is the stage's own, and the kinetic energy of the recombination of states is zero
function AtmosphereModels.closure_before_stage_combination!(closure_fields::AppliedFluxClosureFields,
                                                             closure::VerticallyImplicitTKEClosure, model, Δt,
                                                             recombination::AtmosphereModels.SingleStateRecombination)
    cl = closure_fields.subgrid_cloud.cloud
    @apply_regionally fill!(cl.stage_time_step, Δt)
    grid = model.grid
    @apply_regionally launch!(grid.architecture, grid, :xyz, _store_stage_exchange!, recombination.storage.recombined_exchange, cl)
    @apply_regionally fill!(cl.stage_combination, 0)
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

# The momentum before its implicit solve, in the storage of its tendencies: the stage has applied them by then, and the
# next evaluation of the tendencies replaces them
momentum_before_solve(model) = (model.timestepper.Gⁿ.ρu, model.timestepper.Gⁿ.ρv)

# Not the last face of a `Bounded` direction: no kernel stores a tendency there, so the momentum would stay in the
# storage of the tendencies
@kernel function _copy_horizontal_momentum!(ρu⁻, ρv⁻, ρu, ρv)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        ρu⁻[i, j, k] = ρu[i, j, k]
        ρv⁻[i, j, k] = ρv[i, j, k]
    end
end

function AtmosphereModels.closure_before_implicit_solve!(closure_fields::AppliedFluxClosureFields,
                                                          closure::VerticallyImplicitTKEClosure, model, name)
    # Both momentum components are still unsolved here. Connected regions rotate them as a pair.
    if name === :ρu
        # The boundary faces keep the values of the tendencies: `_correct_tke_to_solved_conversions!` leaves them out
        ρu, ρv = model.momentum.ρu, model.momentum.ρv
        ρu⁻, ρv⁻ = momentum_before_solve(model)
        grid = model.grid
        @apply_regionally launch!(grid.architecture, grid, :xyz, _copy_horizontal_momentum!, ρu⁻, ρv⁻, ρu, ρv)
        fill_halo_regions!((ρu⁻, ρv⁻))
    end
    pre = closure_fields.subgrid_cloud.presolve
    name ∈ keys(pre) && copy_parent!(pre[name], Oceananigans.prognostic_fields(model)[name])
    name === TKE_NAME && tke_solved_first(closure_fields.subgrid_cloud, closure, model) &&
        take_stable_conversion!(closure_fields, closure, model)
    return nothing
end

# The TKE solved first in a stage takes the buoyancy conversion of the start of the stage: its positive part in the
# stage tendency, and its negative part B⁻ in backward Euler. B⁻, the work of the diffusivities against a stable
# stratification, is a sink that the diffusivities make proportional to e, with the rate -B⁻ / e, so the TKE pays
#
#     e - e / (1 - Δt B⁻ / e) = e x / (e + x),   x = -Δt B⁻ ≥ 0,
#
# which is -Δt B⁻ as Δt → 0 and never more than e, however large -Δt B⁻ / e is. Taken explicitly, the sink would
# overshoot e wherever -Δt B⁻ / e > 1 / (1 + Δt ω) (ω the dissipation rate), and the TKE of a stable layer would flip
# from step to step. The solve keeps the dissipation rate alone.
@kernel function _take_stable_conversion!(ρe, Lᵉ, cl, grid, ρ)
    i, j, k = @index(Global, NTuple)
    active = !inactive_cell(i, j, k, grid)
    @inbounds begin
        Δt = cl.stage_time_step[1, 1, 1]
        x = -Δt * min(cl.B[i, j, k], zero(Δt))
        ρᵢ = ρ[i, j, k]
        e = ρe[i, j, k] / ρᵢ
        paid = ifelse(e > 0, e * x / ifelse(e > 0, e + x, one(e)), zero(e))
        Lᵉ[i, j, k] += cl.ωᴮ[i, j, k] * active # the dissipation rate alone
        cl.ωᴮ[i, j, k] = -paid / Δt * active   # Bⁱ⁻, from here to the end of the stage (`buoyancy_sink_rate`)
        ρe[i, j, k] -= ρᵢ * paid * active
    end
end

function take_stable_conversion!(closure_fields, closure, model)
    grid = model.grid
    @apply_regionally launch!(grid.architecture, grid, :xyz, _take_stable_conversion!, model.tracers[TKE_NAME], closure_fields.Lᵉ,
                              closure_fields.subgrid_cloud.cloud, grid, total_density(model.dynamics))
    return nothing
end

# The diffusivities of the solves of momentum and the scalars are those of the solved TKE: the mixing length and
# the diffusivities Kᵘ, Kᶜ = 𝕊 ℓ √e evaluated again at the TKE the stage just solved for (the static stability and
# the shear of the start of the stage). Their conversions, formed after the solves from the fluxes the solves
# applied, differ from the conversions the TKE took by O(Δt); the internal energy takes the difference
# (`_correct_tke_to_solved_conversions!`), so that the energy closes.
function AtmosphereModels.closure_after_first_solves!(closure_fields::AppliedFluxClosureFields,
                                                      closure::VerticallyImplicitTKEClosure, model, Δt)
    tke_solved_first(closure_fields.subgrid_cloud, closure, model) || return nothing
    fill_halo_regions!(model.tracers[TKE_NAME], boundary_condition_args(model)...)
    @apply_regionally update_solved_diffusivities!(closure_fields, closure, model)
    fill_halo_regions!(closure_fields; only_local_halos=true)
    return nothing
end

function update_solved_diffusivities!(closure_fields, closure, model)
    ρe = model.tracers[TKE_NAME]
    tracers = NamedTuple{(TKE_NAME,)}((SpecificValue(ρe, total_density(model.dynamics)),))
    # Momentum interpolates diffusivities from the adjacent halo columns.
    parameters = AtmosphereModels.closure_fields_kernel_parameters(model.grid, closure)
    compute_mixing_length_and_diffusivities!(closure_fields, closure, model, tracers, parameters)
    return nothing
end

# The rate of the buoyancy sink that the solve of the TKE took: none when it is solved first, having paid the sink before
@inline buoyancy_sink_rate(i, j, k, cl, solved_first) = @inbounds ifelse(solved_first, zero(eltype(cl.ωᴮ)), cl.ωᴮ[i, j, k])

@inline store_dissipation!(::Nothing, i, j, k, ε) = nothing
@inline store_dissipation!(budget, i, j, k, ε) = @inbounds budget.ε[i, j, k] = ε

# The TKE density is per total density ρ, the potential temperature density per continuity density ρᵈ
@kernel function _heat_by_implicit_dissipation!(ρθ, cl, budget, grid, Lᵉ, ρe, ρ, ρᵈ, Δt, solved_first)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        ρᵢ = ρ[i, j, k]
        e = ρe[i, j, k] / ρᵢ
        ε = (-Lᵉ[i, j, k] - buoyancy_sink_rate(i, j, k, cl, solved_first)) * e
        store_dissipation!(budget, i, j, k, ε)
        ρθ[i, j, k] += Δt * ρᵈ[i, j, k] * ε / cl.ĉᵖΠ[i, j, k] * !inactive_cell(i, j, k, grid)
    end
end

function AtmosphereModels.closure_before_thermodynamic_solve!(closure_fields::AppliedFluxClosureFields,
                                                               closure::VerticallyImplicitTKEClosure, model, Δt)
    fields = closure_fields.subgrid_cloud
    grid = model.grid
    ρθ = distribution_potential_temperature_density(model)
    @apply_regionally launch!(grid.architecture, grid, :xyz, _heat_by_implicit_dissipation!, ρθ,
                              fields.cloud, fields.budget, grid, closure_fields.Lᵉ, model.tracers[TKE_NAME], total_density(model.dynamics),
                              continuity_density(model.dynamics), Δt, tke_solved_first(fields, closure, model))
    name = AtmosphereModels.thermodynamic_density_name(model.formulation)
    name ∈ keys(fields.presolve) && copy_parent!(fields.presolve[name], ρθ)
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
        budget.combination[i, j, k] = cl.stage_combination[i, j, k]
    end
    return nothing
end

@kernel function _correct_tke_to_solved_conversions!(ρe, cl, budget, grid, closure, s, Kᶜ, Kᵘ, ρu, ρv, momentum⁻, Δt, X, solved_first)
    i, j, k = @index(Global, NTuple)
    u = XFaceVelocity(ρu, s.ρᵈ, grid)
    v = YFaceVelocity(ρv, s.ρᵈ, grid)
    Bᵖ, Pᵖ, _ = interior_conversionsᶜᶜᶜ(i, j, k, grid, s, cl, Kᶜ, Kᵘ, (; u, v))
    Wᵗ = distributed_water_transport_work(latent_stratification(getclosure(i, j, closure).static_stability), cl, i, j, k)
    @inbounds begin
        ρᵢ = s.ρ[i, j, k]
        e = ρe[i, j, k] / ρᵢ
        Dᵘ = implicit_momentum_dissipationᶜᶜᶜ(i, j, k, grid, s, momentum⁻, Δt)
        B = cl.B[i, j, k]
        ωᴮ = buoyancy_sink_rate(i, j, k, cl, solved_first)
        given = cl.P[i, j, k] + max(B, zero(B)) - ωᴮ * e
        stage_state = stage_state_conversion(cl, i, j, k)
        converted = with_transport_work(Pᵖ + Dᵘ + Bᵖ + stage_state, Wᵗ)
        active = !inactive_cell(i, j, k, grid)
        net = net_stage_conversion(X, i, j, k, converted, given, with_transport_work(Pᵖ + Dᵘ + Bᵖ + ωᴮ * e, Wᵗ))
        # Solved first, the TKE keeps what it took of the conversions of the start of the stage; the internal energy
        # takes their difference from the conversions of the solves, net - Bⁱ⁻ (which has replaced ωᴮ)
        unpaid = ifelse(solved_first, cl.ωᴮ[i, j, k] - net, zero(net))
        net = ifelse(solved_first, zero(net), net)
        ρe⁺ = ρe[i, j, k] + (Δt * ρᵢ * net + cl.stage_combination[i, j, k]) * active
        ρe⁺′ = ifelse(ρe⁺ < 0, min(ρe[i, j, k], zero(ρe⁺)), ρe⁺)
        shortfall = ρe⁺′ - ρe⁺ + Δt * ρᵢ * unpaid * active # energy the TKE did not pay
        ρe[i, j, k] = ρe⁺′
        store_stage_energy_budget!(budget, cl, i, j, k, Pᵖ + Dᵘ, Bᵖ, cl.P[i, j, k] + max(B, zero(B)), stage_state, shortfall)
        # The shortfall is an energy per volume; the potential temperature density is per ρᵈ
        # It waits in `stage_combination`, which is used up here: ρθ is read above and below by this kernel
        cl.stage_combination[i, j, k] = - shortfall * (s.ρᵈ[i, j, k] / ρᵢ) / cl.ĉᵖΠ[i, j, k] * active
    end
end

@kernel function _apply_after_solves_heating!(ρθ, cl)
    i, j, k = @index(Global, NTuple)
    @inbounds ρθ[i, j, k] += cl.stage_combination[i, j, k]
end

# The vertical transport of the distributed water qʷ = qᵛ + qᶜˡ by a stratification that transports it itself, in
# place of the downgradient fluxes of vapor and cloud liquid of the solves (see `tracer_diffusivity_field`), from the
# state the solves produced; `nothing` for a stratification that does not. It follows the solves of the scalars and of
# the thermodynamic variable. `Δt` is the time step of the stage, a number or the stored `stage_time_step` (see
# `time_step_value`).
transport_distributed_water!(stratification, closure_fields, closure, model, Δt) = nothing

# The time step of a stage inside a kernel, from a number or from the field that stores it
@inline time_step_value(Δt::Number) = Δt
@inline time_step_value(Δt) = @inbounds Δt[1, 1, 1]

# The work of that transport beyond the work of the downgradient fluxes of the solved state, in a cell
@inline distributed_water_transport_work(stratification, cl, i, j, k) = nothing

@inline with_transport_work(conversion, ::Nothing) = conversion
@inline with_transport_work(conversion, work) = conversion + work

function AtmosphereModels.closure_after_implicit_solves!(closure_fields::AppliedFluxClosureFields,
                                                          closure::FlavorOfTKEClosure, model, Δt)
    transport_distributed_water!(latent_stratification(closure_static_stability(closure)), closure_fields, closure, model, Δt)
    closure isa VerticallyImplicitTKEClosure || return nothing
    grid = model.grid
    cl = closure_fields.subgrid_cloud.cloud
    s = applied_flux_state(model)
    fill_halo_regions!((model.momentum.ρu, model.momentum.ρv), boundary_condition_args(model)...)
    @apply_regionally launch!(grid.architecture, grid, :xyz, _store_applied_stratification!, cl, grid, s)
    @apply_regionally launch!(grid.architecture, grid, :xyz, _correct_tke_to_solved_conversions!, model.tracers[TKE_NAME], cl,
                              closure_fields.subgrid_cloud.budget, grid, closure, s,
                              closure_fields.Kᶜ, closure_fields.Kᵘ, model.momentum.ρu, model.momentum.ρv,
                              momentum_before_solve(model), Δt,
                              recombined_stage_exchange(AtmosphereModels.closure_stage_storage(model.timestepper)),
                              tke_solved_first(closure_fields.subgrid_cloud, closure, model))
    @apply_regionally launch!(grid.architecture, grid, :xyz, _apply_after_solves_heating!, s.ρθ, cl)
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

function add_dissipative_heating!(Gⁿ, fields::SubgridCloudFields{<:AppliedFluxEnergetics}, closure_fields,
                                  closure::FlavorOfTKEClosure{<:ExplicitTimeDiscretization}, model)
    grid = model.grid
    name = AtmosphereModels.thermodynamic_density_name(model.formulation)
    launch!(grid.architecture, grid, :xyz, _add_dissipative_heating!, Gⁿ[name], grid, closure_fields,
            model.tracers[TKE_NAME], total_density(model.dynamics), continuity_density(model.dynamics))
    return nothing
end

add_shear_production_heating!(Gⁿ, stability_functions, fields, closure_fields, closure, model) = nothing

@kernel function _add_shear_production_heating!(Gρθ, grid, closure, cl, ρ)
    i, j, k = @index(Global, NTuple)
    closure_ij = getclosure(i, j, closure)
    ℂᴾ = shear_production_fraction(closure_ij.stability_functions)
    @inbounds Gρθ[i, j, k] += ρ[i, j, k] * (1 - ℂᴾ) * cl.P[i, j, k] / cl.ĉᵖΠ[i, j, k] * !inactive_cell(i, j, k, grid)
end

# For stability functions whose TKE keeps only a part ℂᴾ of the shear production
launch_shear_production_heating!(Gⁿ, fields, closure, model) = nothing

function launch_shear_production_heating!(Gⁿ, fields::SubgridCloudFields{<:AppliedFluxEnergetics}, closure, model)
    grid = model.grid
    name = AtmosphereModels.thermodynamic_density_name(model.formulation)
    launch!(grid.architecture, grid, :xyz, _add_shear_production_heating!, Gⁿ[name], grid, closure, fields.cloud,
            continuity_density(model.dynamics))
    return nothing
end

@inline function distributed_condensateᶜᶜᶜ(i, j, k, grid, s)
    @inbounds begin
        ρ = s.ρ[i, j, k]
        qᵛᵉ = s.ρqᵛᵉ[i, j, k] / ρ
    end
    q = grid_moisture_fractions(i, j, k, grid, s.microphysics, ρ, qᵛᵉ, s.microphysical_fields)
    condensate = distributed_condensate(s.microphysics, s.microphysical_fields)
    return sum(distributed_condensate_fractions(condensate, i, j, k, ρ, q))
end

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
    θʷ, qʷ, thermodynamics = distributed_water(s, grid)
    θ = @inbounds θʷ[i, j, k]
    c_q, c_θ = saturated_condensate_coefficients(thermodynamics, i, j, k, grid, s, θ)
    @inbounds begin
        cl.cell_c_q[i, j, k] = c_q
        cl.cell_c_θ[i, j, k] = c_θ
    end
    store_water!(cl.stored_water, i, j, k, θ, qʷ)
    store_phase_relaxation!(Val(reads_phase_relaxation_rates(s.microphysics)), cl, i, j, k, grid, s, thermodynamics, θ)
end

@inline store_phase_relaxation!(::Val{false}, args...) = nothing

@inline function store_phase_relaxation!(::Val{true}, cl, i, j, k, grid, s, thermodynamics, θ)
    store_ice_saturation_linearization!(cl.cell_Dⁱ, cl, i, j, k, grid, s, thermodynamics, θ)
    store_phase_relaxation_rates!(AtmosphereModels.uniform_phase_relaxation_rates(grid, s.microphysics), cl, i, j, k, grid, s)
    return nothing
end

@inline store_ice_saturation_linearization!(::OneField, args...) = nothing # without ice

@inline function store_ice_saturation_linearization!(cell_Dⁱ, cl, i, j, k, grid, s, thermodynamics, θ)
    linⁱ = cell_saturation_linearization(ice_saturation_thermodynamics(thermodynamics), i, j, k, grid, s, θ)
    @inbounds begin
        cl.cell_vⁱ_q[i, j, k] = linⁱ.v_q
        cl.cell_vⁱ_θ[i, j, k] = linⁱ.v_θ
        cell_Dⁱ[i, j, k] = linⁱ.D
    end
    return nothing
end

@inline store_phase_relaxation_rates!(uniform_rates, args...) = nothing

@inline function store_phase_relaxation_rates!(::Nothing, cl, i, j, k, grid, s)
    ω = cell_phase_relaxation_rates(i, j, k, grid, s)
    @inbounds begin
        cl.cell_ωˡ[i, j, k] = ω.ωˡ
        cl.cell_ωᵈⁱ[i, j, k] = ω.ωᵈⁱ
        cl.cell_ωʷⁱ[i, j, k] = ω.ωʷⁱ
    end
    return nothing
end

store_cell_saturation_thermodynamics!(fields, model, parameters) = nothing

function store_cell_saturation_thermodynamics!(fields::SubgridCloudFields{<:AppliedFluxEnergetics}, model, parameters)
    grid = model.grid
    launch!(grid.architecture, grid, parameters, _store_cell_saturation_thermodynamics!, fields.cloud, grid,
            applied_flux_state(model))
    return nothing
end

# Reuse the saturation derivatives evaluated when computing the subgrid distribution.
@inline stored_saturated_condensate_coefficients(cl, i, j, k) = @inbounds (cl.cell_c_q[i, j, k], cl.cell_c_θ[i, j, k])

# Those over ice, which an instantaneous phase relaxation does not read
@inline stored_ice_saturated_condensate_coefficients(::Val{true}, cl, i, j, k) = (zero(eltype(cl.cell_c_q)), zero(eltype(cl.cell_c_q)))

@inline function stored_ice_saturated_condensate_coefficients(::Val{false}, cl, i, j, k)
    @inbounds Dⁱ = cl.cell_Dⁱ[i, j, k]
    return @inbounds (cl.cell_vⁱ_q[i, j, k] / Dⁱ, cl.cell_vⁱ_θ[i, j, k] / Dⁱ)
end

# The vapor excess coefficients over ice `(vⁱ_q, vⁱ_θ)` of a cell (`cell_saturation_linearization`), stored
@inline stored_ice_vapor_excess_coefficients(cl, i, j, k) = @inbounds (cl.cell_vⁱ_q[i, j, k], cl.cell_vⁱ_θ[i, j, k])

# The phase relaxation rates `(; ωˡ, ωᵈⁱ, ωʷⁱ)` of a cell (`cell_phase_relaxation_rates`), stored unless they are uniform
@inline stored_phase_relaxation_rates(cl, i, j, k, grid, s) =
    stored_phase_relaxation_rates(AtmosphereModels.uniform_phase_relaxation_rates(grid, s.microphysics), cl, i, j, k)
@inline stored_phase_relaxation_rates(uniform_rates, cl, i, j, k) = uniform_rates
@inline stored_phase_relaxation_rates(::Nothing, cl, i, j, k) =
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
    saturated_response_shares(tₑ, aʷ, stored_phase_relaxation_rates(cl, i, j, k, grid, s),
                              stored_phase_relaxation_rates(cl, i, j, k-1, grid, s))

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

# The condensate flux fraction of a cell, from the vapor excess (μ, σ) and the water of its components
@inline function component_condensate_flux_fraction(μ₁, μ₂, σ₁, σ₂, qᵗ₁, qᵗ₂)
    q = component_water_cap(qᵗ₁, qᵗ₂)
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

@inline function component_saturated_excess(μ, σ)
    FT = typeof(μ)
    z = standard_score(μ, zero(FT), σ)
    Φ = erfc(-z / sqrt(FT(2))) / 2
    φ = exp(-z * z / 2) / sqrt(2 * FT(π))
    return μ * Φ + σ * φ
end

@inline component_saturated_fraction(μ, σ) = erfc(-standard_score(μ, zero(μ), σ) / sqrt(2 * one(μ))) / 2

# The condensate flux fraction aʷ of face k, the mean of those of its two cells, which the distribution stores
@inline face_condensate_flux_fraction(stratification, i, j, k, cl) =
    @inbounds (cl.aʷᶜ[i, j, k] + cl.aʷᶜ[i, j, k-1]) / 2

@inline function face_eddy_time(i, j, k, grid, closure_ij, closure_fields, velocities, e)
    ℓ = @inbounds closure_fields.ℓᵐ[i, j, k]
    u = ℑzᵃᵃᶠ(i, j, k, grid, turbulent_velocityᶜᶜᶜ, closure_ij, e)
    𝕊ᴰ = dissipation_stability_functionᶜᶜᶠ(i, j, k, grid, closure_ij, velocities, closure_fields.N², e, closure_fields.ℓᵐ)
    return ℓ / (𝕊ᴰ * u)
end

@inline function latent_correctionᶜᶜᶠ(stratification, i, j, k, grid, closure_ij, closure_fields, velocities, s, qʷ, θʷ, e, thermodynamics, cl,
                                      aʷ)
    instantaneous = Val(AtmosphereModels.instantaneous_phase_relaxation(s.microphysics))
    @inbounds begin
        θ⁺ = θʷ[i, j, k]
        θ⁻ = θʷ[i, j, k-1]
        qʷ⁺ = qʷ[i, j, k]
        qʷ⁻ = qʷ[i, j, k-1]
        Δz = Δzᶜᶜᶠ(i, j, k, grid)
        c_q⁺, c_θ⁺ = stored_saturated_condensate_coefficients(cl, i, j, k)
        c_q⁻, c_θ⁻ = stored_saturated_condensate_coefficients(cl, i, j, k-1)
        c_qⁱ⁺, c_θⁱ⁺ = stored_ice_saturated_condensate_coefficients(instantaneous, cl, i, j, k)
        c_qⁱ⁻, c_θⁱ⁻ = stored_ice_saturated_condensate_coefficients(instantaneous, cl, i, j, k-1)
        c_q = (c_q⁺ + c_q⁻) / 2
        c_θ = (c_θ⁺ + c_θ⁻) / 2
        c_qⁱ = (c_qⁱ⁺ + c_qⁱ⁻) / 2
        c_θⁱ = (c_θⁱ⁺ + c_θⁱ⁻) / 2
        ∂z_s = (c_q * (qʷ⁺ - qʷ⁻) - c_θ * (θ⁺ - θ⁻)) / Δz
        ∂z_sⁱ = (c_qⁱ * (qʷ⁺ - qʷ⁻) - c_θⁱ * (θ⁺ - θ⁻)) / Δz
        Δqᶜ = distributed_condensateᶜᶜᶜ(i, j, k, grid, s) - distributed_condensateᶜᶜᶜ(i, j, k-1, grid, s)
        ∂z_qᶜ = Δqᶜ / Δz
        bᵛ = cl.b_qᵛ[i, j, k] + cl.b_qᵛ[i, j, k-1]
        bᶜᵛ = condensate_buoyancy_derivativeᶜᶜᶠ(i, j, k, cl, s)
        bⁱᵛ = (cl.b_qⁱ[i, j, k] + cl.b_qⁱ[i, j, k-1] - bᵛ) / 2
        bˡᵛ = (cl.b_qˡ[i, j, k] + cl.b_qˡ[i, j, k-1] - bᵛ) / 2
    end
    tₑ = face_eddy_time(i, j, k, grid, closure_ij, closure_fields, velocities, e)
    η, ηⁱ, ηʷⁱ = saturated_response_sharesᶜᶜᶠ(instantaneous, tₑ, aʷ, i, j, k, grid, s, cl)
    ΔN²ᴸ = η * bᶜᵛ * (∂z_qᶜ - aʷ * ∂z_s) - ηⁱ * bⁱᵛ * ∂z_sⁱ - ηʷⁱ * bˡᵛ * ∂z_s
    return (; ΔN²ᴸ)
end

@inline function store_latent_correction!(stratification, cl, i, j, k, interior, aʷ, L)
    FT = typeof(L.ΔN²ᴸ)
    @inbounds begin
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

# The buoyancy derivative of the distributed condensate of a cell, liquid and ice at the temperature of the cell
@inline function condensate_buoyancy_derivativeᶜᶜᶜ(i, j, k, cl, s)
    λ, _ = condensate_liquid_fraction(s.phase_equilibrium, @inbounds(s.T[i, j, k]))
    return @inbounds λ * cl.b_qˡ[i, j, k] + (1 - λ) * cl.b_qⁱ[i, j, k]
end

@inline function condensate_buoyancy_derivativeᶜᶜᶠ(i, j, k, cl, s)
    bᵛ = @inbounds cl.b_qᵛ[i, j, k] + cl.b_qᵛ[i, j, k-1]
    return (condensate_buoyancy_derivativeᶜᶜᶜ(i, j, k, cl, s) + condensate_buoyancy_derivativeᶜᶜᶜ(i, j, k-1, cl, s) - bᵛ) / 2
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
        bᶜᵛ = condensate_buoyancy_derivativeᶜᶜᶠ(i, j, kₛ, cl, s)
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
            model.velocities, evaluated_state(model, fields.cloud), tracers[TKE_NAME])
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
    grid = model.grid
    name = AtmosphereModels.thermodynamic_density_name(model.formulation)
    launch!(grid.architecture, grid, :xyz, _draw_latent_conversion!, Gⁿ[name], grid, fields.cloud, continuity_density(model.dynamics))
    return nothing
end
