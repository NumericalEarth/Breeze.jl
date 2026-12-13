#####
##### The global total-energy fixer of the spectral dynamics
#####
##### The total energy of the hydrostatic primitive equations, per unit area of a column with its top at p = 0,
#####
#####     E = ∫ (cᵖᵈ T + K) dp / g + pˢ Φˢ / g,
#####
##### is conserved by the adiabatic, frictionless equations. Its discrete form here is that of the layers of
##### Breeze: T = Π θ with the layer Exner function of Simmons and Burridge,
#####
#####     Πₖ = (p⁻ Πᶠ⁻ - p⁺ Πᶠ⁺) / ((1 + κ) Δpₖ),
#####
##### which is exactly the mean of Π over the layer by pressure, so that cᵖᵈ θₖ Πₖ Δpₖ / g is the exact enthalpy
##### of a layer of uniform θ. With θₖ = ρθ g Δz / Δp (`_divide_by_layer_density!`) the enthalpy of a cell is
##### cᵖᵈ Πₖ ρθ Az Δz, its kinetic energy Az Δpₖ / g (u² + v²) / 2 with the collocated velocities, and the
##### column adds Az pˢ Φˢ / g. With a model top at pᵗ > 0 the lid does work and E is not an invariant.
#####
##### The fixer (IFS / CAM practice) restores E to its value at the start of the step by one temperature
##### increment ΔT, uniform over the sphere at fixed pressure, so that each layer takes cᵖᵈ ΔT Δpₖ / g: its share
##### by mass. At fixed pressure E is linear in T, so the restoration is exact to rounding in one pass:
#####
#####     ΔT = (E⁰ - E) / (cᵖᵈ Σ Az Δp / g),     ρθ += ρ ΔT / Πₖ    (ρ = Δp / (g Δz)).
#####
##### The surface pressure, the velocities and the water are not touched: the fixer keeps every mass.
##### The two sums are compensated column sums combined in pairs (`reduce_mass_fixer_rows!`); ΔT is computed on
##### the device by every thread of the increment from the reduced sums, so that nothing is read back.
#####
##### Dry air only: the moist form, with the latent terms of the liquid-ice potential temperature, is to come.
#####

# Internal prototyping switch (not public API), as `MASS_FIXER`: `true` turns the energy fixer on
const ENERGY_FIXER = Ref(false)

# The reference E⁰ of each model, a 1×2×2 device array of (sum, carry) pairs, keyed by the identity of the
# array of its surface pressure (an `IdDict`: arrays hash by value). It holds one small array per model.
const ENERGY_REFERENCES = IdDict{Any, Any}()

@inline surface_geopotential_value(Φˢ::Number, i) = Φˢ
@inline surface_geopotential_value(Φˢ, i) = @inbounds Φˢ[i, 1, 1]

# The compensated sums of E and of cᵖᵈ Az Δp / g over the column i
@inline function column_energy!(P, i, grid, ρθ, u, v, A, B, pˢ, Φˢ, pˢᵗ, κ, cᵖᵈ, g, Nz)
    FT = eltype(P)
    @inbounds begin
        Az = Azᶜᶜᵃ(i, 1, 1, grid)
        e, c = neumaier(zero(FT), zero(FT), convert(FT, Az * pˢ[i, 1, 1] * surface_geopotential_value(Φˢ, i) / g))
        h = d = zero(FT)
        p⁻ = interface_pressure(i, 1, 1, A, B, pˢ)
        Πᶠ⁻ = (p⁻ / pˢᵗ)^κ
        for k in 1:Nz
            p⁺ = interface_pressure(i, 1, k+1, A, B, pˢ)
            Πᶠ⁺ = (p⁺ / pˢᵗ)^κ
            Δp = layer_pressure_thickness(i, 1, k, A, B, pˢ)
            Π = layer_exner_function(p⁻, Πᶠ⁻, p⁺, Πᶠ⁺, Δp, κ)
            Az = Azᶜᶜᵃ(i, 1, k, grid)
            m = Az * Δp / g
            K = (u[i, 1, k]^2 + v[i, 1, k]^2) / 2
            e, c = neumaier(e, c, convert(FT, cᵖᵈ * Π * ρθ[i, 1, k] * Az * Δzᶜᶜᶜ(i, 1, k, grid)))
            e, c = neumaier(e, c, convert(FT, m * K))
            h, d = neumaier(h, d, convert(FT, cᵖᵈ * m))
            p⁻ = p⁺
            Πᶠ⁻ = Πᶠ⁺
        end
        P[i, 1, 1] = e
        P[i, 2, 1] = c
        P[i, 1, 2] = h
        P[i, 2, 2] = d
    end
    return nothing
end

@kernel function _energy_fixer_columns!(P, grid, ρθ, u, v, A, B, pˢ, Φˢ, pˢᵗ, κ, cᵖᵈ, g, Nz)
    i = @index(Global)
    column_energy!(P, i, grid, ρθ, u, v, A, B, pˢ, Φˢ, pˢᵗ, κ, cᵖᵈ, g, Nz)
end

# ρθ += ρ ΔT / Πₖ in the column i, with ΔT = (E⁰ - E) / (cᵖᵈ M) from the reduced sums
@kernel function _add_energy_fixer_increment!(ρθ, grid, S⁰, S, A, B, pˢ, pˢᵗ, κ, g, Nz)
    i = @index(Global)
    @inbounds begin
        E⁰ = S⁰[1, 1, 1] + S⁰[1, 2, 1]
        E = S[1, 1, 1] + S[1, 2, 1]
        H = S[1, 1, 2] + S[1, 2, 2]
        ΔT = (E⁰ - E) / H
        p⁻ = interface_pressure(i, 1, 1, A, B, pˢ)
        Πᶠ⁻ = (p⁻ / pˢᵗ)^κ
        for k in 1:Nz
            p⁺ = interface_pressure(i, 1, k+1, A, B, pˢ)
            Πᶠ⁺ = (p⁺ / pˢᵗ)^κ
            Δp = layer_pressure_thickness(i, 1, k, A, B, pˢ)
            Π = layer_exner_function(p⁻, Πᶠ⁻, p⁺, Πᶠ⁺, Δp, κ)
            ρθ[i, 1, k] += Δp / (g * Δzᶜᶜᶜ(i, 1, k, grid)) * ΔT / Π
            p⁻ = p⁺
            Πᶠ⁻ = Πᶠ⁺
        end
    end
end

function energy_fixer_arguments(model)
    dynamics = model.dynamics
    constants = model.thermodynamic_constants
    cᵖᵈ = constants.dry_air.heat_capacity
    κ = dry_air_gas_constant(constants) / cᵖᵈ
    g = constants.gravitational_acceleration
    FT = eltype(model.grid)
    return (dynamics.pressure_coefficient, dynamics.surface_pressure_coefficient, dynamics.surface_pressure,
            dynamics.surface_geopotential, convert(FT, dynamics.standard_pressure), convert(FT, κ),
            convert(FT, cᵖᵈ), convert(FT, g))
end

# The reduced sums (E, cᵖᵈ M) of the state, as (sum, carry) pairs in a 1×2×2 device array
function global_energy_sums(model)
    grid = model.grid
    arch = grid.architecture
    N, _, Nz = size(grid)
    A, B, pˢ, Φˢ, pˢᵗ, κ, cᵖᵈ, g = energy_fixer_arguments(model)
    ρθ = thermodynamic_density(model.formulation)
    u, v, _ = model.velocities
    P = similar(parent(pˢ), eltype(grid), N, 2, 2)
    launch_transform_kernel!(arch, _energy_fixer_columns!, N, P, grid, ρθ, u, v, A, B, pˢ, Φˢ, pˢᵗ, κ, cᵖᵈ, g, Nz)
    return reduce_mass_fixer_rows!(arch, P, Val(2))
end

"""
    total_energy(model)

The discrete total energy of the spectral hydrostatic model, in J, from its prognostic fields (see the head
of `energy_fixer.jl`). One read from the device: for diagnostics and tests, not for the step.
"""
function total_energy(model)
    S = Array(global_energy_sums(model))
    return S[1, 1, 1] + S[1, 2, 1]
end

check_energy_fixer_model(model::DrySpectralHydrostaticModel) = nothing
check_energy_fixer_model(model) =
    throw(ArgumentError("the energy fixer is implemented for dry air only"))

"""
    record_energy_reference!(model)

Keep the total energy of the present state as the reference of `apply_energy_fixer!`. A stepper calls it once
at the start of every step, when `ENERGY_FIXER[]` is on. One reduction on the device, nothing read back.
"""
function record_energy_reference!(model)
    ENERGY_FIXER[] || return nothing
    check_energy_fixer_model(model)
    ENERGY_REFERENCES[parent(model.dynamics.surface_pressure)] = global_energy_sums(model)
    return nothing
end

"""
    apply_energy_fixer!(model, Δt)

The global total-energy fixer, when `ENERGY_FIXER[]` is on: the state takes the uniform temperature increment
ΔT, at fixed pressure and distributed by layer mass, that returns its total energy to the reference that
`record_energy_reference!` kept at the start of the step.

A stepper calls it explicitly, exactly once per step, after the split or column physics of the step and before
its final `update_state!`. It reads the prognostic fields only (ρθ, u, v, pˢ), with the Exner functions
recomputed from pˢ, so it is safe on a state whose diagnostics are stale; the stepper's `update_state!` then
diagnoses the corrected state. Two reductions and two launches on the device, nothing read back.

No physics energy input is added to the reference: what the physics of the step puts into the stage
tendencies is taken out with the error of the dynamics. Physics split after this call (the microphysics update
of MIS3C-exponential) enters the reference of the next step, and is kept. `Δt` is not used yet: it is there for
a reference that adds the physics input over the step.
"""
function apply_energy_fixer!(model, Δt)
    ENERGY_FIXER[] || return nothing
    check_energy_fixer_model(model)
    pˢ = model.dynamics.surface_pressure
    S⁰ = get(ENERGY_REFERENCES, parent(pˢ), nothing)
    isnothing(S⁰) && throw(ArgumentError("apply_energy_fixer! needs record_energy_reference! at the start of the step"))
    grid = model.grid
    N, _, Nz = size(grid)
    A, B, _, _, pˢᵗ, κ, _, g = energy_fixer_arguments(model)
    S = global_energy_sums(model)
    ρθ = thermodynamic_density(model.formulation)
    launch_transform_kernel!(grid.architecture, _add_energy_fixer_increment!, N, ρθ, grid, S⁰, S, A, B, pˢ, pˢᵗ, κ, g, Nz)
    return nothing
end
