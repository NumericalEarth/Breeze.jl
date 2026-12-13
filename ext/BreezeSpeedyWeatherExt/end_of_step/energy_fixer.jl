#####
##### The global total-energy fixer of the spectral dynamics, dry and moist
#####
##### THE ENERGY. The total energy of the hydrostatic equations, per unit area of a column below a top at
##### constant pressure, is the one that the energy ledgers of the core balance:
#####
#####     E = ∫ (H + K + e) dp / g + pˢ Φˢ / g,
#####
##### with H the enthalpy per unit mass of the moist air that the liquid-ice potential temperature defines,
#####
#####     H = ĉᵖ Π θ,    ĉᵖ = qᵈ cᵖᵈ + qᵗ cᵖᵛ,    so that    H = cᵖᵐ T - ℒˡ₀ qˡ - ℒⁱ₀ qⁱ
#####
##### for any partition of the water among its phases and species (`layer_enthalpy_density`): the enthalpy
##### of every water species (vapour, cloud liquid and ice, rain, snow, …) relative to vapour at the energy
##### reference temperature of the constants, with the heat capacities of the thermodynamic constants. It
##### needs only the total water qᵗ, the sum of all the water densities of the model (`water_densities`),
##### and reduces to cᵖᵈ T for dry air. K = (u² + v²) / 2 is the kinetic energy of the collocated
##### velocities, e that of the turbulence when a TKE closure carries it (`ρe`). The work of the air on a
##### top at pᵗ > 0 is the change of - Φᵗ pᵗ / g, which E leaves out (test/hydrostatic_energy_ledger.jl), so
##### E is conserved with or without a top above p = 0. Πₖ is the layer Exner function of Simmons and
##### Burridge, the mean of Π over the layer by pressure, recomputed here from pˢ; the layer density is
##### ρ = Δp / (g Δz), that of the coordinate, so the fixer reads the prognostic fields alone and is safe on
##### a state whose diagnostics are stale.
#####
##### THE SOURCES. What crosses the boundaries of the columns is booked from the ledgers that the physics
##### already keeps, as compensated totals per unit area (J m⁻²):
#####
#####   - `dynamics.moisture.ledger.precipitation_energy` (less its carry): the water that leaves through the
#####     ground with its enthalpy at the temperature of its layer and in its phase, P (cˡ T - ℒˡ₀) for rain,
#####     the ice term for snow, plus P Φˢ and its kinetic energy: an energy sink;
#####   - `closure_fields.ledger.surface_energy` of the moist turbulent mixing: the sensible heat flux and the
#####     vapour from the ground with its enthalpy cᵖᵛ Tˢ + Φˢ and its kinetic energy: an energy source. The
#####     work of the surface stress is kinetic energy returned as heat in the lowest layer: nothing leaves.
#####
##### The radiation of a `RadiativeTransferModel` and a forcing of the energy are not booked yet: the fixer
##### refuses a model that has them rather than fix their energy away. The spectral core has no radiation.
#####
##### THE FIXER (IFS / CAM practice). Over the window from `record_energy_reference!` to `apply_energy_fixer!`
#####
#####     E_target = E⁰ + (B - B⁰),     B = Σ Az (surface_energy - precipitation_energy),
#####
##### and the state takes the uniform increment ΔT of the enthalpy temperature H / ĉᵖ, at fixed pressure and
##### water: ρθ += ρ ΔT / Πₖ, so that each layer takes ĉᵖ ΔT Δp / g, its share by mass. E is linear in ρθ at
##### fixed pressure and water, so one pass is exact to rounding:
#####
#####     ΔT = (E_target - E) / Σ Az ĉᵖ Δp / g.
#####
##### (With condensate the temperature itself changes by ΔT ĉᵖ / cᵖᵐ, within (cˡ - cᵖᵛ) qᶜ / cᵖ of uniform.)
##### pˢ, the velocities, the water and the tracers are not touched: every mass is kept.
#####
##### THE COST. Each of the two calls is one column-sum kernel and two small combining launches
##### (`reduce_mass_fixer_rows!`, the compensated sums of the mass fixer); the apply adds one increment kernel
##### that computes ΔT on the device from the reduced sums. Nothing is read back.
#####

# Internal prototyping switch (not public API), as `MASS_FIXER`: `true` turns the energy fixer on
const ENERGY_FIXER = Ref(false)

# The reference of each model, a 1×2×3 device array of (sum, carry) pairs of (E, Σ ĉᵖ m, B), keyed by the
# identity of the array of its surface pressure (an `IdDict`: arrays hash by value). It is recomputed from
# the state at the start of every step, so nothing of it carries over between steps: a restart restores it.
const ENERGY_REFERENCES = IdDict{Any, Any}()

@inline surface_geopotential_value(Φˢ::Number, i) = Φˢ
@inline surface_geopotential_value(Φˢ, i) = @inbounds Φˢ[i, 1, 1]

@inline tke_density(::Nothing, i, k) = false
@inline tke_density(ρe, i, k) = @inbounds ρe[i, 1, k]

# The booked sources of the column, per unit area: (field, sign) pairs
@inline column_sources(i, ::Tuple{}) = false
@inline column_sources(i, sources::Tuple) =
    @inbounds first(sources)[2] * first(sources)[1][i, 1, 1] + column_sources(i, Base.tail(sources))

# The compensated sums of E, of Σ ĉᵖ Az Δp / g and of the booked sources B over the column i
@inline function column_energy!(P, i, grid, ρθ, u, v, ρqˣ, ρe, sources, A, B, pˢ, Φˢ, pˢᵗ, κ, cᵖᵈ, cᵖᵛ, g, Nz)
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
            Δz = Δzᶜᶜᶜ(i, 1, k, grid)
            ρ = Δp / (g * Δz)
            ρqᵗ = water_sum(i, 1, k, ρqˣ)
            ρĉᵖ = cᵖᵈ * (ρ - ρqᵗ) + cᵖᵛ * ρqᵗ
            K = (u[i, 1, k]^2 + v[i, 1, k]^2) / 2
            e, c = neumaier(e, c, convert(FT, Az * Δz * ρĉᵖ * Π * ρθ[i, 1, k] / ρ))
            e, c = neumaier(e, c, convert(FT, Az * Δp / g * K))
            e, c = neumaier(e, c, convert(FT, Az * Δz * tke_density(ρe, i, k)))
            h, d = neumaier(h, d, convert(FT, Az * Δz * ρĉᵖ))
            p⁻ = p⁺
            Πᶠ⁻ = Πᶠ⁺
        end
        P[i, 1, 1] = e
        P[i, 2, 1] = c
        P[i, 1, 2] = h
        P[i, 2, 2] = d
        P[i, 1, 3] = convert(FT, Azᶜᶜᵃ(i, 1, 1, grid) * column_sources(i, sources))
        P[i, 2, 3] = zero(FT)
    end
    return nothing
end

@kernel function _energy_fixer_columns!(P, grid, ρθ, u, v, ρqˣ, ρe, sources, A, B, pˢ, Φˢ, pˢᵗ, κ, cᵖᵈ, cᵖᵛ, g, Nz)
    i = @index(Global)
    column_energy!(P, i, grid, ρθ, u, v, ρqˣ, ρe, sources, A, B, pˢ, Φˢ, pˢᵗ, κ, cᵖᵈ, cᵖᵛ, g, Nz)
end

@inline reduced(S, d) = @inbounds S[1, 1, d] + S[1, 2, d]

# ρθ += ρ ΔT / Πₖ in the column i, with ΔT = (E⁰ + B - B⁰ - E) / Σ ĉᵖ m from the reduced sums
@kernel function _add_energy_fixer_increment!(ρθ, grid, S⁰, S, A, B, pˢ, pˢᵗ, κ, g, Nz)
    i = @index(Global)
    @inbounds begin
        ΔT = ((reduced(S⁰, 1) - reduced(S, 1)) + (reduced(S, 3) - reduced(S⁰, 3))) / reduced(S, 2)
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

# All the water densities of the model (vapour and every condensate species), whose sum is qᵗ
energy_water_densities(model::DrySpectralHydrostaticModel) = ()
energy_water_densities(model) = water_densities(model)

# The turbulent kinetic energy density, when a TKE closure carries it
energy_tke_density(model) = model.closure_fields isa MoistTurbulentMixing && haskey(model.tracers, :ρe) ? model.tracers.ρe : nothing

# The booked sources, as (field, sign) pairs of accumulated totals per unit area
precipitation_sources(model::DrySpectralHydrostaticModel) = ()
function precipitation_sources(model)
    ledger = model.dynamics.moisture.ledger
    return ((ledger.precipitation_energy, -1), (ledger.precipitation_energy_carry, +1))
end

surface_sources(closure_fields::MoistTurbulentMixing) = ((closure_fields.ledger.surface_energy, +1),)
surface_sources(closure_fields) = ()

booked_energy_sources(model) = (precipitation_sources(model)..., surface_sources(model.closure_fields)...)

unforced(f) = f isa Returns && iszero(f.value)

function check_energy_fixer_model(model)
    isnothing(model.radiation) ||
        throw(ArgumentError("the energy fixer does not book radiation yet: it would fix its energy away"))
    for name in (:ρθ, :ρE)
        haskey(model.forcing, name) && !unforced(model.forcing[name]) &&
            throw(ArgumentError("the energy fixer does not book a forcing of $name: it would fix its energy away"))
    end
    return nothing
end

function energy_fixer_arguments(model)
    dynamics = model.dynamics
    constants = model.thermodynamic_constants
    FT = eltype(model.grid)
    cᵖᵈ = constants.dry_air.heat_capacity
    cᵖᵛ = constants.vapor.heat_capacity
    κ = dry_air_gas_constant(constants) / cᵖᵈ
    g = constants.gravitational_acceleration
    return (dynamics.pressure_coefficient, dynamics.surface_pressure_coefficient, dynamics.surface_pressure,
            dynamics.surface_geopotential, convert(FT, dynamics.standard_pressure), convert(FT, κ),
            convert(FT, cᵖᵈ), convert(FT, cᵖᵛ), convert(FT, g))
end

# The reduced sums (E, Σ ĉᵖ m, B) of the state, as (sum, carry) pairs in a 1×2×3 device array
function global_energy_sums(model)
    grid = model.grid
    arch = grid.architecture
    N, _, Nz = size(grid)
    A, B, pˢ, Φˢ, pˢᵗ, κ, cᵖᵈ, cᵖᵛ, g = energy_fixer_arguments(model)
    ρθ = thermodynamic_density(model.formulation)
    u, v, _ = model.velocities
    P = similar(parent(pˢ), eltype(grid), N, 2, 3)
    launch_transform_kernel!(arch, _energy_fixer_columns!, N, P, grid, ρθ, u, v, energy_water_densities(model),
                             energy_tke_density(model), booked_energy_sources(model), A, B, pˢ, Φˢ, pˢᵗ, κ, cᵖᵈ, cᵖᵛ, g, Nz)
    return reduce_mass_fixer_rows!(arch, P, Val(2))
end

"""
    total_energy(model)

The discrete total energy of the spectral hydrostatic model and its booked boundary sources, in J, from its
prognostic fields and ledgers (see the head of `energy_fixer.jl`): a named tuple `(; E, B)`. One read from the
device: for diagnostics and tests, not for the step.
"""
function total_energy(model)
    S = Array(global_energy_sums(model))
    return (E = S[1, 1, 1] + S[1, 2, 1], B = S[1, 1, 3] + S[1, 2, 3])
end

"""
    record_energy_reference!(model)

Keep the total energy and the booked sources of the present state as the reference of `apply_energy_fixer!`.
A stepper calls it at the start of every step, before any physics of the step, when `ENERGY_FIXER[]` is on.
One reduction on the device, nothing read back. The reference is a function of the state and the ledgers
alone, so a restart from a completed step restores it.
"""
function record_energy_reference!(model)
    ENERGY_FIXER[] || return nothing
    check_energy_fixer_model(model)
    ENERGY_REFERENCES[parent(model.dynamics.surface_pressure)] = global_energy_sums(model)
    return nothing
end

"""
    apply_energy_fixer!(model, Δt)

The global total-energy fixer, when `ENERGY_FIXER[]` is on: the state takes the uniform increment ΔT of the
enthalpy temperature, at fixed pressure and water and distributed by layer mass, that returns its total energy
to the reference of `record_energy_reference!` plus the sources booked in the ledgers since then.

Convention: the reference is captured at the start of the step, before any physics; the fixer is applied once,
after the physics inside the window and before the final `update_state!` of the step. Every source of energy
in the window is either booked (surface fluxes, precipitation) or internal (phase changes, the conversions of
the turbulence, the frictional heating of falling water), so only the residual of the dynamics and the
numerics is corrected. Physics after the call (in MIS3C-exponential: the fallout of the condensate, the
microphysics update and the column mixing at the end of the step) enters the reference of the next step as it
is, so it is never fixed away either. The fixer reads the prognostic fields and the ledgers only, with the
Exner functions recomputed from pˢ, so it is safe on a state whose diagnostics are stale.

`Δt` is not used: the booked sources are accumulated totals, not rates.
"""
function apply_energy_fixer!(model, Δt)
    ENERGY_FIXER[] || return nothing
    pˢ = model.dynamics.surface_pressure
    S⁰ = get(ENERGY_REFERENCES, parent(pˢ), nothing)
    isnothing(S⁰) && throw(ArgumentError("apply_energy_fixer! needs record_energy_reference! at the start of the step"))
    grid = model.grid
    N, _, Nz = size(grid)
    A, B, _, _, pˢᵗ, κ, _, _, g = energy_fixer_arguments(model)
    S = global_energy_sums(model)
    ρθ = thermodynamic_density(model.formulation)
    launch_transform_kernel!(grid.architecture, _add_energy_fixer_increment!, N, ρθ, grid, S⁰, S, A, B, pˢ, pˢᵗ, κ, g, Nz)
    return nothing
end
