#####
##### Deep convection of the closure: the simplified Betts-Miller scheme
#####

using Oceananigans.Grids: znode
using Breeze.AtmosphereModels: continuity_density, liquid_ice_exner_exponent, thermodynamic_density_name
using Breeze.Thermodynamics: saturation_vapor_pressure, condensate_latent_energy

"""
$(TYPEDEF)

Detrainment of the condensate that does not rain out, ``(1 - ε) P``, into the top level of the convecting layer
(the highest level at which the lifted parcel is buoyant), as cloud liquid, or as cloud ice where the adjusted
temperature there is below freezing and the microphysics carries cloud ice.
"""
struct CloudTopDetrainment end

Base.summary(::CloudTopDetrainment) = "CloudTopDetrainment"

"""
$(TYPEDEF)

The simplified Betts-Miller (SBM) relaxation of deep convection of [Frierson (2007)](@cite Frierson2007), after
[Betts (1986)](@cite Betts1986) and [Betts and Miller (1986)](@cite BettsMiller1986), for the `convection` of a
[`TKEBasedTurbulenceClosure`](@ref). Deep convection only: the shallow branch of Frierson (2007, section 2c) is off,
since the closure's turbulence (SHOC) represents shallow convection.

Fields
======

- `time_scale`: the relaxation time ``τ`` (s); ``τ ≈ 2`` h in Betts (1986, after Eq. 10) and Betts and Miller
  (1986, Table 1), ``τ_{SBM} = 2`` h in the control of Frierson (2007, section 3).
- `relative_humidity`: the relative humidity ``RH_{SBM}`` of the reference humidity
  ``q_{ref} = RH_{SBM} \\, qˢ(T_{ref}, p)`` (Frierson 2007, section 2d; 0.7 in his control).
- `precipitation_efficiency`: the fraction ``ε`` of the condensed water that rains out at the surface; ``1 - ε`` is
  detrained as cloud condensate by `detrainment`. ``ε = 1`` is the scheme of the sources.
- `detrainment`: where ``1 - ε`` goes: [`CloudTopDetrainment`](@ref).

Algorithm, for each column and once per time step
=================================================

1. **Reference profiles** (Frierson 2007, section 2d). A parcel is lifted from the lowest level, conserving its moist
   static energy ``cᵖᵈ T + g z + ℒ qᵛ`` with the condensate falling out at once (a pseudoadiabat in height), and
   ``T_{ref}`` is its temperature. The top of the convecting layer is the level of zero buoyancy (LZB) of the parcel:
   the top of the first layer in which its virtual temperature exceeds that of the environment.
   ``q_{ref} = RH_{SBM} \\, qˢ(T_{ref})`` over liquid.
2. **First-guess relaxation**, Frierson (2007) Eqs. (1)–(2) (Betts 1986, Eqs. 4, 11–12), from the lowest level to
   the LZB, over the step ``Δt``:
   ``δq = -(q - q_{ref}) r``, ``δT = -(T - T_{ref}) r``, with ``r = 1 - e^{-Δt/τ}`` (``Δt/τ`` of the explicit
   relaxation, and the exact solution of ``∂ₜ x = -(x - x_{ref})/τ`` with a fixed reference, bounded for ``Δt > τ``).
3. **Deep-convection criterion**, Frierson (2007) Eqs. (3)–(4) and section 2b: with the precipitation due to drying
   ``P_q = -∑ δq \\, ρ Δz`` and due to warming ``P_T = ∑ cᵖᵐ δT \\, ρ Δz / ℒ``, there is deep convection only where
   ``P_q > 0`` and ``P_T > 0``. Elsewhere the scheme does nothing (the shallow branch is off).
4. **Enthalpy conservation**, Frierson (2007) Eqs. (5)–(6) (Betts 1986, Eq. 13b): ``T_{ref}`` is shifted by a
   height-independent amount so that the column moist enthalpy is conserved. Here the moist enthalpy is that of
   Breeze's thermodynamics, ``M = cᵖᵐ T + ℒˡ₀ qᵛ - (ℒⁱ₀ - ℒˡ₀) qⁱ = H + ℒˡ₀ qᵗ``, with ``H = ĉᵖ Π θˡⁱ`` the
   enthalpy that defines ``θˡⁱ``, and the shift ``Δ`` solves ``∑ ΔM \\, ρ Δz = 0`` exactly, including the heat
   capacities of the changed composition and the detrained condensate (Frierson's ``k / cᵖ`` to leading order).
   The precipitation is then ``P = P_q`` (Betts 1986, Eq. 14; Frierson 2007, section 2b).
5. **Precipitation and detrainment** (the design of this closure): ``ε P`` leaves the column as the surface
   precipitation flux `precipitation_rate` ``= ε P / Δt`` (kg m⁻² s⁻¹), carrying no moist enthalpy (Frierson 2007,
   Eq. 5); ``(1 - ε) P`` is detrained as cloud condensate at the LZB (`detrainment`).

The increments enter the prognostics as the interface keys say: the water ``δqᵛ + δqᶜ`` goes to the prognostic
moisture (and the detrained condensate to the cloud liquid or cloud ice of the microphysics when it carries them), and
the energy to the thermodynamic variable through the enthalpy, ``θˡⁱ = (H + ΔH) / (ĉᵖ Π)`` evaluated at the new
composition, never as a temperature tendency on ``θˡⁱ``. The column moist enthalpy ``∑ M ρ Δz`` is then unchanged and
the column water falls by exactly the precipitation ``ε P``, to round-off.

The scheme runs in the closure's hook after the solve of the TKE, `closure_after_first_solves!` (before the solves of
momentum, the scalars and the thermodynamic variable), once per step: in the final stage of the time stepper, over the
whole step (see `final_stage_time_step`). It requires the vertically implicit closure (the hooks run with the
implicit solves) and the liquid-ice potential temperature formulation.
"""
struct BettsMillerConvection{FT, D}
    time_scale :: FT
    relative_humidity :: FT
    precipitation_efficiency :: FT
    detrainment :: D
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return a [`BettsMillerConvection`](@ref) with relaxation time `time_scale` (s), reference relative humidity
`relative_humidity` and precipitation efficiency `precipitation_efficiency`, for the `convection` of a
[`TKEBasedTurbulenceClosure`](@ref).

```jldoctest
using Breeze

convection = BettsMillerConvection(time_scale = 3600)
convection.time_scale

# output
3600.0
```
"""
function BettsMillerConvection(FT::DataType = Oceananigans.defaults.FloatType;
                               time_scale = 7200,
                               relative_humidity = 0.8,
                               precipitation_efficiency = 1,
                               detrainment = CloudTopDetrainment())
    time_scale > 0 || throw(ArgumentError("BettsMillerConvection: time_scale must be positive, got $time_scale."))
    0 < relative_humidity <= 1 ||
        throw(ArgumentError("BettsMillerConvection: relative_humidity must be in (0, 1], got $relative_humidity."))
    0 <= precipitation_efficiency <= 1 ||
        throw(ArgumentError("BettsMillerConvection: precipitation_efficiency must be in [0, 1], got $precipitation_efficiency."))
    detrainment isa CloudTopDetrainment ||
        throw(ArgumentError("BettsMillerConvection: the only detrainment is CloudTopDetrainment()."))
    return BettsMillerConvection(convert(FT, time_scale), convert(FT, relative_humidity),
                                 convert(FT, precipitation_efficiency), detrainment)
end

@inline convert_eltype(::Type{FT}, c::BettsMillerConvection) where FT =
    BettsMillerConvection(convert(FT, c.time_scale), convert(FT, c.relative_humidity),
                          convert(FT, c.precipitation_efficiency), c.detrainment)

Base.summary(c::BettsMillerConvection{FT}) where FT =
    string("BettsMillerConvection{$FT}(τ = ", prettysummary(c.time_scale), ", RH = ", prettysummary(c.relative_humidity),
           ", ε = ", prettysummary(c.precipitation_efficiency), ")")

Base.show(io::IO, c::BettsMillerConvection) = print(io, summary(c))

#####
##### Fields
#####

build_convection_fields(grid, ::Nothing) = nothing

# `precipitation_rate` (kg m⁻² s⁻¹) of the last step, `accumulated_precipitation` (kg m⁻²) since construction (it is
# not checkpointed), the level of the top of the convecting layer (0 where there is no deep convection) and the
# reference temperature of the lifted parcel up to it.
build_convection_fields(grid, ::BettsMillerConvection) =
    (precipitation_rate = Field{Center, Center, Nothing}(grid),
     accumulated_precipitation = Field{Center, Center, Nothing}(grid),
     top_level = Field{Center, Center, Nothing}(grid),
     reference_temperature = CenterField(grid))

#####
##### The hook
#####

function AtmosphereModels.closure_after_first_solves!(closure_fields::TKEClosureFields, closure::FlavorOfTKEClosure, model, Δt)
    tke_after_first_solves!(closure_fields, closure, model, Δt)
    convect!(closure_fields.convection, closure_convection(closure), model, Δt)
    return nothing
end

tke_after_first_solves!(closure_fields, closure, model, Δt) = nothing

convect!(::Nothing, ::Nothing, model, Δt) = nothing

function convect!(fields, convection::BettsMillerConvection, model, Δt)
    Δtˢ = AtmosphereModels.final_stage_time_step(model.timestepper, model.clock, Δt)
    Δtˢ > 0 || return nothing
    betts_miller_convection!(fields, convection, model, Δtˢ)
    return nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Apply one step `Δt` of the [`BettsMillerConvection`](@ref) `convection` to the prognostics of `model`, recording
its precipitation in `fields` (see `build_convection_fields`).
"""
function betts_miller_convection!(fields, convection, model, Δt)
    grid = model.grid
    state, carries_ice = convection_state(model)
    FT = eltype(grid)
    @apply_regionally launch!(grid.architecture, grid, :xy, _betts_miller_convection!, fields, convection, grid, state,
                              convert(FT, Δt), carries_ice)
    return nothing
end

# The prognostics and thermodynamic context the convection reads and writes, and whether the detrained condensate can
# be ice: the cloud liquid and ice prognostics of a non-equilibrium microphysics, or else the moisture of an
# equilibrium one (whose saturation adjustment then partitions it)
function convection_state(model)
    thermodynamic_density_name(model.formulation) === :ρθ ||
        throw(ArgumentError("BettsMillerConvection requires the liquid-ice potential temperature formulation, but the " *
                            "model formulation is $(summary(model.formulation))."))
    names = keys(Oceananigans.prognostic_fields(model))
    mf = model.microphysical_fields
    liquid = :ρqᶜˡ ∈ names ? mf.ρqᶜˡ : model.moisture_density
    ice = :ρqᶜⁱ ∈ names ? mf.ρqᶜⁱ : liquid
    carries_ice = :ρqᶜⁱ ∈ names || !(:ρqᶜˡ ∈ names)
    state = (ρ = total_density(model.dynamics),
             ρᶜ = continuity_density(model.dynamics),
             ρθ = Oceananigans.prognostic_fields(model.formulation).ρθ,
             ρqᵛᵉ = model.moisture_density,
             ρqᶜˡ = liquid,
             ρqᶜⁱ = ice,
             p = dynamics_pressure(model.dynamics),
             pˢᵗ = standard_pressure(model.dynamics),
             κ̂ = liquid_ice_exner_exponent(model.formulation),
             microphysics = model.microphysics,
             microphysical_fields = mf,
             constants = model.thermodynamic_constants)
    return state, carries_ice
end

# The thermodynamic state of the environment at level k: its mass per unit area ρ Δz, moisture mass fractions q,
# enthalpy H = ĉᵖ Π θˡⁱ, heat capacity cᵖᵐ and temperature T = (H + ℒˡ₀ qˡ + ℒⁱ₀ qⁱ) / cᵖᵐ
@inline function convective_environment(i, j, k, grid, s)
    @inbounds begin
        ρ = s.ρ[i, j, k]
        θ = s.ρθ[i, j, k] / s.ρᶜ[i, j, k]
        qᵛᵉ = s.ρqᵛᵉ[i, j, k] / ρ
        p = s.p[i, j, k]
    end
    m = ρ * Δzᶜᶜᶜ(i, j, k, grid)
    q = grid_moisture_fractions(i, j, k, grid, s.microphysics, ρ, qᵛᵉ, s.microphysical_fields)
    ĉᵖ = vapor_equivalent_heat_capacity(q, s.constants)
    Π = (p / s.pˢᵗ)^exner_exponent(s.κ̂, q, s.constants)
    H = ĉᵖ * Π * θ
    cᵖᵐ = mixture_heat_capacity(q, s.constants)
    T = (H + condensate_latent_energy(q, s.constants)) / cᵖᵐ
    return (; ρ, m, q, p, T, cᵖᵐ, z = znode(i, j, k, grid, Center(), Center(), Center()))
end

# Saturation specific humidity over liquid of air at temperature T and pressure p that holds no condensate
@inline function liquid_saturation_specific_humidity(T, p, constants)
    pᵛ⁺ = saturation_vapor_pressure(T, constants, PlanarLiquidSurface())
    ϵ = dry_air_gas_constant(constants) / vapor_gas_constant(constants)
    return ϵ * pᵛ⁺ / max(p - (1 - ϵ) * pᵛ⁺, ϵ * pᵛ⁺)
end

@inline virtual_temperature(T, qᵛ, qᶜ, constants) =
    T * (1 + (vapor_gas_constant(constants) / dry_air_gas_constant(constants) - 1) * qᵛ - qᶜ)

# The temperature at height z and pressure p of the pseudoadiabatic parcel of moist static energy h, cᵖᵈ T + g z + ℒ q,
# that holds vapor qᵛ below its saturation, and its vapor
@inline function lifted_parcel(h, qᵛ, z, p, ℒ, constants)
    cᵖᵈ = constants.dry_air.heat_capacity
    g = constants.gravitational_acceleration
    T = (h - g * z - ℒ * qᵛ) / cᵖᵈ
    qˢ = liquid_saturation_specific_humidity(T, p, constants)
    saturated = qˢ < qᵛ
    # Newton iterations on cᵖᵈ T + ℒ qˢ(T, p) = h - g z, from the unsaturated temperature, which is too cold
    Tˢ = T
    for _ in 1:6
        qˢ⁺ = liquid_saturation_specific_humidity(Tˢ, p, constants)
        f = cᵖᵈ * Tˢ + ℒ * qˢ⁺ - (h - g * z)
        f′ = cᵖᵈ + ℒ * qˢ⁺ * saturation_vapor_pressure_log_slope(Tˢ, constants, PlanarLiquidSurface())
        Tˢ -= f / f′
    end
    qˢ = liquid_saturation_specific_humidity(Tˢ, p, constants)
    return ifelse(saturated, Tˢ, T), ifelse(saturated, qˢ, qᵛ)
end

# The first-guess relaxation increments (δT, δqᵛ) at level k, Frierson (2007) Eqs. (1)–(2)
@inline function first_guess_increments(e, Tʳ, convection, r, constants)
    qʳ = convection.relative_humidity * liquid_saturation_specific_humidity(Tʳ, e.p, constants)
    return r * (Tʳ - e.T), r * (qʳ - e.q.vapor)
end

# The new composition at level k, with the vapor increment δqᵛ and the detrained condensate δqᶜ in phase `ice`
@inline function adjusted_fractions(q, δqᵛ, δqᶜ, ice)
    δqˡ = ifelse(ice, zero(δqᶜ), δqᶜ)
    δqⁱ = ifelse(ice, δqᶜ, zero(δqᶜ))
    return MoistureMassFractions(q.vapor + δqᵛ, q.liquid + δqˡ, q.ice + δqⁱ), δqⁱ
end

@kernel function _betts_miller_convection!(fields, convection, grid, s, Δt, carries_ice)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)
    constants = s.constants
    FT = typeof(Δt)
    cᵖᵈ = constants.dry_air.heat_capacity
    g = constants.gravitational_acceleration
    ℒˡ₀ = absolute_zero_latent_heat(constants, constants.liquid)
    ℒᶠ₀ = absolute_zero_latent_heat(constants, constants.ice) - ℒˡ₀
    Tᶠ = convert(FT, 273.15) # freezing temperature that chooses the phase of the detrained condensate
    r = 1 - exp(-Δt / convection.time_scale)
    ε = convection.precipitation_efficiency
    Tʳ = fields.reference_temperature

    # 1. The parcel lifted from the lowest level, its reference temperature and its level of zero buoyancy
    e₁ = convective_environment(i, j, 1, grid, s)
    ℒ = liquid_latent_heat(e₁.T, constants)
    h = cᵖᵈ * e₁.T + g * e₁.z + ℒ * e₁.q.vapor
    qᵖ = e₁.q.vapor
    @inbounds Tʳ[i, j, 1] = e₁.T
    top = 0
    rising = true
    for k in 2:Nz
        e = convective_environment(i, j, k, grid, s)
        Tᵖ, qᵖ = lifted_parcel(h, qᵖ, e.z, e.p, ℒ, constants)
        buoyant = virtual_temperature(Tᵖ, qᵖ, zero(FT), constants) >
                  virtual_temperature(e.T, e.q.vapor, e.q.liquid + e.q.ice, constants)
        rising = rising & (buoyant | (top == 0))
        top = ifelse(rising & buoyant, k, top)
        @inbounds Tʳ[i, j, k] = Tᵖ
    end

    # 2-3. The first-guess precipitation due to drying, Pq, and due to warming, PT, Frierson (2007) Eqs. (3)–(4)
    Pq = zero(FT)
    PT = zero(FT)
    for k in 1:top
        e = convective_environment(i, j, k, grid, s)
        δT, δqᵛ = first_guess_increments(e, @inbounds(Tʳ[i, j, k]), convection, r, constants)
        Pq -= e.m * δqᵛ
        PT += e.m * e.cᵖᵐ * δT / liquid_latent_heat(e.T, constants)
    end
    deep = (top > 0) & (Pq > 0) & (PT > 0)
    top = ifelse(deep, top, 0)
    Pq = ifelse(deep, Pq, zero(FT))

    # The detrained condensate (1 - ε) Pq at the top, in the phase of its adjusted first-guess temperature
    eᵗ = convective_environment(i, j, max(top, 1), grid, s)
    δTᵗ, _ = first_guess_increments(eᵗ, @inbounds(Tʳ[i, j, max(top, 1)]), convection, r, constants)
    ice = carries_ice & (eᵗ.T + δTᵗ < Tᶠ)
    δqᶜᵗ = (1 - ε) * Pq / eᵗ.m

    # 4. The uniform shift Δ of the adjusted temperature that conserves the column moist enthalpy,
    #    ∑ m [cᵖᵐ⁺ (T + δT - Δ) - cᵖᵐ T + ℒˡ₀ δqᵛ - ℒᶠ₀ δqⁱ] = 0, Frierson (2007) Eqs. (5)–(6)
    A = zero(FT)
    B = zero(FT)
    for k in 1:top
        e = convective_environment(i, j, k, grid, s)
        δT, δqᵛ = first_guess_increments(e, @inbounds(Tʳ[i, j, k]), convection, r, constants)
        q⁺, δqⁱ = adjusted_fractions(e.q, δqᵛ, ifelse(k == top, δqᶜᵗ, zero(FT)), ice)
        cᵖᵐ⁺ = mixture_heat_capacity(q⁺, constants)
        A += e.m * (cᵖᵐ⁺ * (e.T + δT) - e.cᵖᵐ * e.T + ℒˡ₀ * δqᵛ - ℒᶠ₀ * δqⁱ)
        B += e.m * cᵖᵐ⁺
    end
    Δ = ifelse(deep, A / ifelse(deep, B, one(FT)), zero(FT))

    # 5. The increments of the prognostics: water on the moisture (and the detrained condensate on the cloud
    #    condensate the microphysics carries), energy on θˡⁱ through the enthalpy H = cᵖᵐ T - ℒˡ₀ qˡ - ℒⁱ₀ qⁱ
    for k in 1:top
        e = convective_environment(i, j, k, grid, s)
        δT, δqᵛ = first_guess_increments(e, @inbounds(Tʳ[i, j, k]), convection, r, constants)
        δqᶜ = ifelse(k == top, δqᶜᵗ, zero(FT))
        q⁺, _ = adjusted_fractions(e.q, δqᵛ, δqᶜ, ice)
        T⁺ = e.T + δT - Δ
        H⁺ = mixture_heat_capacity(q⁺, constants) * T⁺ - condensate_latent_energy(q⁺, constants)
        Π⁺ = (e.p / s.pˢᵗ)^exner_exponent(s.κ̂, q⁺, constants)
        θ⁺ = H⁺ / (vapor_equivalent_heat_capacity(q⁺, constants) * Π⁺)
        @inbounds begin
            s.ρθ[i, j, k] = s.ρᶜ[i, j, k] * θ⁺
            s.ρqᵛᵉ[i, j, k] += e.ρ * δqᵛ
            s.ρqᶜˡ[i, j, k] += e.ρ * ifelse(ice, zero(FT), δqᶜ)
            s.ρqᶜⁱ[i, j, k] += e.ρ * ifelse(ice, δqᶜ, zero(FT))
        end
    end

    @inbounds begin
        fields.precipitation_rate[i, j, 1] = ε * Pq / Δt
        fields.accumulated_precipitation[i, j, 1] += ε * Pq
        fields.top_level[i, j, 1] = top
    end
end
