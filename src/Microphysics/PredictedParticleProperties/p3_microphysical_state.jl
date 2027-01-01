using Oceananigans: CenterField, Field, set!
using Oceananigans.Fields: ZeroField
using Oceananigans.Grids: Center
using Oceananigans.Operators: ℑzᵃᵃᶜ

using Breeze.AtmosphereModels: AtmosphereModels as AM
using Breeze.AtmosphereModels: AbstractMicrophysicalState

using Breeze: Microphysics

const P3 = PredictedParticlePropertiesMicrophysics

# Rain and the prognostic ice particles (including their liquid coating) are not
# equilibrating cloud liquid in the saturated displacement used by the closure.
@inline AM.precipitating_mass_fraction(i, j, k, ::P3, μ) =
    @inbounds μ.qʳ[i, j, k] + μ.qⁱ[i, j, k] + μ.qʷⁱ[i, j, k]

# Liquid (cloud + rain + liquid on ice) and ice, partitioned as in `moisture_fractions`
function AM.liquid_mass_fraction(::P3, model)
    μ = model.microphysical_fields
    return μ.qᶜˡ + μ.qʳ + μ.qʷⁱ
end

AM.ice_mass_fraction(::P3, model) = model.microphysical_fields.qⁱ

#####
##### P3MicrophysicalState
#####

"""
    P3MicrophysicalState{FT} <: AbstractMicrophysicalState{FT}

Microphysical state for P3 (Predicted Particle Properties) microphysics.

Contains the local mixing ratios and number concentrations needed to compute
tendencies for cloud liquid, rain, ice, rime, and predicted liquid fraction.

# Fields
$(TYPEDFIELDS)
"""
struct P3MicrophysicalState{FT} <: AbstractMicrophysicalState{FT}
    "Cloud liquid mixing ratio [kg/kg]"
    qᶜˡ :: FT
    "Cloud number concentration [1/kg]"
    nᶜˡ :: FT
    "Rain mixing ratio [kg/kg]"
    qʳ  :: FT
    "Rain number concentration [1/kg]"
    nʳ  :: FT
    "Ice mixing ratio [kg/kg]"
    qⁱ  :: FT
    "Ice number concentration [1/kg]"
    nⁱ  :: FT
    "Rime mass mixing ratio [kg/kg]"
    qᶠ  :: FT
    "Rime volume [m³/kg]"
    bᶠ  :: FT
    "Liquid water on ice mixing ratio [kg/kg]"
    qʷⁱ :: FT
    "Vapor excess over liquid [kg/kg] (Grabowski & Morrison 2008)"
    δqᵛ⁺ˡ :: FT
    "Unactivated aerosol number concentration [1/kg] (zero when no aerosol prognostic)"
    nᵃ  :: FT
    "Cell-center vertical velocity [m/s]; drives the adiabatic temperature tendency"
    w   :: FT
end

# Aerosol modes specify number per unit mass [kg⁻¹]; multiply by air density
# to initialize the prognostic number density [m⁻³].
@inline AM.initial_aerosol_number(p3::P3) = initial_aerosol_number(p3.aerosol)
@inline initial_aerosol_number(::Nothing) = 0
@inline initial_aerosol_number(aerosol::AerosolActivation) = sum_aerosol_number(aerosol)
@inline AM.initial_aerosol_number_density(p3::P3, ρ) = ρ * AM.initial_aerosol_number(p3)

#####
##### Prognostic field names
#####

# Each optional-field switch must be resolvable to a constant tuple at compile time,
# otherwise the resulting Union return type forces the generic GPU
# `extract_microphysical_prognostics` recursion to allocate.
#
# We therefore dispatch on the *type* of the optional container, so the compiler folds
# the helper down to a static tuple per concrete P3 type. The vapor excess treatment is
# carried by `ProcessRate`'s second type parameter for the same reason.
#
# Every switch here gates allocation as well as transport: the fields a configuration
# does not use are never created (see `materialize_microphysical_fields`), so an
# unguarded read would be a missing-property error rather than a silent zero.

@inline vapor_excess_prognostic_names(::ProcessRate{FT, DiagnosticVaporExcess}) where FT = ()
@inline vapor_excess_prognostic_names(::ProcessRate{FT, PrognosticVaporExcess}) where FT = (:ρδqᵛ⁺ˡ,)

# Droplet number is prognostic iff `p3.aerosol` is a concrete `AerosolActivation`. In the
# prescribed-Nᶜˡ path, `nᶜˡ`
# is the scheme parameter `p3.cloud.number_concentration` at every microphysics call, so
# no rate reads `ρnᶜˡ` or `ρnᵃ`. Advecting them would integrate transport unrelated to the
# number the physics uses, and `materialize_microphysical_fields` does not even allocate
# them in that path.
@inline cloud_prognostic_names(::Nothing) = (:ρqᶜˡ,)
@inline cloud_prognostic_names(::AerosolActivation) = (:ρqᶜˡ, :ρnᶜˡ)

# Carry the aerosol reservoir only with prognostic=true.
@inline aerosol_prognostic_names(::Nothing) = ()
@inline aerosol_prognostic_names(::AerosolActivation{<:Any, false}) = ()
@inline aerosol_prognostic_names(::AerosolActivation{<:Any, true}) = (:ρnᵃ,)

@inline AM.aerosol_field_names(p3::P3) = aerosol_prognostic_names(p3.aerosol)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return prognostic field names for the P3 scheme.

- Cloud mass (always): ρqᶜˡ
- Cloud number (only when `aerosol::AerosolActivation` is set): ρnᶜˡ
- Rain: ρqʳ, ρnʳ
- Ice (always): ρqⁱ, ρnⁱ, ρqᶠ, ρbᶠ, ρqʷⁱ
- Vapor excess over liquid (only when `vapor_excess = PrognosticVaporExcess()`): ρδqᵛ⁺ˡ
- Aerosol (only when `aerosol::AerosolActivation` sets `prognostic`): ρnᵃ
"""
@inline function AM.prognostic_field_names(p3::P3)
    cloud_names = cloud_prognostic_names(p3.aerosol)
    rain_names = (:ρqʳ, :ρnʳ)
    ice_names = (:ρqⁱ, :ρnⁱ, :ρqᶠ, :ρbᶠ, :ρqʷⁱ)
    vapor_excess_names = vapor_excess_prognostic_names(p3.process_rates)
    aero_names = AM.aerosol_field_names(p3)

    return tuple(cloud_names..., rain_names..., ice_names...,
                 vapor_excess_names..., aero_names...)
end

# True condensate partial densities that contribute to total air mass. Number moments,
# supersaturation, and aerosol are not masses. Rime mass is already contained in total
# ice mass, so including ρqᶠ would count it twice; ρbᶠ is an ice property.
@inline AM.condensate_field_names(::P3) = (:ρqᶜˡ, :ρqʳ, :ρqⁱ, :ρqʷⁱ)

#####
##### Negative moisture correction
#####
#
# The advection operator is not positive-definite, so any of P3's prognostic
# densities can come back negative from a stage update. Without this repair the
# negative values persist: the process rates clamp what they read at zero, but
# `total_condensate_density` (and through it the total density, buoyancy, and the
# diagnosed thermodynamic state) keeps seeing the raw negative mass.

AM.negative_moisture_correction(p3::P3) = p3.negative_moisture_correction

# Species-borrowing chain, ordered so that each species borrows from the next and the
# last borrows from vapor: ρqʷⁱ ← ρqⁱ ← ρqʳ ← ρqᶜˡ ← ρqᵛ. A negative liquid-on-ice
# deficit is covered by the ice mass that carries it (implied refreezing), negative ice
# by rain (implied freezing), and the warm-phase tail matches the 1- and 2-moment
# schemes. Rime mass and volume are *components* of the ice state rather than
# independent water reservoirs, so they are repaired by clamping instead of borrowing.
#
# Borrowing searches the whole lighter-species tail, so an empty immediate donor does
# not prevent a deficit from reaching available water farther down the chain.
@inline AM.correction_moisture_fields(::P3, μ) = (μ.ρqʷⁱ, μ.ρqⁱ, μ.ρqʳ, μ.ρqᶜˡ)

# Fields that must vanish with the mass they describe. Ice number, rime mass, and rime
# volume are all properties of the ice population, so zeroing them when `ρqⁱ` is gone
# destroys no water. Liquid on ice is deliberately not paired with `ρqⁱ`: it is real
# water, and the whole-particle clip in `p3_phase2_rates` (Fˡ > 0.99) already sheds it
# to rain when the dry ice mass is gone.
@inline AM.correction_number_mass_pairs(p3::P3, μ) =
    (cloud_number_correction_pairs(p3.aerosol, μ)...,
     (μ.ρnʳ, μ.ρqʳ), (μ.ρnⁱ, μ.ρqⁱ),
     (μ.ρqᶠ, μ.ρqⁱ), (μ.ρbᶠ, μ.ρqⁱ))

# Fields clamped to zero rather than borrowed against, because they carry no water:
# the number moments, the rime properties, and the unactivated aerosol count.
# `ρδqᵛ⁺ˡ` is excluded because the vapor excess over liquid may be negative.
@inline AM.correction_number_fields(p3::P3, μ) =
    (cloud_number_correction_fields(p3.aerosol, μ)...,
     μ.ρnʳ, μ.ρnⁱ, μ.ρqᶠ, μ.ρbᶠ,
     aerosol_correction_fields(p3.aerosol, μ)...)

# Same compile-time switch as `prognostic_field_names`: dispatch on the *type* of the
# aerosol container so each tuple folds to a constant. The prescribed-Nᶜˡ path has no
# `ρnᶜˡ`/`ρnᵃ` fields at all, so there is nothing to repair.
@inline cloud_number_correction_pairs(::Nothing, μ) = ()
@inline cloud_number_correction_pairs(::AerosolActivation, μ) = tuple((μ.ρnᶜˡ, μ.ρqᶜˡ))

@inline cloud_number_correction_fields(::Nothing, μ) = ()
@inline cloud_number_correction_fields(::AerosolActivation, μ) = tuple(μ.ρnᶜˡ)

@inline aerosol_correction_fields(::Nothing, μ) = ()
@inline aerosol_correction_fields(::AerosolActivation{<:Any, false}, μ) = ()
@inline aerosol_correction_fields(::AerosolActivation{<:Any, true}, μ) = (μ.ρnᵃ,)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Effective cloud droplet number concentration [kg⁻¹] seen by P3's process rates.

In the prescribed-Nᶜˡ path (`p3.aerosol === nothing`), the droplet number is always
`p3.cloud.number_concentration` at every microphysics call, so this helper returns
that prescribed value divided by `ρ` and ignores its `ρnᶜˡ` argument. Droplet number is
not a state variable in that configuration: `prognostic_field_names` omits `ρnᶜˡ` and
`materialize_microphysical_fields` does not allocate it.

In the prognostic path (aerosol activation enabled), it returns the advected
per-mass number `μ.ρnᶜˡ / ρ` as usual.
"""
@inline effective_cloud_droplet_number(p3::P3, ρnᶜˡ, ρ) =
    @withmath p3.arithmetic isnothing(p3.aerosol) ? p3.cloud.number_concentration / ρ : ρnᶜˡ / ρ

#####
##### Moisture prognostic name
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

P3 is a non-equilibrium scheme: vapor (`qᵛ`) is the prognostic moisture variable.
"""
AM.moisture_prognostic_name(::P3) = :ρqᵛ

@inline AM.distributed_condensate(::P3, μ) = AM.PrognosticCloudLiquid(μ.ρqᶜˡ)

#####
##### Materialize microphysical fields
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Create prognostic and diagnostic fields for P3 microphysics.

The P3 scheme requires the following fields on `grid`:

**Prognostic (density-weighted):**
- `ρqᶜˡ`: Cloud liquid mass density
- `ρqʳ`, `ρnʳ`: Rain mass and number densities
- `ρqⁱ`, `ρnⁱ`: Ice mass and number densities
- `ρqᶠ`, `ρbᶠ`: Rime mass and volume densities
- `ρqʷⁱ`: Liquid water on ice mass density
- `ρnᶜˡ`: Cloud number density, allocated only when `p3.aerosol isa AerosolActivation`.
- `ρnᵃ`: Unactivated aerosol number density, allocated with `AerosolActivation(...; prognostic=true)`.
- `ρδqᵛ⁺ˡ`: Vapor excess over liquid, allocated with `vapor_excess = PrognosticVaporExcess()`.

**Specific diagnostics** (rewritten by `update_microphysical_auxiliaries!`):
- `qᵛ`: Vapor specific humidity (mirrors the prognostic vapor field)
- `qᶜˡ`, `qʳ`, `nʳ`, `qⁱ`, `nⁱ`, `qᶠ`, `bᶠ`, `qʷⁱ`: specific counterparts of the
  density-weighted prognostics
- `nᶜˡ`, `nᵃ`, `δqᵛ⁺ˡ`: specific counterparts of the optional prognostics, each
  allocated alongside its own prognostic

**Surface temperature** (`surface_temperature`): one value per column for
Hallett–Mossop splintering, refreshed by `compute_p3_surface_temperature!` whenever
`update_state!` computes the temperature, which precedes each stage's microphysical tendencies.

**Sedimentation velocities** (`wᶜˡ`, `wⁿᶜˡ`, `wʳ`, `wⁿʳ`, `wⁱ`, `wⁿⁱ`):
z-Face fields, because the scalar flux divergence consumes them as advecting velocities at
(Center, Center, Face). The surface face carries the precipitation flux out of the domain
unless `precipitation_boundary_condition = ImpenetrableBoundaryCondition()`; the top face
is held at zero so nothing sediments in from above the model top.
"""
function AM.materialize_microphysical_fields(p3::P3, grid, bcs)
    # Create all prognostic fields
    ρqᶜˡ = CenterField(grid)  # Cloud liquid
    ρqʳ  = CenterField(grid)  # Rain mass
    ρnʳ  = CenterField(grid)  # Rain number
    ρqⁱ  = CenterField(grid)  # Ice mass
    ρnⁱ  = CenterField(grid)  # Ice number
    ρqᶠ  = CenterField(grid)  # Rime mass
    ρbᶠ  = CenterField(grid)  # Rime volume
    ρqʷⁱ = CenterField(grid)  # Liquid on ice

    # Diagnostic mixing ratio / number-concentration fields
    # (updated each step in update_microphysical_auxiliaries!, matching the Kessler pattern)
    qᶜˡ = CenterField(grid)  # Cloud liquid specific humidity [kg/kg]
    qʳ  = CenterField(grid)  # Rain specific humidity [kg/kg]
    nʳ  = CenterField(grid)  # Rain number concentration [kg⁻¹]
    qⁱ  = CenterField(grid)  # Ice specific humidity [kg/kg]
    nⁱ  = CenterField(grid)  # Ice number concentration [kg⁻¹]
    qᶠ  = CenterField(grid)  # Rime mass mixing ratio [kg/kg]
    bᶠ  = CenterField(grid)  # Rime volume [m³/kg]
    qʷⁱ = CenterField(grid)  # Liquid water on ice [kg/kg]

    # Diagnostic field for vapor
    qᵛ = CenterField(grid)

    # Sedimentation velocity fields, diagnosed once per RK-stage tendency evaluation. The
    # scalar flux divergence reads them at the cell's z-Face, so they live at (Center, Center,
    # Face), with the bottom face written by the diagnosing kernel rather than by halo filling
    # and an impenetrable top holding w = 0 so nothing falls in through the model top.
    wᶜˡ = AM.sedimentation_velocity_field(grid)  # Cloud mass-weighted terminal velocity
    wⁿᶜˡ = AM.sedimentation_velocity_field(grid) # Cloud number-weighted terminal velocity
    wʳ = AM.sedimentation_velocity_field(grid)   # Rain mass-weighted terminal velocity
    wⁿʳ = AM.sedimentation_velocity_field(grid)  # Rain number-weighted terminal velocity
    wⁱ = AM.sedimentation_velocity_field(grid)   # Ice mass-weighted terminal velocity
    wⁿⁱ = AM.sedimentation_velocity_field(grid)  # Ice number-weighted terminal velocity

    # Hallett–Mossop uses the temperature at the lowest active atmospheric cell.
    # Store one value per column rather than assuming that local k=1 is active.
    surface_temperature = Field{Center, Center, Nothing}(grid)

    fields = (; ρqᶜˡ, ρqʳ, ρnʳ, ρqⁱ, ρnⁱ, ρqᶠ, ρbᶠ, ρqʷⁱ,
                qᶜˡ, qʳ, nʳ, qⁱ, nⁱ, qᶠ, bᶠ, qʷⁱ, qᵛ,
                wᶜˡ, wⁿᶜˡ, wʳ, wⁿʳ, wⁱ, wⁿⁱ,
                surface_temperature)

    return merge(fields,
                 cloud_number_fields(p3.aerosol, grid),
                 aerosol_fields(p3.aerosol, grid),
                 vapor_excess_fields(p3.process_rates, grid))
end

# Type dispatch fixes the optional field set at compile time for GPU kernels.
@inline cloud_number_fields(::Nothing, grid) = (;)

@inline cloud_number_fields(::AerosolActivation, grid) =
    (; ρnᶜˡ = CenterField(grid),        # Cloud number density [1/m³]
     nᶜˡ = CenterField(grid))           # Cloud number concentration [kg⁻¹]

@inline aerosol_fields(::Nothing, grid) = (;)
@inline aerosol_fields(::AerosolActivation{<:Any, false}, grid) = (;)

function aerosol_fields(aerosol::AerosolActivation{<:Any, false, <:Any, true}, grid)
    nᵃ = CenterField(grid)              # Prescribed total aerosol number [kg⁻¹]
    set!(nᵃ, sum_aerosol_number(aerosol))
    return (; nᵃ)
end

@inline aerosol_fields(::AerosolActivation{<:Any, true}, grid) =
    (; ρnᵃ = CenterField(grid),         # Unactivated aerosol number density [1/m³]
     nᵃ = CenterField(grid))            # Unactivated aerosol [kg⁻¹]

# Prognostic vapor excess, off by default. With the switch off every rate that
# would touch `δqᵛ⁺ˡ` is gated to zero, so the prognostic carries no information.
@inline vapor_excess_fields(::ProcessRate{FT, DiagnosticVaporExcess}, grid) where FT = (;)

@inline vapor_excess_fields(::ProcessRate{FT, PrognosticVaporExcess}, grid) where FT =
    (; ρδqᵛ⁺ˡ = CenterField(grid), δqᵛ⁺ˡ = CenterField(grid))

#####
##### Gridless MicrophysicalState construction
#####
#
# P3 is a non-equilibrium scheme: all condensate comes from prognostic fields μ.

# Compile-time NamedTuple field lookup with a default — used so that the gridless
# `microphysical_state` path works whether or not `μ` carries the optional
# `ρnᶜˡ`/`ρnᵃ` (prognostic aerosol) and `ρδqᵛ⁺ˡ` (vapor excess over liquid) fields.
@generated function get_or_default(μ::NamedTuple{names}, ::Val{key}, default) where {names, key}
    return key in names ? :(μ.$key) : :(default)
end

@inline vertical_velocity(velocities, FT) = FT(velocities.w)

# Interpolate a face-located w field to a cell center.
# All call sites pass face fields (or ZeroField placeholders); no scalar fallback needed.
@inline interpolate_w_to_center(grid, i, j, k, w_field, FT) = FT(ℑzᵃᵃᶜ(i, j, k, grid, w_field))

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Build a [`P3MicrophysicalState`](@ref) from density-weighted prognostic variables.

P3 is a non-equilibrium scheme, so all cloud and precipitation variables come
from the prognostic fields `μ`, not from the thermodynamic state `𝒰`.
"""
@inline function AM.microphysical_state(p3::P3, ρ, μ, 𝒰, velocities)
    qᶜˡ = @withmath p3.arithmetic μ.ρqᶜˡ / ρ
    # ρnᶜˡ is absent unless the aerosol-activation path is enabled; the prescribed-Nᶜˡ
    # branch of `effective_cloud_droplet_number` ignores the value it is handed.
    nᶜˡ = effective_cloud_droplet_number(p3, get_or_default(μ, Val(:ρnᶜˡ), 0 * ρ), ρ)
    qʳ  = @withmath p3.arithmetic μ.ρqʳ / ρ
    nʳ  = @withmath p3.arithmetic μ.ρnʳ / ρ
    qⁱ  = @withmath p3.arithmetic μ.ρqⁱ / ρ
    nⁱ  = @withmath p3.arithmetic μ.ρnⁱ / ρ
    FT = typeof(ρ)
    qʷⁱ = @withmath p3.arithmetic μ.ρqʷⁱ / ρ
    rime_state = @withmath p3.arithmetic consistent_rime_state(p3, qⁱ, μ.ρqᶠ / ρ, μ.ρbᶠ / ρ)
    qᶠ  = rime_state.qᶠ
    bᶠ  = rime_state.bᶠ
    # ρδqᵛ⁺ˡ is absent unless prognostic vapor excess is enabled; default to 0.
    δqᵛ⁺ˡ = @withmath p3.arithmetic get_or_default(μ, Val(:ρδqᵛ⁺ˡ), 0 * ρ) / ρ
    # ρnᵃ is absent unless the reservoir is prognostic; default to 0.
    nᵃ = @withmath p3.arithmetic get_or_default(μ, Val(:ρnᵃ), 0 * ρ) / ρ
    return P3MicrophysicalState(qᶜˡ, nᶜˡ, qʳ, nʳ, qⁱ, nⁱ, qᶠ, bᶠ, qʷⁱ, δqᵛ⁺ˡ, nᵃ,
                                vertical_velocity(velocities, FT))
end

# Disambiguation for P3 with Nothing or empty microphysical fields
@inline AM.microphysical_state(::P3, ρ, ::Nothing, 𝒰, velocities) = AM.NothingMicrophysicalState(typeof(ρ))
@inline AM.microphysical_state(::P3, ρ, ::NamedTuple{(), Tuple{}}, 𝒰, velocities) = AM.NothingMicrophysicalState(typeof(ρ))

# Write the consistent rime state back to parcel prognostics after each parcel substep.
# The grid path does not: there, the projection is applied only where the state is read
# (see `AM.update_microphysical_fields!`), because writing it back would overwrite the
# prognostics between the stages of a multistage time step.
@inline function AM.postprocess_microphysical_prognostics(p3::P3, μ::NamedTuple, ρ)
    qⁱ = @withmath p3.arithmetic μ.ρqⁱ / ρ
    qᶠ = @withmath p3.arithmetic μ.ρqᶠ / ρ
    bᶠ = @withmath p3.arithmetic μ.ρbᶠ / ρ
    rime_state = consistent_rime_state(p3, qⁱ, qᶠ, bᶠ)
    return merge(μ, (; ρqᶠ = ρ * rime_state.qᶠ,
                     ρbᶠ = ρ * rime_state.bᶠ))
end

# Droplet number and unactivated aerosol on the grid. Dispatch on the *type* of
# `p3.aerosol` rather than indexing behind a runtime branch, because in the prescribed-Nᶜˡ
# path the `ρnᶜˡ`/`ρnᵃ` fields do not exist at all.
@inline grid_cloud_droplet_number(p3::P3, ::Nothing, μ, i, j, k, ρ) =
    @withmath p3.arithmetic p3.cloud.number_concentration / ρ
@inline grid_cloud_droplet_number(p3::P3, ::AerosolActivation, μ, i, j, k, ρ) =
    @inbounds @withmath p3.arithmetic μ.ρnᶜˡ[i, j, k] / ρ

@inline grid_aerosol_number(::Nothing, μ, i, j, k, ρ, arithmetic = IEEEArithmetic()) = 0 * ρ
@inline grid_aerosol_number(::AerosolActivation{<:Any, false}, μ, i, j, k, ρ, arithmetic = IEEEArithmetic()) = 0 * ρ
@inline grid_aerosol_number(::AerosolActivation{<:Any, false, <:Any, true}, μ, i, j, k, ρ, arithmetic = IEEEArithmetic()) =
    @inbounds μ.nᵃ[i, j, k]

@inline grid_aerosol_number(::AerosolActivation{<:Any, true}, μ, i, j, k, ρ, arithmetic = IEEEArithmetic()) =
    @inbounds @withmath arithmetic μ.ρnᵃ[i, j, k] / ρ

# Same for the optional vapor-excess prognostic: absent with prediction
# disabled, where it collapses to zero anyway.
@inline grid_vapor_excess(::ProcessRate{FT, DiagnosticVaporExcess}, μ, i, j, k, ρ, arithmetic = IEEEArithmetic()) where FT = 0 * ρ
@inline grid_vapor_excess(::ProcessRate{FT, PrognosticVaporExcess}, μ, i, j, k, ρ, arithmetic = IEEEArithmetic()) where FT =
    @inbounds @withmath arithmetic μ.ρδqᵛ⁺ˡ[i, j, k] / ρ

@inline AM.grid_microphysical_state(i, j, k, grid, p3::P3, μ, ρ, 𝒰, velocities) =
    first(p3_grid_state_and_rime(i, j, k, grid, p3, μ, ρ, velocities))

# The grid state together with the full consistent rime state (`Fᶠ` and `ρᶠ` as well as
# the `qᶠ`, `bᶠ` the state carries), so the P3 kernels need not re-derive the rime
# fraction and density from a state that is already consistent. The specific quantities
# stay `ρx / ρ` rather than `ρx × (1/ρ)`: the reservoir limiters compare `q / τ × τ` with
# `q`, so `q` must round exactly as before or cells near those limits re-sort.
@inline p3_grid_state_and_rime(i, j, k, grid, p3::P3, μ, ρ, velocities) =
    p3_grid_state_and_rime(ComputedSpecificQuantities(), i, j, k, grid, p3, μ, ρ, velocities)

# Where the grid state takes its specific quantities from
struct ComputedSpecificQuantities end   # ρx / ρ, from the prognostic fields
struct StoredSpecificQuantities end     # the specific fields that `p3_update_microphysical_auxiliaries!` wrote

# The tendency kernel reads the stored specific fields: `update_state!` wrote them as ρx / ρ from
# the prognostic fields and the density that the kernel sees, so they are the quotients the kernel
# would form, bit for bit, and reading them saves nine divisions in every cell, including the cells
# the activity gate then skips. With fast math the kernel divides differently than the auxiliary
# kernel does, so there it keeps dividing; and it keeps dividing with approximate division, whose
# divisions cost less than reading nine more fields.
@inline tendency_specific_quantities(arithmetic) = StoredSpecificQuantities()
@inline tendency_specific_quantities(::FastArithmetic) = ComputedSpecificQuantities()
@inline tendency_specific_quantities(::ApproximateDivision) = ComputedSpecificQuantities()

@inline stored_cloud_droplet_number(p3::P3, ::Nothing, μ, i, j, k, ρ) = grid_cloud_droplet_number(p3, nothing, μ, i, j, k, ρ)
@inline stored_cloud_droplet_number(p3::P3, ::AerosolActivation, μ, i, j, k, ρ) = @inbounds μ.nᶜˡ[i, j, k]

@inline stored_aerosol_number(aerosol, μ, i, j, k, ρ) = grid_aerosol_number(aerosol, μ, i, j, k, ρ)
@inline stored_aerosol_number(::AerosolActivation{<:Any, true}, μ, i, j, k, ρ) = @inbounds μ.nᵃ[i, j, k]

@inline stored_vapor_excess(::ProcessRate{FT, DiagnosticVaporExcess}, μ, i, j, k, ρ) where FT = 0 * ρ
@inline stored_vapor_excess(::ProcessRate{FT, PrognosticVaporExcess}, μ, i, j, k, ρ) where FT = @inbounds μ.δqᵛ⁺ˡ[i, j, k]

# The grid state before the rime projection: `qᶠ` and `bᶠ` are the raw ratios ρqᶠ / ρ and ρbᶠ / ρ.
# The activity gate of the tendency kernel reads nothing of the rime, so the kernel builds this
# state for every cell and projects the rime (`p3_consistent_state`) only in the cells it evaluates.
@inline function p3_grid_raw_state(::StoredSpecificQuantities, i, j, k, grid, p3::P3, μ, ρ, velocities)
    nᶜˡ = stored_cloud_droplet_number(p3, p3.aerosol, μ, i, j, k, ρ)
    @inbounds begin
        qᶜˡ = μ.qᶜˡ[i, j, k]
        qʳ  = μ.qʳ[i, j, k]
        nʳ  = μ.nʳ[i, j, k]
        qⁱ  = μ.qⁱ[i, j, k]
        nⁱ  = μ.nⁱ[i, j, k]
        qᶠ  = μ.qᶠ[i, j, k]
        bᶠ  = μ.bᶠ[i, j, k]
        qʷⁱ = μ.qʷⁱ[i, j, k]
    end
    FT = typeof(ρ)
    δqᵛ⁺ˡ = stored_vapor_excess(p3.process_rates, μ, i, j, k, ρ)
    nᵃ = stored_aerosol_number(p3.aerosol, μ, i, j, k, ρ)
    w = interpolate_w_to_center(grid, i, j, k, velocities.w, FT)
    return P3MicrophysicalState(qᶜˡ, nᶜˡ, qʳ, nʳ, qⁱ, nⁱ, qᶠ, bᶠ, qʷⁱ, δqᵛ⁺ˡ, nᵃ, w)
end

@inline function p3_grid_raw_state(::ComputedSpecificQuantities, i, j, k, grid, p3::P3, μ, ρ, velocities)
    nᶜˡ = grid_cloud_droplet_number(p3, p3.aerosol, μ, i, j, k, ρ)
    @inbounds begin
        qᶜˡ = @withmath p3.arithmetic μ.ρqᶜˡ[i, j, k] / ρ
        qʳ  = @withmath p3.arithmetic μ.ρqʳ[i, j, k] / ρ
        nʳ  = @withmath p3.arithmetic μ.ρnʳ[i, j, k] / ρ
        qⁱ  = @withmath p3.arithmetic μ.ρqⁱ[i, j, k] / ρ
        nⁱ  = @withmath p3.arithmetic μ.ρnⁱ[i, j, k] / ρ
        qᶠ  = @withmath p3.arithmetic μ.ρqᶠ[i, j, k] / ρ
        bᶠ  = @withmath p3.arithmetic μ.ρbᶠ[i, j, k] / ρ
        qʷⁱ = @withmath p3.arithmetic μ.ρqʷⁱ[i, j, k] / ρ
    end
    FT = typeof(ρ)
    δqᵛ⁺ˡ = grid_vapor_excess(p3.process_rates, μ, i, j, k, ρ, p3.arithmetic)
    nᵃ = grid_aerosol_number(p3.aerosol, μ, i, j, k, ρ, p3.arithmetic)
    w = interpolate_w_to_center(grid, i, j, k, velocities.w, FT)
    return P3MicrophysicalState(qᶜˡ, nᶜˡ, qʳ, nʳ, qⁱ, nⁱ, qᶠ, bᶠ, qʷⁱ, δqᵛ⁺ˡ, nᵃ, w)
end

# The state with its rime projected onto the consistent rime state, and that rime state
@inline function p3_consistent_state(p3::P3, ℳ::P3MicrophysicalState)
    rime_state = consistent_rime_state(p3, ℳ.qⁱ, ℳ.qᶠ, ℳ.bᶠ)
    consistent = P3MicrophysicalState(ℳ.qᶜˡ, ℳ.nᶜˡ, ℳ.qʳ, ℳ.nʳ, ℳ.qⁱ, ℳ.nⁱ, rime_state.qᶠ, rime_state.bᶠ,
                                      ℳ.qʷⁱ, ℳ.δqᵛ⁺ˡ, ℳ.nᵃ, ℳ.w)
    return consistent, rime_state
end

@inline p3_grid_state_and_rime(source, i, j, k, grid, p3::P3, μ, ρ, velocities) =
    p3_consistent_state(p3, p3_grid_raw_state(source, i, j, k, grid, p3, μ, ρ, velocities))

# Bounded ice moments plus the Table-1 bracket (`prep`) of the diagnostic population, which
# the λ-limiter and the mean-density read share.
struct P3IceMoments{FT, P}
    qⁱ_total :: FT
    nⁱ_diagnostic :: FT
    nⁱ :: FT
    prep :: P
end

struct P3IceMomentBounds{FT}
    qⁱ_total :: FT
    nⁱ_diagnostic :: FT
    nⁱ :: FT
    ρ_mean :: FT
end

@inline function p3_ice_moments(p3::P3, ρ, qⁱ_raw, nⁱ_raw, Fᶠ, Fˡ, ρᶠ)
    FT = typeof(ρ)
    floors = p3.process_rates.floors
    mass_scale = FT(floors.mass_scale)
    has_ice_mass = qⁱ_raw > mass_scale
    qⁱ_total = max(qⁱ_raw, mass_scale)
    nⁱ_global = @withmath p3.arithmetic min(max(0, nⁱ_raw),
                                            p3.process_rates.maximum_ice_number_density / ρ)
    nⁱ_diagnostic = max(nⁱ_global, p3.minimum_number_per_unit_mass)
    limiter = p3.ice.lambda_limiter
    prep = diagnostic_ice_bracket(limiter, qⁱ_total, nⁱ_diagnostic, Fᶠ, Fˡ, ρᶠ, floors, p3.arithmetic)
    nⁱ_bounded = bounded_ice_number(limiter, prep, qⁱ_total, nⁱ_diagnostic, floors)
    nⁱ = ifelse(has_ice_mass, nⁱ_bounded, FT(0))
    return P3IceMoments{FT, typeof(prep)}(qⁱ_total, nⁱ_diagnostic, nⁱ, prep)
end

@inline function p3_ice_moment_bounds(p3::P3, ρ, qⁱ_raw, nⁱ_raw, Fᶠ, Fˡ, ρᶠ)
    FT = typeof(ρ)
    moments = p3_ice_moments(p3, ρ, qⁱ_raw, nⁱ_raw, Fᶠ, Fˡ, ρᶠ)
    ρ_mean = ice_mean_density(p3.ice.bulk, moments.prep)
    return P3IceMomentBounds{FT}(moments.qⁱ_total, moments.nⁱ_diagnostic,
                                 moments.nⁱ, ρ_mean)
end

# The rime state is made consistent where it is read (`consistent_rime_state`, inside
# `grid_microphysical_state`), never written back to the prognostics. Writing it back would
# overwrite the prognostic densities between the stages of a time step, which multistage
# time steppers cannot account for, and would add grid-scale noise wherever it fires.
# Transport stays consistent because the specific rime fields advect the raw prognostics.

# GPU-compatible update_microphysical_fields! for P3.
# Bypasses the generic extract_microphysical_prognostics which uses runtime Symbol
# dispatch that GPU compilers cannot resolve. Instead, directly constructs
# P3MicrophysicalState from @inbounds field access and delegates to
# update_microphysical_auxiliaries!.
@inline function AM.update_microphysical_fields!(μ, i, j, k, grid, p3::P3, ρ, 𝒰, constants)
    @inbounds begin
        # TODO: thread real velocities here once AM.update_microphysical_fields!
        # signature carries them. ℳ.w == 0 is acceptable in this auxiliary path because
        # nothing downstream of it consumes w: the auxiliary writes are copies of the
        # prognostic state, and the fall-speed path reads only the size distributions.
        # `w` enters P3 solely through the adiabatic temperature tendency, which lives
        # in the tendency kernel.
        velocities = (u = ZeroField(), v = ZeroField(), w = ZeroField())
        ℳ, rime_state = p3_grid_state_and_rime(i, j, k, grid, p3, μ, ρ, velocities)
        p3_update_microphysical_auxiliaries!(μ, i, j, k, grid, p3, ℳ, rime_state, ρ, 𝒰, constants)
    end
    return nothing
end

#####
##### Update microphysical auxiliary fields
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Update diagnostic microphysical fields after state update.

Writes the specific quantities `qᶜˡ`, `qʳ`, `nʳ`, `qⁱ`, `nⁱ`, `qᶠ`, `bᶠ`, `qʷⁱ`, the
optional number and supersaturation diagnostics, and the six z-Face terminal velocities
that sedimentation advects with.

After the moisture refactor, vapor is the prognostic moisture variable.
The diagnostic `qᵛ` field is updated from the thermodynamic state.
"""
# Called from the thermodynamic variables kernel, so every auxiliary field P3 owns is
# established by `update_state!` and carries the same time level as the prognostics it was
# built from. That matters for the terminal velocities in particular: they are diagnostics
# a user can output, and they are also the advecting velocities sedimentation reads, so
# computing them anywhere else would leave them one stage behind the rest of the state.
#
# The process rates are the exception, and legitimately so: they are tendencies, not state.
# `compute_microphysical_tendencies!` evaluates them from the current state with an
# adiabatic-only driver, which also keeps ~1000 lines of P3 process physics out of this
# kernel. The fall-speed path is small by comparison.
@inline AM.update_microphysical_auxiliaries!(μ, i, j, k, grid, p3::P3, ℳ::P3MicrophysicalState, ρ, 𝒰, constants) =
    p3_update_microphysical_auxiliaries!(μ, i, j, k, grid, p3, ℳ,
                                         consistent_rime_state(p3, ℳ.qⁱ, ℳ.qᶠ, ℳ.bᶠ),
                                         ρ, 𝒰, constants)

# `rime_state` is the consistent rime state of `ℳ` (whose `qᶠ`, `bᶠ` it already carries).
@inline function p3_update_microphysical_auxiliaries!(μ, i, j, k, grid, p3::P3, ℳ::P3MicrophysicalState,
                                                      rime_state, ρ, 𝒰, constants)
    @inbounds μ.qᵛ[i, j, k]  = 𝒰.moisture_mass_fractions.vapor
    @inbounds μ.qᶜˡ[i, j, k] = ℳ.qᶜˡ
    @inbounds μ.qʳ[i, j, k]  = ℳ.qʳ
    @inbounds μ.nʳ[i, j, k]  = ℳ.nʳ
    @inbounds μ.qⁱ[i, j, k]  = ℳ.qⁱ
    @inbounds μ.nⁱ[i, j, k]  = ℳ.nⁱ
    # The raw prognostic ratios, not the consistent rime state the rates see: these are what
    # transport advects, and they must equal ρqᶠ / ρ and ρbᶠ / ρ.
    @inbounds μ.qᶠ[i, j, k]  = @withmath p3.arithmetic μ.ρqᶠ[i, j, k] / ρ
    @inbounds μ.bᶠ[i, j, k]  = @withmath p3.arithmetic μ.ρbᶠ[i, j, k] / ρ
    @inbounds μ.qʷⁱ[i, j, k] = ℳ.qʷⁱ
    write_cloud_number_diagnostic!(μ, i, j, k, grid, p3.aerosol, ℳ)
    write_aerosol_diagnostic!(μ, i, j, k, grid, p3.aerosol, ℳ)
    write_vapor_excess_diagnostic!(μ, i, j, k, grid, p3.process_rates, ℳ)
    p3_compute_fall_speeds!(μ, i, j, k, p3, ρ, ℳ, rime_state, 𝒰, constants)

    return nothing
end

# Specific diagnostics must equal ρx / ρ for advection of the prognostic ρx.
@inline write_cloud_number_diagnostic!(μ, i, j, k, grid, ::Nothing, ℳ) = nothing

@inline function write_cloud_number_diagnostic!(μ, i, j, k, grid, ::AerosolActivation, ℳ)
    @inbounds μ.nᶜˡ[i, j, k] = ℳ.nᶜˡ
    return nothing
end

@inline write_aerosol_diagnostic!(μ, i, j, k, grid, ::Nothing, ℳ) = nothing
@inline write_aerosol_diagnostic!(μ, i, j, k, grid, ::AerosolActivation{<:Any, false}, ℳ) = nothing

@inline function write_aerosol_diagnostic!(μ, i, j, k, grid, ::AerosolActivation{<:Any, true}, ℳ)
    @inbounds μ.nᵃ[i, j, k] = ℳ.nᵃ
    return nothing
end

@inline write_vapor_excess_diagnostic!(
    μ, i, j, k, grid, ::ProcessRate{FT, DiagnosticVaporExcess}, ℳ
) where FT = nothing

@inline function write_vapor_excess_diagnostic!(
    μ, i, j, k, grid, ::ProcessRate{FT, PrognosticVaporExcess}, ℳ
) where FT
    @inbounds μ.δqᵛ⁺ˡ[i, j, k] = ℳ.δqᵛ⁺ˡ
    return nothing
end

# GPU-safe property structs (NamedTuples require jl_f_tuple on GPU).
struct P3CoreIceProperties{FT, P}
    qᶠ :: FT
    bᶠ :: FT
    Fᶠ :: FT
    Fˡ :: FT
    ρᶠ :: FT
    qⁱ_total :: FT
    # Number after the global cap, number floor, and λ-limiter in `p3_ice_moments`.
    # `compute_p3_process_rates` reuses it throughout the tabulated process rates.
    nⁱ :: FT
    # Number diagnosed before the lambda limiter; the process payload combines it
    # with mean density to build the volume-equivalent diameter.
    nⁱ_diagnostic :: FT
    # Table-1 bracket of the diagnostic population, for the mean-density read.
    prep :: P
end

struct P3FallSpeedProperties{FT}
    Fᶠ :: FT
    Fˡ :: FT
    ρᶠ :: FT
    qⁱ_total :: FT
    nⁱ :: FT
    μᶜˡ :: FT
    λᶜˡ :: FT
    ν :: FT
end

struct P3ProcessProperties{FT}
    qᶠ :: FT
    bᶠ :: FT
    Fᶠ :: FT
    Fˡ :: FT
    ρᶠ :: FT
    qⁱ_total :: FT
    nⁱ :: FT
    nⁱ_diagnostic :: FT
    nⁱ_minimum_per_mass :: FT  # fewest ice particles per unit ice mass: the lower λ bound [1/kg]
    nⁱ_maximum_per_mass :: FT  # most ice particles per unit ice mass: the upper λ bound [1/kg]
    ρ_mean :: FT
    # Cloud size distribution of `ℳ`, reused by `compute_p3_process_rates` when no
    # supersaturation adjustment changes the cloud water.
    Nᶜˡ :: FT  # cloud droplet number per unit volume [1/m³]
    nᶜˡ :: FT  # cloud droplet number per unit mass of air [1/kg]
    μᶜˡ :: FT
    λᶜˡ :: FT
    λʳ :: FT
end

# GPU-safe return structs (NamedTuples require jl_f_tuple on GPU). Fall-speed results use
# Breeze's positive-downward 𝕎 convention; `write_p3_fall_speeds!` converts them to the
# signed vertical advection fields `w = -𝕎`.
struct P3FallSpeedResult{FT}
    𝕎ᶜˡ :: FT
    𝕎ⁿᶜˡ :: FT
    𝕎ʳ :: FT
    𝕎ⁿʳ :: FT
    𝕎ⁱ :: FT
    𝕎ⁿⁱ :: FT
end

struct P3TendencyResult{FT}
    tendency_ρqᶜˡ :: FT; tendency_ρnᶜˡ :: FT
    tendency_ρqʳ :: FT; tendency_ρnʳ :: FT
    tendency_ρqⁱ :: FT; tendency_ρnⁱ :: FT
    tendency_ρqᶠ :: FT; tendency_ρbᶠ :: FT
    tendency_ρqʷⁱ :: FT; tendency_ρδqᵛ⁺ˡ :: FT
    tendency_ρqᵛ :: FT; tendency_ρnᵃ :: FT
end

# Terminal velocities must be available before scalar tendency assembly, while
# process rates need the resolved host tendencies assembled during that step.
# Keep both computations scalar and return concrete structs for GPU compilation.
@inline function p3_fall_speed_compute(p3::P3, ρ, ℳ::P3MicrophysicalState,
                                       properties::P3FallSpeedProperties, constants)
    Fᶠ = properties.Fᶠ
    ρᶠ = properties.ρᶠ

    # Cloud terminal velocities — cloud mass and number sediment with DSD-integrated
    # Stokes velocities.
    cloud_speeds = cloud_terminal_velocities(p3, ℳ.qᶜˡ, ρ, properties.ν,
                                             properties.μᶜˡ, properties.λᶜˡ, constants)
    𝕎ᶜˡ = cloud_speeds.mass_weighted
    𝕎ⁿᶜˡ = cloud_speeds.number_weighted

    # Rain terminal velocities — fused call shares λ_r, ρ_correction, log10(λ_r)
    # across the two 1D table lookups (mass- and number-weighted).
    rain_speeds = rain_terminal_velocities(p3, ℳ.qʳ, ℳ.nʳ, ρ)
    𝕎ʳ   = rain_speeds.mass_weighted
    𝕎ⁿʳ  = rain_speeds.number_weighted
    # The bounded ice number must be seen consistently by all downstream math —
    # process rates and terminal velocities alike — so use `properties.nⁱ`, which
    # `p3_ice_moments` builds from the raw prognostic by applying the global cap, the
    # number floor, and the λ-limiter clamp, rather than the raw prognostic here.
    # The ice fall-speed lookup is indexed with the total ice mass.
    # `properties.qⁱ_total` includes the liquid coating only when that prognostic
    # mode is active, so a stale restart coating cannot affect the
    # non-liquid-fraction fast branch.
    qⁱ_total = properties.qⁱ_total
    # Fused call: shares m̄, ρ_correction, log(m̄), and the 4D interpolation indices
    # across mass- and number-weighted fall speeds.
    ice_speeds = ice_terminal_velocities(p3, qⁱ_total, properties.nⁱ, Fᶠ, ρᶠ, ρ;
                                         Fˡ = properties.Fˡ)
    𝕎ⁱ, 𝕎ⁿⁱ = ice_speeds.mass_weighted, ice_speeds.number_weighted

    FT = typeof(ρ)
    return P3FallSpeedResult{FT}(𝕎ᶜˡ, 𝕎ⁿᶜˡ, 𝕎ʳ, 𝕎ⁿʳ, 𝕎ⁱ, 𝕎ⁿⁱ)
end

@inline p3_tendency_compute(p3::P3, ρ, ℳ::P3MicrophysicalState, 𝒰,
                            constants, properties::P3ProcessProperties,
                            surface_temperature, temperature_tendency, pressure_tendency) =
    p3_tendency_compute(p3, ρ, ℳ, 𝒰, constants, properties,
                        surface_temperature, temperature_tendency, pressure_tendency,
                        nothing)

# `subgrid_statistics` are the statistics of the `condensation` option (`nothing`
# for `GridMeanCondensation`).
@inline function p3_tendency_compute(p3::P3, ρ, ℳ::P3MicrophysicalState, 𝒰,
                                     constants, properties::P3ProcessProperties,
                                     surface_temperature, temperature_tendency,
                                     pressure_tendency, subgrid_statistics)
    # Passing `properties` lets compute_p3_process_rates skip the redundant
    # rain_slope_parameter / consistent_rime_state / qⁱ_total / Fˡ recomputation.
    rates = compute_p3_process_rates(p3, ρ, ℳ, 𝒰, constants, properties,
                                     surface_temperature, temperature_tendency,
                                     pressure_tendency, subgrid_statistics)

    return p3_tendencies(p3, ρ, ℳ, properties, rates)
end

# The tendency of every P3 prognostic from one set of process rates.
@inline function p3_tendencies(p3::P3, ρ, ℳ::P3MicrophysicalState, properties::P3ProcessProperties,
                               rates::P3ProcessRates, vapor_excess_tendency = tendency_ρδqᵛ⁺ˡ(rates, ρ, p3.process_rates))
    Fᶠ = properties.Fᶠ
    ρᶠ = properties.ρᶠ

    cloud_mass_tendency = tendency_ρqᶜˡ(rates, ρ)
    # Prescribed-Nᶜˡ path: nc is a scheme parameter (not advected); tendency = 0.
    cloud_number_tendency = isnothing(p3.aerosol) ? zero(typeof(ρ)) :
                            tendency_ρnᶜˡ(rates, ρ, properties.Nᶜˡ, ℳ.qᶜˡ, p3)
    rain_mass_tendency = tendency_ρqʳ(rates, ρ, p3.process_rates)
    rain_number_tendency = tendency_ρnʳ(rates, ρ, p3)
    ice_mass_tendency = tendency_ρqⁱ(rates, ρ)
    ice_number_tendency = tendency_ρnⁱ(rates, ρ)
    rime_mass_tendency = tendency_ρqᶠ(rates, ρ, Fᶠ)
    rime_volume_tendency = tendency_ρbᶠ(rates, ρ, Fᶠ, ρᶠ, ℳ.qⁱ, p3.process_rates, p3.arithmetic)
    coating_mass_tendency = tendency_ρqʷⁱ(rates, ρ, p3.process_rates)
    vapor_mass_tendency = tendency_ρqᵛ(rates, ρ)
    # Aerosol depletion: every activated cloud droplet removes one from ρnᵃ. Zero in the
    # prescribed-Nᶜˡ path, and discarded when the population is fixed rather than prognostic.
    aerosol_number_tendency = tendency_ρnᵃ(rates, ρ)

    FT = typeof(ρ)
    return P3TendencyResult{FT}(cloud_mass_tendency, cloud_number_tendency,
                                rain_mass_tendency, rain_number_tendency,
                                ice_mass_tendency, ice_number_tendency,
                                rime_mass_tendency, rime_volume_tendency,
                                coating_mass_tendency, vapor_excess_tendency,
                                vapor_mass_tendency, aerosol_number_tendency)
end

# Hydrostatic adiabatic temperature and pressure tendencies from the local vertical
# velocity, ∂ₜT = -g w / cᵖᵐ and ∂ₜp = -ρ g w, used as P3's external thermodynamic
# forcing on the gridded and parcel paths alike. This deliberately omits resolved transport,
# turbulent mixing, radiation, and user forcing from the diffusional-growth driver; see
# `_p3_add_tendencies_kernel!`.
@inline function p3_adiabatic_temperature_tendency(ℳ::P3MicrophysicalState, 𝒰, constants, arithmetic = IEEEArithmetic())
    cᵖᵐ = mixture_heat_capacity(𝒰.moisture_mass_fractions, constants)
    return @withmath arithmetic -constants.gravitational_acceleration * ℳ.w / cᵖᵐ
end

@inline p3_adiabatic_pressure_tendency(ρ, ℳ::P3MicrophysicalState, constants) =
    -ρ * constants.gravitational_acceleration * ℳ.w

#####
##### Surface precipitation boundary condition
#####
#
# The bottom-face and sign conventions live in `AM.write_sedimentation_velocity!`, shared
# with the CloudMicrophysics-based schemes.

@inline function write_p3_fall_speeds!(μ, i, j, k, p3::P3, result::P3FallSpeedResult)
    bc = p3.precipitation_boundary_condition
    AM.write_sedimentation_velocity!(μ.wᶜˡ, i, j, k, bc, result.𝕎ᶜˡ)
    AM.write_sedimentation_velocity!(μ.wⁿᶜˡ, i, j, k, bc, result.𝕎ⁿᶜˡ)
    AM.write_sedimentation_velocity!(μ.wʳ, i, j, k, bc, result.𝕎ʳ)
    AM.write_sedimentation_velocity!(μ.wⁿʳ, i, j, k, bc, result.𝕎ⁿʳ)
    AM.write_sedimentation_velocity!(μ.wⁱ, i, j, k, bc, result.𝕎ⁱ)
    AM.write_sedimentation_velocity!(μ.wⁿⁱ, i, j, k, bc, result.𝕎ⁿⁱ)
    return nothing
end

# `G` is the reduced tuple from `p3_tendency_fields`. The sums land on top of the
# advection, diffusion and forcing the scalar kernels have already written. `relaxations`
# and `rime` supply the number and rime corrections (see `p3_driver.jl`). The rime mass
# tendency is already summed so it can match the dry ice tendency exactly.
#
# Every sum is formed before any is stored. The compiler cannot tell that the tendency
# fields do not alias, so a load that follows a store is issued again; loading first lets
# it reuse the values that the sink fractions, relaxations and rime limits already read.
@inline function add_p3_tendencies!(G, i, j, k, grid, p3::P3, result::P3TendencyResult, relaxations, rime)
    @inbounds begin
        Gρqᶜˡ = G.ρqᶜˡ[i, j, k] + result.tendency_ρqᶜˡ
        Gρqʳ  = G.ρqʳ[i, j, k]  + result.tendency_ρqʳ
        Gρnʳ  = G.ρnʳ[i, j, k]  + result.tendency_ρnʳ + relaxations.rain
        Gρqⁱ  = G.ρqⁱ[i, j, k]  + result.tendency_ρqⁱ
        Gρnⁱ  = G.ρnⁱ[i, j, k]  + result.tendency_ρnⁱ + relaxations.ice
        Gρqᶠ  = rime.mass_tendency
        Gρbᶠ  = G.ρbᶠ[i, j, k]  + result.tendency_ρbᶠ + rime.volume
        Gρqʷⁱ = G.ρqʷⁱ[i, j, k] + result.tendency_ρqʷⁱ
        Gρqᵛ  = G.ρqᵛ[i, j, k]  + result.tendency_ρqᵛ

        G.ρqᶜˡ[i, j, k] = Gρqᶜˡ
        G.ρqʳ[i, j, k]  = Gρqʳ
        G.ρnʳ[i, j, k]  = Gρnʳ
        G.ρqⁱ[i, j, k]  = Gρqⁱ
        G.ρnⁱ[i, j, k]  = Gρnⁱ
        G.ρqᶠ[i, j, k]  = Gρqᶠ
        G.ρbᶠ[i, j, k]  = Gρbᶠ
        G.ρqʷⁱ[i, j, k] = Gρqʷⁱ
        G.ρqᵛ[i, j, k]  = Gρqᵛ
    end
    add_cloud_number_tendency!(G, i, j, k, grid, p3.aerosol, result, relaxations)
    add_aerosol_tendency!(G, i, j, k, grid, p3.aerosol, result)
    add_vapor_excess_tendency!(G, i, j, k, grid, p3.process_rates, result)
    return nothing
end

# Match tendency writes to the allocated prognostic fields.
@inline add_cloud_number_tendency!(G, i, j, k, grid, ::Nothing, result, relaxations) = nothing

@inline function add_cloud_number_tendency!(G, i, j, k, grid, ::AerosolActivation, result, relaxations)
    @inbounds G.ρnᶜˡ[i, j, k] = G.ρnᶜˡ[i, j, k] + result.tendency_ρnᶜˡ + relaxations.cloud
    return nothing
end

@inline add_aerosol_tendency!(G, i, j, k, grid, ::Nothing, result) = nothing
@inline add_aerosol_tendency!(G, i, j, k, grid, ::AerosolActivation{<:Any, false}, result) = nothing

@inline function add_aerosol_tendency!(G, i, j, k, grid, ::AerosolActivation{<:Any, true}, result)
    @inbounds G.ρnᵃ[i, j, k] += result.tendency_ρnᵃ
    return nothing
end

@inline add_vapor_excess_tendency!(
    G, i, j, k, grid, ::ProcessRate{FT, DiagnosticVaporExcess}, result
) where FT = nothing

@inline function add_vapor_excess_tendency!(
    G, i, j, k, grid, ::ProcessRate{FT, PrognosticVaporExcess}, result
) where FT
    @inbounds G.ρδqᵛ⁺ˡ[i, j, k] += result.tendency_ρδqᵛ⁺ˡ
    return nothing
end

# The caller supplies `ℳ` rather than a grid and velocities: `update_microphysical_auxiliaries!`
# has already built the state for this cell, so rebuilding it here would repeat the whole
# `grid_microphysical_state` read for nothing.
#
# Each species' fall speeds are gated to zero below its own mass floor, so they are diagnosed
# only where that species is present: the λ-limiter and fall-speed table reads are skipped
# outside ice, the cloud size distribution outside cloud. This is the same quantity as
# `p3_fall_speed_compute` at `p3_fall_speed_properties`, evaluated one species at a time. The
# branches are deliberate: clear air, warm rain, and ice-only anvil are each spatially
# coherent, so warps take them together.
@inline p3_compute_fall_speeds!(μ, i, j, k, p3::P3, ρ, ℳ::P3MicrophysicalState, 𝒰, constants) =
    p3_compute_fall_speeds!(μ, i, j, k, p3, ρ, ℳ, consistent_rime_state(p3, ℳ.qⁱ, ℳ.qᶠ, ℳ.bᶠ),
                            𝒰, constants)

@inline function p3_compute_fall_speeds!(μ, i, j, k, p3::P3, ρ, ℳ::P3MicrophysicalState, rime_state,
                                         𝒰, constants)
    FT = typeof(ρ)
    qᵐⁱⁿ = p3.minimum_mass_fraction

    cloud = if ℳ.qᶜˡ ≥ qᵐⁱⁿ
        cloud_size_distribution = diagnose_cloud_size_distribution(p3, ℳ.qᶜˡ, ℳ.nᶜˡ, ρ)
        ν = air_kinematic_viscosity(temperature(𝒰, constants), air_pressure(𝒰, constants), constants, p3.arithmetic)
        cloud_terminal_velocities(p3, ℳ.qᶜˡ, ρ, ν, cloud_size_distribution.μᶜˡ, cloud_size_distribution.λᶜˡ, constants)
    else
        CloudTerminalVelocities{FT}(0, 0)
    end

    # Rain and ice fall speeds share the density power ρ^(-α) of their air-density
    # corrections; evaluate it once where either species is present.
    rain_present = max(0, ℳ.qʳ) ≥ qᵐⁱⁿ
    ice_present = total_ice_mass(ℳ.qⁱ, active_liquid_on_ice(p3, ℳ.qʷⁱ)) ≥ qᵐⁱⁿ
    ρ⁻ᵅ = if rain_present | ice_present
        fall_speed_density_factor(p3.process_rates, ρ)
    else
        zero(FT)
    end

    rain = if rain_present
        rain_terminal_velocities(p3, ℳ.qʳ, ℳ.nʳ, ρ, ρ⁻ᵅ)
    else
        RainTerminalVelocities{FT}(0, 0)
    end

    ice = if ice_present
        ice_properties = p3_core_ice_properties(p3, ρ, ℳ, rime_state)
        ice_terminal_velocities(p3, ice_properties.qⁱ_total, ice_properties.nⁱ, ice_properties.Fᶠ, ice_properties.ρᶠ, ρ;
                                Fˡ = ice_properties.Fˡ, ρ⁻ᵅ)
    else
        IceTerminalVelocities{FT}(0, 0)
    end

    result = P3FallSpeedResult{FT}(cloud.mass_weighted, cloud.number_weighted,
                                   rain.mass_weighted, rain.number_weighted,
                                   ice.mass_weighted, ice.number_weighted)
    return write_p3_fall_speeds!(μ, i, j, k, p3, result)
end

#####
##### Moisture fractions (state-based)
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute moisture mass fractions from P3 microphysical state.

After the moisture refactor, the first argument `qᵛ` is the prognostic
vapor specific humidity (not total moisture). Returns `MoistureMassFractions`
with vapor, liquid (cloud + rain + liquid on ice), and ice components.
"""
@inline function AM.moisture_fractions(::P3, ℳ::P3MicrophysicalState, qᵛ)
    # Total liquid = cloud + rain + liquid on ice
    qˡ = ℳ.qᶜˡ + ℳ.qʳ + ℳ.qʷⁱ

    # Ice (frozen fraction)
    qⁱ = ℳ.qⁱ

    return MoistureMassFractions(qᵛ, qˡ, qⁱ)
end

#####
##### Sedimentation velocities
#####
#
# Terminal velocities are diagnosed in update_microphysical_auxiliaries! and stored in
# diagnostic fields, so they are current whenever `update_state!` has run. The generic
# `microphysical_velocities` wrapper turns each of these into the `(u, v, w)` NamedTuple
# that the advection operator adds to the transport velocity.

# Cloud mass and number: mass- and number-weighted Stokes fall speeds
@inline AM.sedimentation_velocity(::P3, μ, ::Val{:ρqᶜˡ}) = μ.wᶜˡ
@inline AM.sedimentation_velocity(::P3, μ, ::Val{:ρnᶜˡ}) = μ.wⁿᶜˡ

# Rain mass and number
@inline AM.sedimentation_velocity(::P3, μ, ::Val{:ρqʳ}) = μ.wʳ
@inline AM.sedimentation_velocity(::P3, μ, ::Val{:ρnʳ}) = μ.wⁿʳ

# Ice mass and number
@inline AM.sedimentation_velocity(::P3, μ, ::Val{:ρqⁱ}) = μ.wⁱ
@inline AM.sedimentation_velocity(::P3, μ, ::Val{:ρnⁱ}) = μ.wⁿⁱ

# Rime mass, rime volume, and liquid on ice all ride on the ice particle, so they fall
# at the ice mass-weighted speed.
@inline AM.sedimentation_velocity(::P3, μ, ::Val{:ρqᶠ}) = μ.wⁱ
@inline AM.sedimentation_velocity(::P3, μ, ::Val{:ρbᶠ}) = μ.wⁱ
@inline AM.sedimentation_velocity(::P3, μ, ::Val{:ρqʷⁱ}) = μ.wⁱ

# Liquid fraction of each sedimenting condensate mass (1 liquid, 0 ice), which routes its mass flux to the
# right latent heat in the sedimentation transport of ρθ and ρs.
#
# Liquid on ice `ρqʷⁱ` rides on an ice particle and falls at `wⁱ`, but its enthalpy is liquid:
# no fusion enthalpy has been released for it, and `moisture_fractions` counts it in qˡ. The
# velocity and the phase are independent declarations, so this is one tracer with two
# properties, not a contradiction. Rime mass `ρqᶠ` and rime volume `ρbᶠ` need no phase: the
# interface consults only `condensate_field_names`, which excludes them (`ρqᶠ` is a portion of
# `ρqⁱ`, Fᶠ = qᶠ / qⁱ, and `ρbᶠ` is not a mass), so neither can double-count the ice.
@inline AM.condensate_liquid_fraction(::P3, ::Val{:ρqᶜˡ}) = 1
@inline AM.condensate_liquid_fraction(::P3, ::Val{:ρqʳ})  = 1
@inline AM.condensate_liquid_fraction(::P3, ::Val{:ρqʷⁱ}) = 1
@inline AM.condensate_liquid_fraction(::P3, ::Val{:ρqⁱ})  = 0

#####
##### Microphysical tendencies
#####
#
# Two paths, both evaluating the process-rate bundle once per cell:
#   1. Grid-based (AtmosphereModel): the fused driver builds the state with the
#      adiabatic-only forcing and adds every tendency straight into Gⁿ.
#   2. Gridless (ParcelModel): microphysical_tendencies builds state and computes rates directly.

# Ice properties shared within each specialized consumer payload.
@inline p3_core_ice_properties(p3, ρ, ℳ::P3MicrophysicalState) =
    p3_core_ice_properties(p3, ρ, ℳ, consistent_rime_state(p3, ℳ.qⁱ, ℳ.qᶠ, ℳ.bᶠ))

# `rime_state` is the consistent rime state of `ℳ`; the grid kernels pass the one
# `p3_grid_state_and_rime` built, rather than re-deriving it from the consistent state.
@inline function p3_core_ice_properties(p3, ρ, ℳ::P3MicrophysicalState, rime_state)
    FT = typeof(ρ)
    qʷⁱ = active_liquid_on_ice(p3, ℳ.qʷⁱ)
    qⁱ_raw = total_ice_mass(ℳ.qⁱ, qʷⁱ)
    Fˡ = liquid_fraction_on_ice(ℳ.qⁱ, qʷⁱ, p3.process_rates.floors, p3.arithmetic)
    moments = p3_ice_moments(p3, ρ, qⁱ_raw, ℳ.nⁱ,
                             rime_state.Fᶠ, Fˡ, rime_state.ρᶠ)
    return P3CoreIceProperties{FT, typeof(moments.prep)}(rime_state.qᶠ, rime_state.bᶠ,
                                                    rime_state.Fᶠ, Fˡ, rime_state.ρᶠ,
                                                    moments.qⁱ_total, moments.nⁱ,
                                                    moments.nⁱ_diagnostic, moments.prep)
end

# Ice and its coating share a projected area. Use the same bounded population as the
# process rates, but its true mass for optics (the moment calculation has a mass floor).
@inline function AM.radiative_cloud_properties(i, j, k, grid, p3::P3, ρ, μ, q, ice_radius)
    @inbounds begin
        qᶜˡ = @withmath p3.arithmetic μ.ρqᶜˡ[i, j, k] / ρ
        qʷⁱ = @withmath p3.arithmetic active_liquid_on_ice(p3, μ.ρqʷⁱ[i, j, k] / ρ)
        nⁱ = @withmath p3.arithmetic μ.ρnⁱ[i, j, k] / ρ
        qᶠ = @withmath p3.arithmetic μ.ρqᶠ[i, j, k] / ρ
        bᶠ = @withmath p3.arithmetic μ.ρbᶠ[i, j, k] / ρ
    end

    floors = p3.process_rates.floors
    qⁱ = total_ice_mass(q.ice, qʷⁱ)
    rime = consistent_rime_state(p3, q.ice, qᶠ, bᶠ)
    Fˡ = liquid_fraction_on_ice(q.ice, qʷⁱ, floors, p3.arithmetic)
    moments = p3_ice_moments(p3, ρ, qⁱ, nⁱ, rime.Fᶠ, Fˡ, rime.ρᶠ)
    m̄ = mean_total_ice_mass(q.ice, qʷⁱ, moments.nⁱ, floors, p3.arithmetic)
    table = p3.ice.bulk.effective_radius
    bracket = ice_table_bracket(table, m̄, rime.Fᶠ, Fˡ, rime.ρᶠ, floors)
    radius = evaluate_at(table, bracket)
    radius = ifelse((qⁱ > 0) & (radius > 0), radius, ice_radius)
    return (liquid = qᶜˡ, ice = qⁱ, ice_radius = radius)
end

@inline function p3_fall_speed_properties(p3, ρ, ℳ::P3MicrophysicalState, 𝒰, constants)
    FT = typeof(ρ)
    ice = p3_core_ice_properties(p3, ρ, ℳ)
    cloud = diagnose_cloud_size_distribution(p3, ℳ.qᶜˡ, ℳ.nᶜˡ, ρ)
    T = temperature(𝒰, constants)
    P = air_pressure(𝒰, constants)
    ν = air_kinematic_viscosity(T, P, constants, p3.arithmetic)
    return P3FallSpeedProperties{FT}(ice.Fᶠ, ice.Fˡ, ice.ρᶠ, ice.qⁱ_total, ice.nⁱ,
                                cloud.μᶜˡ, cloud.λᶜˡ, ν)
end

@inline p3_process_properties(p3, ρ, ℳ::P3MicrophysicalState) =
    p3_process_properties(p3, ρ, ℳ, consistent_rime_state(p3, ℳ.qⁱ, ℳ.qᶠ, ℳ.bᶠ))

@inline function p3_process_properties(p3, ρ, ℳ::P3MicrophysicalState, rime_state)
    FT = typeof(ρ)
    ice = p3_core_ice_properties(p3, ρ, ℳ, rime_state)
    cloud = diagnose_cloud_size_distribution(p3, ℳ.qᶜˡ, ℳ.nᶜˡ, ρ)
    λʳ = rain_slope_parameter(ℳ.qʳ, ℳ.nʳ, p3.process_rates, p3.arithmetic)
    ρ_mean = ice_mean_density(p3.ice.bulk, ice.prep)
    nⁱ_minimum_per_mass = minimum_ice_number_per_mass(p3.ice.lambda_limiter, ice.prep, ice.qⁱ_total)
    nⁱ_maximum_per_mass = maximum_ice_number_per_mass(p3.ice.lambda_limiter, ice.prep, ice.qⁱ_total)
    return P3ProcessProperties{FT}(ice.qᶠ, ice.bᶠ, ice.Fᶠ, ice.Fˡ, ice.ρᶠ,
                              ice.qⁱ_total, ice.nⁱ, ice.nⁱ_diagnostic, nⁱ_minimum_per_mass, nⁱ_maximum_per_mass,
                              ρ_mean,
                              cloud.Nᶜˡ, cloud.nᶜˡ, cloud.μᶜˡ, cloud.λᶜˡ, λʳ)
end

# Every P3 tendency from one process-rate evaluation, for callers with no grid. With no
# column below, the local temperature stands in for the surface temperature.
@inline function p3_state_tendencies(p3, ρ, ℳ::P3MicrophysicalState, 𝒰, constants)
    # Build process properties once, then reuse them when computing rates to avoid
    # redundant rain-slope, consistent-rime-state, total-ice-mass, and liquid-fraction
    # diagnoses inside compute_p3_process_rates.
    properties = p3_process_properties(p3, ρ, ℳ)
    surface_temperature = temperature(𝒰, constants)
    temperature_tendency = p3_adiabatic_temperature_tendency(ℳ, 𝒰, constants, p3.arithmetic)
    pressure_tendency = p3_adiabatic_pressure_tendency(ρ, ℳ, constants)
    return p3_tendency_compute(p3, ρ, ℳ, 𝒰, constants, properties,
                               surface_temperature, temperature_tendency, pressure_tendency)
end

# Name-to-slot map for `P3TendencyResult`. Names P3 does not evolve (`:s`, `:qᵗ`, host
# tracers) take the zero fallback. Leave the result type unparameterized in every method,
# or the fallback becomes ambiguous with the named slots.
@inline p3_tendency_component(result::P3TendencyResult, ::Val) = zero(result.tendency_ρqᵛ)
@inline p3_tendency_component(result::P3TendencyResult, ::Val{:ρqᶜˡ}) = result.tendency_ρqᶜˡ
@inline p3_tendency_component(result::P3TendencyResult, ::Val{:ρnᶜˡ}) = result.tendency_ρnᶜˡ
@inline p3_tendency_component(result::P3TendencyResult, ::Val{:ρqʳ})  = result.tendency_ρqʳ
@inline p3_tendency_component(result::P3TendencyResult, ::Val{:ρnʳ})  = result.tendency_ρnʳ
@inline p3_tendency_component(result::P3TendencyResult, ::Val{:ρqⁱ})  = result.tendency_ρqⁱ
@inline p3_tendency_component(result::P3TendencyResult, ::Val{:ρnⁱ})  = result.tendency_ρnⁱ
@inline p3_tendency_component(result::P3TendencyResult, ::Val{:ρqᶠ})  = result.tendency_ρqᶠ
@inline p3_tendency_component(result::P3TendencyResult, ::Val{:ρbᶠ})  = result.tendency_ρbᶠ
@inline p3_tendency_component(result::P3TendencyResult, ::Val{:ρqʷⁱ}) = result.tendency_ρqʷⁱ
@inline p3_tendency_component(result::P3TendencyResult, ::Val{:ρδqᵛ⁺ˡ}) = result.tendency_ρδqᵛ⁺ˡ
@inline p3_tendency_component(result::P3TendencyResult, ::Val{:ρqᵛ})  = result.tendency_ρqᵛ
@inline p3_tendency_component(result::P3TendencyResult, ::Val{:ρnᵃ})  = result.tendency_ρnᵃ
