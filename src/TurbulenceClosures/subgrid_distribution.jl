using Oceananigans.Grids: znode
using Oceananigans.Operators: Δzᶜᶜᶠ

#####
##### The return-to-isotropy time scale of the stability functions
#####
"""
$(TYPEDEF)

The time scale `τ` of the second moments (`θˡⁱ′² = ℂᵛ₁ τ Kᶜ (∂z θˡⁱ)²`, ...) and of the third-moment diagnosis
taken from the closure's stability functions: the return-to-isotropy time scale with which they form the
diffusivities, `Kᶜ = ℂᶜ τ e` (SHOC's `isotropy`, [`ColumnStabilityDamping`](@ref)), so that the moments and the
fluxes share one time scale. It needs stability functions that have one.
"""
struct ReturnToIsotropyTimeScale end

convert_eltype(::Type{FT}, ts::ReturnToIsotropyTimeScale) where FT = ts
Base.summary(::ReturnToIsotropyTimeScale) = "ReturnToIsotropyTimeScale()"
Base.show(io::IO, ts::ReturnToIsotropyTimeScale) = print(io, summary(ts))

validate_moment_time_scale(stability_functions, time_scale) = nothing
validate_moment_time_scale(stability_functions, ::ReturnToIsotropyTimeScale) =
    throw(ArgumentError("ReturnToIsotropyTimeScale takes the time scale of the moments from the stability functions, " *
                        "which $(summary(stability_functions)) do not have; use " *
                        "Breeze.TurbulenceClosures.ColumnStabilityDamping or another time scale."))

@inline moment_time_scaleᶜᶜᶠ(i, j, k, grid, ::ReturnToIsotropyTimeScale, closure, velocities, closure_fields, e, ℓ, u) =
    return_to_isotropy_time_scaleᶜᶜᶠ(i, j, k, grid, closure.stability_functions, closure, closure_fields, ℓ, u)

@inline third_moment_time_scale(::ReturnToIsotropyTimeScale, τ, ℓ, u, N²) = τ

#####
##### Part 1: the subgrid distribution
#####
"""
$(TYPEDEF)

The subgrid distribution of θˡⁱ, qᵗ and w of [`TKEBasedTurbulenceClosure`](@ref) (`subgrid_distribution`): the
second moments, the third moment and its limiter and the assumed PDF, evaluated on the mixing length, turbulent
kinetic energy, diffusivities and static stability of the closure.

The PDF condenses with the thermodynamics of the model. With saturation adjustment it distributes all of the water,
which condenses to liquid, or to liquid and ice if the adjustment is mixed-phase. A scheme with prognostic cloud liquid
(P3, `NonEquilibriumCloudFormation`) distributes its vapor and cloud liquid, which condense over liquid. The ice of
such a scheme is not in the PDF: it is not in equilibrium with the vapor, and enters through its phase relaxation rate
(`AtmosphereModels.phase_relaxation_rates`) and the saturation excess over ice.
"""
struct DoubleGaussian{TS, SM, TM, SB, SK, PDF, VT, VS, TT, FT}
    time_scale :: TS
    second_moments :: SM
    third_moment :: TM
    stratification_number_bound :: SB
    skewness :: SK
    assumed_pdf :: PDF
    variance_transport :: VT
    variance_stability_functions :: VS
    tke_transport :: TT
    ℂᵐ :: FT
end

Adapt.@adapt_structure DoubleGaussian
"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return a [`DoubleGaussian`](@ref). The defaults are the components of E3SM `shoc.F90`, those of
[`SimplifiedHigherOrderClosure`](@ref), whose time scale needs the stability functions [`ColumnStabilityDamping`](@ref).
"""
function DoubleGaussian(FT::DataType = Oceananigans.defaults.FloatType;
                             time_scale = ReturnToIsotropyTimeScale(),
                             second_moments = DowngradientSecondMoments(FT),
                             third_moment = AlgebraicThirdMoment(FT),
                             stratification_number_bound = RationalSaturatedStratificationNumber(FT),
                             assumed_pdf = DoubleGaussianPDF(FT),
                             skewness = PolynomialSaturatedSkewness(FT),
                             variance_transport = nothing,
                             variance_stability_functions = nothing,
                             tke_transport = nothing,
                             ℂᵐ = 1)
    variance_transport = convert_component(FT, variance_transport)
    variance_stability_functions = convert_component(FT, variance_stability_functions)
    tke_transport = convert_component(FT, tke_transport)
    return DoubleGaussian(time_scale, second_moments, third_moment, stratification_number_bound, skewness, assumed_pdf,
                          variance_transport, variance_stability_functions, tke_transport, convert(FT, ℂᵐ))
end

function convert_eltype(::Type{FT}, distribution::DoubleGaussian) where FT
    (; time_scale, second_moments, third_moment, stratification_number_bound, skewness, assumed_pdf,
       variance_transport, variance_stability_functions, tke_transport, ℂᵐ) = distribution

    components = (second_moments, third_moment, stratification_number_bound, skewness, assumed_pdf,
                  variance_transport, variance_stability_functions, tke_transport, ℂᵐ)

    return DoubleGaussian(convert_eltype(FT, time_scale), map(c -> convert_component(FT, c), components)...)
end

convert_component(FT, ::Nothing) = nothing
convert_component(FT, c) = convert_eltype(FT, c)
convert_component(FT, c::Number) = convert(FT, c)

function Base.summary(distribution::DoubleGaussian)
    (; assumed_pdf, third_moment) = distribution
    third_moment_name = third_moment === nothing ? "none" : nameof(typeof(third_moment))
    return string("DoubleGaussian(", nameof(typeof(assumed_pdf)), ", third moment: ", third_moment_name, ")")
end

struct AppliedFluxEnergetics end

"""
$(TYPEDEF)

The `fraction` of [`SaturationWeightedStaticStability`](@ref) given by the closure's own [`DoubleGaussian`](@ref):
the ratio of the subgrid condensate flux to the flux of the potential liquid.
"""
struct CondensateFluxFraction{S, T}
    initial_stability :: S
    stratification :: T
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return a [`CondensateFluxFraction`](@ref).
"""
CondensateFluxFraction(initial_stability = DryStaticStability(); stratification = MeanLiquidStratification()) =
    CondensateFluxFraction(initial_stability, stratification)

Base.show(io::IO, f::CondensateFluxFraction) =
    print(io, "CondensateFluxFraction(", summary(f.initial_stability), stratification_summary(f.stratification), ")")

"""
$(TYPEDEF)

The static stability of [`CondensateFluxFraction`](@ref), once the distribution exists, of the grid-mean state with
the distribution's mean liquid as its condensate (the Brunt–Väisälä frequency of `shoc.F90`).
"""
struct MeanLiquidStratification end

Base.summary(::MeanLiquidStratification) = "MeanLiquidStratification()"

stratification_summary(stratification) = string(", ", summary(stratification))

@inline condensate_flux_stratification(::MeanLiquidStratification, N²ᵉ, N²ᵇ, bˡᵛ, Δqˡ, Δqᶜ, Δz, N²⁰) =
    N²ᵇ + bˡᵛ * (Δqˡ - Δqᶜ) / Δz

const CondensateFluxFractionStability = SaturationWeightedStaticStability{<:CondensateFluxFraction}

@inline static_stabilityᶜᶜᶠ(i, j, k, grid, ss::CondensateFluxFractionStability, buoyancy, tracers, closure_fields) =
    static_stabilityᶜᶜᶠ(i, j, k, grid, ss.fraction.initial_stability, buoyancy, tracers, closure_fields)

#####
##### Validation of the keywords of the closure
#####

function validate_subgrid_coupling(static_stability, distribution)
    if static_stability isa CondensateFluxFractionStability && isnothing(distribution)
        throw(ArgumentError("SaturationWeightedStaticStability(CondensateFluxFraction(...)) needs a subgrid_distribution, " *
                            "whose condensate flux gives the saturated fraction."))
    end
    return nothing
end

#####
##### The components a scheme outside Breeze may supply, and their absence
#####

# The scalar second moments of a local diagnosis with stability functions of their own
@inline local_scalar_second_moments(::Nothing, i, j, k, grid, closure, velocities, closure_fields, e, Δθ, Δq, Δz,
                                    θˡⁱ′², qᵗ′², θˡⁱ′qᵗ′) = (θˡⁱ′², qᵗ′², θˡⁱ′qᵗ′)

validate_variance_stability_functions(stability_functions, ::Nothing) = nothing

# The transport of the scalar second moments
scalar_variance_transport_fields(grid, ::Nothing) = NamedTuple()
@inline transport_scalar_variances!(::Nothing, moments, cloud, i, j, grid, distribution, closure, closure_fields, g, θ, e) = nothing

# θʷ and qʷ of the cells, `(CenterField(grid), CenterField(grid))` for a distribution whose evaluation reads them in enough
# passes to pay for two fields. The others form them where they read them
stored_water_fields(grid, distribution) = nothing

@inline store_water!(::Nothing, i, j, k, θ, qʷ) = nothing
@inline store_water!((θʷ, qᵗ), i, j, k, θ, qʷ) = @inbounds (θʷ[i, j, k] = θ; qᵗ[i, j, k] = qʷ[i, j, k]; nothing)

# A third moment with fields, an evaluation and a transport of TKE of its own
third_moment_fields(grid, third_moment) = NamedTuple()
diagnose_third_moment!(fields, distribution, closure_fields, closure, model, tracers, parameters) = nothing
compute_tke_budget!(fields, distribution, closure_fields, closure, model, tracers) = nothing
@inline tke_budget_transportᶜᶜᶜ(i, j, k, grid, distribution, fields) = zero(grid)

#####
##### Fields
#####

struct SubgridCloudFields{BF, M, C, P, B, S}
    energetics :: BF
    moments :: M
    cloud :: C
    presolve :: P # the closure's scalars and the momentum before their implicit solves, for the stage energy budget
    budget :: B   # the terms of the stage energy budget (`stage_energy_budget`), or `nothing`
    stages :: S   # what a multistage time step keeps from stage to stage (`stored_stage_fields`), or `nothing`
end

@regional SubgridCloudFields

const AppliedFluxCloudFields = SubgridCloudFields{<:AppliedFluxEnergetics}

# Kernels take what they read of `stages` as arguments
Adapt.adapt_structure(to, f::SubgridCloudFields) =
    SubgridCloudFields(f.energetics, adapt_each(to, f.moments), adapt_each(to, f.cloud), adapt(to, f.presolve),
                       adapt(to, f.budget), nothing)

# `adapt` of a NamedTuple allocates on the host for more than 32 entries, in every launch of a kernel; this does not
@generated adapt_each(to, fields::NamedTuple{names}) where names =
    :(NamedTuple{names}(($((:(adapt(to, fields[$n])) for n in 1:length(names))...),)))

# Enable extra stage diagnostics during model construction.
const stage_energy_budget = ScopedValue(false)

build_subgrid_cloud_fields(grid, ::Nothing, static_stability, tracer_names, microphysics, stages) = nothing

function build_subgrid_cloud_fields(grid, distribution, static_stability, tracer_names, microphysics, stages)
    energetics = AppliedFluxEnergetics()
    stratification = latent_stratification(static_stability)
    subgrid_condensation = AtmosphereModels.has_subgrid_condensation(microphysics)
    budgeted = stage_energy_budget[]

    moments = (τ = ZFaceField(grid), w′³ = ZFaceField(grid),
               θˡⁱ′² = ZFaceField(grid), qᵗ′² = ZFaceField(grid), θˡⁱ′qᵗ′ = ZFaceField(grid),
               w′θˡⁱ′ = ZFaceField(grid), w′qᵗ′ = ZFaceField(grid),
               scalar_variance_transport_fields(grid, distribution.variance_transport)...)

    # Only an evaluation of the closure fields reads its time scale τ, and a stage forms and uses up `stage_combination`
    # between two evaluations: one field holds both, unless a budget reads the combination after the next evaluation
    cloud = (aᶜ = CenterField(grid), qˡ = CenterField(grid),
             vapor_excess_statistics_fields(grid, Val(subgrid_condensation))...,
             applied_flux_conversion_fields(grid, energetics, microphysics)...,
             stage_combination = budgeted ? CenterField(grid) : moments.τ,
             stored_water = stored_water_fields(grid, distribution),
             phase_relaxation_fields(grid, microphysics)...,
             latent_correction_fields(grid, stratification, microphysics)...,
             third_moment_fields(grid, distribution.third_moment)...,
             tke_transport_fields(grid, distribution.tke_transport)...)

    presolve = budgeted ? build_presolve_fields(grid, energetics, tracer_names) : NamedTuple()
    budget = budgeted ? stage_energy_budget_fields(grid, energetics) : nothing

    return SubgridCloudFields(energetics, moments, cloud, presolve, budget, stored_stage_fields(grid, stages))
end

# The exchange of energy with the resolved flow that the tendencies of each stage but the last were built with, its
# combination in the current stage, and the momentum of the states after the first
function stored_stage_fields(grid, stages)
    stages == 0 && return nothing
    exchange = ntuple(_ -> CenterField(grid), stages - 1)
    momentum = ntuple(_ -> (ρu = XFaceField(grid), ρv = YFaceField(grid)), stages - 1)
    return (; exchange, recombined_exchange = CenterField(grid), momentum)
end

# Only the readers of a field decide whether it exists: the type of the stratification of the latent correction and the
# microphysics, by which the kernels that store it dispatch too

# What only `supersaturation_statistics` reads and does not form from the stored moments: the exchange rate of the
# components and the moments of the condensate outside the distribution
vapor_excess_statistics_fields(grid, ::Val{false}) = NamedTuple()
vapor_excess_statistics_fields(grid, ::Val{true}) = NamedTuple(name => CenterField(grid) for name in (:ωᵐ, :qⁱ′sⁱ′, :qᵈ′²))

function applied_flux_conversion_fields(grid, ::AppliedFluxEnergetics, microphysics)
    names = (:B, :Bᴸ, :P, :ωᴮ, :b_θ, :b_qᵛ, :b_qˡ, :ĉᵖΠ, cell_saturation_field_names...)
    centers = NamedTuple(name => CenterField(grid) for name in names)
    surface = NamedTuple(name => Field{Center, Center, Nothing}(grid) for name in (:Bˢ, :Pˢ))

    return merge(centers, surface, (b_qⁱ = ice_center_field(grid, microphysics, ZeroField),
                                    ΔN²ᴸ = ZFaceField(grid),
                                    N²ᵇ = ZFaceField(grid),
                                    stage_time_step = Field{Nothing, Nothing, Nothing}(grid)))
end

# The fields of the latent correction particular to its stratification and the microphysics. `MeanLiquidStratification` reads
# the condensate flux fraction aʷᶜ of the cells
latent_correction_fields(grid, ::Nothing, microphysics) = NamedTuple()
latent_correction_fields(grid, ::MeanLiquidStratification, microphysics) = (; aʷᶜ = CenterField(grid))
latent_correction_fields(grid, stratification, microphysics) =
    throw(ArgumentError("$(nameof(typeof(stratification))) has no method " *
                        "latent_correction_fields(grid, stratification, microphysics)."))

# The cell thermodynamics that depend on the state alone, stored once per evaluation of the closure fields
# (`store_cell_saturation_thermodynamics!`): the saturated condensate coefficients of the distributed water
const cell_saturation_field_names = (:cell_c_q, :cell_c_θ)

# A field that is read only times an amount or a rate of ice. A microphysics without ice stores none: the constant
# field `C` stands for it
ice_center_field(grid, microphysics, C) = AtmosphereModels.has_ice_phase(microphysics) ? CenterField(grid) : C(eltype(grid))

@inline store_cell_value!(field, i, j, k, value) = @inbounds field[i, j, k] = value
@inline store_cell_value!(::Union{OneField, ZeroField}, i, j, k, value) = nothing

# The saturation linearization over ice and the phase relaxation rates, which the moments of the outside condensate
# read, and the latent correction unless the phase relaxation is instantaneous
@inline reads_phase_relaxation_rates(microphysics) =
    AtmosphereModels.has_subgrid_condensation(microphysics) || !AtmosphereModels.instantaneous_phase_relaxation(microphysics)

function phase_relaxation_fields(grid, microphysics)
    reads_phase_relaxation_rates(microphysics) || return NamedTuple()

    linearization = (cell_vⁱ_q = ice_center_field(grid, microphysics, ZeroField),
                     cell_vⁱ_θ = ice_center_field(grid, microphysics, ZeroField),
                     cell_Dⁱ = ice_center_field(grid, microphysics, OneField)) # a divisor

    uniform_rates = AtmosphereModels.uniform_phase_relaxation_rates(grid, microphysics)
    return merge(linearization, phase_relaxation_rate_fields(grid, uniform_rates))
end

# Rates that are the same in every cell are read from the microphysics (`stored_phase_relaxation_rates`)
phase_relaxation_rate_fields(grid, uniform_rates) = NamedTuple()
phase_relaxation_rate_fields(grid, ::Nothing) = NamedTuple(name => CenterField(grid) for name in (:cell_ωˡ, :cell_ωᵈⁱ, :cell_ωʷⁱ))

build_presolve_fields(grid, ::AppliedFluxEnergetics, tracer_names) =
    merge(NamedTuple(name => CenterField(grid) for name in tracer_names), (ρu = XFaceField(grid), ρv = YFaceField(grid)))

function stage_energy_budget_fields(grid, ::AppliedFluxEnergetics)
    names = (:Bᵖ, :Pᵖ, :given, :stage_b_θ, :stage_b_qᵛ, :stage_b_qˡ, :stage_b_qⁱ, :stage_surface, :shortfall,
             :combination, :ε)
    return NamedTuple(name => CenterField(grid) for name in names)
end

#####
##### Specific values from densities, for the kernels
#####

struct SpecificValue{F, R}
    field :: F
    density :: R
end

Adapt.adapt_structure(to, q::SpecificValue) = SpecificValue(adapt(to, q.field), adapt(to, q.density))
@inline Base.getindex(q::SpecificValue, i, j, k) = @inbounds q.field[i, j, k] / q.density[i, j, k]
@inline Base.getindex(q::SpecificValue{<:Any, Nothing}, i, j, k) = @inbounds q.field[i, j, k]

# The kernels here form the structs below themselves, from the densities that they hold already
struct XFaceVelocity{F, R, G}
    momentum :: F
    density :: R
    grid :: G
end

struct YFaceVelocity{F, R, G}
    momentum :: F
    density :: R
    grid :: G
end

@inline Base.getindex(u::XFaceVelocity, i, j, k) = @inbounds u.momentum[i, j, k] / ℑxᶠᵃᵃ(i, j, k, u.grid, u.density)
@inline Base.getindex(v::YFaceVelocity, i, j, k) = @inbounds v.momentum[i, j, k] / ℑyᵃᶠᵃ(i, j, k, v.grid, v.density)

# The specific distributed water: the moisture density, with the cloud liquid where that is prognostic beside it
struct SpecificTotalWater{V, C, R}
    moisture_density :: V
    condensate :: C
    density :: R
end

@inline Base.getindex(q::SpecificTotalWater, i, j, k) =
    @inbounds q.moisture_density[i, j, k] / q.density[i, j, k]
@inline Base.getindex(q::SpecificTotalWater{<:Any, <:PrognosticCloudLiquid}, i, j, k) =
    @inbounds (q.moisture_density[i, j, k] + q.condensate.ρqᶜˡ[i, j, k]) / q.density[i, j, k]

function distribution_potential_temperature_density(model)
    AtmosphereModels.thermodynamic_density_name(model.formulation) === :ρθ ||
        throw(ArgumentError("The subgrid distribution of TKEBasedTurbulenceClosure requires the liquid-ice " *
                            "potential temperature formulation, but the model formulation is $(summary(model.formulation))."))
    return Oceananigans.prognostic_fields(model.formulation).ρθ
end

struct DistributedWaterPotentialTemperature{Θ, D, R, V, L, P, G, M, F, C, X, S}
    ρθ :: Θ
    continuity_density :: D
    density :: R
    moisture_density :: V
    condensate :: L
    pressure :: P
    grid :: G
    microphysics :: M
    microphysical_fields :: F
    constants :: C
    exner_exponent :: X
    standard_pressure :: S
end

# Closures that launch over the distributed water themselves pass this one to their kernels
Adapt.adapt_structure(to, θ::DistributedWaterPotentialTemperature) =
    DistributedWaterPotentialTemperature(adapt(to, θ.ρθ), adapt(to, θ.continuity_density), adapt(to, θ.density),
                                         adapt(to, θ.moisture_density), adapt(to, θ.condensate),
                                         adapt(to, θ.pressure), adapt(to, θ.grid),
                                         adapt(to, θ.microphysics), adapt(to, θ.microphysical_fields),
                                         θ.constants, θ.exner_exponent, θ.standard_pressure)

@inline function Base.getindex(θ::DistributedWaterPotentialTemperature, i, j, k)
    constants = θ.constants

    @inbounds begin
        ρ = θ.density[i, j, k]
        θˡⁱ = θ.ρθ[i, j, k] / θ.continuity_density[i, j, k]
        p = θ.pressure[i, j, k]
        qᵛᵉ = θ.moisture_density[i, j, k] / ρ
    end

    q = grid_moisture_fractions(i, j, k, θ.grid, θ.microphysics, ρ, qᵛᵉ, θ.microphysical_fields)
    qᶜˡ, qᶜⁱ = distributed_condensate_fractions(θ.condensate, i, j, k, ρ, q)

    κ = exner_exponent(θ.exner_exponent, q, constants)
    Π = (p / θ.standard_pressure)^κ
    ĉᵖ = vapor_equivalent_heat_capacity(q, constants)
    ℒˡ₀ = absolute_zero_latent_heat(constants, constants.liquid)
    ℒⁱ₀ = absolute_zero_latent_heat(constants, constants.ice)

    return θˡⁱ + (ℒˡ₀ * (q.liquid - qᶜˡ) + ℒⁱ₀ * (q.ice - qᶜⁱ)) / (ĉᵖ * Π)
end

struct HeldCondensate{R, V, L, G, M, F}
    density :: R
    moisture_density :: V
    condensate :: L
    grid :: G
    microphysics :: M
    microphysical_fields :: F
end

@inline function Base.getindex(h::HeldCondensate, i, j, k)
    @inbounds begin
        ρ = h.density[i, j, k]
        qᵛᵉ = h.moisture_density[i, j, k] / ρ
    end

    q = grid_moisture_fractions(i, j, k, h.grid, h.microphysics, ρ, qᵛᵉ, h.microphysical_fields)
    qᶜˡ, qᶜⁱ = distributed_condensate_fractions(h.condensate, i, j, k, ρ, q)
    return (; liquid = q.liquid - qᶜˡ, ice = q.ice - qᶜⁱ)
end

@inline held_condensate_field(state, grid, ::AllCondensate) = nothing
@inline held_condensate_field(state, grid, condensate) =
    HeldCondensate(state.ρ, state.ρqᵛᵉ, condensate, grid, state.microphysics, state.microphysical_fields)

@inline level_thermodynamics(thermodynamics::NamedTuple{names}, i, j, k) where names =
    level_thermodynamics(Val(:held_condensate ∈ names), thermodynamics, i, j, k)
@inline level_thermodynamics(::Val{false}, thermodynamics, i, j, k) = thermodynamics
@inline level_thermodynamics(::Val{true}, thermodynamics, i, j, k) =
    level_thermodynamics(thermodynamics.held_condensate, thermodynamics, i, j, k)
@inline level_thermodynamics(::Nothing, thermodynamics, i, j, k) = thermodynamics
@inline level_thermodynamics(held, thermodynamics, i, j, k) = merge(thermodynamics, (; held = held[i, j, k]))

# The potential temperature density is per continuity density (the dry density on `CompressibleDynamics`), the water
# densities per total density
@inline distributed_water_potential_temperature(state, grid, ::AllCondensate) = SpecificValue(state.ρθ, state.ρᵈ)
@inline distributed_water_potential_temperature(state, grid, condensate) =
    DistributedWaterPotentialTemperature(state.ρθ, state.ρᵈ, state.ρ, state.ρqᵛᵉ, condensate, state.p, grid,
                                         state.microphysics, state.microphysical_fields, state.constants,
                                         state.exner_exponent, state.standard_pressure)

# θʷ and qʷ of `state`: those stored for an evaluation of the closure fields (`evaluated_state`), or else formed
# where they are read
@inline distributed_water_values(stored, state, grid, condensate) = stored
@inline distributed_water_values(::Nothing, state, grid, condensate) =
    (distributed_water_potential_temperature(state, grid, condensate), SpecificTotalWater(state.ρqᵛᵉ, condensate, state.ρ))

@inline function distributed_water(state, grid)
    condensate = distributed_condensate(state.microphysics, state.microphysical_fields)
    θ, qᵗ = distributed_water_values(state.stored_water, state, grid, condensate)

    thermodynamics = (constants = state.constants,
                      standard_pressure = state.standard_pressure,
                      exner_exponent = state.exner_exponent,
                      phase_equilibrium = state.phase_equilibrium,
                      held_condensate = held_condensate_field(state, grid, condensate))

    return (; θ, qᵗ, thermodynamics)
end

#####
##### The column computation of the distribution
#####

@inline subgrid_third_moment(moment, distribution, g, args...) =
    third_moment(moment, distribution.stratification_number_bound, g, args...)

@inline third_moment_diagnosis(moment, i, j, k, distribution, cloud, g, algebraic_arguments) =
    subgrid_third_moment(moment, distribution, g, algebraic_arguments...)

# The variance of the vertical velocity of a cell depends on its TKE alone
@inline cell_vertical_velocity_varianceᶜᶜᶜ(i, j, k, distribution, closure, e) =
    vertical_velocity_variance(distribution.second_moments, max(@inbounds(e[i, j, k]), closure.minimum_tke))

@inline function face_third_moment(i, j, k, grid, distribution, closure, closure_fields, moments, cloud, g, θ, e)
    FT = grid_float_type(grid)
    eᵐⁱⁿ = closure.minimum_tke

    zᶜ⁺ = znode(i, j, k, grid, Center(), Center(), Center())
    zᶜ⁻ = znode(i, j, k-1, grid, Center(), Center(), Center())
    zᶠ = znode(i, j, k, grid, Center(), Center(), Face())

    @inbounds begin
        ℓ = closure_fields.ℓᵐ[i, j, k]
        N² = closure_fields.N²[i, j, k]
        u = ℑzᵃᵃᶠ(i, j, k, grid, turbulent_velocityᶜᶜᶜ, closure, e)
        τ³ = third_moment_time_scale(distribution.time_scale, moments.τ[i, j, k], ℓ, u, N²)
        τ³ = ifelse(isfinite(τ³), τ³, zero(FT))

        w′²⁺ = cell_vertical_velocity_varianceᶜᶜᶜ(i, j, k, distribution, closure, e)
        w′²⁻ = cell_vertical_velocity_varianceᶜᶜᶜ(i, j, k-1, distribution, closure, e)
        w′² = linearly_interpolate(zᶜ⁺, zᶜ⁻, w′²⁺, w′²⁻, zᶠ)
        θᶠ = linearly_interpolate(zᶜ⁺, zᶜ⁻, θ[i, j, k], θ[i, j, k-1], zᶠ)

        algebraic_arguments = (τ³, N², w′², θᶠ,
                               1 / (zᶜ⁺ - zᶜ⁻),
                               1 / (Δzᶜᶜᶜ(i, j, k, grid) + Δzᶜᶜᶜ(i, j, k-1, grid)),
                               moments.θˡⁱ′²[i, j, k+1] - moments.θˡⁱ′²[i, j, k-1],
                               moments.w′θˡⁱ′[i, j, k+1] - moments.w′θˡⁱ′[i, j, k-1],
                               w′²⁺ - w′²⁻,
                               max(e[i, j, k], eᵐⁱⁿ) - max(e[i, j, k-1], eᵐⁱⁿ),
                               moments.w′θˡⁱ′[i, j, k])
    end

    return third_moment_diagnosis(distribution.third_moment, i, j, k, distribution, cloud, g, algebraic_arguments)
end

# The variance of a scalar of unit gradient at face k > 1, which only the moments of the condensate outside the distribution
# read. It waits for them in `qᵈ′²`, which they replace from the bottom up, each cell after the face at its top is read
@inline store_unit_variance!(::Val{false}, args...) = nothing

@inline function store_unit_variance!(::Val{true}, cloud, i, j, k, grid, distribution, closure, closure_fields, e,
                                      velocities, τ, Kᶜ, Δz)
    O = zero(τ)
    _, unit_variance, _ = interface_second_moments(distribution.second_moments, τ, Kᶜ, O, 1 / Δz, O, Δz, O, O, O)
    _, unit_variance, _ = local_scalar_second_moments(distribution.variance_stability_functions, i, j, k, grid, closure,
                                                      velocities, closure_fields, e, O, Δz, Δz, O, unit_variance, O)

    @inbounds cloud.qᵈ′²[i, j, k] = unit_variance
    return nothing
end

# The time scale, the scalar second moments, the fluxes and the unit variance of face k, from the diffusivities, mixing
# length, static stability and TKE of the closure fields, before the transport of the scalar variances
@inline function local_subgrid_moments!(moments, cloud, i, j, k, grid, distribution, closure, closure_fields, θ, qᵗ, e,
                                        velocities, subgrid_condensation)
    O = zero(grid_float_type(grid))
    kᶠ = max(k, 2) # the lowest face takes the moments of the face above
    Δz = Δzᶜᶜᶠ(i, j, kᶠ, grid)

    @inbounds begin
        Kᶜ = closure_fields.Kᶜ[i, j, kᶠ]
        ℓ = closure_fields.ℓᵐ[i, j, kᶠ]
        Δθ = θ[i, j, kᶠ] - θ[i, j, kᶠ-1]
        Δq = qᵗ[i, j, kᶠ] - qᵗ[i, j, kᶠ-1]
    end

    u = ℑzᵃᵃᶠ(i, j, kᶠ, grid, turbulent_velocityᶜᶜᶜ, closure, e)
    τ = moment_time_scaleᶜᶜᶠ(i, j, kᶠ, grid, distribution.time_scale, closure, velocities, closure_fields, e, ℓ, u)
    τ = ifelse(isfinite(τ), τ, O)

    θˡⁱ′², qᵗ′², θˡⁱ′qᵗ′, w′θˡⁱ′, w′qᵗ′, _, _, _ =
        interface_second_moments(distribution.second_moments, τ, Kᶜ, O, 1 / Δz, Δθ, Δq, O, O, O)
    θˡⁱ′², qᵗ′², θˡⁱ′qᵗ′ =
        local_scalar_second_moments(distribution.variance_stability_functions, i, j, kᶠ, grid, closure, velocities,
                                    closure_fields, e, Δθ, Δq, Δz, θˡⁱ′², qᵗ′², θˡⁱ′qᵗ′)

    @inbounds begin
        moments.τ[i, j, k] = τ
        moments.θˡⁱ′²[i, j, k] = θˡⁱ′²
        moments.qᵗ′²[i, j, k] = qᵗ′²
        moments.θˡⁱ′qᵗ′[i, j, k] = θˡⁱ′qᵗ′
        moments.w′θˡⁱ′[i, j, k] = w′θˡⁱ′
        moments.w′qᵗ′[i, j, k] = w′qᵗ′
    end

    k > 1 && store_unit_variance!(subgrid_condensation, cloud, i, j, k, grid, distribution, closure, closure_fields, e,
                                  velocities, τ, Kᶜ, Δz)
    return nothing
end

# What the assumed PDF of a cell is formed from: its variance w′² and the moments of its faces interpolated to it, with the
# limited third moment w′³ first
@inline function cell_distribution_moments(moments, i, j, k, grid, distribution, closure, e)
    zᶜ = znode(i, j, k, grid, Center(), Center(), Center())
    z⁻ = znode(i, j, k, grid, Center(), Center(), Face())
    z⁺ = znode(i, j, k+1, grid, Center(), Center(), Face())

    interface_moments(k) =
        @inbounds (moments.θˡⁱ′²[i, j, k], moments.w′θˡⁱ′[i, j, k], moments.θˡⁱ′qᵗ′[i, j, k], moments.w′qᵗ′[i, j, k],
                   moments.qᵗ′²[i, j, k])

    w′² = cell_vertical_velocity_varianceᶜᶜᶜ(i, j, k, distribution, closure, e)
    w′³ = @inbounds linearly_interpolate(z⁺, z⁻, moments.w′³[i, j, k+1], moments.w′³[i, j, k], zᶜ)
    w′³ = limit_third_moment(distribution.skewness, w′², w′³)
    cell_moments = map((m⁺, m⁻) -> linearly_interpolate(z⁺, z⁻, m⁺, m⁻, zᶜ), interface_moments(k+1), interface_moments(k))

    return w′², (w′³, cell_moments...)
end

# The assumed PDF of a cell
@inline function subgrid_distribution_pdf_cell!(moments, cloud, i, j, k, grid, distribution, closure, closure_fields, θ,
                                                qᵗ, e, p, thermodynamics, subgrid_condensation)
    w′², cell_moments = cell_distribution_moments(moments, i, j, k, grid, distribution, closure, e)
    thermodynamicsᵏ = level_thermodynamics(thermodynamics, i, j, k)
    @inbounds pᵏ, θᵏ, qᵗᵏ = p[i, j, k], θ[i, j, k], qᵗ[i, j, k]

    aᶜ, qˡ, components, potential_liquid = assumed_pdf_cloud(distribution.assumed_pdf, thermodynamicsᵏ, pᵏ, θᵏ, qᵗᵏ, w′², cell_moments)

    @inbounds begin
        cloud.aᶜ[i, j, k] = aᶜ
        cloud.qˡ[i, j, k] = qˡ
    end

    store_component_exchange_rate!(subgrid_condensation, cloud, i, j, k, grid, distribution, closure, closure_fields, e)
    store_latent_correction_statistics!(latent_stratification(closure.static_stability), cloud, i, j, k, distribution, w′²,
                                        first(cell_moments), potential_liquid, components, thermodynamicsᵏ, pᵏ)
    return nothing
end

# What the stratification of the latent correction reads of the distribution of a cell, in its `latent_correction_fields`: of
# the variance w′² and the limited third moment w′³ of the vertical velocity, and of the components and their potential liquid
@inline store_latent_correction_statistics!(::Nothing, cloud, i, j, k, distribution, w′², w′³, potential_liquid, components,
                                            thermodynamics, p) = nothing

@inline function store_latent_correction_statistics!(::MeanLiquidStratification, cloud, i, j, k, distribution, w′², w′³,
                                                     potential_liquid, components, thermodynamics, p)
    (; μ₁, μ₂, σ₁, σ₂) = component_liquid_vapor_excess(thermodynamics, p, components)
    (; qᵗ₁, qᵗ₂) = potential_liquid
    @inbounds cloud.aʷᶜ[i, j, k] = component_condensate_flux_fraction(μ₁, μ₂, σ₁, σ₂, qᵗ₁, qᵗ₂)
    return nothing
end

# The moments of the faces. The faces above the uppermost cells keep the zeros of their fields
@kernel function _compute_local_subgrid_moments!(closure_fields, grid, closure, e, velocities, state, subgrid_condensation)
    i, j, k = @index(Global, NTuple)
    closure_ij = getclosure(i, j, closure)
    fields = closure_fields.subgrid_cloud
    water = distributed_water(state, grid)

    local_subgrid_moments!(fields.moments, fields.cloud, i, j, k, grid, closure_ij.subgrid_distribution, closure_ij,
                           closure_fields, water.θ, water.qᵗ, e, velocities, subgrid_condensation)
end

# The transport of the scalar variances sweeps the column
@kernel function _transport_scalar_variances!(closure_fields, grid, closure, e, state)
    i, j = @index(Global, NTuple)
    closure_ij = getclosure(i, j, closure)
    distribution = closure_ij.subgrid_distribution
    moments, cloud = closure_fields.subgrid_cloud.moments, closure_fields.subgrid_cloud.cloud
    θ, _, thermodynamics = distributed_water(state, grid)
    g = thermodynamics.constants.gravitational_acceleration

    transport_scalar_variances!(distribution.variance_transport, moments, cloud, i, j, grid, distribution, closure_ij,
                                closure_fields, g, θ, e)

    @inbounds begin
        moments.θˡⁱ′²[i, j, 1] = moments.θˡⁱ′²[i, j, 2]
        moments.qᵗ′²[i, j, 1] = moments.qᵗ′²[i, j, 2]
        moments.θˡⁱ′qᵗ′[i, j, 1] = moments.θˡⁱ′qᵗ′[i, j, 2]
    end
end

# The third moment of a face reads the transported moments of the faces beside it
@kernel function _compute_subgrid_third_moment!(closure_fields, grid, closure, e, state)
    i, j, k = @index(Global, NTuple)
    closure_ij = getclosure(i, j, closure)
    moments, cloud = closure_fields.subgrid_cloud.moments, closure_fields.subgrid_cloud.cloud
    θ, _, thermodynamics = distributed_water(state, grid)
    g = thermodynamics.constants.gravitational_acceleration

    w′³ = face_third_moment(i, j, max(k, 2), grid, closure_ij.subgrid_distribution, closure_ij, closure_fields, moments,
                            cloud, g, θ, e)
    @inbounds moments.w′³[i, j, k] = ifelse(k > 1, w′³, zero(w′³))
end

function compute_subgrid_moments!(closure_fields, closure, model, e, state, subgrid_condensation, parameters)
    grid = model.grid
    arch = grid.architecture
    launch!(arch, grid, parameters, _compute_local_subgrid_moments!, closure_fields, grid, closure, e, model.velocities,
            state, subgrid_condensation)
    isnothing(subgrid_distribution(closure).variance_transport) ||
        launch!(arch, grid, column_kernel_parameters(parameters), _transport_scalar_variances!, closure_fields, grid,
                closure, e, state)
    return nothing
end

# The assumed PDF is local, and most of the work: a kernel over the cells spreads the levels of a column over threads
@kernel function _compute_subgrid_distribution!(closure_fields, grid, closure, e, state, subgrid_condensation)
    i, j, k = @index(Global, NTuple)
    closure_ij = getclosure(i, j, closure)
    fields = closure_fields.subgrid_cloud
    water = distributed_water(state, grid)

    subgrid_distribution_pdf_cell!(fields.moments, fields.cloud, i, j, k, grid, closure_ij.subgrid_distribution, closure_ij,
                                   closure_fields, water.θ, water.qᵗ, e, state.p, water.thermodynamics, subgrid_condensation)
end

# Evaluate the same halo columns as the diffusivities. Reuse moments only for unchanged inputs.
function compute_subgrid_distribution!(fields::SubgridCloudFields, closure_fields, closure, model;
                                       parameters, moments = true, statistics = true)
    grid = model.grid
    e = SpecificValue(model.tracers[TKE_NAME], nothing) # within `update_state!` the tracer holds its specific value
    state = evaluated_state(model, fields.cloud)
    subgrid_condensation = Val(AtmosphereModels.has_subgrid_condensation(model.microphysics))

    if size(grid, 3) > 1 # a single level has no interior face: its moments stay zero
        moments && compute_subgrid_moments!(closure_fields, closure, model, e, state, subgrid_condensation, parameters)
        launch!(grid.architecture, grid, parameters, _compute_subgrid_third_moment!, closure_fields, grid, closure, e, state)
    end

    launch!(grid.architecture, grid, parameters, _compute_subgrid_distribution!, closure_fields, grid, closure, e, state,
            subgrid_condensation)

    statistics && compute_outside_condensate_moments!(fields, closure_fields, model, parameters)
    return nothing
end

# If true, the evaluation that formed the moments must have `statistics = false`: these replace the unit variance in `qᵈ′²`.
distribution_moments_current(distribution) = false

# Skip storing statistics when a later evaluation replaces them before use.
distribution_evaluated_again(stratification, energetics) = false

compute_outside_condensate_moments!(fields, closure_fields, model, parameters) = nothing

# The moments of the condensate outside the distributed water enter only the statistics of the vapor excess
function compute_outside_condensate_moments!(fields::AppliedFluxCloudFields, closure_fields, model, parameters)
    AtmosphereModels.has_subgrid_condensation(model.microphysics) || return nothing
    grid = model.grid
    launch!(grid.architecture, grid, column_kernel_parameters(parameters), _compute_outside_condensate_moments!, fields.cloud,
            fields.moments, grid, closure_fields.Kᶜ, evaluated_state(model, fields.cloud))
    return nothing
end

@inline outside_ice(::Nothing, i, j, k) = 0
@inline outside_ice(held, i, j, k) = held[i, j, k].ice

@kernel function _compute_outside_condensate_moments!(cloud, moments, grid, Kᶜ, state)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)
    FT = grid_float_type(grid)
    θ, qʷ, thermodynamics = distributed_water(state, grid)
    held = thermodynamics.held_condensate
    qⁱ′sⁱ′⁻ = qᵈ′²⁻ = zero(FT) # of the face below

    @inbounds begin
        for k in 2:Nz
            Δz = Δzᶜᶜᶠ(i, j, k, grid)
            K = Kᶜ[i, j, k]
            mixing = K > 0
            τᵠ = ifelse(mixing, cloud.qᵈ′²[i, j, k] / (2 * ifelse(mixing, K, one(FT))), zero(FT))

            # The excess over ice sⁱ = vⁱ_q qʷ - vⁱ_θ θʷ: its variance and its gradient
            vⁱ_q⁺, vⁱ_θ⁺ = stored_ice_vapor_excess_coefficients(cloud, i, j, k)
            vⁱ_q⁻, vⁱ_θ⁻ = stored_ice_vapor_excess_coefficients(cloud, i, j, k-1)
            vⁱ_q = (vⁱ_q⁺ + vⁱ_q⁻) / 2
            vⁱ_θ = (vⁱ_θ⁺ + vⁱ_θ⁻) / 2
            θʷ′², qʷ′², θʷ′qʷ′ = moments.θˡⁱ′²[i, j, k], moments.qᵗ′²[i, j, k], moments.θˡⁱ′qᵗ′[i, j, k]
            sⁱ′² = max(0, vⁱ_q * vⁱ_q * qʷ′² - 2 * vⁱ_q * vⁱ_θ * θʷ′qʷ′ + vⁱ_θ * vⁱ_θ * θʷ′²)
            ∂z_sⁱ = (vⁱ_q * (qʷ[i, j, k] - qʷ[i, j, k-1]) - vⁱ_θ * (θ[i, j, k] - θ[i, j, k-1])) / Δz

            ω⁺ = stored_phase_relaxation_rates(cloud, i, j, k, grid, state)
            ω⁻ = stored_phase_relaxation_rates(cloud, i, j, k-1, grid, state)
            ωᵈⁱ = (ω⁺.ωᵈⁱ + ω⁻.ωᵈⁱ) / 2
            ωˡ = (ω⁺.ωˡ + ω⁻.ωˡ) / 2

            # The covariance of the ice outside the distribution with the excess, bounded by the variances of both
            ∂z_qⁱ = (convert(FT, outside_ice(held, i, j, k)) - convert(FT, outside_ice(held, i, j, k-1))) / Δz
            qⁱ′sⁱ′★ = τᵠ * (2 * K * ∂z_qⁱ * ∂z_sⁱ + ωᵈⁱ * sⁱ′²) / (1 + τᵠ * ωᵈⁱ)
            qⁱ′² = τᵠ * (2 * K * ∂z_qⁱ * ∂z_qⁱ + 2 * ωᵈⁱ * qⁱ′sⁱ′★)
            bound = sqrt(max(0, qⁱ′²) * sⁱ′²)
            scale = max(bound, abs(qⁱ′sⁱ′★))
            correlated = scale > 0
            scale = ifelse(correlated, scale, one(FT))
            norm⁴ = (bound / scale)^4 + (qⁱ′sⁱ′★ / scale)^4
            qⁱ′sⁱ′ = ifelse(correlated, qⁱ′sⁱ′★ * bound / (scale * sqrt(sqrt(norm⁴))), zero(FT))

            # The variance of the departure of the condensate from that of the distribution
            qᵈ⁺ = distributed_condensateᶜᶜᶜ(i, j, k, grid, state) - cloud.qˡ[i, j, k]
            qᵈ⁻ = distributed_condensateᶜᶜᶜ(i, j, k-1, grid, state) - cloud.qˡ[i, j, k-1]
            ∂z_qᵈ = (qᵈ⁺ - qᵈ⁻) / Δz
            qᵈ′² = 2 * K * τᵠ * ∂z_qᵈ * ∂z_qᵈ / (1 + 2 * τᵠ * ωˡ)

            # The lowest face takes the moments of the face above, and those of the highest vanish
            cloud.qⁱ′sⁱ′[i, j, k-1] = (ifelse(k == 2, qⁱ′sⁱ′, qⁱ′sⁱ′⁻) + qⁱ′sⁱ′) / 2
            cloud.qᵈ′²[i, j, k-1] = (ifelse(k == 2, qᵈ′², qᵈ′²⁻) + qᵈ′²) / 2
            qⁱ′sⁱ′⁻ = qⁱ′sⁱ′
            qᵈ′²⁻ = qᵈ′²
        end

        cloud.qⁱ′sⁱ′[i, j, Nz] = qⁱ′sⁱ′⁻ / 2
        cloud.qᵈ′²[i, j, Nz] = qᵈ′²⁻ / 2
    end
end

#####
##### Coupling to the closure
#####

compute_subgrid_cloud_buoyancy_derivatives!(fields, distribution, model, parameters) =
    compute_buoyancy_derivatives!(fields, model, parameters)

compute_subgrid_cloud_budget_fluxes!(fields, distribution, closure_fields, closure, model, tracers) = nothing

function compute_subgrid_cloud!(fields::SubgridCloudFields, closure_fields, closure, model, tracers, parameters)
    distribution = subgrid_distribution(closure)
    stratification = latent_stratification(closure_static_stability(closure))
    energetics = fields.energetics

    compute_subgrid_cloud_buoyancy_derivatives!(fields, distribution, model, parameters)
    compute_subgrid_cloud_budget_fluxes!(fields, distribution, closure_fields, closure, model, tracers)
    compute_subgrid_distribution!(fields, closure_fields, closure, model; parameters,
                                  moments = !distribution_moments_current(distribution),
                                  statistics = !distribution_evaluated_again(stratification, energetics))

    solve_static_stability!(closure.static_stability, energetics, fields, closure_fields, closure, model, tracers, parameters)
    distribute_applied_fluxes!(stratification, energetics, fields, closure_fields, closure, model, tracers, parameters)
    return nothing
end

# A further evaluation of the distribution on the diffusivities of the applied fluxes, for a stratification that has one
distribute_applied_fluxes!(stratification, energetics, fields, closure_fields, closure, model, tracers, parameters) = nothing

solve_static_stability!(static_stability, energetics, args...) = nothing
solve_static_stability!(::CondensateFluxFractionStability, energetics, args...) =
    applied_flux_stability!(energetics, args...)

applied_flux_stability!(::AppliedFluxEnergetics, fields, closure_fields, closure, model, tracers, parameters) =
    applied_flux_stability_pass!(fields, closure_fields, closure, model, tracers, parameters)

@inline tke_buoyancy_productionᶜᶜᶜ(i, j, k, grid, fields::AppliedFluxCloudFields, closure_fields) =
    @inbounds fields.cloud.B[i, j, k]

closure_components(closure::TKEBasedTurbulenceClosure) =
    (closure.mixing_length, closure.stability_functions, closure.static_stability, closure.shear,
     closure.subgrid_distribution)

rebuild_component(::Nothing, scalars, n) = nothing, n

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return a copy of the [`TKEBasedTurbulenceClosure`](@ref) `closure` in which the scalars named by the
keyword arguments are replaced, whichever component (mixing length, stability functions, static
stability, shear, subgrid distribution) holds them. [`closure_parameters`](@ref) lists the
coefficients. The non-integer scalars are promoted with the replacements, so that traced scalars
give a closure whose components all have the promoted scalar type.
"""
function with_parameters(closure::TKEBasedTurbulenceClosure{TD}; kw...) where TD
    scalars = closure_scalars(closure)
    names = keys(scalars)
    all(name -> name ∈ names, keys(kw)) ||
        throw(ArgumentError("with_parameters: $(setdiff(keys(kw), names)) are not scalars of the components of " *
                            "$(summary(closure)); they are $(names)."))
    replaced = map(name -> haskey(kw, name) ? kw[name] : scalars[name], names)
    is_count(x) = x isa Integer
    T = promote_type(map(typeof, filter(!is_count, replaced))...)
    promoted = map(x -> is_count(x) ? x : convert(T, x), replaced)

    n = 1
    components = ()
    for component in closure_components(closure)
        component, n = rebuild_component(component, promoted, n)
        components = (components..., component)
    end
    mixing_length, stability_functions, static_stability, shear, subgrid_distribution = components

    return TKEBasedTurbulenceClosure{TD}(mixing_length, stability_functions, static_stability,
                                         closure.minimum_tke, shear,
                                         closure.negative_tke_damping_time_scale, subgrid_distribution,
                                         closure.skip_interior_divergence)
end

# The exchange rate ωᵐ of the components is stored: the mixing length changes after the distribution that it belongs to
@inline store_component_exchange_rate!(::Val{false}, args...) = nothing

@inline function store_component_exchange_rate!(::Val{true}, cloud, i, j, k, grid, distribution, closure, closure_fields, e)
    FT = grid_float_type(grid)
    @inbounds begin
        ℓᶜ = (closure_fields.ℓᵐ[i, j, k] + closure_fields.ℓᵐ[i, j, k+1]) / 2
        uᶜ = turbulent_velocityᶜᶜᶜ(i, j, k, grid, closure, e)
        cloud.ωᵐ[i, j, k] = ifelse(ℓᶜ > 0, uᶜ / (distribution.ℂᵐ * ifelse(ℓᶜ > 0, ℓᶜ, one(FT))), zero(FT))
    end
    return nothing
end

# The state that the closure fields were evaluated on, which the statistics of a distribution are formed from again
function AtmosphereModels.supersaturation_statistics_model_fields(::TurbulenceClosureStatistics, model, specific_tracers)
    fields = AtmosphereModels.supersaturation_statistics_model_fields(model)
    has_distribution(model.closure_fields) || return fields
    e = SpecificValue(model.tracers[TKE_NAME], specific_tracers ? nothing : total_density(model.dynamics))
    return merge(fields, (; distribution_state = applied_flux_state(model), specific_tke = e))
end

# The components of the distribution in cell (i, j, k), of the moments that the closure fields hold: those of its last
# evaluation, whose vapor excess is evaluated here, for the one reader, rather than stored
@inline function closure_vapor_excess_statistics(i, j, k, grid, closure, fields::SubgridCloudFields, model_fields)
    state = model_fields.distribution_state
    closure_ij = getclosure(i, j, closure)
    distribution = closure_ij.subgrid_distribution
    cloud = fields.cloud
    θ, qᵗ, thermodynamics = distributed_water(state, grid)
    thermodynamicsᵏ = level_thermodynamics(thermodynamics, i, j, k)
    w′², moments = cell_distribution_moments(fields.moments, i, j, k, grid, distribution, closure_ij,
                                             model_fields.specific_tke)
    @inbounds begin
        p = state.p[i, j, k]
        components = double_gaussian_components(distribution.assumed_pdf, θ[i, j, k], qᵗ[i, j, k], w′², moments)
        (; a₁, μ₁, μ₂, σ₁, σ₂, μⁱ₁, μⁱ₂, σⁱ₁, σⁱ₂, 𝕏ⁱ₁, 𝕏ⁱ₂) = component_vapor_excess(thermodynamicsᵏ, p, components)

        return (; a = (a₁, 1 - a₁), μ = (μ₁, μ₂), σ = (σ₁, σ₂), f⁺ = cloud.aᶜ[i, j, k], ωᵐ = cloud.ωᵐ[i, j, k],
                  μⁱ = (μⁱ₁, μⁱ₂), σⁱ = (σⁱ₁, σⁱ₂), 𝕏ⁱ = (𝕏ⁱ₁, 𝕏ⁱ₂),
                  ice_covariance = cloud.qⁱ′sⁱ′[i, j, k], departure_variance = cloud.qᵈ′²[i, j, k])
    end
end

@inline AtmosphereModels.supersaturation_statistics(::TurbulenceClosureStatistics, i, j, k, grid, closure::FlavorOfTKEClosure,
                                                    closure_fields::TKEClosureFields, model_fields) =
    closure_vapor_excess_statistics(i, j, k, grid, closure, closure_fields.subgrid_cloud, model_fields)

# A tuple of closures supplies the statistics of its first member with a subgrid distribution (or of its last member)
const DistributionClosureFields = TKEClosureFields{<:Any, <:Any, <:Any, <:Any, <:Any, <:SubgridCloudFields}

@inline AtmosphereModels.supersaturation_statistics(statistics::TurbulenceClosureStatistics, i, j, k, grid, closures::Tuple,
                                                    closure_fields::Tuple, model_fields) =
    member_supersaturation_statistics(statistics, i, j, k, grid, first(closures), first(closure_fields),
                                      Base.tail(closures), Base.tail(closure_fields), model_fields)

@inline member_supersaturation_statistics(statistics, i, j, k, grid, closure, fields, closures, closure_fields,
                                          model_fields) =
    AtmosphereModels.supersaturation_statistics(statistics, i, j, k, grid, closures, closure_fields, model_fields)

@inline member_supersaturation_statistics(statistics, i, j, k, grid, closure, fields::DistributionClosureFields,
                                          closures, closure_fields, model_fields) =
    AtmosphereModels.supersaturation_statistics(statistics, i, j, k, grid, closure, fields, model_fields)

@inline member_supersaturation_statistics(statistics, i, j, k, grid, closure, fields, ::Tuple{}, ::Tuple{}, model_fields) =
    AtmosphereModels.supersaturation_statistics(statistics, i, j, k, grid, closure, fields, model_fields)

@inline member_supersaturation_statistics(statistics, i, j, k, grid, closure, fields::DistributionClosureFields, ::Tuple{},
                                          ::Tuple{}, model_fields) =
    AtmosphereModels.supersaturation_statistics(statistics, i, j, k, grid, closure, fields, model_fields)

has_distribution(closure_fields) = false
has_distribution(::DistributionClosureFields) = true
has_distribution(closure_fields::Tuple) = any(has_distribution, closure_fields)

@inline function closure_vapor_excess_statistics(i, j, k, grid, closure, ::Nothing, model_fields)
    FT = grid_float_type(grid)
    return (; μ = zero(FT), σ = zero(FT), skewness = zero(FT), f⁺ = zero(FT))
end
