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
    return DoubleGaussian(time_scale, second_moments, third_moment, stratification_number_bound,
                               skewness, assumed_pdf, variance_transport,
                               variance_stability_functions, tke_transport, convert(FT, ℂᵐ))
end

convert_eltype(::Type{FT}, d::DoubleGaussian) where FT =
    DoubleGaussian(convert_eltype(FT, d.time_scale), map(c -> convert_component(FT, c),
                        (d.second_moments, d.third_moment, d.stratification_number_bound, d.skewness,
                         d.assumed_pdf, d.variance_transport,
                         d.variance_stability_functions, d.tke_transport, d.ℂᵐ))...)

convert_component(FT, ::Nothing) = nothing
convert_component(FT, c) = convert_eltype(FT, c)
convert_component(FT, c::Number) = convert(FT, c)

Base.summary(d::DoubleGaussian) = string("DoubleGaussian(", nameof(typeof(d.assumed_pdf)), ", third moment: ",
                                              d.third_moment === nothing ? "none" : nameof(typeof(d.third_moment)), ")")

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

@inline condensate_flux_stratification(::MeanLiquidStratification, N²ᵉ, N²ᵇ, bˡᵛ, Δqˡ, Δqᶜ, Δz, N²⁰) = N²ᵇ + bˡᵛ * (Δqˡ - Δqᶜ) / Δz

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
@inline transport_scalar_variances!(::Nothing, m, cl, i, j, grid, d, closure, closure_fields, g, θ, e) = nothing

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
    presolve :: P # every closure scalar and the momentum just before their implicit solves, with the stage energy budget; else empty
    budget :: B   # the terms of the stage energy budget (`stage_energy_budget`), or `nothing`
    stages :: S   # what the energy budget keeps from stage to stage of a time step (`stored_stage_fields`), or `nothing`
end

@regional SubgridCloudFields

Adapt.adapt_structure(to, f::SubgridCloudFields) =
    SubgridCloudFields(f.energetics, adapt_each(to, f.moments), adapt_each(to, f.cloud),
                       adapt(to, f.presolve), adapt(to, f.budget), nothing) # kernels take what they read of `stages` as arguments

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
    moments = (τ = ZFaceField(grid), w′³ = ZFaceField(grid),
               θˡⁱ′² = ZFaceField(grid), qᵗ′² = ZFaceField(grid), θˡⁱ′qᵗ′ = ZFaceField(grid),
               w′θˡⁱ′ = ZFaceField(grid), w′qᵗ′ = ZFaceField(grid),
               scalar_variance_transport_fields(grid, distribution.variance_transport)...)
    # Only an evaluation of the closure fields reads its time scale τ, and a stage forms and uses up `stage_combination`
    # between two evaluations: one field holds both, unless a budget reads the combination after the next evaluation
    cloud = (aᶜ = CenterField(grid), qˡ = CenterField(grid),
             vapor_excess_statistics_fields(grid, Val(subgrid_condensation))...,
             applied_flux_conversion_fields(grid, energetics, microphysics)...,
             stage_combination = stage_energy_budget[] ? CenterField(grid) : moments.τ,
             stored_water = stored_water_fields(grid, distribution),
             phase_relaxation_fields(grid, microphysics)...,
             latent_correction_fields(grid, stratification, microphysics)...,
             third_moment_fields(grid, distribution.third_moment)...,
             tke_transport_fields(grid, distribution.tke_transport)...)
    budgeted = stage_energy_budget[]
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
    centers = NamedTuple(name => CenterField(grid) for name in (:B, :Bᴸ, :P, :ωᴮ, :b_θ, :b_qᵛ, :b_qˡ, :ĉᵖΠ,
                                                     cell_saturation_field_names...))
    surface = NamedTuple(name => Oceananigans.Fields.Field{Center, Center, Nothing}(grid) for name in (:Bˢ, :Pˢ))
    return merge(centers, surface, (b_qⁱ = ice_center_field(grid, microphysics, ZeroField), ΔN²ᴸ = ZFaceField(grid), N²ᵇ = ZFaceField(grid),
                           stage_time_step = Oceananigans.Fields.Field{Nothing, Nothing, Nothing}(grid)))
end

# The fields of the latent correction particular to its stratification and the microphysics. `MeanLiquidStratification` reads
# the condensate flux fraction aʷᶜ of the cells
latent_correction_fields(grid, ::Nothing, microphysics) = NamedTuple()
latent_correction_fields(grid, ::MeanLiquidStratification, microphysics) = (; aʷᶜ = CenterField(grid))
latent_correction_fields(grid, stratification, microphysics) =
    throw(ArgumentError("$(nameof(typeof(stratification))) has no method latent_correction_fields(grid, stratification, microphysics). " *
                        "It was written for an earlier interface: a stratification has to evaluate its inputs over the kernel " *
                        "parameters of the closure fields, which include horizontal halos."))

# The cell thermodynamics that depend on the state alone, stored once per evaluation of the closure fields
# (`store_cell_saturation_thermodynamics!`): the saturated condensate coefficients of the distributed water
const cell_saturation_field_names = (:cell_c_q, :cell_c_θ)

# A field that is read only times an amount or a rate of ice. A microphysics without ice stores none: the constant
# field `C` stands for it
ice_center_field(grid, microphysics, C) = AtmosphereModels.has_ice_phase(microphysics) ? CenterField(grid) : C(eltype(grid))

@inline store_cell_value!(field, i, j, k, value) = @inbounds field[i, j, k] = value
@inline store_cell_value!(::Union{OneField, ZeroField}, i, j, k, value) = nothing

# The saturation linearisation over ice and the phase relaxation rates, which the moments of the outside condensate
# read, and the latent correction unless the phase relaxation is instantaneous
@inline reads_phase_relaxation_rates(microphysics) =
    AtmosphereModels.has_subgrid_condensation(microphysics) || !AtmosphereModels.instantaneous_phase_relaxation(microphysics)

function phase_relaxation_fields(grid, microphysics)
    reads_phase_relaxation_rates(microphysics) || return NamedTuple()
    linearization = (cell_vⁱ_q = ice_center_field(grid, microphysics, ZeroField),
                     cell_vⁱ_θ = ice_center_field(grid, microphysics, ZeroField),
                     cell_Dⁱ = ice_center_field(grid, microphysics, OneField)) # a divisor
    return merge(linearization, phase_relaxation_rate_fields(grid, AtmosphereModels.uniform_phase_relaxation_rates(grid, microphysics)))
end

# Rates that are the same in every cell are read from the microphysics (`stored_phase_relaxation_rates`)
phase_relaxation_rate_fields(grid, uniform_rates) = NamedTuple()
phase_relaxation_rate_fields(grid, ::Nothing) = NamedTuple(name => CenterField(grid) for name in (:cell_ωˡ, :cell_ωᵈⁱ, :cell_ωʷⁱ))

build_presolve_fields(grid, ::AppliedFluxEnergetics, tracer_names) =
    merge(NamedTuple(name => CenterField(grid) for name in tracer_names), (ρu = XFaceField(grid), ρv = YFaceField(grid)))

stage_energy_budget_fields(grid, ::AppliedFluxEnergetics) =
    NamedTuple(name => CenterField(grid) for name in (:Bᵖ, :Pᵖ, :given, :stage_b_θ, :stage_b_qᵛ, :stage_b_qˡ, :stage_b_qⁱ,
                                                      :stage_surface, :shortfall, :combination, :ε))
#####
##### Specific values from densities, for the kernels
#####

struct SpecificValue{F, R}
    field :: F
    density :: R
end

Adapt.adapt_structure(to, s::SpecificValue) = SpecificValue(adapt(to, s.field), adapt(to, s.density))
@inline Base.getindex(s::SpecificValue, i, j, k) = @inbounds s.field[i, j, k] / s.density[i, j, k]
@inline Base.getindex(s::SpecificValue{<:Any, Nothing}, i, j, k) = @inbounds s.field[i, j, k]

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
                                         adapt(to, θ.moisture_density),
                                         adapt(to, θ.condensate), adapt(to, θ.pressure), adapt(to, θ.grid),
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
    ĉᵖ = vapor_equivalent_heat_capacity(q, constants)
    Π = (p / θ.standard_pressure)^exner_exponent(θ.exner_exponent, q, constants)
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

@inline held_condensate_field(s, grid, ::AllCondensate) = nothing
@inline held_condensate_field(s, grid, condensate) = HeldCondensate(s.ρ, s.ρqᵛᵉ, condensate, grid, s.microphysics, s.microphysical_fields)

@inline level_thermodynamics(thermodynamics::NamedTuple{names}, i, j, k) where names =
    level_thermodynamics(Val(:held_condensate ∈ names), thermodynamics, i, j, k)
@inline level_thermodynamics(::Val{false}, thermodynamics, i, j, k) = thermodynamics
@inline level_thermodynamics(::Val{true}, thermodynamics, i, j, k) =
    level_thermodynamics(thermodynamics.held_condensate, thermodynamics, i, j, k)
@inline level_thermodynamics(::Nothing, thermodynamics, i, j, k) = thermodynamics
@inline level_thermodynamics(held, thermodynamics, i, j, k) = merge(thermodynamics, (; held = held[i, j, k]))

# The potential temperature density is per continuity density (the dry density on `CompressibleDynamics`), the water
# densities per total density
@inline distributed_water_potential_temperature(s, grid, ::AllCondensate) = SpecificValue(s.ρθ, s.ρᵈ)
@inline distributed_water_potential_temperature(s, grid, condensate) =
    DistributedWaterPotentialTemperature(s.ρθ, s.ρᵈ, s.ρ, s.ρqᵛᵉ, condensate, s.p, grid, s.microphysics, s.microphysical_fields, s.constants,
                                         s.exner_exponent, s.standard_pressure)

# θʷ and qʷ of the state `s`: those stored for an evaluation of the closure fields (`evaluated_state`), or else formed where they are read
@inline distributed_water_values(stored, s, grid, condensate) = stored
@inline distributed_water_values(::Nothing, s, grid, condensate) =
    (distributed_water_potential_temperature(s, grid, condensate), SpecificTotalWater(s.ρqᵛᵉ, condensate, s.ρ))

@inline function distributed_water(s, grid)
    condensate = distributed_condensate(s.microphysics, s.microphysical_fields)
    θ, qᵗ = distributed_water_values(s.stored_water, s, grid, condensate)
    thermodynamics = (constants = s.constants, standard_pressure = s.standard_pressure, exner_exponent = s.exner_exponent,
                      phase_equilibrium = s.phase_equilibrium, held_condensate = held_condensate_field(s, grid, condensate))
    return (; θ, qᵗ, thermodynamics)
end

#####
##### The column computation of the distribution
#####

@inline subgrid_third_moment(tm, d, g, args...) = third_moment(tm, d.stratification_number_bound, g, args...)

@inline third_moment_diagnosis(tm, i, j, k, d, cl, g, algebraic_arguments) =
    subgrid_third_moment(tm, d, g, algebraic_arguments...)

# The variance of the vertical velocity of a cell depends on its TKE alone
@inline cell_vertical_velocity_varianceᶜᶜᶜ(i, j, k, d, closure, e) =
    vertical_velocity_variance(d.second_moments, max(@inbounds(e[i, j, k]), closure.minimum_tke))

@inline function face_third_moment(i, j, k, grid, d, closure, closure_fields, m, cl, g, θ, e)
    FT = grid_float_type(grid)
    eᵐⁱⁿ = closure.minimum_tke
    ccc = (Center(), Center(), Center())
    @inbounds begin
        zᵘ = znode(i, j, k, grid, ccc...)
        zˡ = znode(i, j, k - 1, grid, ccc...)
        zᶠ = znode(i, j, k, grid, Center(), Center(), Face())
        ℓ = closure_fields.ℓᵐ[i, j, k]
        N² = closure_fields.N²[i, j, k]
        u = ℑzᵃᵃᶠ(i, j, k, grid, turbulent_velocityᶜᶜᶜ, closure, e)
        τ³ = third_moment_time_scale(d.time_scale, m.τ[i, j, k], ℓ, u, N²)
        τ³ = ifelse(isfinite(τ³), τ³, zero(FT))
        w′²⁺ = cell_vertical_velocity_varianceᶜᶜᶜ(i, j, k, d, closure, e)
        w′²⁻ = cell_vertical_velocity_varianceᶜᶜᶜ(i, j, k-1, d, closure, e)
        w′² = linearly_interpolate(zᵘ, zˡ, w′²⁺, w′²⁻, zᶠ)
        θᶠ = linearly_interpolate(zᵘ, zˡ, θ[i, j, k], θ[i, j, k-1], zᶠ)
        algebraic_arguments = (τ³, N², w′², θᶠ,
                               1 / (zᵘ - zˡ), 1 / (Δzᶜᶜᶜ(i, j, k, grid) + Δzᶜᶜᶜ(i, j, k-1, grid)),
                               m.θˡⁱ′²[i, j, k+1] - m.θˡⁱ′²[i, j, k-1],
                               m.w′θˡⁱ′[i, j, k+1] - m.w′θˡⁱ′[i, j, k-1],
                               w′²⁺ - w′²⁻,
                               max(e[i, j, k], eᵐⁱⁿ) - max(e[i, j, k-1], eᵐⁱⁿ),
                               m.w′θˡⁱ′[i, j, k])
        w′³ = third_moment_diagnosis(d.third_moment, i, j, k, d, cl, g, algebraic_arguments)
    end
    return w′³
end

# The variance of a scalar of unit gradient at face k > 1, which only the moments of the condensate outside the distribution
# read. It waits for them in `qᵈ′²`, which they replace from the bottom up, each cell after the face at its top is read
@inline store_unit_variance!(::Val{false}, args...) = nothing

@inline function store_unit_variance!(::Val{true}, cl, i, j, k, grid, d, closure, closure_fields, e, velocities, τ, Kᶜ, Δz)
    O = zero(τ)
    _, unit_variance, _ = interface_second_moments(d.second_moments, τ, Kᶜ, O, 1 / Δz, O, Δz, O, O, O)
    _, unit_variance, _ = local_scalar_second_moments(d.variance_stability_functions, i, j, k, grid, closure, velocities,
                                                      closure_fields, e, O, Δz, Δz, O, unit_variance, O)
    @inbounds cl.qᵈ′²[i, j, k] = unit_variance
    return nothing
end

# The time scale, the scalar second moments, the fluxes and the unit variance of face k, from the diffusivities, mixing
# length, static stability and TKE of the closure fields, before the transport of the scalar variances
@inline function local_subgrid_moments!(m, cl, i, j, k, grid, d, closure, closure_fields, θ, qᵗ, e, velocities, subgrid_condensation)
    O = zero(grid_float_type(grid))
    kᶠ = max(k, 2) # the lowest face takes the moments of the face above
    @inbounds begin
        Δz = Δzᶜᶜᶠ(i, j, kᶠ, grid)
        Kᶜ = closure_fields.Kᶜ[i, j, kᶠ]
        ℓ = closure_fields.ℓᵐ[i, j, kᶠ]
        u = ℑzᵃᵃᶠ(i, j, kᶠ, grid, turbulent_velocityᶜᶜᶜ, closure, e)
        τ = moment_time_scaleᶜᶜᶠ(i, j, kᶠ, grid, d.time_scale, closure, velocities, closure_fields, e, ℓ, u)
        τ = ifelse(isfinite(τ), τ, O)

        Δθ = θ[i, j, kᶠ] - θ[i, j, kᶠ-1]
        Δq = qᵗ[i, j, kᶠ] - qᵗ[i, j, kᶠ-1]
        θˡⁱ′², qᵗ′², θˡⁱ′qᵗ′, w′θˡⁱ′, w′qᵗ′, _, _, _ = interface_second_moments(d.second_moments, τ, Kᶜ, O, 1 / Δz, Δθ, Δq, O, O, O)
        θˡⁱ′², qᵗ′², θˡⁱ′qᵗ′ = local_scalar_second_moments(d.variance_stability_functions, i, j, kᶠ, grid, closure, velocities,
                                                         closure_fields, e, Δθ, Δq, Δz, θˡⁱ′², qᵗ′², θˡⁱ′qᵗ′)
        m.τ[i, j, k] = τ
        m.θˡⁱ′²[i, j, k] = θˡⁱ′²
        m.qᵗ′²[i, j, k] = qᵗ′²
        m.θˡⁱ′qᵗ′[i, j, k] = θˡⁱ′qᵗ′
        m.w′θˡⁱ′[i, j, k] = w′θˡⁱ′
        m.w′qᵗ′[i, j, k] = w′qᵗ′
    end
    k > 1 && store_unit_variance!(subgrid_condensation, cl, i, j, k, grid, d, closure, closure_fields, e, velocities, τ, Kᶜ, Δz)
    return nothing
end

# What the assumed PDF of a cell is formed from: its variance w′² and the moments of its faces interpolated to it, with the
# limited third moment w′³ first
@inline function cell_distribution_moments(m, i, j, k, grid, d, closure, e)
    ccc = (Center(), Center(), Center())
    ccf = (Center(), Center(), Face())

    @inbounds begin
        interface_moments(k) = @inbounds (m.θˡⁱ′²[i, j, k], m.w′θˡⁱ′[i, j, k], m.θˡⁱ′qᵗ′[i, j, k], m.w′qᵗ′[i, j, k], m.qᵗ′²[i, j, k])
        zᶜ = znode(i, j, k, grid, ccc...)
        zˡ = znode(i, j, k, grid, ccf...)
        zᵘ = znode(i, j, k+1, grid, ccf...)
        w′²ᶜ = cell_vertical_velocity_varianceᶜᶜᶜ(i, j, k, d, closure, e)
        w′³ᶜ = limit_third_moment(d.skewness, w′²ᶜ, linearly_interpolate(zᵘ, zˡ, m.w′³[i, j, k+1], m.w′³[i, j, k], zᶜ))
        mˡ = interface_moments(k)
        mᵘ = interface_moments(k+1)
        mᶜ = map((yᵘ, yˡ) -> linearly_interpolate(zᵘ, zˡ, yᵘ, yˡ, zᶜ), mᵘ, mˡ)
    end
    return w′²ᶜ, (w′³ᶜ, mᶜ...)
end

# The assumed PDF of a cell
@inline function subgrid_distribution_pdf_cell!(m, cl, i, j, k, grid, d, closure, closure_fields, θ, qᵗ, e, p,
                                                thermodynamics, subgrid_condensation)
    w′², moments = cell_distribution_moments(m, i, j, k, grid, d, closure, e)
    thermodynamicsᵏ = level_thermodynamics(thermodynamics, i, j, k)
    @inbounds begin
        aᶜ, qˡ, components, potential_liquid = assumed_pdf_cloud(d.assumed_pdf, thermodynamicsᵏ, p[i, j, k], θ[i, j, k], qᵗ[i, j, k],
                                                                 w′², moments)
        cl.aᶜ[i, j, k] = aᶜ
        cl.qˡ[i, j, k] = qˡ
        store_component_exchange_rate!(subgrid_condensation, cl, i, j, k, grid, d, closure, closure_fields, e)
        store_latent_correction_statistics!(latent_stratification(closure.static_stability), cl, i, j, k, d, w′², first(moments),
                                            potential_liquid, components, thermodynamicsᵏ, p[i, j, k])
    end
    return nothing
end

# What the stratification of the latent correction reads of the distribution of a cell, in its `latent_correction_fields`: of
# the variance w′² and the limited third moment w′³ of the vertical velocity, and of the components and their potential liquid
@inline store_latent_correction_statistics!(::Nothing, cl, i, j, k, d, w′², w′³, potential_liquid, components, thermodynamics, p) = nothing

@inline function store_latent_correction_statistics!(::MeanLiquidStratification, cl, i, j, k, d, w′², w′³, potential_liquid, components,
                                                     thermodynamics, p)
    (; μ₁, μ₂, σ₁, σ₂) = component_liquid_vapor_excess(thermodynamics, p, components)
    @inbounds cl.aʷᶜ[i, j, k] = component_condensate_flux_fraction(μ₁, μ₂, σ₁, σ₂, potential_liquid.qᵗ₁, potential_liquid.qᵗ₂)
    return nothing
end

# The moments of the faces. The faces above the uppermost cells keep the zeros of their fields
@kernel function _compute_local_subgrid_moments!(closure_fields, grid, closure, e, velocities, s, subgrid_condensation)
    i, j, k = @index(Global, NTuple)
    closure_ij = getclosure(i, j, closure)
    water = distributed_water(s, grid)
    fields = closure_fields.subgrid_cloud
    local_subgrid_moments!(fields.moments, fields.cloud, i, j, k, grid, closure_ij.subgrid_distribution, closure_ij,
                           closure_fields, water.θ, water.qᵗ, e, velocities, subgrid_condensation)
end

# The transport of the scalar variances sweeps the column
@kernel function _transport_scalar_variances!(closure_fields, grid, closure, e, s)
    i, j = @index(Global, NTuple)
    closure_ij = getclosure(i, j, closure)
    d = closure_ij.subgrid_distribution
    m, cl = closure_fields.subgrid_cloud.moments, closure_fields.subgrid_cloud.cloud
    water = distributed_water(s, grid)
    transport_scalar_variances!(d.variance_transport, m, cl, i, j, grid, d, closure_ij, closure_fields,
                                water.thermodynamics.constants.gravitational_acceleration, water.θ, e)
    @inbounds begin
        m.θˡⁱ′²[i, j, 1] = m.θˡⁱ′²[i, j, 2]
        m.qᵗ′²[i, j, 1] = m.qᵗ′²[i, j, 2]
        m.θˡⁱ′qᵗ′[i, j, 1] = m.θˡⁱ′qᵗ′[i, j, 2]
    end
end

# The third moment of a face reads the transported moments of the faces beside it
@kernel function _compute_subgrid_third_moment!(closure_fields, grid, closure, e, s)
    i, j, k = @index(Global, NTuple)
    closure_ij = getclosure(i, j, closure)
    m, cl = closure_fields.subgrid_cloud.moments, closure_fields.subgrid_cloud.cloud
    water = distributed_water(s, grid)
    w′³ = face_third_moment(i, j, max(k, 2), grid, closure_ij.subgrid_distribution, closure_ij, closure_fields, m, cl,
                            water.thermodynamics.constants.gravitational_acceleration, water.θ, e)
    @inbounds m.w′³[i, j, k] = ifelse(k > 1, w′³, zero(w′³))
end

function compute_subgrid_moments!(closure_fields, closure, model, e, s, subgrid_condensation, parameters)
    grid = model.grid
    arch = grid.architecture
    launch!(arch, grid, parameters, _compute_local_subgrid_moments!, closure_fields, grid, closure, e, model.velocities, s, subgrid_condensation)
    isnothing(subgrid_distribution(closure).variance_transport) ||
        launch!(arch, grid, column_kernel_parameters(parameters), _transport_scalar_variances!, closure_fields, grid, closure, e, s)
    return nothing
end

# The assumed PDF is local, and most of the work: a kernel over the cells spreads the levels of a column over threads
@kernel function _compute_subgrid_distribution!(closure_fields, grid, closure, e, s, subgrid_condensation)
    i, j, k = @index(Global, NTuple)
    closure_ij = getclosure(i, j, closure)
    fields = closure_fields.subgrid_cloud
    water = distributed_water(s, grid)
    subgrid_distribution_pdf_cell!(fields.moments, fields.cloud, i, j, k, grid, closure_ij.subgrid_distribution, closure_ij,
                                   closure_fields, water.θ, water.qᵗ, e, s.p, water.thermodynamics, subgrid_condensation)
end

# Evaluate the same halo columns as the diffusivities. Reuse moments only for unchanged inputs.
function compute_subgrid_distribution!(fields::SubgridCloudFields, closure_fields, closure, model;
                                       parameters, moments = true, statistics = true)
    grid = model.grid
    e = SpecificValue(model.tracers[TKE_NAME], nothing) # within `update_state!` the tracer holds its specific value
    s = evaluated_state(model, fields.cloud)
    subgrid_condensation = Val(AtmosphereModels.has_subgrid_condensation(model.microphysics))
    if size(grid, 3) > 1 # a single level has no interior face: its moments stay zero
        moments && compute_subgrid_moments!(closure_fields, closure, model, e, s, subgrid_condensation, parameters)
        launch!(grid.architecture, grid, parameters, _compute_subgrid_third_moment!, closure_fields, grid, closure, e, s)
    end
    launch!(grid.architecture, grid, parameters, _compute_subgrid_distribution!, closure_fields, grid, closure, e, s,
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
function compute_outside_condensate_moments!(fields::SubgridCloudFields{<:AppliedFluxEnergetics}, closure_fields, model, parameters)
    AtmosphereModels.has_subgrid_condensation(model.microphysics) || return nothing
    grid = model.grid
    launch!(grid.architecture, grid, column_kernel_parameters(parameters), _compute_outside_condensate_moments!, fields.cloud,
            fields.moments, grid, closure_fields.Kᶜ, evaluated_state(model, fields.cloud))
    return nothing
end

@inline outside_ice(::Nothing, i, j, k) = 0
@inline outside_ice(held, i, j, k) = held[i, j, k].ice

@kernel function _compute_outside_condensate_moments!(cl, m, grid, Kᶜ, s)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)
    FT = grid_float_type(grid)
    θ, qʷ, thermodynamics = distributed_water(s, grid)
    held = thermodynamics.held_condensate
    qⁱ′sⁱ′⁻ = qᵈ′²⁻ = zero(FT) # of the face below
    @inbounds begin
        for k in 2:Nz
            Δz = Δzᶜᶜᶠ(i, j, k, grid)
            K = Kᶜ[i, j, k]
            resolved = K > 0
            τᵠ = ifelse(resolved, cl.qᵈ′²[i, j, k] / (2 * ifelse(resolved, K, one(FT))), zero(FT))
            vⁱ_q⁺, vⁱ_θ⁺ = stored_ice_vapor_excess_coefficients(cl, i, j, k)
            vⁱ_q⁻, vⁱ_θ⁻ = stored_ice_vapor_excess_coefficients(cl, i, j, k-1)
            vⁱ_q = (vⁱ_q⁺ + vⁱ_q⁻) / 2
            vⁱ_θ = (vⁱ_θ⁺ + vⁱ_θ⁻) / 2
            sⁱ′² = max(0, vⁱ_q * vⁱ_q * m.qᵗ′²[i, j, k] - 2 * vⁱ_q * vⁱ_θ * m.θˡⁱ′qᵗ′[i, j, k] + vⁱ_θ * vⁱ_θ * m.θˡⁱ′²[i, j, k])
            ∂z_sⁱ = (vⁱ_q * (qʷ[i, j, k] - qʷ[i, j, k-1]) - vⁱ_θ * (θ[i, j, k] - θ[i, j, k-1])) / Δz
            ∂z_qⁱ = (convert(FT, outside_ice(held, i, j, k)) - convert(FT, outside_ice(held, i, j, k-1))) / Δz
            ω⁺ = stored_phase_relaxation_rates(cl, i, j, k, grid, s)
            ω⁻ = stored_phase_relaxation_rates(cl, i, j, k-1, grid, s)
            ωⁱ = (ω⁺.ωᵈⁱ + ω⁻.ωᵈⁱ) / 2
            ωˡ = (ω⁺.ωˡ + ω⁻.ωˡ) / 2
            covariance = τᵠ * (2 * K * ∂z_qⁱ * ∂z_sⁱ + ωⁱ * sⁱ′²) / (1 + τᵠ * ωⁱ)
            variance = τᵠ * (2 * K * ∂z_qⁱ * ∂z_qⁱ + 2 * ωⁱ * covariance)
            bound = sqrt(max(0, variance) * sⁱ′²)
            scale = max(bound, abs(covariance))
            resolved = scale > 0
            scaleₛ = ifelse(resolved, scale, one(FT))
            qⁱ′sⁱ′ = ifelse(resolved, covariance * bound / (scaleₛ * sqrt(sqrt((bound / scaleₛ)^4 + (covariance / scaleₛ)^4))), zero(FT))
            d⁺ = distributed_condensateᶜᶜᶜ(i, j, k, grid, s) - cl.qˡ[i, j, k]
            d⁻ = distributed_condensateᶜᶜᶜ(i, j, k-1, grid, s) - cl.qˡ[i, j, k-1]
            ∂z_d = (d⁺ - d⁻) / Δz
            qᵈ′² = 2 * K * τᵠ * ∂z_d * ∂z_d / (1 + 2 * τᵠ * ωˡ)
            # The lowest face takes the moments of the face above, and those of the highest vanish
            cl.qⁱ′sⁱ′[i, j, k-1] = (ifelse(k == 2, qⁱ′sⁱ′, qⁱ′sⁱ′⁻) + qⁱ′sⁱ′) / 2
            cl.qᵈ′²[i, j, k-1] = (ifelse(k == 2, qᵈ′², qᵈ′²⁻) + qᵈ′²) / 2
            qⁱ′sⁱ′⁻ = qⁱ′sⁱ′
            qᵈ′²⁻ = qᵈ′²
        end
        cl.qⁱ′sⁱ′[i, j, Nz] = qⁱ′sⁱ′⁻ / 2
        cl.qᵈ′²[i, j, Nz] = qᵈ′²⁻ / 2
    end
end

#####
##### Coupling to the closure
#####

compute_subgrid_cloud_buoyancy_derivatives!(fields, distribution, model, parameters) = compute_buoyancy_derivatives!(fields, model, parameters)

compute_subgrid_cloud_budget_fluxes!(fields, distribution, closure_fields, closure, model, tracers) = nothing

function compute_subgrid_cloud!(fields::SubgridCloudFields, closure_fields, closure, model, tracers, parameters)
    stratification = latent_stratification(closure_static_stability(closure))
    compute_subgrid_cloud_buoyancy_derivatives!(fields, subgrid_distribution(closure), model, parameters)
    compute_subgrid_cloud_budget_fluxes!(fields, subgrid_distribution(closure), closure_fields, closure, model, tracers)
    compute_subgrid_distribution!(fields, closure_fields, closure, model; parameters,
                                  moments = !distribution_moments_current(subgrid_distribution(closure)),
                                  statistics = !distribution_evaluated_again(stratification, fields.energetics))
    solve_static_stability!(closure.static_stability, fields.energetics, fields, closure_fields, closure, model, tracers, parameters)
    distribute_applied_fluxes!(stratification, fields.energetics, fields, closure_fields, closure, model, tracers, parameters)
    return nothing
end

# A further evaluation of the distribution on the diffusivities of the applied fluxes, for a stratification that has one
distribute_applied_fluxes!(stratification, energetics, fields, closure_fields, closure, model, tracers, parameters) = nothing

solve_static_stability!(static_stability, energetics, args...) = nothing
solve_static_stability!(::CondensateFluxFractionStability, energetics, args...) = applied_flux_stability!(energetics, args...)

applied_flux_stability!(::AppliedFluxEnergetics, fields, closure_fields, closure, model, tracers, parameters) =
    applied_flux_stability_pass!(fields, closure_fields, closure, model, tracers, parameters)

@inline tke_buoyancy_productionᶜᶜᶜ(i, j, k, grid, fields::SubgridCloudFields{<:AppliedFluxEnergetics}, closure_fields) =
    @inbounds fields.cloud.B[i, j, k]

closure_components(closure::TKEBasedTurbulenceClosure) =
    (closure.mixing_length, closure.stability_functions, closure.static_stability, closure.shear, closure.subgrid_distribution)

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

@inline function store_component_exchange_rate!(::Val{true}, cl, i, j, k, grid, d, closure, closure_fields, e)
    FT = grid_float_type(grid)
    @inbounds begin
        ℓᶜ = (closure_fields.ℓᵐ[i, j, k] + closure_fields.ℓᵐ[i, j, k+1]) / 2
        uᶜ = turbulent_velocityᶜᶜᶜ(i, j, k, grid, closure, e)
        cl.ωᵐ[i, j, k] = ifelse(ℓᶜ > 0, uᶜ / (d.ℂᵐ * ifelse(ℓᶜ > 0, ℓᶜ, one(FT))), zero(FT))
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
    s = model_fields.distribution_state
    closure_ij = getclosure(i, j, closure)
    d = closure_ij.subgrid_distribution
    cl = fields.cloud
    θ, qᵗ, thermodynamics = distributed_water(s, grid)
    thermodynamicsᵏ = level_thermodynamics(thermodynamics, i, j, k)
    w′², moments = cell_distribution_moments(fields.moments, i, j, k, grid, d, closure_ij, model_fields.specific_tke)
    @inbounds begin
        p = s.p[i, j, k]
        components = double_gaussian_components(d.assumed_pdf, θ[i, j, k], qᵗ[i, j, k], w′², moments)
        (; a₁, μ₁, μ₂, σ₁, σ₂, μⁱ₁, μⁱ₂, σⁱ₁, σⁱ₂, 𝕏ⁱ₁, 𝕏ⁱ₂) = component_vapor_excess(thermodynamicsᵏ, p, components)
        return (; a = (a₁, 1 - a₁), μ = (μ₁, μ₂), σ = (σ₁, σ₂), f⁺ = cl.aᶜ[i, j, k], ωᵐ = cl.ωᵐ[i, j, k],
                  μⁱ = (μⁱ₁, μⁱ₂), σⁱ = (σⁱ₁, σⁱ₂), 𝕏ⁱ = (𝕏ⁱ₁, 𝕏ⁱ₂),
                  ice_covariance = cl.qⁱ′sⁱ′[i, j, k], departure_variance = cl.qᵈ′²[i, j, k])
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

@inline member_supersaturation_statistics(statistics, i, j, k, grid, closure, fields, closures, closure_fields, model_fields) =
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
