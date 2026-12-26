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
kinetic energy, diffusivities and static stability of the closure. The PDF condenses with the thermodynamics of
the model, on the phase of the condensate of the water it distributes (`condensate_phase_equilibrium`): liquid, or
liquid and ice for mixed-phase saturation adjustment. With P3 the distributed water is the vapor and the cloud
liquid, which condenses over liquid; P3's ice enters through its relaxation rate and the saturation excess over ice.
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

# A third moment with fields, an evaluation and a transport of TKE of its own
third_moment_fields(grid, third_moment) = NamedTuple()
diagnose_third_moment!(fields, distribution, closure_fields, closure, model, tracers, parameters) = nothing
compute_tke_budget!(fields, distribution, closure_fields, closure, model, tracers) = nothing
@inline tke_budget_transportᶜᶜᶜ(i, j, k, grid, distribution, fields) = zero(grid)

#####
##### Fields
#####

struct SubgridCloudFields{BF, M, C, P, B}
    energetics :: BF
    moments :: M
    cloud :: C
    presolve :: P # every closure scalar just before its implicit solve, with the stage energy budget; else empty
    budget :: B   # the terms of the stage energy budget (`stage_energy_budget`), or `nothing`
end

Adapt.adapt_structure(to, f::SubgridCloudFields) =
    SubgridCloudFields(f.energetics, adapt(to, f.moments), adapt(to, f.cloud),
                       adapt(to, f.presolve), adapt(to, f.budget))

# The closure fields of a multi-region model are split into regions before the kernels are launched
# (`@regional TKEClosureFields`); the subgrid cloud fields they hold must split with them.
@regional SubgridCloudFields

"""
Whether the subgrid cloud fields of a [`TKEBasedTurbulenceClosure`](@ref) with a subgrid distribution, built within
this scope, store the terms of the energy budget of each stage: the closure's scalars just before their implicit
solves, and the conversions, buoyancy derivatives and shortfall of the stage. They are diagnostics only (the time
step does not read them), and `false` by default. Set it around the construction of the model, with
`Base.ScopedValues.with(f, Breeze.TurbulenceClosures.stage_energy_budget => true)` and a function `f` that builds it.
"""
const stage_energy_budget = ScopedValue(false)

build_subgrid_cloud_fields(grid, ::Nothing, static_stability, tracer_names, microphysics) = nothing

function build_subgrid_cloud_fields(grid, distribution, static_stability, tracer_names, microphysics)
    energetics = AppliedFluxEnergetics()
    stratification = latent_stratification(static_stability)
    read_statistics = AtmosphereModels.reads_supersaturation_statistics(microphysics)
    read_components = read_statistics || reads_vapor_excess_components(stratification)
    read_rates = read_statistics || !AtmosphereModels.instantaneous_phase_relaxation(microphysics)
    moments = (τ = ZFaceField(grid), w′³ = ZFaceField(grid),
               θˡⁱ′² = ZFaceField(grid), qᵗ′² = ZFaceField(grid), θˡⁱ′qᵗ′ = ZFaceField(grid),
               w′θˡⁱ′ = ZFaceField(grid), w′qᵗ′ = ZFaceField(grid),
               outside_condensate_moment_fields(grid, Val(read_statistics))...,
               scalar_variance_transport_fields(grid, distribution.variance_transport)...)
    cloud = (aᶜ = CenterField(grid), qˡ = CenterField(grid), qˡ′² = CenterField(grid),
             vapor_excess_component_fields(grid, Val(read_components))...,
             condensate_flux_fraction_fields(grid, stratification)...,
             saturation_excess_fields(grid, stratification)...,
             vapor_excess_statistics_fields(grid, Val(read_statistics))...,
             applied_flux_conversion_fields(grid, energetics)...,
             phase_relaxation_rate_fields(grid, Val(read_rates))...,
             latent_correction_fields(grid, stratification, microphysics)...,
             third_moment_fields(grid, distribution.third_moment)...,
             tke_transport_fields(grid, distribution.tke_transport)...)
    budgeted = stage_energy_budget[]
    presolve = budgeted ? build_presolve_fields(grid, energetics, tracer_names) : NamedTuple()
    budget = budgeted ? stage_energy_budget_fields(grid, energetics) : nothing
    return SubgridCloudFields(energetics, moments, cloud, presolve, budget)
end

# Only the readers of a field decide whether it exists: reading one that does not is an error that names it, and
# `store!` skips it

# The saturation excess of the components and its width (s, σₛ), and the condensate flux fraction aʷ, which a
# stratification of the latent correction may read. `MeanLiquidStratification` and no stratification do not
saturation_excess_fields(grid, stratification) =
    merge(NamedTuple(name => CenterField(grid) for name in (:s₁, :s₂, :σₛ₁, :σₛ₂)), (; aʷ = ZFaceField(grid)))
saturation_excess_fields(grid, ::Union{Nothing, MeanLiquidStratification}) = NamedTuple()

# The vapor excess over liquid of the components (μ, σ), which `supersaturation_statistics` reads, and a stratification
# of the latent correction unless it says otherwise. The distribution forms the condensate flux fraction of the cells
# from them as it evaluates the assumed PDF, so that `MeanLiquidStratification` reads that alone
reads_vapor_excess_components(stratification) = true
reads_vapor_excess_components(::Union{Nothing, MeanLiquidStratification}) = false

# The condensate flux fraction of the cells, aʷᶜ, for `face_condensate_flux_fraction`, and the water of the components,
# from which a stratification may form its own
condensate_flux_fraction_fields(grid, ::Nothing) = NamedTuple()
condensate_flux_fraction_fields(grid, ::MeanLiquidStratification) = (; aʷᶜ = CenterField(grid))
condensate_flux_fraction_fields(grid, stratification) =
    NamedTuple(name => CenterField(grid) for name in (reads_vapor_excess_components(stratification) ? (:aʷᶜ, :qᵗ₁, :qᵗ₂) : (:qᵗ₁, :qᵗ₂)))

vapor_excess_component_fields(grid, ::Val{false}) = NamedTuple()
vapor_excess_component_fields(grid, ::Val{true}) = NamedTuple(name => CenterField(grid) for name in (:μ₁, :μ₂, :σ₁, :σ₂))

# What only `supersaturation_statistics` reads: the weight and the exchange rate of the components, the statistics of
# their vapor excess over ice (μⁱ, σⁱ, 𝕏ⁱ), and the moments of the condensate outside the distribution
vapor_excess_statistics_fields(grid, ::Val{false}) = NamedTuple()
vapor_excess_statistics_fields(grid, ::Val{true}) =
    NamedTuple(name => CenterField(grid) for name in (:a₁, :ωᵐ, :μⁱ₁, :μⁱ₂, :σⁱ₁, :σⁱ₂, :𝕏ⁱ₁, :𝕏ⁱ₂, :qⁱ′sⁱ′, :qᵈ′²))

outside_condensate_moment_fields(grid, ::Val{false}) = NamedTuple()
outside_condensate_moment_fields(grid, ::Val{true}) =
    NamedTuple(name => ZFaceField(grid) for name in (:unit_variance, :qⁱ′², :qⁱ′sⁱ′, :qᵈ′²))

# Store `value` in the field `name` of `fields`, if they have it
@inline function store!(fields::NamedTuple{names}, ::Val{name}, value, i, j, k) where {names, name}
    name in names && @inbounds fields[name][i, j, k] = value
    return nothing
end

function applied_flux_conversion_fields(grid, ::AppliedFluxEnergetics)
    centers = NamedTuple(name => CenterField(grid) for name in (:B, :Bᴸ, :ωᴰ, :P, :ωᴮ, :b_θ, :b_qᵛ, :b_qˡ, :b_qⁱ, :ĉᵖΠ, :stage_combination,
                                                     cell_saturation_field_names...))
    surface = NamedTuple(name => Oceananigans.Fields.Field{Center, Center, Nothing}(grid) for name in (:Bˢ, :Pˢ))
    return merge(centers, surface, (ΔN²ᴸ = ZFaceField(grid), ρu⁻ = XFaceField(grid), ρv⁻ = YFaceField(grid),
                           stage_time_step = Oceananigans.Fields.Field{Nothing, Nothing, Nothing}(grid)))
end

# The stability of the mixing length is N² itself with these, which do not give it its own
length_stability_field(grid, ::BlendedMixingLength, ::Union{Nothing, MeanLiquidStratification}, N²) = N²

# The fields of the latent correction particular to its stratification and the microphysics
latent_correction_fields(grid, ::Union{Nothing, MeanLiquidStratification}, microphysics) = NamedTuple()
latent_correction_fields(grid, stratification, microphysics) =
    throw(ArgumentError("$(nameof(typeof(stratification))) has no method latent_correction_fields(grid, stratification, microphysics). " *
                        "It was written for an earlier interface: a stratification has to evaluate its inputs over the kernel " *
                        "parameters of the closure fields, which include horizontal halos."))

# The cell thermodynamics that depend on the state alone, stored once per evaluation of the closure fields
# (`store_cell_saturation_thermodynamics!`): the saturated condensate coefficients of the distributed water
const cell_saturation_field_names = (:cell_c_q, :cell_c_θ)

# The saturation linearisation over ice and the phase relaxation rates, which the moments of the outside condensate
# read, and the latent correction unless the phase relaxation is instantaneous
phase_relaxation_rate_fields(grid, ::Val{false}) = NamedTuple()
phase_relaxation_rate_fields(grid, ::Val{true}) =
    NamedTuple(name => CenterField(grid) for name in (:cell_vⁱ_q, :cell_vⁱ_θ, :cell_Dⁱ, :cell_ωˡ, :cell_ωᵈⁱ, :cell_ωʷⁱ))

build_presolve_fields(grid, ::AppliedFluxEnergetics, tracer_names) = NamedTuple(name => CenterField(grid) for name in tracer_names)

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

struct SpecificTotalWater{V, L, R}
    vapor :: V
    cloud_liquid :: L
    density :: R
end

@inline Base.getindex(q::SpecificTotalWater, i, j, k) =
    @inbounds (q.vapor[i, j, k] + q.cloud_liquid[i, j, k]) / q.density[i, j, k]
@inline Base.getindex(q::SpecificTotalWater{<:Any, Nothing}, i, j, k) =
    @inbounds q.vapor[i, j, k] / q.density[i, j, k]

@inline cloud_liquid_density(microphysical_fields) =
    hasproperty(microphysical_fields, :ρqᶜˡ) ? microphysical_fields.ρqᶜˡ : nothing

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
    cloud_liquid :: L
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
                                         adapt(to, θ.cloud_liquid), adapt(to, θ.pressure), adapt(to, θ.grid),
                                         adapt(to, θ.microphysics), adapt(to, θ.microphysical_fields),
                                         θ.constants, θ.exner_exponent, θ.standard_pressure)

@inline function Base.getindex(θ::DistributedWaterPotentialTemperature, i, j, k)
    constants = θ.constants
    @inbounds begin
        ρ = θ.density[i, j, k]
        θˡⁱ = θ.ρθ[i, j, k] / θ.continuity_density[i, j, k]
        qᶜˡ = θ.cloud_liquid[i, j, k] / ρ
        p = θ.pressure[i, j, k]
        qᵛᵉ = θ.moisture_density[i, j, k] / ρ
    end
    q = grid_moisture_fractions(i, j, k, θ.grid, θ.microphysics, ρ, qᵛᵉ, θ.microphysical_fields)
    ĉᵖ = vapor_equivalent_heat_capacity(q, constants)
    Π = (p / θ.standard_pressure)^exner_exponent(θ.exner_exponent, q, constants)
    ℒˡ₀ = absolute_zero_latent_heat(constants, constants.liquid)
    ℒⁱ₀ = absolute_zero_latent_heat(constants, constants.ice)
    return θˡⁱ + (ℒˡ₀ * (q.liquid - qᶜˡ) + ℒⁱ₀ * q.ice) / (ĉᵖ * Π)
end

struct HeldCondensate{R, V, L, G, M, F}
    density :: R
    moisture_density :: V
    cloud_liquid :: L
    grid :: G
    microphysics :: M
    microphysical_fields :: F
end

@inline function Base.getindex(h::HeldCondensate, i, j, k)
    @inbounds begin
        ρ = h.density[i, j, k]
        qᶜˡ = h.cloud_liquid[i, j, k] / ρ
        qᵛᵉ = h.moisture_density[i, j, k] / ρ
    end
    q = grid_moisture_fractions(i, j, k, h.grid, h.microphysics, ρ, qᵛᵉ, h.microphysical_fields)
    return (; liquid = q.liquid - qᶜˡ, ice = q.ice)
end

@inline held_condensate_field(s, grid, ::Nothing) = nothing
@inline held_condensate_field(s, grid, ρqᶜˡ) = HeldCondensate(s.ρ, s.ρqᵛᵉ, ρqᶜˡ, grid, s.microphysics, s.microphysical_fields)

@inline level_thermodynamics(thermodynamics::NamedTuple{names}, i, j, k) where names =
    level_thermodynamics(Val(:held_condensate ∈ names), thermodynamics, i, j, k)
@inline level_thermodynamics(::Val{false}, thermodynamics, i, j, k) = thermodynamics
@inline level_thermodynamics(::Val{true}, thermodynamics, i, j, k) =
    level_thermodynamics(thermodynamics.held_condensate, thermodynamics, i, j, k)
@inline level_thermodynamics(::Nothing, thermodynamics, i, j, k) = thermodynamics
@inline level_thermodynamics(held, thermodynamics, i, j, k) = merge(thermodynamics, (; held = held[i, j, k]))

# The potential temperature density is per continuity density (the dry density on `CompressibleDynamics`), the water
# densities per total density
@inline distributed_water_potential_temperature(s, grid, ::Nothing) = SpecificValue(s.ρθ, s.ρᵈ)

@inline distributed_water_potential_temperature(s, grid, ρqᶜˡ) =
    DistributedWaterPotentialTemperature(s.ρθ, s.ρᵈ, s.ρ, s.ρqᵛᵉ, ρqᶜˡ, s.p, grid, s.microphysics, s.microphysical_fields, s.constants,
                                         s.exner_exponent, s.standard_pressure)

@inline function distributed_water(s, grid)
    ρqᶜˡ = cloud_liquid_density(s.microphysical_fields)
    θ = distributed_water_potential_temperature(s, grid, ρqᶜˡ)
    qᵗ = SpecificTotalWater(s.ρqᵛᵉ, ρqᶜˡ, s.ρ)
    thermodynamics = (constants = s.constants, standard_pressure = s.standard_pressure, exner_exponent = s.exner_exponent,
                      phase_equilibrium = s.phase_equilibrium, held_condensate = held_condensate_field(s, grid, ρqᶜˡ))
    return (; θ, qᵗ, thermodynamics)
end

#####
##### The column computation of the distribution
#####

@inline subgrid_third_moment(tm, d, g, args...) = third_moment(tm, d.stratification_number_bound, g, args...)

@inline third_moment_diagnosis(tm, i, j, k, d, cl, g, algebraic_arguments) =
    subgrid_third_moment(tm, d, g, algebraic_arguments...)

# The variance of the vertical velocity of a cell depends on its TKE alone. It is stored, like the limited third moment of
# the cell, only for a stratification with those fields (`latent_correction_fields`)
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

@inline function third_moment_profile!(m, cl, i, j, grid, d, closure, closure_fields, g, θ, e)
    Nz = size(grid, 3)
    FT = grid_float_type(grid)
    @inbounds begin
        m.w′³[i, j, 1] = zero(FT)
        m.w′³[i, j, Nz+1] = zero(FT)
        for k in 2:Nz
            m.w′³[i, j, k] = face_third_moment(i, j, k, grid, d, closure, closure_fields, m, cl, g, θ, e)
        end
    end
    return nothing
end

# The time scale, the scalar second moments, the fluxes, the unit variance, w′² and the transport of the scalar
# variances of a column, from the diffusivities, mixing length, static stability and TKE of the closure fields
@inline function subgrid_distribution_moments_column!(m, cl, i, j, grid, d, closure, closure_fields, θ, qᵗ, e, velocities,
                                                      thermodynamics)
    Nz = size(grid, 3)
    FT = grid_float_type(grid)
    sm = d.second_moments
    g = thermodynamics.constants.gravitational_acceleration

    @inbounds begin
        for k in 2:Nz
            Δz = Δzᶜᶜᶠ(i, j, k, grid)
            Kᶜ = closure_fields.Kᶜ[i, j, k]
            Kᵘ = closure_fields.Kᵘ[i, j, k]
            ℓ = closure_fields.ℓᵐ[i, j, k]
            u = ℑzᵃᵃᶠ(i, j, k, grid, turbulent_velocityᶜᶜᶜ, closure, e)
            τ = moment_time_scaleᶜᶜᶠ(i, j, k, grid, d.time_scale, closure, velocities, closure_fields, e, ℓ, u)
            τ = ifelse(isfinite(τ), τ, zero(FT))

            Δθ = θ[i, j, k] - θ[i, j, k-1]
            Δq = qᵗ[i, j, k] - qᵗ[i, j, k-1]
            θˡⁱ′², qᵗ′², θˡⁱ′qᵗ′, w′θˡⁱ′, w′qᵗ′, _, _, _ =
                interface_second_moments(sm, τ, Kᶜ, Kᵘ, 1 / Δz, Δθ, Δq, zero(FT), zero(FT), zero(FT))

            θˡⁱ′², qᵗ′², θˡⁱ′qᵗ′ = local_scalar_second_moments(d.variance_stability_functions, i, j, k, grid, closure, velocities,
                                                             closure_fields, e, Δθ, Δq, Δz, θˡⁱ′², qᵗ′², θˡⁱ′qᵗ′)

            _, unit_variance, _ = interface_second_moments(sm, τ, Kᶜ, Kᵘ, 1 / Δz, zero(FT), Δz, zero(FT), zero(FT), zero(FT))
            _, unit_variance, _ = local_scalar_second_moments(d.variance_stability_functions, i, j, k, grid, closure, velocities,
                                                              closure_fields, e, zero(FT), Δz, Δz, zero(FT), unit_variance, zero(FT))
            store!(m, Val(:unit_variance), unit_variance, i, j, k)

            m.τ[i, j, k] = τ
            m.θˡⁱ′²[i, j, k] = θˡⁱ′²
            m.qᵗ′²[i, j, k] = qᵗ′²
            m.θˡⁱ′qᵗ′[i, j, k] = θˡⁱ′qᵗ′
            m.w′θˡⁱ′[i, j, k] = w′θˡⁱ′
            m.w′qᵗ′[i, j, k] = w′qᵗ′
        end

        k′ = min(2, Nz)
        m.τ[i, j, 1] = m.τ[i, j, k′]
        m.θˡⁱ′²[i, j, 1] = m.θˡⁱ′²[i, j, k′]
        m.qᵗ′²[i, j, 1] = m.qᵗ′²[i, j, k′]
        m.θˡⁱ′qᵗ′[i, j, 1] = m.θˡⁱ′qᵗ′[i, j, k′]
        m.w′θˡⁱ′[i, j, 1] = m.w′θˡⁱ′[i, j, k′]
        m.w′qᵗ′[i, j, 1] = m.w′qᵗ′[i, j, k′]
        m.τ[i, j, Nz+1] = 0
        m.θˡⁱ′²[i, j, Nz+1] = 0
        m.qᵗ′²[i, j, Nz+1] = 0
        m.θˡⁱ′qᵗ′[i, j, Nz+1] = 0
        m.w′θˡⁱ′[i, j, Nz+1] = 0
        m.w′qᵗ′[i, j, Nz+1] = 0

        for k in 1:Nz
            store!(cl, Val(:w′²), cell_vertical_velocity_varianceᶜᶜᶜ(i, j, k, d, closure, e), i, j, k)
        end

        transport_scalar_variances!(d.variance_transport, m, cl, i, j, grid, d, closure, closure_fields, g, θ, e)

        m.θˡⁱ′²[i, j, 1] = m.θˡⁱ′²[i, j, k′]
        m.qᵗ′²[i, j, 1] = m.qᵗ′²[i, j, k′]
        m.θˡⁱ′qᵗ′[i, j, 1] = m.θˡⁱ′qᵗ′[i, j, k′]
    end

    return nothing
end

# The assumed PDF of a cell, from the moments and the third moment of its faces
@inline function subgrid_distribution_pdf_cell!(m, cl, i, j, k, grid, d, closure, closure_fields, θ, qᵗ, e, velocities, p,
                                                thermodynamics, statistics)
    w = velocities.w
    ccc = (Center(), Center(), Center())
    ccf = (Center(), Center(), Face())

    @inbounds begin
        interface_moments(k) = @inbounds (m.θˡⁱ′²[i, j, k], m.w′θˡⁱ′[i, j, k], m.θˡⁱ′qᵗ′[i, j, k], m.w′qᵗ′[i, j, k], m.qᵗ′²[i, j, k])
        zᶜ = znode(i, j, k, grid, ccc...)
        zˡ = znode(i, j, k, grid, ccf...)
        zᵘ = znode(i, j, k+1, grid, ccf...)
        wᶜ = (w[i, j, k] + w[i, j, k+1]) / 2
        θᵏ = θ[i, j, k]
        w′²ᶜ = cell_vertical_velocity_varianceᶜᶜᶜ(i, j, k, d, closure, e)
        w′³ᶜ = limit_third_moment(d.skewness, w′²ᶜ, linearly_interpolate(zᵘ, zˡ, m.w′³[i, j, k+1], m.w′³[i, j, k], zᶜ))
        store!(cl, Val(:w′³), w′³ᶜ, i, j, k)
        mˡ = interface_moments(k)
        mᵘ = interface_moments(k+1)
        mᶜ = map((yᵘ, yˡ) -> linearly_interpolate(zᵘ, zˡ, yᵘ, yˡ, zᶜ), mᵘ, mˡ)
        mᶜ = (w′³ᶜ, mᶜ...)
        thermodynamicsᵏ = level_thermodynamics(thermodynamics, i, j, k)
        store_assumed_pdf!(statistics, cl, i, j, k, grid, d, closure, closure_fields, e, thermodynamicsᵏ, zᵘ, zˡ, zᶜ,
                           p[i, j, k], θᵏ, wᶜ, qᵗ[i, j, k], w′²ᶜ, mᶜ)
    end

    return nothing
end

# The assumed PDF of a cell with every statistic of its components
@inline function store_assumed_pdf!(::Val{true}, cl, i, j, k, grid, d, closure, closure_fields, e, thermodynamics, zᵘ, zˡ, zᶜ,
                                    p, θ, w, qᵗ, w′², moments)
    FT = grid_float_type(grid)
    (aᶜ, qˡ, qˡ′²), components =
        assumed_pdf_and_components(d.assumed_pdf, thermodynamics, zᵘ, zˡ, zᶜ, p, θ, w, qᵗ, w′², moments, moments)
    store_distribution_components!(cl, i, j, k, components)
    @inbounds begin
        cl.aᶜ[i, j, k] = aᶜ
        ℓᶜ = (closure_fields.ℓᵐ[i, j, k] + closure_fields.ℓᵐ[i, j, k+1]) / 2
        uᶜ = turbulent_velocityᶜᶜᶜ(i, j, k, grid, closure, e)
        ωᵐ = ifelse(ℓᶜ > 0, uᶜ / (d.ℂᵐ * ifelse(ℓᶜ > 0, ℓᶜ, one(FT))), zero(FT))
        store!(cl, Val(:ωᵐ), ωᵐ, i, j, k)
        cl.qˡ[i, j, k] = qˡ
        cl.qˡ′²[i, j, k] = qˡ′²
    end
    return nothing
end

# The cloud and the potential liquid of the components alone, for an evaluation that a later one of the same evaluation
# of the closure fields replaces (`distribution_evaluated_again`)
@inline function store_assumed_pdf!(::Val{false}, cl, i, j, k, grid, d, closure, closure_fields, e, thermodynamics, zᵘ, zˡ, zᶜ,
                                    p, θ, w, qᵗ, w′², moments)
    aᶜ, qˡ, c = assumed_pdf_potential_liquid(d.assumed_pdf, thermodynamics, zᵘ, zˡ, zᶜ, p, θ, w, qᵗ, w′², moments, moments)
    @inbounds begin
        cl.aᶜ[i, j, k] = aᶜ
        cl.qˡ[i, j, k] = qˡ
        store!(cl, Val(:s₁), c.s₁, i, j, k)
        store!(cl, Val(:s₂), c.s₂, i, j, k)
        store!(cl, Val(:σₛ₁), c.σₛ₁, i, j, k)
        store!(cl, Val(:σₛ₂), c.σₛ₂, i, j, k)
        store!(cl, Val(:qᵗ₁), c.qᵗ₁, i, j, k)
        store!(cl, Val(:qᵗ₂), c.qᵗ₂, i, j, k)
    end
    return nothing
end

@inline distribution_moments_column!(::Val{false}, args...) = nothing
@inline distribution_moments_column!(::Val{true}, args...) = subgrid_distribution_moments_column!(args...)

# The moments of a column and its third moment, whose hooks sweep the column (`transport_scalar_variances!`,
# `third_moment_profile!`)
@kernel function _compute_subgrid_moments!(closure_fields, grid, closure, e, velocities, s, moments)
    i, j = @index(Global, NTuple)
    closure_ij = getclosure(i, j, closure)
    d = closure_ij.subgrid_distribution
    fields = closure_fields.subgrid_cloud
    water = distributed_water(s, grid)
    distribution_moments_column!(moments, fields.moments, fields.cloud, i, j, grid, d, closure_ij, closure_fields, water.θ,
                                 water.qᵗ, e, velocities, water.thermodynamics)
    third_moment_profile!(fields.moments, fields.cloud, i, j, grid, d, closure_ij, closure_fields,
                          water.thermodynamics.constants.gravitational_acceleration, water.θ, e)
end

# The assumed PDF is local, and most of the work: a kernel over the cells spreads the levels of a column over threads
@kernel function _compute_subgrid_distribution!(closure_fields, grid, closure, e, velocities, s, statistics)
    i, j, k = @index(Global, NTuple)
    closure_ij = getclosure(i, j, closure)
    fields = closure_fields.subgrid_cloud
    water = distributed_water(s, grid)
    subgrid_distribution_pdf_cell!(fields.moments, fields.cloud, i, j, k, grid, closure_ij.subgrid_distribution, closure_ij,
                                   closure_fields, water.θ, water.qᵗ, e, velocities, s.p, water.thermodynamics, statistics)
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Evaluate the subgrid distribution of every column: its moments, unless `moments = false`, and then its third moment
and assumed PDF. With `moments = false` the moments are those the fields hold, which a caller may keep only where
it knows that an earlier evaluation within the same evaluation of the closure fields computed them from the same
inputs (see [`distribution_moments_current`](@ref)). With `statistics = false` it stores only the cloud fraction, the
condensate and the potential liquid of the components, not the vapor excess of the components and the moments of the
condensate outside the distribution: for an evaluation that a later one replaces before anything reads those (see
[`distribution_evaluated_again`](@ref)). The columns are those of `parameters`, the kernel parameters of the evaluation of
the closure fields: the diffusivities of a column read its distribution, so that both cover the same columns. They have no
default: a caller that evaluated other columns would leave the halo columns of the diffusivities without inputs.
"""
function compute_subgrid_distribution!(fields::SubgridCloudFields, closure_fields, closure, model;
                                       parameters, moments = true, statistics = true)
    grid = model.grid
    e = SpecificValue(model.tracers[TKE_NAME], nothing) # within `update_state!` the tracer holds its specific value
    s = applied_flux_state(model)
    launch!(grid.architecture, grid, column_kernel_parameters(parameters), _compute_subgrid_moments!, closure_fields, grid, closure, e,
            model.velocities, s, Val(moments))
    launch!(grid.architecture, grid, parameters, _compute_subgrid_distribution!, closure_fields, grid, closure, e, model.velocities, s,
            Val(statistics))
    statistics && compute_outside_condensate_moments!(fields, closure_fields, model, parameters)
    return nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Whether the moments of the subgrid `distribution` (the time scale, the scalar second moments and fluxes, the unit
variance, w′² and the transported variances) that the subgrid cloud fields hold when `compute_subgrid_cloud!` runs
are already those of the current evaluation of the closure fields, so that its evaluation of the distribution
keeps them and evaluates the third moment and the PDF alone. That holds only where an earlier evaluation of the
distribution, in the same evaluation of the closure fields (a third-moment pass), computed them from the same
diffusivities, mixing length, static stability, TKE and column stability, with a variance transport that does not
read the third moment. `false` by default; a distribution whose third-moment pass meets those conditions may
return `true`.
"""
distribution_moments_current(distribution) = false

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Whether `distribute_applied_fluxes!` of the `stratification` of the latent correction and the `energetics` evaluates the distribution again,
after the static stability, from the potential liquid of the components alone: the evaluations before it then skip the
other statistics (`statistics = false` of [`compute_subgrid_distribution!`](@ref)). `false` by default.
"""
distribution_evaluated_again(stratification, energetics) = false

compute_outside_condensate_moments!(fields, closure_fields, model, parameters) = nothing

# The moments of the condensate outside the distributed water enter only the statistics of the vapor excess
function compute_outside_condensate_moments!(fields::SubgridCloudFields{<:AppliedFluxEnergetics}, closure_fields, model, parameters)
    AtmosphereModels.reads_supersaturation_statistics(model.microphysics) || return nothing
    grid = model.grid
    launch!(grid.architecture, grid, column_kernel_parameters(parameters), _compute_outside_condensate_moments!, fields.moments,
            fields.cloud, grid, closure_fields.Kᶜ, applied_flux_state(model))
    return nothing
end

@inline outside_ice(::Nothing, i, j, k) = 0
@inline outside_ice(held, i, j, k) = held[i, j, k].ice

@kernel function _compute_outside_condensate_moments!(m, cl, grid, Kᶜ, s)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)
    FT = grid_float_type(grid)
    θ, qʷ, thermodynamics = distributed_water(s, grid)
    held = thermodynamics.held_condensate
    @inbounds begin
        for k in 2:Nz
            Δz = Δzᶜᶜᶠ(i, j, k, grid)
            K = Kᶜ[i, j, k]
            resolved = K > 0
            τᵠ = ifelse(resolved, m.unit_variance[i, j, k] / (2 * ifelse(resolved, K, one(FT))), zero(FT))
            vⁱ_q⁺, vⁱ_θ⁺ = stored_ice_vapor_excess_coefficients(cl, i, j, k)
            vⁱ_q⁻, vⁱ_θ⁻ = stored_ice_vapor_excess_coefficients(cl, i, j, k-1)
            vⁱ_q = (vⁱ_q⁺ + vⁱ_q⁻) / 2
            vⁱ_θ = (vⁱ_θ⁺ + vⁱ_θ⁻) / 2
            sⁱ′² = max(0, vⁱ_q * vⁱ_q * m.qᵗ′²[i, j, k] - 2 * vⁱ_q * vⁱ_θ * m.θˡⁱ′qᵗ′[i, j, k] + vⁱ_θ * vⁱ_θ * m.θˡⁱ′²[i, j, k])
            ∂z_sⁱ = (vⁱ_q * (qʷ[i, j, k] - qʷ[i, j, k-1]) - vⁱ_θ * (θ[i, j, k] - θ[i, j, k-1])) / Δz
            ∂z_qⁱ = (convert(FT, outside_ice(held, i, j, k)) - convert(FT, outside_ice(held, i, j, k-1))) / Δz
            ω⁺ = stored_phase_relaxation_rates(cl, i, j, k)
            ω⁻ = stored_phase_relaxation_rates(cl, i, j, k-1)
            ωⁱ = (ω⁺.ωᵈⁱ + ω⁻.ωᵈⁱ) / 2
            ωˡ = (ω⁺.ωˡ + ω⁻.ωˡ) / 2
            covariance = τᵠ * (2 * K * ∂z_qⁱ * ∂z_sⁱ + ωⁱ * sⁱ′²) / (1 + τᵠ * ωⁱ)
            variance = τᵠ * (2 * K * ∂z_qⁱ * ∂z_qⁱ + 2 * ωⁱ * covariance)
            bound = sqrt(max(0, variance) * sⁱ′²)
            scale = max(bound, abs(covariance))
            resolved = scale > 0
            scaleₛ = ifelse(resolved, scale, one(FT))
            m.qⁱ′²[i, j, k] = max(0, variance)
            m.qⁱ′sⁱ′[i, j, k] = ifelse(resolved, covariance * bound / (scaleₛ * sqrt(sqrt((bound / scaleₛ)^4 + (covariance / scaleₛ)^4))), zero(FT))
            d⁺ = distributed_condensateᶜᶜᶜ(i, j, k, grid, s) - cl.qˡ[i, j, k]
            d⁻ = distributed_condensateᶜᶜᶜ(i, j, k-1, grid, s) - cl.qˡ[i, j, k-1]
            ∂z_d = (d⁺ - d⁻) / Δz
            m.qᵈ′²[i, j, k] = 2 * K * τᵠ * ∂z_d * ∂z_d / (1 + 2 * τᵠ * ωˡ)
        end
        m.qⁱ′²[i, j, 1] = m.qⁱ′²[i, j, min(2, Nz)]
        m.qⁱ′sⁱ′[i, j, 1] = m.qⁱ′sⁱ′[i, j, min(2, Nz)]
        m.qᵈ′²[i, j, 1] = m.qᵈ′²[i, j, min(2, Nz)]
        m.qⁱ′²[i, j, Nz+1] = 0
        m.qⁱ′sⁱ′[i, j, Nz+1] = 0
        m.qᵈ′²[i, j, Nz+1] = 0
        for k in 1:Nz
            cl.qⁱ′sⁱ′[i, j, k] = (m.qⁱ′sⁱ′[i, j, k] + m.qⁱ′sⁱ′[i, j, k+1]) / 2
            cl.qᵈ′²[i, j, k] = (m.qᵈ′²[i, j, k] + m.qᵈ′²[i, j, k+1]) / 2
        end
    end
end

#####
##### Coupling to the closure
#####

compute_subgrid_cloud_buoyancy_derivatives!(fields, distribution, model, parameters) = compute_buoyancy_derivatives!(fields, model, parameters)

compute_subgrid_cloud_budget_fluxes!(fields, distribution, closure_fields, closure, model, tracers) = nothing

# The buoyancy derivatives it reads are computed just before it, halos included
# (`compute_closure_fields!` of the TKE-based closure).
function compute_subgrid_cloud!(fields::SubgridCloudFields, closure_fields, closure, model, tracers, parameters)
    stratification = latent_stratification(closure_static_stability(closure))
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
                                         closure.negative_tke_damping_time_scale, subgrid_distribution)
end

@inline function store_distribution_components!(components, i, j, k,
                                                (a, μ₁, μ₂, σ₁, σ₂, μⁱ₁, μⁱ₂, σⁱ₁, σⁱ₂, r₁, r₂, s₁, s₂, σₛ₁, σₛ₂, qᵗ₁, qᵗ₂))
    haskey(components, :aʷᶜ) &&
        store!(components, Val(:aʷᶜ), component_condensate_flux_fraction(μ₁, μ₂, σ₁, σ₂, qᵗ₁, qᵗ₂), i, j, k)
    @inbounds begin
        store!(components, Val(:qᵗ₁), qᵗ₁, i, j, k)
        store!(components, Val(:qᵗ₂), qᵗ₂, i, j, k)
        store!(components, Val(:s₁), s₁, i, j, k)
        store!(components, Val(:s₂), s₂, i, j, k)
        store!(components, Val(:σₛ₁), σₛ₁, i, j, k)
        store!(components, Val(:σₛ₂), σₛ₂, i, j, k)
        store!(components, Val(:a₁), a, i, j, k)
        store!(components, Val(:μ₁), μ₁, i, j, k)
        store!(components, Val(:μ₂), μ₂, i, j, k)
        store!(components, Val(:σ₁), σ₁, i, j, k)
        store!(components, Val(:σ₂), σ₂, i, j, k)
        store!(components, Val(:μⁱ₁), μⁱ₁, i, j, k)
        store!(components, Val(:μⁱ₂), μⁱ₂, i, j, k)
        store!(components, Val(:σⁱ₁), σⁱ₁, i, j, k)
        store!(components, Val(:σⁱ₂), σⁱ₂, i, j, k)
        store!(components, Val(:𝕏ⁱ₁), r₁, i, j, k)
        store!(components, Val(:𝕏ⁱ₂), r₂, i, j, k)
    end
    return nothing
end

@inline function stored_vapor_excess_components(i, j, k, components)
    @inbounds begin
        a = components.a₁[i, j, k]
        return (; a = (a, 1 - a), μ = (components.μ₁[i, j, k], components.μ₂[i, j, k]),
                  σ = (components.σ₁[i, j, k], components.σ₂[i, j, k]), f⁺ = components.aᶜ[i, j, k],
                  ωᵐ = components.ωᵐ[i, j, k],
                  μⁱ = (components.μⁱ₁[i, j, k], components.μⁱ₂[i, j, k]),
                  σⁱ = (components.σⁱ₁[i, j, k], components.σⁱ₂[i, j, k]),
                  𝕏ⁱ = (components.𝕏ⁱ₁[i, j, k], components.𝕏ⁱ₂[i, j, k]),
                  ice_covariance = components.qⁱ′sⁱ′[i, j, k], departure_variance = components.qᵈ′²[i, j, k])
    end
end

@inline AtmosphereModels.supersaturation_statistics(::TurbulenceClosureStatistics, i, j, k, grid, ::FlavorOfTKEClosure,
                                                    closure_fields::TKEClosureFields, model_fields) =
    closure_vapor_excess_statistics(i, j, k, grid, closure_fields.subgrid_cloud)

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

@inline function closure_vapor_excess_statistics(i, j, k, grid, ::Nothing)
    FT = grid_float_type(grid)
    return (; μ = zero(FT), σ = zero(FT), skewness = zero(FT), f⁺ = zero(FT))
end

@inline closure_vapor_excess_statistics(i, j, k, grid, fields::SubgridCloudFields{<:Any, Nothing}) =
    closure_vapor_excess_statistics(i, j, k, grid, nothing)

@inline closure_vapor_excess_statistics(i, j, k, grid, fields::SubgridCloudFields) =
    stored_vapor_excess_components(i, j, k, fields.cloud)
