module BreezeCloudMicrophysicsExt

using CloudMicrophysics: CloudMicrophysics
using CloudMicrophysics.Parameters:
    Rain,
    Snow,
    CloudIce,
    CloudLiquid,
    Microphysics1MParams,
    KesslerAcnv,
    TemperatureDependent,
    WithSupersaturation,
    SublimationOnly,
    CloudIceMelt,
    Homogeneous,
    Heterogeneous,
    HomogeneousAndHeterogeneous
using CloudMicrophysics.Parameters: Blk1MVelType, Blk1MVelTypeRain, Blk1MVelTypeSnow
using CloudMicrophysics.Parameters: AirProperties
# Two-moment parameters
using CloudMicrophysics.Parameters: SB2006, StokesRegimeVelType, SB2006VelType, Chen2022VelTypeRain
using CloudMicrophysics.Parameters: TerminalVelocityParams
# Aerosol activation parameters
using CloudMicrophysics.Parameters: AerosolActivationParameters
using CloudMicrophysics: AerosolModel as CMAM
# SpecialFunctions for error function
using SpecialFunctions: erf

using CloudMicrophysics.Microphysics1M:
    conv_q_lcl_to_q_rai,
    conv_q_icl_to_q_sno,
    conv_q_lcl_to_q_icl,
    accretion,
    accretion_rain_sink,
    accretion_snow_rain,
    terminal_velocity,
    get_n0,
    lambda_inverse

# Two-moment microphysics
using CloudMicrophysics: Microphysics2M as CM2
# Non-equilibrium cloud condensate terminal velocities
using CloudMicrophysics: MicrophysicsNonEq as CMNonEq

using Breeze.AtmosphereModels: AtmosphereModels,
    AbstractNumberConcentrationCategories,
    total_density,
    write_sedimentation_velocity!

using Breeze.Thermodynamics:
    MoistureMassFractions,
    with_moisture,
    temperature,
    density,
    air_pressure,
    PlanarLiquidSurface,
    PlanarIceSurface,
    saturation_vapor_pressure,
    saturation_vapor_pressure_log_slope,
    saturation_specific_humidity,
    supersaturation,
    liquid_latent_heat,
    ice_latent_heat,
    vapor_gas_constant,
    mixture_gas_constant,
    mixture_heat_capacity

using Breeze: Microphysics

using Breeze.Microphysics:
    center_field_tuple,
    BulkMicrophysics,
    WarmPhaseSaturationAdjustment,
    MixedPhaseSaturationAdjustment,
    AbstractCondensateFormation,
    ConstantRateCondensateFormation,
    NonEquilibriumCloudFormation,
    NumberConcentrationKernelFunction,
    condensation_rate,
    deposition_rate,
    thermodynamic_adjustment_factor,
    two_phase_adjustment_factors,
    implicit_condensation_rate,
    implicit_condensation_deposition_rates,
    adjust_thermodynamic_state,
    equilibrium_moisture_phase_fractions

using Breeze.Microphysics.PredictedParticleProperties: external_vapor_excess_forcing

using Breeze.Utils: TYPEDSIGNATURES_WITH_DEFAULTS, TYPEDSIGNATURES_WITH_DEFAULTS_NO_RETURN

using Oceananigans: Oceananigans, Center, Field
using Oceananigans.AbstractOperations: KernelFunctionOperation
using Oceananigans.Operators: ℑzᵃᵃᶜ
using Oceananigans.Utils: launch!
using KernelAbstractions: @kernel, @index
using Adapt: Adapt, adapt

include("cloud_microphysics_translations.jl")
include("sink_budgets.jl")
include("one_moment_microphysics.jl")
include("one_moment_helpers.jl")
include("two_moment_microphysics.jl")
include("two_moment_helpers.jl")

end # module BreezeCloudMicrophysicsExt
