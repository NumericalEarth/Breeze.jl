"""
The components that only [`SimplifiedHigherOrderClosure`](@ref) has: its mixing length, and its return-to-isotropy time
scale and diffusivities as stability functions. Its subgrid distribution is the [`DoubleGaussian`](@ref) that other
configurations of [`TKEBasedTurbulenceClosure`](@ref) use too.
"""
module SimplifiedHigherOrderClosures

export SimplifiedHigherOrderClosure, BlendedMixingLength, ColumnStabilityDamping

using Adapt: Adapt
using DocStringExtensions: TYPEDEF
using KernelAbstractions: @kernel, @index

using Oceananigans: Oceananigans
using Oceananigans.Fields: Field, ZFaceField
using Oceananigans.Grids: AbstractGrid, Center, Flat
using Oceananigans.Operators: Δxᶜᶜᶜ, Δyᶜᶜᶜ, Δzᶜᶜᶜ, ℑzᵃᵃᶠ
using Oceananigans.TimeSteppers: time_discretization
using Oceananigans.TurbulenceClosures: VerticallyImplicitTimeDiscretization, getclosure,
                                         height_above_bottomᶜᶜᶜ, height_above_bottomᶜᶜᶠ
using Oceananigans.TurbulenceClosures.TKEBasedVerticalDiffusivities: turbulent_velocityᶜᶜᶜ, ℑbzᵃᵃᶜ
using Oceananigans.Utils: launch!, prettysummary

using Breeze.AtmosphereModels: dynamics_pressure
using Breeze.Utils: TYPEDSIGNATURES_WITH_DEFAULTS
using ..TurbulenceClosures: TurbulenceClosures, AbstractMixingLength, AlgebraicThirdMoment, CondensateFluxFraction,
                            DoubleGaussian, DoubleGaussianPDF, DowngradientSecondMoments, MeanLiquidStratification,
                            PerColumnCoefficient, PolynomialSaturatedSkewness, RationalSaturatedStratificationNumber,
                            ReturnToIsotropyTimeScale, SaturationWeightedStaticStability, TKEBasedTurbulenceClosure,
                            column_kernel_parameters, component_from_keywords, face_valueᶜᶜᶠ, grid_float_type,
                            launch_shear_production_heating!, map_scalars, show_stability_function_lines

include("blended_mixing_length.jl")
include("column_stability_damping.jl")
include("simplified_higher_order_closure.jl")

end # module SimplifiedHigherOrderClosures
