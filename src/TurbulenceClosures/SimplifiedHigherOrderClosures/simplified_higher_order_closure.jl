"""
    SimplifiedHigherOrderClosure

The Simplified Higher-Order Closure of [Bogenschutz and Krueger (2013)](@cite Bogenschutz2013), as E3SM
implements it (`shoc.F90`, pinned at E3SM `ba53243f`), as a configuration of [`TKEBasedTurbulenceClosure`](@ref):
the TKE closure with SHOC's mixing length ([`BlendedMixingLength`](@ref)), SHOC's return-to-isotropy time scale
and diffusivities as stability functions ([`ColumnStabilityDamping`](@ref)) and a [`DoubleGaussian`](@ref)
subgrid distribution. A closure is a `SimplifiedHigherOrderClosure` when it has these three component types.

Differences from E3SM and combinations of coefficients that the closure cannot tell apart:

- The buoyancy production of the TKE is the downgradient flux `-Kᶜ N²` of the static stability (with the latent
  and surface parts of `AppliedFluxEnergetics`), not the buoyancy flux of the assumed PDF: the PDF's `w′θᵛ′` and
  `w′qˡ′`, from which E3SM takes the TKE budget, are not stored.
- The bounds of the assumed PDF are smooth ([`SmoothClipping`](@ref Breeze.TurbulenceClosures.SmoothClipping)) where
  E3SM takes a `min` and a `max`.
- The share of the skewness of `w` that `qᵗ` takes is a smooth function of the distance of the components, in place
  of a linear ramp between the normalized distances 0.2 and 0.4.
- The third moment of `w` saturates toward its bound along an odd quintic polynomial; E3SM sets it to 0.02 m³ s⁻³
  beyond the bound.
- The stratification number of the third moment saturates at half its first pole in stable air; E3SM does not bound it.
- The condensate of every parcel of a component is at most the mean water of the component; E3SM caps only the mean
  condensate of the component.
- The second moments that E3SM diagnoses from the surface fluxes are not used: the surface face takes the moments of
  the face above.
- The bounds of the return-to-isotropy time scale are smooth, and it is damped in unstable air too, where E3SM leaves
  it undamped. E3SM's diffusivities for a stable boundary layer over a cold surface are not included.
- The dissipation coefficients `ℂᴰ₁, …, ℂᴰ₅` enter only through one product,
  `𝕊ᴰ = ℂᴰ₁³ / ℂᴰ₂⁴ × (ℂᴰ₃ + ℂᴰ₄) / ℂᴰ₅`, and the mixing length coefficients `ℂˡ₁` and `ℂˡ₂` only through
  their ratio `ℂˡ₁ / ℂˡ₂`. Calibrating more than one coefficient of each group fits a single quantity.
"""
const SimplifiedHigherOrderClosure{TD} = TKEBasedTurbulenceClosure{TD, <:BlendedMixingLength, <:ColumnStabilityDamping,
                                                                   <:Any, <:Any, <:Any, <:DoubleGaussian} where TD

shoc_distribution(FT::DataType = Oceananigans.defaults.FloatType; kw...) =
    DoubleGaussian(FT; time_scale = ReturnToIsotropyTimeScale(),
                       second_moments = DowngradientSecondMoments(FT),
                       third_moment = AlgebraicThirdMoment(FT),
                       stratification_number_bound = RationalSaturatedStratificationNumber(FT),
                       skewness = PolynomialSaturatedSkewness(FT),
                       assumed_pdf = DoubleGaussianPDF(FT),
                       variance_transport = nothing,
                       variance_stability_functions = nothing,
                       kw...)
"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return a [`SimplifiedHigherOrderClosure`](@ref): a [`TKEBasedTurbulenceClosure`](@ref) with the components of
E3SM `shoc.F90` and its published coefficients.
"""
function SimplifiedHigherOrderClosure(time_discretization = VerticallyImplicitTimeDiscretization(),
                                      FT = Oceananigans.defaults.FloatType;
                                      mixing_length = BlendedMixingLength(FT),
                                      stability_functions = ColumnStabilityDamping(FT),
                                      static_stability = SaturationWeightedStaticStability(CondensateFluxFraction()),
                                      subgrid_distribution = shoc_distribution(FT),
                                      kw...)

    return TKEBasedTurbulenceClosure(time_discretization, FT; mixing_length, stability_functions, static_stability,
                                     subgrid_distribution, kw...)
end

SimplifiedHigherOrderClosure(FT::DataType; kw...) =
    SimplifiedHigherOrderClosure(VerticallyImplicitTimeDiscretization(), FT; kw...)

TurbulenceClosures.validate_moment_time_scale(::ColumnStabilityDamping, ::ReturnToIsotropyTimeScale) = nothing

function Base.summary(closure::SimplifiedHigherOrderClosure)
    TD = nameof(typeof(time_discretization(closure)))
    return string("SimplifiedHigherOrderClosure{$TD}")
end

static_stability_summary(static_stability) = summary(static_stability)
static_stability_summary(ss::SaturationWeightedStaticStability) = string(summary(ss), "(", sprint(show, ss.fraction), ")")

function Base.show(io::IO, closure::SimplifiedHigherOrderClosure)
    d = closure.subgrid_distribution
    print(io, summary(closure), '\n',
              "├── mixing_length: ", closure.mixing_length, '\n',
              "├── stability_functions: ", summary(closure.stability_functions), '\n')
    show_stability_function_lines(io, closure.stability_functions, "│   ")
    print(io, '\n',
              "├── static_stability: ", static_stability_summary(closure.static_stability), '\n',
              "├── subgrid_distribution: DoubleGaussian", '\n',
              "│   ├── time_scale: ", summary(d.time_scale), '\n',
              "│   ├── second_moments: ", summary(d.second_moments), '\n',
              "│   ├── third_moment: ", summary(d.third_moment), '\n',
              "│   ├── stratification_number_bound: ", summary(d.stratification_number_bound), '\n',
              "│   ├── skewness: ", summary(d.skewness), '\n',
              "│   └── assumed_pdf: ", summary(d.assumed_pdf), '\n')
    print(io, "└── minimum_tke: ", prettysummary(closure.minimum_tke))
    return nothing
end
