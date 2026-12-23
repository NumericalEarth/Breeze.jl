include(joinpath(@__DIR__, "setup.jl"))

#####
##### The condensate the subgrid distribution of a TKE closure carries: `SchemeCondensate` and `CloudCondensate`
#####

using Breeze
using Breeze.Thermodynamics: MoistureMassFractions, mixture_heat_capacity, vapor_equivalent_heat_capacity, exner_exponent, absolute_zero_latent_heat
using Breeze.TurbulenceClosures: applied_flux_state, distributed_water, cloud_condensate_incrementᶜᶜᶠ, mean_potential_liquid
using CloudMicrophysics
using Oceananigans
using Oceananigans.TimeSteppers: update_state!
using Test

const BreezeCloudMicrophysicsExt = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)

condensate_column(f) = Array(interior(f))[1, 1, :]

function condensate_test_model(microphysics, distributed_condensate, FT; precipitation = false, ice_cloud = false)
    grid = RectilinearGrid(CPU(), FT; size = 40, z = (0, ice_cloud ? 14000 : 10000), topology = (Flat, Flat, Bounded))
    constants = ThermodynamicConstants(FT)
    reference_state = ReferenceState(grid, constants; base_pressure = 101500, potential_temperature = z -> 299 + 4.2e-3 * z)
    shoc = SimplifiedHigherOrderClosure(FT)
    subgrid_distribution = DoubleGaussian(FT; distributed_condensate)
    closure = TKEBasedTurbulenceClosure(FT; mixing_length = shoc.mixing_length, stability_functions = shoc.stability_functions,
                                        static_stability = shoc.static_stability, subgrid_distribution)
    model = AtmosphereModel(grid; dynamics = AnelasticDynamics(reference_state), thermodynamic_constants = constants,
                            microphysics, closure)
    # At a given θˡⁱ precipitation warms the column by its latent heat: more water keeps the cloud
    qᵗ₀ = precipitation ? 0.034 : 0.026
    qᵗ = ice_cloud ? (z -> 12300 < z < 13500 ? 8e-4 : 1e-5) : (z -> qᵗ₀ * exp(-z / 3500))
    set!(model; θ = z -> 299 + 4.2e-3 * z, qᵗ, u = z -> 2e-3 * z, ρe = z -> 0.8 * exp(-z / 5000))
    if precipitation
        set!(model.microphysical_fields.ρqʳ, z -> 1000 < z < 5000 ? 6e-4 : 0)
        set!(model.microphysical_fields.ρqˢⁿ, z -> z > 5000 ? 8e-4 : 0)
    end
    update_state!(model)
    return model
end

one_moment(FT) = BreezeCloudMicrophysicsExt.OneMomentCloudMicrophysics(FT;
    cloud_formation = SaturationAdjustment(FT; equilibrium = MixedPhaseEquilibrium(FT)))

warm_adjustment(FT) = SaturationAdjustment(FT; equilibrium = WarmPhaseEquilibrium())

@testset "CloudCondensate is SchemeCondensate without precipitation [$microphysics, $FT]" for (microphysics, FT) in
        ((PredictedParticlePropertiesMicrophysics, Float64), (warm_adjustment, Float64), (warm_adjustment, Float32))
    models = map((SchemeCondensate(), CloudCondensate())) do condensate
        model = condensate_test_model(microphysics(FT), condensate, FT)
        foreach(_ -> time_step!(model, 5), 1:5)
        model
    end
    a, b = map(Oceananigans.prognostic_fields, models)
    @test maximum(condensate_column(models[1].closure_fields.Kᶜ)) > 0
    @test all(name -> isequal(condensate_column(a[name]), condensate_column(b[name])), keys(a))
end

@testset "CloudCondensate is SchemeCondensate in mixed-phase and all-ice cloud without precipitation [ice_cloud = $ice_cloud, $FT]" for
        FT in (Float64, Float32), ice_cloud in (false, true)
    mixed_adjustment = SaturationAdjustment(FT; equilibrium = MixedPhaseEquilibrium(FT))
    models = map((SchemeCondensate(), CloudCondensate())) do condensate
        model = condensate_test_model(mixed_adjustment, condensate, FT; ice_cloud)
        foreach(_ -> time_step!(model, 5), 1:5)
        model
    end
    a, b = map(Oceananigans.prognostic_fields, models)
    @test maximum(condensate_column(models[1].microphysical_fields.qⁱ)) > 1e-4
    @test (maximum(condensate_column(models[1].microphysical_fields.qˡ)) == 0) == ice_cloud
    @test maximum(condensate_column(models[1].closure_fields.Kᶜ)) > 0
    @test all(name -> isequal(condensate_column(a[name]), condensate_column(b[name])), keys(a))
end

@testset "CloudCondensate holds rain and snow under saturation adjustment [ice_cloud = $ice_cloud, $FT]" for
        FT in (Float64, Float32), ice_cloud in (false, true)
    model = condensate_test_model(one_moment(FT), CloudCondensate(), FT; precipitation = true, ice_cloud)
    grid = model.grid
    μ = model.microphysical_fields
    s = applied_flux_state(model)
    water = distributed_water(s, grid)
    values(x) = [x[1, 1, k] for k in 1:40]
    qᶜˡ, qᶜⁱ, qᵛ = condensate_column(μ.qᶜˡ), condensate_column(μ.qᶜⁱ), condensate_column(μ.qᵛ)
    qᶜ = qᶜˡ .+ qᶜⁱ
    @test maximum(qᶜⁱ) > 1e-5 && (ice_cloud ? maximum(qᶜˡ) == 0 : maximum(qᶜˡ) > 1e-4) && maximum(condensate_column(μ.qˢⁿ)) > 1e-4
    @test values(water.qᵗ) ≈ qᵛ .+ qᶜ rtol = 10eps(FT)

    # The distributed θ carries the latent heat of the cloud alone: ĉᵖ Π θ = cᵖᵐ T - ℒˡ₀ qᶜˡ - ℒⁱ₀ qᶜⁱ
    constants = model.thermodynamic_constants
    T, p = condensate_column(model.temperature), condensate_column(model.dynamics.reference_state.pressure)
    q = MoistureMassFractions.(qᵛ, qᶜˡ .+ condensate_column(μ.qʳ), qᶜⁱ .+ condensate_column(μ.qˢⁿ))
    cᵖᵐ = mixture_heat_capacity.(q, Ref(constants))
    ĉᵖ = vapor_equivalent_heat_capacity.(q, Ref(constants))
    Π = [(p[k] / s.standard_pressure)^exner_exponent(s.exner_exponent, q[k], constants) for k in 1:40]
    ℒˡ₀ = absolute_zero_latent_heat(constants, constants.liquid)
    ℒⁱ₀ = absolute_zero_latent_heat(constants, constants.ice)
    @test ĉᵖ .* Π .* values(water.θ) ≈ cᵖᵐ .* T .- ℒˡ₀ .* qᶜˡ .- ℒⁱ₀ .* qᶜⁱ rtol = 20eps(FT)
    @test !isapprox(values(water.θ), condensate_column(model.formulation.potential_temperature); rtol = 1e-4)

    # The vapor in cloud sits on the surface the distribution condenses over, in liquid, mixed-phase and all-ice cloud,
    # so that the mean potential condensate is the whole cloud
    cloudy = findall(>(1e-6), qᶜ)
    @test length(cloudy) ≥ 3
    potential = [mean_potential_liquid(water.thermodynamics, 1, 1, k, grid, s, water.θ[1, 1, k], water.qᵗ[1, 1, k]) for k in cloudy]
    @test maximum(abs, potential .- qᶜ[cloudy]) < 1e-3 * maximum(qᵛ[cloudy])

    # The increment the mixing length of a closure reads is that of the cloud
    @test [cloud_condensate_incrementᶜᶜᶠ(1, 1, k, grid, s) for k in 2:40] ≈ diff(qᶜ) rtol = 1e-5
end
