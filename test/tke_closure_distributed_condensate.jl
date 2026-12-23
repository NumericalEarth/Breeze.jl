include(joinpath(@__DIR__, "setup.jl"))

#####
##### The condensate the subgrid distribution of a TKE closure carries: `SchemeCondensate` and `CloudLiquidCondensate`
#####

using Breeze
using Breeze.Thermodynamics: MoistureMassFractions, mixture_heat_capacity, vapor_equivalent_heat_capacity, exner_exponent, absolute_zero_latent_heat
using Breeze.TurbulenceClosures: applied_flux_state, distributed_water, cloud_liquid_incrementᶜᶜᶠ, mean_potential_liquid
using CloudMicrophysics
using Oceananigans
using Oceananigans.TimeSteppers: update_state!
using Test

const BreezeCloudMicrophysicsExt = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)

condensate_column(f) = Array(interior(f))[1, 1, :]

function condensate_test_model(microphysics, distributed_condensate, FT; precipitation = false)
    grid = RectilinearGrid(CPU(), FT; size = 40, z = (0, 10000), topology = (Flat, Flat, Bounded))
    constants = ThermodynamicConstants(FT)
    reference_state = ReferenceState(grid, constants; base_pressure = 101500, potential_temperature = z -> 299 + 4.2e-3 * z)
    shoc = SimplifiedHigherOrderClosure(FT)
    subgrid_distribution = DoubleGaussian(FT; distributed_condensate)
    closure = TKEBasedTurbulenceClosure(FT; mixing_length = shoc.mixing_length, stability_functions = shoc.stability_functions,
                                        static_stability = shoc.static_stability, subgrid_distribution)
    model = AtmosphereModel(grid; dynamics = AnelasticDynamics(reference_state), thermodynamic_constants = constants,
                            microphysics, closure)
    set!(model; θ = z -> 299 + 4.2e-3 * z, qᵗ = z -> 0.026 * exp(-z / 2900), u = z -> 2e-3 * z, ρe = z -> 0.8 * exp(-z / 5000))
    if precipitation
        set!(model.microphysical_fields.ρqʳ, z -> 1000 < z < 5000 ? 6e-4 : 0)
        set!(model.microphysical_fields.ρqˢⁿ, z -> 5000 < z < 9000 ? 8e-4 : 0)
    end
    update_state!(model)
    return model
end

one_moment(FT) = BreezeCloudMicrophysicsExt.OneMomentCloudMicrophysics(FT;
    cloud_formation = SaturationAdjustment(FT; equilibrium = MixedPhaseEquilibrium(FT)))

warm_adjustment(FT) = SaturationAdjustment(FT; equilibrium = WarmPhaseEquilibrium())

@testset "CloudLiquidCondensate is SchemeCondensate without rain and ice [$microphysics, $FT]" for (microphysics, FT) in
        ((PredictedParticlePropertiesMicrophysics, Float64), (warm_adjustment, Float64), (warm_adjustment, Float32))
    models = map((SchemeCondensate(), CloudLiquidCondensate())) do condensate
        model = condensate_test_model(microphysics(FT), condensate, FT)
        foreach(_ -> time_step!(model, 5), 1:5)
        model
    end
    a, b = map(Oceananigans.prognostic_fields, models)
    @test maximum(condensate_column(models[1].closure_fields.Kᶜ)) > 0
    @test all(name -> isequal(condensate_column(a[name]), condensate_column(b[name])), keys(a))
end

@testset "CloudLiquidCondensate holds rain and ice under saturation adjustment [$FT]" for FT in (Float64, Float32)
    model = condensate_test_model(one_moment(FT), CloudLiquidCondensate(), FT; precipitation = true)
    grid = model.grid
    μ = model.microphysical_fields
    s = applied_flux_state(model)
    water = distributed_water(s, grid)
    values(x) = [x[1, 1, k] for k in 1:40]
    qᶜˡ, qᶜⁱ, qᵛ = condensate_column(μ.qᶜˡ), condensate_column(μ.qᶜⁱ), condensate_column(μ.qᵛ)
    @test maximum(qᶜˡ) > 1e-4 && maximum(qᶜⁱ) > 1e-5 && maximum(condensate_column(μ.qʳ)) > 1e-4
    @test values(water.qᵗ) ≈ qᵛ .+ qᶜˡ rtol = 10eps(FT)

    # The distributed θ carries the latent heat of the cloud liquid alone: ĉᵖ Π θ = cᵖᵐ T - ℒˡ₀ qᶜˡ
    constants = model.thermodynamic_constants
    T, p = condensate_column(model.temperature), condensate_column(model.dynamics.reference_state.pressure)
    q = MoistureMassFractions.(qᵛ, qᶜˡ .+ condensate_column(μ.qʳ), qᶜⁱ .+ condensate_column(μ.qˢⁿ))
    cᵖᵐ = mixture_heat_capacity.(q, Ref(constants))
    ĉᵖ = vapor_equivalent_heat_capacity.(q, Ref(constants))
    Π = [(p[k] / s.standard_pressure)^exner_exponent(s.exner_exponent, q[k], constants) for k in 1:40]
    ℒˡ₀ = absolute_zero_latent_heat(constants, constants.liquid)
    @test ĉᵖ .* Π .* values(water.θ) ≈ cᵖᵐ .* T .- ℒˡ₀ .* qᶜˡ rtol = 20eps(FT)
    @test !isapprox(values(water.θ), condensate_column(model.formulation.potential_temperature); rtol = 1e-4)

    # In mixed-phase cloud the vapor sits on the surface the distribution condenses over, so that the mean potential
    # liquid is the cloud liquid, and the cloud liquid weighs the buoyancy as liquid
    mixed = findall(k -> qᶜˡ[k] > 1e-6 && qᶜⁱ[k] > 1e-6, 1:40)
    @test length(mixed) ≥ 3
    potential_liquid = [mean_potential_liquid(water.thermodynamics, 1, 1, k, grid, s, water.θ[1, 1, k], water.qᵗ[1, 1, k]) for k in mixed]
    @test maximum(abs, potential_liquid .- qᶜˡ[mixed]) < 1e-3 * maximum(qᵛ[mixed])
    cloud = model.closure_fields.subgrid_cloud.cloud
    @test condensate_column(cloud.b_qᶜ) == condensate_column(cloud.b_qˡ)

    # The increment the mixing length of a closure reads is that of the cloud liquid
    @test [cloud_liquid_incrementᶜᶜᶠ(1, 1, k, grid, s) for k in 2:40] ≈ diff(qᶜˡ) rtol = 1e-5
end
