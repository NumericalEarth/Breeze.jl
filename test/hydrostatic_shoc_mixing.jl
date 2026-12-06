using Breeze
using Oceananigans
using Test

include("hydrostatic_moist_utils.jl")

using Oceananigans.TimeSteppers: update_state!
using Breeze.HydrostaticMoistTurbulence: MoistTurbulentMixing, moist_turbulent_mixing_step!
using Breeze.TurbulenceClosures: SimplifiedHigherOrderClosure, MoistStaticStability

#####
##### SimplifiedHigherOrderClosure as the vertical mixing of moist `HydrostaticDynamics`
##### (`MoistTurbulentMixing`), in the heights of the column. Single columns, Float64, CPU.
#####

using Breeze.PressureLevelDiscretization: PressureLevelVerticalDiscretization
using Breeze.Microphysics: MixedPhaseEquilibrium

# A moist column on a PressureLevelGrid, as the hydrostatic AMIP configuration, nearly saturated in
# its lower half so that the subgrid distribution forms partial clouds, with a sheared wind and
# turbulent kinetic energy
function shoc_column(microphysics; Nz = 24, top_pressure = 2e4, p₀ = 1e5, e = 0.5)
    η = range(1, top_pressure / p₀, length = Nz + 1)
    B = [max(0, (x - 0.4) / 0.6) for x in η]
    A = [x * p₀ - b * p₀ for (x, b) in zip(η, B)]
    A[1] = 0; B[1] = 1; B[end] = 0; A[end] = top_pressure
    grid = RectilinearGrid(CPU(), Float64; size=Nz, x=0, y=0, z = PressureLevelVerticalDiscretization(A, B),
                           topology=(Flat, Flat, Bounded))
    model = AtmosphereModel(grid; dynamics = HydrostaticDynamics(), microphysics, tracers = :ρe,
                            formulation = moist_formulation(), momentum_advection = VectorInvariant())
    set!(model; pˢ = p₀, θ = z -> 290 + 4e-3 * z, qᵗ = z -> 0.0115 * exp(-z / 2200), u = z -> 2 + 4e-3 * z)
    ρ = Array(interior(model.dynamics.density))
    interior(model.tracers.ρe) .= ρ .* e
    update_state!(model; compute_tendencies=false)
    return model
end

microphysics_cases = (("0M mixed phase", () -> Breeze.Microphysics.InstantaneousPrecipitation(Float64; equilibrium = MixedPhaseEquilibrium(Float64))),
                      ("1M mixed phase", () -> mixed_phase_microphysics()))

@testset "SimplifiedHigherOrderClosure on moist HydrostaticDynamics" begin
    for (name, microphysics) in microphysics_cases
        @testset "Mixing and subgrid cloud [$name]" begin
            model = shoc_column(microphysics())
            mixing = MoistTurbulentMixing(model; closure = SimplifiedHigherOrderClosure(Float64))
            @test mixing.closure.static_stability isa MoistStaticStability
            @test !isnothing(mixing.closure_fields.subgrid_cloud)
            W⁰ = sum(column_water(model))
            for _ in 1:20
                moist_turbulent_mixing_step!(mixing, model, 600.0)
            end
            K = Array(interior(mixing.closure_fields.Kᶜ))
            cl = mixing.closure_fields.subgrid_cloud.cloud
            aᶜ = Array(interior(cl.aᶜ)); qˡ = Array(interior(cl.qˡ)); qˡ′² = Array(interior(cl.qˡ′²))
            @info name maximum(K) extrema(aᶜ) maximum(qˡ) maximum(qˡ′²)
            @test all(isfinite, K) && all(≥(0), K) && maximum(K) > 0
            @test all(isfinite, aᶜ) && all(a -> 0 ≤ a ≤ 1, aᶜ)
            @test all(isfinite, qˡ) && all(≥(0), qˡ)
            @test all(isfinite, qˡ′²) && all(≥(0), qˡ′²)
            @test all(isfinite, Array(interior(model.tracers.ρe)))
            @test isapprox(sum(column_water(model)), W⁰; rtol=1e-10)
        end
    end
end

#####
##### Calibrated coefficients, and P3's link to the statistics of the mixing
#####

using Breeze.TurbulenceClosures: calibrated_simplified_higher_order_closure, CALIBRATED_SHOC_COEFFICIENTS, closure_parameters,
                                 LinkedClosureStatistics, link_closure!, TurbulenceClosureStatistics
using Breeze.AtmosphereModels: supersaturation_closure
using Adapt: adapt

@testset "Calibrated SimplifiedHigherOrderClosure" begin
    closure = calibrated_simplified_higher_order_closure(Float64)
    @test closure isa SimplifiedHigherOrderClosure
    parameters = closure_parameters(closure)
    @test issubset(keys(CALIBRATED_SHOC_COEFFICIENTS), keys(parameters))
    @test all(name -> parameters[name] == CALIBRATED_SHOC_COEFFICIENTS[name], keys(CALIBRATED_SHOC_COEFFICIENTS))
    @test parameters.ℂᴰ₂ ≈ 1.5284960607958198 * parameters.ℂᴰ₁
    # The published defaults stay the default
    @test closure_parameters(SimplifiedHigherOrderClosure(Float64)).ℂˡ₄ != parameters.ℂˡ₄
end

@testset "Statistics of a linked closure" begin
    statistics = LinkedClosureStatistics()
    @test supersaturation_closure(statistics, nothing) == (nothing, nothing)
    @test adapt(Array, statistics) === TurbulenceClosureStatistics()

    microphysics = (; condensation = (; statistics))
    model = shoc_column(mixed_phase_microphysics())
    mixing = MoistTurbulentMixing(model; closure = SimplifiedHigherOrderClosure(Float64))
    Breeze.HydrostaticMoistTurbulence.link_condensation_statistics!(microphysics, mixing.closure, mixing.closure_fields)
    closure, closure_fields = supersaturation_closure(statistics, model)
    @test closure === mixing.closure
    @test closure_fields === mixing.closure_fields
    # The model's own statistics source reads the model's closure
    @test supersaturation_closure(TurbulenceClosureStatistics(), model) == (model.closure, model.closure_fields)
end

@testset "P3 condensation from the statistics of the hydrostatic SHOC" begin
    P3PP = Breeze.Microphysics.PredictedParticleProperties
    statistics = LinkedClosureStatistics()
    microphysics = P3PP.PredictedParticlePropertiesMicrophysics(Float64; condensation = P3PP.SubgridCondensation(statistics))
    model = shoc_column(microphysics)
    mixing = MoistTurbulentMixing(model; closure = calibrated_simplified_higher_order_closure(Float64))
    closure, closure_fields = supersaturation_closure(model.microphysics.condensation.statistics, model)
    @test closure_fields === mixing.closure_fields
    W⁰ = sum(column_water(model))
    for _ in 1:6
        time_step!(model, 300.0)
        moist_turbulent_mixing_step!(mixing, model, 300.0)
    end
    # The statistics P3 reads are SHOC's: a spread where the distribution holds cloud
    fields = P3PP.subgrid_supersaturation_fields(model.microphysics.condensation, model)
    @test fields[2] === mixing.closure_fields
    σ = [Breeze.AtmosphereModels.supersaturation_statistics(model.microphysics.condensation.statistics, 1, 1, k, model.grid, fields...).σ
         for k in 1:size(model.grid, 3)]
    @info "P3 + SHOC" maximum(σ) extrema(Array(interior(mixing.closure_fields.subgrid_cloud.cloud.aᶜ))) maximum(Array(interior(model.microphysical_fields.ρqᶜˡ)))
    σ = map(s -> maximum(s), σ)   # the largest spread of the components of each cell
    @test all(isfinite, σ) && maximum(σ) > 0
    @test all(name -> all(isfinite, Array(interior(model.microphysical_fields[name]))), keys(model.microphysical_fields))
    @test all(isfinite, Array(interior(model.tracers.ρe)))
    @test sum(column_water(model)) > 0.5W⁰
end
