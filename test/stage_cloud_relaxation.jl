using Breeze, CloudMicrophysics, Test

using Breeze.Thermodynamics: MoistureMassFractions, LiquidIcePotentialTemperatureState, with_temperature, density,
                             saturation_specific_humidity, PlanarLiquidSurface, PlanarIceSurface
using Breeze.AtmosphereModels: StageStart
const CM = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)

# Exercise the same non-equilibrium cloud scheme and stage budget as the forward
# model. Start with no condensate or precipitation so the only source is vapor.
function parcel(FT, T, qᵛ, dt)
    c = ThermodynamicConstants(FT)
    categories = CM.one_moment_cloud_microphysics_categories(FT)
    cloud_formation = NonEquilibriumCloudFormation(nothing, categories.parameters.cloud.ice)
    scheme = CM.OneMomentCloudMicrophysics(FT; cloud_formation, categories)
    q = MoistureMassFractions(qᵛ, zero(FT), zero(FT))
    state = with_temperature(LiquidIcePotentialTemperatureState(zero(FT), q, FT(1e5), FT(90000)), T, c)
    ρ = density(state, c)
    micro = CM.MixedPhaseOneMomentState(ntuple(_ -> zero(FT), 5)...)
    sat = saturation_specific_humidity(T, ρ, c, T > FT(273.15) ? PlanarLiquidSurface() : PlanarIceSurface())
    cell(v) = fill(v, 1, 1, 1)
    fields = (; ρqᵛ=cell(ρ*qᵛ), ρqᶜˡ=cell(zero(FT)), ρqᶜⁱ=cell(zero(FT)), ρqʳ=cell(zero(FT)), ρqˢⁿ=cell(zero(FT)))
    stage = StageStart(fields, fields, false, dt)
    budget = CM.StageSinkBudget(1, 1, 1, map(zero, fields), stage, FT(10))
    G = CM.mpne1m_tendencies(scheme, ρ, micro, state, c, budget)
    after = qᵛ + dt * G.ρqᵛ / ρ
    return (; after, sat, G)
end

@testset "Mixed phase stage relaxation" begin
    for FT in (Float32, Float64), (temp, vapor) in ((280, 0.009), (268, 0.005), (250, 0.001))
        for dt in FT.((0.001, 10, 40, 60, 120, 240, 360))
            q = FT(vapor)
            after, sat, G = parcel(FT, FT(temp), q, dt)
            # The vapor left after a stage must stay above saturation at the
            # initial temperature. Latent warming raises the saturation value.
            @test sat <= after < q
            @test all(isfinite, G)
            @test abs(sum(G)) <= 10eps(FT) * maximum(abs, G)
            @test all(>=(0), (G.ρqᶜˡ, G.ρqᶜⁱ, G.ρqʳ, G.ρqˢⁿ))
        end
    end
end

@testset "Stage length and shared vapor reservoir" begin
    for FT in (Float32, Float64)
        function rates(dt, liquid, ice)
            stage = StageStart(nothing, nothing, false, FT(dt))
            budget = CM.StageSinkBudget(1, 1, 1, nothing, stage, FT(10))
            return CM.stage_cloud_rates(budget, FT(liquid), FT(ice), FT(10), FT(20))
        end
        for dt in (0, Inf, NaN)
            @test rates(dt, 2, 1) == (FT(2), FT(1))
        end
        @test rates(120, 0, 0) == (zero(FT), zero(FT))
        for dt in FT.((1e-5, 10, 120, 360))
            liquid, ice = rates(dt, 2, 1)
            @test liquid isa FT && ice isa FT
            @test liquid ≈ 2ice
            @test (liquid + ice) * dt ≈ -20 * expm1(-dt * FT(0.15))
            @test first(rates(dt, -2, 0)) * dt ≈ 20 * expm1(-dt / 10)
            @test last(rates(dt, 0, -1)) * dt ≈ 20 * expm1(-dt / 20)
        end
    end
end
