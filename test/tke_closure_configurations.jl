include(joinpath(@__DIR__, "setup.jl"))

#####
##### The calibrated configurations of TKEBasedTurbulenceClosure: the defaults (the updated TKE closure) and
##### SimplifiedHigherOrderClosure, with P3 condensing from the closure's distribution
#####

using Breeze
using Breeze.Microphysics.PredictedParticleProperties: SubgridCondensation, AllProcesses
using Oceananigans
using Oceananigans.BoundaryConditions: ImpenetrableBoundaryCondition
using Test

column_values(f) = Array(interior(f))[1, 1, :]

# A trade-cumulus column: a mixed layer, a conditionally unstable cloud layer and an inversion, with surface fluxes
function trade_cumulus_column(closure; FT = Float64, processes = AllProcesses())
    grid = RectilinearGrid(default_arch, FT; size = 32, z = (0, 2400), topology = (Flat, Flat, Bounded))
    constants = ThermodynamicConstants(FT)
    reference_state = ReferenceState(grid, constants; base_pressure = 101500, potential_temperature = 299)
    condensation = SubgridCondensation(TurbulenceClosureStatistics(); processes)
    microphysics = PredictedParticlePropertiesMicrophysics(FT; thermodynamic_constants = constants, condensation,
                                                           precipitation_boundary_condition = ImpenetrableBoundaryCondition())
    flux(J) = FieldBoundaryConditions(bottom = FluxBoundaryCondition(FT(J)))
    boundary_conditions = (ρθ = flux(1.17 * 8e-3), ρqᵗ = flux(1.17 * 5.2e-5), ρu = flux(1.17 * 0.08), ρv = flux(0))
    model = AtmosphereModel(grid; dynamics = AnelasticDynamics(reference_state), thermodynamic_constants = constants,
                            microphysics, closure, boundary_conditions)
    θ₀(z) = z < 520 ? 298.7 : z < 1480 ? 298.7 + (z - 520) * 3.7 / 960 : 302.4 + (z - 1480) * 5.8 / 520
    qᵗ₀(z) = 1e-3 * (z < 520 ? 17.0 - z * 0.7 / 520 : z < 1480 ? 16.3 - (z - 520) * 5.6 / 960 : max(4.2, 10.7 - (z - 1480) * 6.5 / 520))
    set!(model; θ = θ₀, qᵗ = qᵗ₀, u = z -> -8.75 + 1.8e-3 * max(z - 700, 0), ρe = z -> 1.17 * 0.6 * exp(-z / 500))
    return model
end

@testset "The constructors' defaults are the calibrated configurations" begin
    closure = TKEBasedTurbulenceClosure()
    d = closure.subgrid_distribution
    @test closure.mixing_length isa GradientLimitedMixingLength
    @test closure.stability_functions isa TurbulentRichardsonStabilityFunction
    @test closure.static_stability isa SaturationWeightedStaticStability
    @test closure.static_stability.fraction.stratification isa LatentStratification
    @test d isa DoubleGaussian
    @test d.time_scale isa DissipationTimeScale
    @test d.third_moment isa TKEBudgetThirdMoment
    @test d.assumed_pdf isa DoubleGaussianPDF
    @test d.variance_transport isa ScalarVarianceTransport
    @test d.variance_stability_functions isa VarianceStabilityFunctions
    @test !(closure isa SimplifiedHigherOrderClosure)
    @test isbits(closure)

    shoc = SimplifiedHigherOrderClosure()
    @test shoc isa SimplifiedHigherOrderClosure && SHOC === SimplifiedHigherOrderClosure
    @test shoc.mixing_length isa BlendedMixingLength
    @test shoc.stability_functions isa ColumnStabilityDamping
    @test shoc.static_stability.fraction.stratification isa MeanLiquidStratification
    s = shoc.subgrid_distribution
    @test s.time_scale isa ReturnToIsotropyTimeScale
    @test s.third_moment isa AlgebraicThirdMoment
    @test s.assumed_pdf isa DoubleGaussianPDF
    @test isnothing(s.variance_transport) && isnothing(s.variance_stability_functions)
    @test isbits(shoc)

    # The published coefficients of shoc.F90
    p = closure_parameters(shoc)
    @test p.ℂᶜ == 0.1 && p.ℂᵘ == 0.1 && p.ℂᴾ == 0.1
    @test p.ℂˡ₁ == 0.5 && p.ℂˡ₅ == 400
    @test p.ℂʷ₂ == 7 && p.ℂᵍ₁ == 0.4

    # with_parameters replaces the coefficients and keeps the configuration and the float type
    for c in (closure, shoc)
        names = keys(closure_parameters(c))
        rebuilt = with_parameters(c; NamedTuple{(names[1],)}((0.3,))...)
        @test typeof(rebuilt) == typeof(c)
        @test closure_parameters(rebuilt)[names[1]] == 0.3
        @test with_parameters(c) === c
        @test_throws ArgumentError with_parameters(c; ℂ_not_a_coefficient = 1)
    end
    @test closure_parameters(TKEBasedTurbulenceClosure(Float32)) == map(Float32, closure_parameters(closure))
    @test summary(shoc) == "SimplifiedHigherOrderClosure{VerticallyImplicitTimeDiscretization}"
    @test startswith(sprint(show, closure), "TKEBasedTurbulenceClosure{VerticallyImplicitTimeDiscretization}")
end

# One short column of each calibrated configuration: finite, realizable, and the same as when it was calibrated
# Σ e (m² s⁻²), the largest cloud fraction and Σ ρqᶜˡ (kg m⁻³) after 20 minutes, with the P3 vapor limited by the
# vapor and activation a channel of the implicit liquid relaxation (#1243); at the calibrated commit they were
# (2.825995495882156, 0.0041570081060038, 1.5924532691005748e-7), (0.9032918412584622, 9.494176956646707e-9,
# 5.3137606541913e-8) and (2.6726511998460794, 2.198283854539088e-6, 5.3802022565686416e-8). With the stable buoyancy
# conversion of a stage at the TKE of its backward Euler step (the diffusivity of stable faces and the sink of the
# TKE), instead of explicitly after the solves, they changed from (2.825963802259923, 0.004182943511429558,
# 1.432466647025727e-7), (0.9032893275518391, 9.502628905822751e-9, 5.302631977382515e-8) and (2.672646925418039,
# 2.1946753945856037e-6, 5.36897298882235e-8): at Δt = 3 s both discretizations give Σ e = 2.8225 ± 0.0002. With the
# TKE solved first in a stage, the other prognostics at the diffusivities of the solved TKE, and without the heating
# budget flux, they changed from (2.82774150186081, 0.002288595750406443, 7.904267317341452e-8), (0.9254162810579071,
# 1.452924043674938e-8, 5.50401985614727e-8) and (2.724469853476356, 5.856246115740249e-6, 5.6039271275999777e-8); at
# Δt = 3 s they are (2.8209807258378303, 0.004201932958974916, 1.0908744678021714e-7), (0.8918802419719336,
# 4.759229398053393e-9, 4.8270203103358266e-8) and (2.661983793147742, 1.821442052351371e-6, 4.8788687198535176e-8).
# With the buoyancy flux of the distribution (the condensate flux fraction of the saturation excess of its components,
# evaluated on the diffusivities of the applied fluxes, as the whole condensate flux) and the unequal-width
# `DoubleGaussianPDF` in the TKE closure, they changed from (2.8253869543745647, 0.0025427702820857946,
# 7.44509001878309e-8), (0.9140898212065207, 1.0350123369493408e-8, 5.3853678163244395e-8) and (2.6969522241754125,
# 3.0708513342878036e-6, 5.4701786625262e-8)
const REGRESSION = Dict("TKEBasedTurbulenceClosure" => (2.8268385364333044, 0.01165986294214386, 1.142383392827956e-6),
                        "SimplifiedHigherOrderClosure" => (0.9137447252334304, 2.416532337801701e-8, 6.090284401045138e-8),
                        "SimplifiedHigherOrderClosure with ℂᴾ = 1" => (2.6965712370489165, 9.319532154160442e-6, 6.19530403630361e-8))

configurations = (("TKEBasedTurbulenceClosure", TKEBasedTurbulenceClosure(), AllProcesses()),
                  ("SimplifiedHigherOrderClosure", SimplifiedHigherOrderClosure(), Breeze.Microphysics.PredictedParticleProperties.CloudCondensationOnly()),
                  ("SimplifiedHigherOrderClosure with ℂᴾ = 1", with_parameters(SimplifiedHigherOrderClosure(); ℂᴾ = 1.0),
                   Breeze.Microphysics.PredictedParticleProperties.CloudCondensationOnly()))

@testset "A trade-cumulus column [$label]" for (label, closure, processes) in configurations
    model = trade_cumulus_column(closure; processes)
    for _ in 1:40
        time_step!(model, 30)
    end
    ρ = column_values(model.dynamics.reference_state.density)
    e = column_values(model.tracers.ρe) ./ ρ
    cloud = model.closure_fields.subgrid_cloud.cloud
    fields = Oceananigans.prognostic_fields(model)
    @test all(name -> all(isfinite, interior(fields[name])), keys(fields))
    @test minimum(e) > -1e-6 && maximum(e) > 0.05
    @test all(a -> 0 ≤ a ≤ 1, column_values(cloud.aᶜ))
    @test all(≥(0), column_values(model.microphysical_fields.ρqᶜˡ))
    @test all(≥(0), column_values(model.closure_fields.Kᶜ))
    regression = (sum(e), maximum(column_values(cloud.aᶜ)), sum(column_values(model.microphysical_fields.ρqᶜˡ)))
    @test all(isapprox.(regression, REGRESSION[label]; rtol = 1e-6))
end
