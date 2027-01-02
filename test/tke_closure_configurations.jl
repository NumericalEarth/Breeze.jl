include(joinpath(@__DIR__, "setup.jl"))

#####
##### The configurations of TKEBasedTurbulenceClosure: its defaults and SimplifiedHigherOrderClosure, with P3
##### condensing from the closure's distribution
#####

using Breeze
using Breeze.AtmosphereModels: PrescribedStatistics
using Breeze.TurbulenceClosures
using Breeze.TurbulenceClosures.SimplifiedHigherOrderClosures: shoc_distribution
using CloudMicrophysics
using GPUArraysCore: @allowscalar
using Breeze.Microphysics.PredictedParticleProperties: SubgridCondensation, AllProcesses, CloudCondensationOnly
using Oceananigans
using Oceananigans.Architectures: on_architecture
using Oceananigans.Grids: topology
using Oceananigans.BoundaryConditions: ImpenetrableBoundaryCondition
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid, GridFittedBottom
using Oceananigans.TurbulenceClosures: ExplicitTimeDiscretization
using Test

column_values(f) = Array(interior(f))[1, 1, :]

# A trade-cumulus column: a mixed layer, a conditionally unstable cloud layer and an inversion, with surface fluxes
function trade_cumulus_column(closure; FT = Float64, processes = AllProcesses(), timestepper = :SSPRungeKutta3, microphysics = nothing,
                              grid = RectilinearGrid(default_arch, FT; size = 32, z = (0, 2400), topology = (Flat, Flat, Bounded)))
    constants = ThermodynamicConstants(FT)
    reference_state = ReferenceState(grid, constants; base_pressure = 101500, potential_temperature = 299)
    condensation = SubgridCondensation(TurbulenceClosureStatistics(); processes)
    P3 = PredictedParticlePropertiesMicrophysics(FT; thermodynamic_constants = constants, condensation,
                                                 precipitation_boundary_condition = ImpenetrableBoundaryCondition())
    microphysics = something(microphysics, P3)
    flux(J) = FieldBoundaryConditions(bottom = FluxBoundaryCondition(FT(J)))
    boundary_conditions = (ρθ = flux(1.17 * 8e-3), ρqᵗ = flux(1.17 * 5.2e-5), ρu = flux(1.17 * 0.08), ρv = flux(0))
    model = AtmosphereModel(grid; dynamics = AnelasticDynamics(reference_state), thermodynamic_constants = constants,
                            microphysics, closure, boundary_conditions, timestepper)
    θ₀(z) = z < 520 ? 298.7 : z < 1480 ? 298.7 + (z - 520) * 3.7 / 960 : 302.4 + (z - 1480) * 5.8 / 520
    qᵗ₀(z) = 1e-3 * (z < 520 ? 17.0 - z * 0.7 / 520 : z < 1480 ? 16.3 - (z - 520) * 5.6 / 960 : max(4.2, 10.7 - (z - 1480) * 6.5 / 520))
    of_height(f) = topology(model.grid, 1) === Flat ? f : (x, y, z) -> f(z)
    set!(model; θ = of_height(θ₀), qᵗ = of_height(qᵗ₀), u = of_height(z -> -8.75 + 1.8e-3 * max(z - 700, 0)),
                ρe = of_height(z -> 1.17 * 0.6 * exp(-z / 500)))
    return model
end

@testset "The components of a closure with a distribution" begin
    # A distribution brings the saturation-weighted static stability of its condensate flux fraction, and the moments'
    # time scale is that of the stability functions
    closure = TKEBasedTurbulenceClosure(; subgrid_distribution = DoubleGaussian(), stability_functions = ColumnStabilityDamping())
    @test closure.static_stability isa SaturationWeightedStaticStability
    @test_throws ArgumentError SimplifiedHigherOrderClosure(stability_functions = ConstantStabilityFunctions())

    # The closure distributes the vapor and cloud liquid of P3, which condense over liquid; P3's ice is not distributed
    model = trade_cumulus_column(SimplifiedHigherOrderClosure())
    @test Breeze.TurbulenceClosures.applied_flux_state(model).phase_equilibrium === WarmPhaseEquilibrium()

    # The published coefficients of shoc.F90
    p = closure_parameters(SimplifiedHigherOrderClosure())
    @test p.ℂᶜ == 0.1 && p.ℂᵘ == 0.1 && p.ℂᴾ == 0.1
    @test p.ℂˡ₁ == 0.5 && p.ℂˡ₅ == 400
    @test p.ℂʷ₂ == 7 && p.ℂᵍ₁ == 0.4
end

@testset "with_parameters replaces coefficients only" begin
    for closure in (TKEBasedTurbulenceClosure(), SimplifiedHigherOrderClosure())
        name = first(keys(closure_parameters(closure)))
        rebuilt = with_parameters(closure; NamedTuple{(name,)}((0.3,))...)
        @test typeof(rebuilt) == typeof(closure)
        @test closure_parameters(rebuilt) == merge(closure_parameters(closure), NamedTuple{(name,)}((0.3,)))
        @test with_parameters(closure) === closure
        @test_throws ArgumentError with_parameters(closure; ℂ_not_a_coefficient = 1)
    end
end

@testset "Printing of a closure with a distribution and of its components" begin
    shoc = SimplifiedHigherOrderClosure(Float64)
    @test summary(shoc) == "SimplifiedHigherOrderClosure{VerticallyImplicitTimeDiscretization}"
    @test all(line -> occursin(line, sprint(show, shoc)), ("BlendedMixingLength{Float64}", "ℂᴾ: 0.1", "DoubleGaussianPDF"))
    @test summary(DoubleGaussian()) == "DoubleGaussian(DoubleGaussianPDF, third moment: AlgebraicThirdMoment)"
    @test sprint(show, ReturnToIsotropyTimeScale()) == "ReturnToIsotropyTimeScale()"
    @test occursin("width = 0.01", sprint(show, Breeze.TurbulenceClosures.SmoothClipping(Float64)))
    @test sprint(show, PerColumnCoefficient(zeros(2, 3))) == "PerColumnCoefficient of 2×3 Matrix{Float64}"
end

@testset "A subgrid distribution on an immersed grid is an error" begin
    grid = RectilinearGrid(default_arch; size = (4, 4), x = (0, 4000), z = (0, 1000), topology = (Periodic, Flat, Bounded))
    immersed_grid = ImmersedBoundaryGrid(grid, GridFittedBottom(x -> 300))
    dynamics = AnelasticDynamics(ReferenceState(immersed_grid, ThermodynamicConstants()))
    @test_throws "terrain-following grid" AtmosphereModel(immersed_grid; dynamics, closure = SimplifiedHigherOrderClosure())
    @test_throws ArgumentError AtmosphereModel(immersed_grid; dynamics, closure = (SmagorinskyLilly(), SimplifiedHigherOrderClosure()))
    @test AtmosphereModel(immersed_grid; dynamics, closure = TKEBasedTurbulenceClosure()) isa AtmosphereModel
end

@testset "A subgrid distribution without prognostic momentum is an error" begin
    grid = RectilinearGrid(default_arch; size = 4, z = (0, 1000), topology = (Flat, Flat, Bounded))
    dynamics = PrescribedDynamics(ReferenceState(grid, ThermodynamicConstants()))
    shoc = SimplifiedHigherOrderClosure()
    @test_throws "prognostic momentum" AtmosphereModel(grid; dynamics, closure = shoc)
    @test_throws ArgumentError AtmosphereModel(grid; dynamics, closure = (SmagorinskyLilly(), shoc))
    @test AtmosphereModel(grid; dynamics, closure = TKEBasedTurbulenceClosure()) isa AtmosphereModel
end

@testset "A boundary condition of its own keeps the diffusivity of the TKE apart" begin
    grid = RectilinearGrid(default_arch; size = (4, 4), x = (0, 1), z = (0, 1), topology = (Bounded, Flat, Bounded))
    west(value) = FieldBoundaryConditions(grid, (Center(), Center(), Face()); west = ValueBoundaryCondition(value))
    bcs = (Kᵘ = west(1), Kᶜ = west(1), Kᵉ = west(2))
    closure = SimplifiedHigherOrderClosure()
    fields = Oceananigans.TurbulenceClosures.build_closure_fields(grid, nothing, (:ρθ, :ρqᵛ, :ρe), bcs, closure)
    @test fields.Kᵉ !== fields.Kᶜ
end

@testset "Closure methods without a distribution or a moisture dependence" begin
    TC = Breeze.TurbulenceClosures
    @test_throws ArgumentError SimplifiedHigherOrderClosure(stability_functions = ConstantStabilityFunctions())
    stability_functions = ConstantStabilityFunctions()
    (; ℂᵘ, ℂᴰ) = stability_functions
    @test TC.neutral_wall_length_coefficient(stability_functions) ≈ 0.4 * (ℂᴰ / ℂᵘ^3)^(1/4)

    grid = RectilinearGrid(default_arch; size = 4, z = (0, 1), topology = (Flat, Flat, Bounded))
    statistics = Breeze.AtmosphereModels.supersaturation_statistics(TurbulenceClosureStatistics(), 1, 1, 1, grid,
                                                                    nothing, nothing, nothing)
    @test statistics == (; μ = 0, σ = 0, skewness = 0, f⁺ = 0)
    @test Breeze.AtmosphereModels.closure_fields_kernel_parameters(grid, [TKEBasedTurbulenceClosure()]) === :xyz
    @test TC.exner_exponent_moisture_derivative(Breeze.Thermodynamics.DryExponent(), 290.0, 1005.0, 287.0, 461.0, 1005.0,
                                                1850.0) === 0.0
    @test TC.bottom_boundary_flux(ValueBoundaryCondition(1), 1, 1, grid, nothing) === 0.0
end

# Only a P3 that condenses over the closure's distribution needs the statistics of the vapor excess stored
@testset "P3 with prescribed statistics stores none of the closure's" begin
    p3(statistics) = P3Microphysics(; condensation = SubgridCondensation(statistics))
    column(statistics) = trade_cumulus_column(SimplifiedHigherOrderClosure(); microphysics = p3(statistics))
    stored(model) = keys(model.closure_fields.subgrid_cloud.cloud)
    @test :ωᵐ ∈ stored(column(TurbulenceClosureStatistics()))

    # The stored mixing rate of the components is inverse to ℂᵐ
    ωᵐ(ℂᵐ) = column_values(trade_cumulus_column(with_parameters(SimplifiedHigherOrderClosure(); ℂᵐ);
                                                microphysics = p3(TurbulenceClosureStatistics())).closure_fields.subgrid_cloud.cloud.ωᵐ)
    @test maximum(ωᵐ(1)) > 0
    @test ωᵐ(1) ≈ 4 * ωᵐ(4)

    model = column(PrescribedStatistics(1e-4))
    @test :ωᵐ ∉ stored(model)
    time_step!(model, 30)
    @test all(isfinite, column_values(model.microphysical_fields.ρqᶜˡ))
end

# A short column: finite, realizable, and equal to the stored regression values, Σ e (m² s⁻²), the largest cloud
# fraction and Σ ρqᶜˡ (kg m⁻³) after 20 minutes
@testset "A trade-cumulus column" begin
    model = trade_cumulus_column(SimplifiedHigherOrderClosure(); processes = CloudCondensationOnly())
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
    @test all(isapprox.(regression, (0.9140898212065207, 1.0350123369493408e-8, 5.3853678163244395e-8); rtol = 1e-6))
end

#####
##### The transport of TKE by a velocity of the distribution's `tke_transport`, in the implicit solve of ρe
#####

# A transport of the TKE with a uniform upward velocity w₀ in the interior faces, zero on the boundary faces
struct UniformTKETransport{FT}
    w₀ :: FT
end

Breeze.TurbulenceClosures.convert_eltype(::Type{FT}, t::UniformTKETransport) where FT = UniformTKETransport(convert(FT, t.w₀))
Breeze.TurbulenceClosures.tke_transport_fields(grid, ::UniformTKETransport) = (wᵉ = ZFaceField(grid),)

function Breeze.TurbulenceClosures.compute_tke_transport_velocity!(fields, t::UniformTKETransport, closure, model)
    wᵉ = fields.cloud.wᵉ
    Nz = size(model.grid, 3)
    set!(wᵉ, t.w₀)
    interior(wᵉ, :, :, 1) .= 0
    interior(wᵉ, :, :, Nz+1) .= 0
    return nothing
end

@testset "TKE transport by a velocity of the distribution" begin
    closure(w₀) = SimplifiedHigherOrderClosure(; subgrid_distribution = shoc_distribution(Float64; tke_transport = UniformTKETransport(w₀)))
    function stepped(closure)
        grid = RectilinearGrid(default_arch; size = 16, z = (0, 1600), topology = (Flat, Flat, Bounded))
        model = AtmosphereModel(grid; closure, advection = nothing)
        set!(model; θ = z -> 300 + 3e-3 * z, qᵗ = 5e-3, ρe = z -> 0.5 * exp(-((z - 400) / 150)^2))
        for _ in 1:4
            time_step!(model, 100)
        end
        return model
    end
    ρe(model) = column_values(model.tracers.ρe)

    # A zero velocity is no transport, bit for bit
    @test ρe(stepped(closure(0.0))) == ρe(stepped(SimplifiedHigherOrderClosure()))

    # An upward velocity at a Courant number of 1.6 per step moves the TKE up and keeps it non-negative
    still, carried = stepped(closure(0.0)), stepped(closure(1.6))
    z = Array(znodes(still.grid, Center()))
    centroid(e) = sum(z .* e) / sum(e)
    @test centroid(ρe(carried)) > centroid(ρe(still)) + 50
    @test all(≥(0), ρe(carried))
end

#####
##### A closure in a tuple keeps its hooks around the implicit solves of a stage
#####

@testset "SHOC in a closure tuple [$timestepper]" for timestepper in (:SSPRungeKutta3, :MultirateInfinitesimalStep)
    function stepped(closure)
        model = trade_cumulus_column(closure; timestepper, processes = CloudCondensationOnly())
        for _ in 1:4
            time_step!(model, 30)
        end
        return model
    end
    alone = stepped(SimplifiedHigherOrderClosure())
    paired = stepped((SimplifiedHigherOrderClosure(), VerticalScalarDiffusivity(ν = 0, κ = 0)))
    for name in (:ρe, :ρθ)
        @test column_values(Oceananigans.prognostic_fields(paired)[name]) == column_values(Oceananigans.prognostic_fields(alone)[name])
    end
end

# The closure fields are computed one cell into the horizontal halos, from inputs that must be evaluated there too. On a
# periodic grid the solution of a shifted state is the shifted solution, whichever columns are next to the boundaries
# (to roundoff, which P3 amplifies where a trace of cloud evaporates: one step for P3)
@testset "A shifted state has the shifted solution [$name]" for (name, steps) in ((:one_moment, 5), (:P3, 1))
    function solution(shift)
        grid = RectilinearGrid(default_arch, Float64; size = (6, 6, 32), x = (0, 12000), y = (0, 12000), z = (0, 2400),
                               topology = (Periodic, Periodic, Bounded))
        microphysics = name === :P3 ? nothing : SaturationAdjustment(Float64; equilibrium = WarmPhaseEquilibrium())
        model = trade_cumulus_column(SimplifiedHigherOrderClosure(); grid, microphysics)
        δ = [sin(2.3i + 1.7j^2 + 0.9k) * (k < 20) for i in 1:6, j in 1:6, k in 1:32]
        perturbation(amplitude) = on_architecture(default_arch, 1 .+ amplitude .* circshift(δ, shift))
        interior(model.formulation.potential_temperature_density) .*= perturbation(3e-4)
        interior(model.moisture_density) .*= perturbation(2e-2)
        Oceananigans.TimeSteppers.update_state!(model)
        foreach(_ -> time_step!(model, 10), 1:steps)
        (; Kᵘ, Kᶜ, subgrid_cloud) = model.closure_fields
        fields = merge(Oceananigans.prognostic_fields(model), (; Kᵘ, Kᶜ, qˡ = subgrid_cloud.cloud.qˡ))
        return map(field -> Array(interior(field)), fields)
    end
    reference = solution((0, 0, 0))
    shifted = solution((3, 3, 0))
    @test maximum(reference.qˡ) > 0
    @test maximum(abs, reference.ρw) > 0
    @testset "$field" for field in keys(reference)
        @test shifted[field] ≈ circshift(reference[field], (3, 3, 0)) rtol=1e-8
    end
end

# A bulk scheme relaxes every cell at the same rates, and one without cloud ice has no rate of ice
@testset "Phase relaxation of one-moment microphysics [ice = $ice]" for ice in (false, true)
    one_moment = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt).OneMomentCloudMicrophysics
    cloud_formation = ice ? NonEquilibriumCloudFormation(nothing, ConstantRateCondensateFormation(1e-3)) :
                            NonEquilibriumCloudFormation(nothing, nothing)
    model = trade_cumulus_column(SimplifiedHigherOrderClosure(); microphysics = one_moment(; cloud_formation))
    time_step!(model, 30)
    (; cloud) = model.closure_fields.subgrid_cloud
    s = Breeze.TurbulenceClosures.applied_flux_state(model)
    rates = Breeze.TurbulenceClosures.stored_phase_relaxation_rates(cloud, 1, 1, 20, model.grid, s)
    @test rates.ωˡ > 0 && (rates.ωᵈⁱ > 0) == ice
    @test s.phase_equilibrium === WarmPhaseEquilibrium()
end

# The saturated air of a cell shares its response among cloud liquid, dry ice and wet ice by their relaxation rates
@testset "Shares of the saturated response" begin
    shares(tₑ, aʷ; ωˡ = 0.0, ωᵈⁱ = 0.0, ωʷⁱ = 0.0) =
        (rates = (; ωˡ, ωᵈⁱ, ωʷⁱ); Breeze.TurbulenceClosures.saturated_response_shares(tₑ, aʷ, rates, rates))

    # Over a long time the whole response is taken: by the liquid alone, or by the two kinds of ice in the whole cell
    @test all(shares(1e12, 0.3; ωˡ = 0.1) .≈ (1, 0, 0))
    @test all(shares(1e12, 0.3; ωᵈⁱ = 0.02, ωʷⁱ = 0.01) .≈ (0, 2/3, 1/3))

    # In the saturated part, the ice competes with the liquid
    η, ηⁱ, ηʷⁱ = shares(1e12, 1.0; ωˡ = 0.1, ωᵈⁱ = 0.06, ωʷⁱ = 0.04)
    @test all((η, ηⁱ, ηʷⁱ) .≈ (0.5, 0.3, 0.2))
    @test all(shares(1e-9, 0.3; ωˡ = 0.1, ωᵈⁱ = 0.06) .< 1e-9)
end

#####
##### The explicit discretization: the dissipation is a tendency of θˡⁱ, and the TKE transport one of ρe
#####

@testset "Explicit dissipative heating and TKE transport" begin
    w₀ = 0.5
    function tendencies(w)
        closure = SimplifiedHigherOrderClosure(ExplicitTimeDiscretization();
                      stability_functions = ColumnStabilityDamping(; ℂᴾ = 1),
                      subgrid_distribution = shoc_distribution(Float64; tke_transport = UniformTKETransport(w)))
        grid = RectilinearGrid(default_arch; size = 16, z = (0, 1600), topology = (Flat, Flat, Bounded))
        model = AtmosphereModel(grid; closure, advection = nothing)
        # Uniform θ and water: no stratification, so the TKE has no buoyancy conversion
        set!(model; θ = 300, qᵗ = 1e-3, u = z -> 2e-3 * z, ρe = z -> 0.5 * exp(-((z - 400) / 300)^2))
        map(G -> fill!(parent(G), 0), model.timestepper.Gⁿ)
        Breeze.AtmosphereModels.compute_closure_tendencies!(model.timestepper.Gⁿ, model.closure_fields, model.closure, model)
        return model
    end
    still, carried = tendencies(0.0), tendencies(w₀)
    ρ = column_values(still.dynamics.reference_state.density)
    cloud = still.closure_fields.subgrid_cloud.cloud
    P = column_values(cloud.P)
    Gᵉ = column_values(still.timestepper.Gⁿ.ρe)
    Gᶿ = column_values(still.timestepper.Gⁿ.ρθ)

    # What the shear gives and the TKE does not keep is its dissipation, which heats the air
    heating = column_values(cloud.ĉᵖΠ) .* Gᶿ
    @test all(>(0), heating)
    @test heating ≈ ρ .* P .- Gᵉ rtol=1e-12

    # The transport is the divergence of the upwind flux ρᶠ w e of the cell below
    e = column_values(still.tracers.ρe) ./ ρ
    Nz = length(e)
    F = zeros(Nz + 1)
    for k in 2:Nz
        F[k] = (ρ[k-1] + ρ[k]) / 2 * w₀ * e[k-1]
    end
    Δz = 1600 / Nz
    @test column_values(carried.timestepper.Gⁿ.ρe) .- Gᵉ ≈ -(F[2:end] .- F[1:end-1]) ./ Δz rtol=1e-10
end

@testset "The rain of one-moment microphysics is outside the distributed water" begin
    one_moment = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt).OneMomentCloudMicrophysics
    grid = RectilinearGrid(default_arch; size = 4, z = (0, 400), topology = (Flat, Flat, Bounded))
    for cloud_formation in (SaturationAdjustment(equilibrium = WarmPhaseEquilibrium()),
                            SaturationAdjustment(equilibrium = MixedPhaseEquilibrium()), NonEquilibriumCloudFormation(nothing, nothing))
        model = AtmosphereModel(grid; closure = SimplifiedHigherOrderClosure(), microphysics = one_moment(; cloud_formation))
        set!(model; θ = 300, qᵗ = 0.03, ρqʳ = 1e-3)
        Oceananigans.TimeSteppers.update_state!(model)
        state = Breeze.TurbulenceClosures.applied_flux_state(model)
        μ = model.microphysical_fields
        water = Breeze.TurbulenceClosures.distributed_water(state, grid)
        @allowscalar begin
            outside = water.thermodynamics.held_condensate[1, 1, 2]
            @test μ.qʳ[1, 1, 2] > 0
            @test outside.liquid ≈ μ.qʳ[1, 1, 2]
            @test outside.ice == 0
            @test Breeze.TurbulenceClosures.distributed_condensateᶜᶜᶜ(1, 1, 2, grid, state) ≈ μ.qᶜˡ[1, 1, 2]
        end
    end
end

# 10.0 and 10f0 are the same number, so a difference is arithmetic in the type of the step rather than of the grid: it was
# at least 3e-7 of the maximum when the implicit solves took the type of the step. Rounding the length of a stage once or
# twice may move the last digit. The clock is kept in Float64
@testset "The type of the time step does not enter the arithmetic of the grid [$name, $timestepper]" for
        (name, closure) in (("default", TKEBasedTurbulenceClosure(Float32)), ("SHOC", SimplifiedHigherOrderClosure(Float32))),
        timestepper in (:SSPRungeKutta3, :MultirateInfinitesimalStep)
    solutions = map((10.0, 10f0)) do Δt
        model = trade_cumulus_column(closure; FT = Float32, timestepper, microphysics = SaturationAdjustment(Float32))
        foreach(_ -> time_step!(model, Δt), 1:5)
        map(column_values, Oceananigans.prognostic_fields(model))
    end
    foreach(solutions...) do ψ₁, ψ₂
        @test maximum(abs, ψ₁ .- ψ₂) ≤ 2 * eps(Float32) * maximum(abs, ψ₁)
    end
end
