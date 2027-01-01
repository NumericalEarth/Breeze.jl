include(joinpath(@__DIR__, "setup.jl"))

#####
##### The configurations of TKEBasedTurbulenceClosure: its defaults and SimplifiedHigherOrderClosure, with P3
##### condensing from the closure's distribution
#####

using Adapt: Adapt
using Breeze
using CloudMicrophysics
using GPUArraysCore: @allowscalar
using Breeze.Microphysics.PredictedParticleProperties: SubgridCondensation, AllProcesses
using Breeze.TurbulenceClosures: CondensateFluxFraction, MeanLiquidStratification, ReturnToIsotropyTimeScale, SaturationWeightedStaticStability
using Oceananigans
using Oceananigans.Architectures: on_architecture
using Oceananigans.Grids: topology
using Oceananigans.BoundaryConditions: ImpenetrableBoundaryCondition, NormalFlowBoundaryCondition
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

@testset "The constructors' defaults" begin
    closure = TKEBasedTurbulenceClosure()
    @test closure.mixing_length isa GradientLimitedMixingLength
    @test closure.stability_functions isa RationalStabilityFunction
    @test closure.static_stability isa MoistStaticStability
    @test isnothing(closure.subgrid_distribution)
    @test !(closure isa SimplifiedHigherOrderClosure)

    # A distribution brings the saturation-weighted static stability of its condensate flux fraction, and its defaults
    # are the components of SHOC
    d = DoubleGaussian()
    @test TKEBasedTurbulenceClosure(; subgrid_distribution = d, stability_functions = ColumnStabilityDamping()).static_stability isa
          SaturationWeightedStaticStability
    @test d.time_scale isa ReturnToIsotropyTimeScale
    @test d.third_moment isa AlgebraicThirdMoment
    @test d.assumed_pdf isa DoubleGaussianPDF
    @test isnothing(d.variance_transport) && isnothing(d.variance_stability_functions) && isnothing(d.tke_transport)
    @test CondensateFluxFraction().stratification isa MeanLiquidStratification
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

# One short column of each configuration: finite, realizable, and equal to the stored regression values,
# Σ e (m² s⁻²), the largest cloud fraction and Σ ρqᶜˡ (kg m⁻³) after 20 minutes
const REGRESSION = Dict("SimplifiedHigherOrderClosure" => (0.9140898212065207, 1.0350123369493408e-8, 5.3853678163244395e-8),
                        "SimplifiedHigherOrderClosure with ℂᴾ = 1" => (2.6969522241754125, 3.0708513342878036e-6, 5.4701786625262e-8))

configurations = (("SimplifiedHigherOrderClosure", SimplifiedHigherOrderClosure(), Breeze.Microphysics.PredictedParticleProperties.CloudCondensationOnly()),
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
    closure(w₀) = SimplifiedHigherOrderClosure(; subgrid_distribution = Breeze.TurbulenceClosures.shoc_distribution(Float64;
                                                                                                         tke_transport = UniformTKETransport(w₀)))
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
        model = trade_cumulus_column(closure; timestepper,
                                     processes = Breeze.Microphysics.PredictedParticleProperties.CloudCondensationOnly())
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

# The closure stores a statistic of its distribution only where something reads it. The cloud fraction and the
# condensate have a reader outside the closure, a radiation with subgrid clouds, and are stored with any microphysics
@testset "Stored statistics of the distribution [$name]" for name in (:saturation_adjustment, :P3)
    model = if name === :P3
        trade_cumulus_column(SimplifiedHigherOrderClosure())
    else
        microphysics = SaturationAdjustment(Float64; equilibrium = WarmPhaseEquilibrium())
        trade_cumulus_column(SimplifiedHigherOrderClosure(); microphysics)
    end
    foreach(_ -> time_step!(model, 30), 1:10)
    (; cloud, moments) = model.closure_fields.subgrid_cloud
    for statistic in (:aᶜ, :qˡ)
        @test maximum(column_values(cloud[statistic])) > 0
    end
    read_by_P3 = (:ωᵐ, :qⁱ′sⁱ′, :qᵈ′², :cell_ωˡ, :cell_Dⁱ)
    @test all(statistic -> haskey(cloud, statistic) == (name === :P3), read_by_P3)
    @test !any(statistic -> haskey(cloud, statistic), (:s₁, :σₛ₁, :aʷ, :w′qˡ′, :w′θᵛ′, :qᵗ₁, :qᵗ₂, :qˡ′², :a₁, :μ₁, :σ₁, :μⁱ₁))
    @test (cloud.b_qⁱ isa Field) == (name === :P3)
    # The combination of a stage is used up before the next evaluation of the closure fields forms its time scale
    @test cloud.stage_combination === moments.τ
    # The latent correction reads the condensate flux fraction of the cells, which the distribution forms from its components
    aʷᶜ = column_values(cloud.aʷᶜ)
    @test all(a -> 0 ≤ a ≤ 1, aʷᶜ) && maximum(aʷᶜ) > 0
end

# A bulk scheme relaxes every cell at the same rates, and one without cloud ice has no amount or rate of ice to weight
# what the closure evaluates over ice: neither is stored, and the kernels read the same values without the fields
@testset "Stored phase relaxation of one-moment microphysics [ice = $ice]" for ice in (false, true)
    one_moment = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt).OneMomentCloudMicrophysics
    cloud_formation = ice ? NonEquilibriumCloudFormation(nothing, ConstantRateCondensateFormation(1e-3)) :
                            NonEquilibriumCloudFormation(nothing, nothing)
    model = trade_cumulus_column(SimplifiedHigherOrderClosure(); microphysics = one_moment(; cloud_formation))
    @test Breeze.AtmosphereModels.holds_ice(model.microphysics) == ice
    time_step!(model, 30)
    (; cloud) = model.closure_fields.subgrid_cloud
    @test !haskey(cloud, :cell_ωˡ)
    @test all(name -> (cloud[name] isa Field) == ice, (:b_qⁱ, :cell_vⁱ_q, :cell_vⁱ_θ, :cell_Dⁱ))
    s = Breeze.TurbulenceClosures.applied_flux_state(model)
    k = 20
    rates = Breeze.TurbulenceClosures.stored_phase_relaxation_rates(cloud, 1, 1, k, model.grid, s)
    @test rates === @allowscalar Breeze.TurbulenceClosures.cell_phase_relaxation_rates(1, 1, k, model.grid, s)
    @test rates.ωˡ > 0 && (rates.ωᵈⁱ > 0) == ice
end

# Every launch of a kernel adapts the fields of the distribution, more than 32 with the subgrid condensation of P3. Plain
# arrays, whose own adaptation is free, leave only the cost of the containers: the result itself and nothing on the way
adapt_and_keep!(kept, ::Type{T}, fields) where T = (kept[] = Adapt.adapt(T, fields); nothing)

@testset "The fields of the distribution are adapted without intermediate allocations" begin
    names = ntuple(n -> Symbol(:field, n), 48)
    arrays = NamedTuple{names}(ntuple(n -> zeros(1, 1, 2), 48))
    fields = Breeze.TurbulenceClosures.SubgridCloudFields(nothing, arrays, arrays, nothing, nothing)
    kept = Ref(Adapt.adapt(Array, fields))
    adapt_and_keep!(kept, Array, fields)
    @test (@allocated adapt_and_keep!(kept, Array, fields)) < 2 * sizeof(fields)
    @test kept[].cloud === arrays
end

# A component says which of the closure's own fields its closure does not read; a closure that does not say keeps them all
@testset "Stored fields of the closure" begin
    microphysics = SaturationAdjustment(Float64; equilibrium = WarmPhaseEquilibrium())
    fields = trade_cumulus_column(SimplifiedHigherOrderClosure(); microphysics).closure_fields
    @test fields.S² === nothing && fields.ℓˢᶜ === nothing
    @test fields.N²ℓ === fields.N² && fields.Kᵉ === fields.Kᶜ && fields.Kᵘ === fields.Kᶜ
    @test size(fields.ℓˢ, 3) == 1

    every = trade_cumulus_column(TKEBasedTurbulenceClosure(); microphysics).closure_fields
    @test every.S² isa Field && every.ℓˢᶜ isa Field && size(every.ℓˢ) == size(every.ℓᵐ)
    @test every.N²ℓ !== every.N² && every.Kᵉ !== every.Kᶜ

    # A boundary condition of its own keeps the diffusivity of the TKE apart
    grid = RectilinearGrid(default_arch; size = (4, 4), x = (0, 1), z = (0, 1), topology = (Bounded, Flat, Bounded))
    west(value) = FieldBoundaryConditions(grid, (Center(), Center(), Face()); west = ValueBoundaryCondition(value))
    bcs = (Kᵘ = west(1), Kᶜ = west(1), Kᵉ = west(2))
    own = Oceananigans.TurbulenceClosures.build_closure_fields(grid, nothing, (:ρθ, :ρqᵛ, :ρe), bcs, SimplifiedHigherOrderClosure())
    @test own.Kᵉ !== own.Kᶜ
end

# A stratification written before the closure fields were computed in the halos has `latent_correction_fields` of two
# arguments only. It would give wrong diffusivities next to the periodic edges, so the model must not be built with it
struct EarlierStratification end
Breeze.TurbulenceClosures.latent_correction_fields(grid, ::EarlierStratification) = NamedTuple()

@testset "A stratification of the earlier interface is an error at construction [$name]" for name in (:one_moment, :P3)
    static_stability = SaturationWeightedStaticStability(CondensateFluxFraction(stratification = EarlierStratification()))
    (; mixing_length, stability_functions, subgrid_distribution) = SimplifiedHigherOrderClosure()
    closure = TKEBasedTurbulenceClosure(; mixing_length, stability_functions, static_stability, subgrid_distribution)
    microphysics = name === :P3 ? nothing : SaturationAdjustment(Float64; equilibrium = WarmPhaseEquilibrium())
    @test_throws "EarlierStratification has no method latent_correction_fields" trade_cumulus_column(closure; microphysics)
end

# The closure fields are computed one cell into the horizontal halos, where a rank or a panel next to another reads them:
# there they equal their periodic images before the fill that would hide a difference
@testset "The diffusivities computed in the halos are the periodic images of the interior" begin
    grid = RectilinearGrid(default_arch, Float64; size = (4, 3, 24), halo = (3, 3, 3), x = (0, 8000), y = (0, 6000), z = (0, 2400),
                           topology = (Periodic, Periodic, Bounded))
    reference_state = ReferenceState(grid, ThermodynamicConstants(Float64); base_pressure = 101500, potential_temperature = 299)
    flux(J) = FieldBoundaryConditions(bottom = FluxBoundaryCondition(J))
    model = AtmosphereModel(grid; dynamics = AnelasticDynamics(reference_state), closure = SimplifiedHigherOrderClosure(Float64),
                            microphysics = SaturationAdjustment(Float64; equilibrium = WarmPhaseEquilibrium()),
                            boundary_conditions = (ρθ = flux(1e-2), ρqᵗ = flux(6e-5)))
    δ(x, y) = sinpi(x / 4000 + 0.3) * sinpi(y / 3000 + 0.2)
    set!(model; θ = (x, y, z) -> 298.7 + 3.6e-3 * max(z - 520, 0) + 0.2 * δ(x, y),
                qᵗ = (x, y, z) -> 1.7e-2 * exp(-z / 6000) * (1 + 0.05 * δ(x, y)), u = (x, y, z) -> -8 + 2e-3 * z,
                ρe = (x, y, z) -> 0.6 * exp(-z / 500))
    foreach(_ -> time_step!(model, 5), 1:3)
    Breeze.AtmosphereModels.compute_extended_closure_fields!(model.closure_fields, model.closure, model)

    Nx, Ny, Nz = size(grid)
    (; Kᵘ, Kᶜ, Kᵉ, N², ℓᵐ, subgrid_cloud) = model.closure_fields
    @test maximum(interior(subgrid_cloud.cloud.aᶜ)) > 0
    @test maximum(interior(Kᶜ)) > 0
    host(field) = Array(parent(field))
    @testset "$name" for (name, field) in pairs((; Kᵘ, Kᶜ, Kᵉ, N², ℓᵐ))
        f = host(field)
        x(i) = view(f, i + 3, 4:Ny+3, 4:Nz+3)
        y(j) = view(f, 4:Nx+3, j + 3, 4:Nz+3)
        @test x(0) ≈ x(Nx)
        @test x(Nx + 1) ≈ x(1)
        @test y(0) ≈ y(Ny)
        @test y(Ny + 1) ≈ y(1)
    end
end

@testset "The initial momentum on boundary faces with a normal flow" begin
    FT = Float64
    grid = RectilinearGrid(default_arch, FT; size = (4, 4, 8), x = (0, 400), y = (0, 400), z = (0, 1600),
                           topology = (Bounded, Periodic, Bounded))
    ρu_bcs = FieldBoundaryConditions(west = NormalFlowBoundaryCondition(FT(5)), east = NormalFlowBoundaryCondition(FT(5)))
    constants = ThermodynamicConstants(FT)
    reference_state = ReferenceState(grid, constants; base_pressure = 101500, potential_temperature = 299)
    condensation = SubgridCondensation(TurbulenceClosureStatistics())
    microphysics = PredictedParticlePropertiesMicrophysics(FT; thermodynamic_constants = constants, condensation,
                                                           precipitation_boundary_condition = ImpenetrableBoundaryCondition())
    model = AtmosphereModel(grid; dynamics = AnelasticDynamics(reference_state), thermodynamic_constants = constants,
                            microphysics, closure = SimplifiedHigherOrderClosure(), boundary_conditions = (; ρu = ρu_bcs),
                            timestepper = :SSPRungeKutta3)
    set!(model; θ = 299, qᵗ = 0.012, u = 5, ρe = 0.1)

    for step in 1:2
        initial = Array(interior(model.momentum.ρu))
        fill!(parent(model.timestepper.U⁰.ρu), FT(NaN))
        time_step!(model, 2)
        @test Array(interior(model.timestepper.U⁰.ρu)) == initial
        @test all(isfinite, Array(interior(model.tracers.ρe)))
    end
end

#####
##### The explicit discretization: the dissipation is a tendency of θˡⁱ, and the TKE transport one of ρe
#####

@testset "Explicit dissipative heating and TKE transport" begin
    w₀ = 0.5
    function tendencies(w)
        closure = SimplifiedHigherOrderClosure(ExplicitTimeDiscretization();
                      stability_functions = ColumnStabilityDamping(; ℂᴾ = 1),
                      subgrid_distribution = Breeze.TurbulenceClosures.shoc_distribution(Float64; tke_transport = UniformTKETransport(w)))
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
    cl = still.closure_fields.subgrid_cloud.cloud
    P = column_values(cl.P)
    Gᵉ = column_values(still.timestepper.Gⁿ.ρe)
    Gᶿ = column_values(still.timestepper.Gⁿ.ρθ)

    # What the shear gives and the TKE does not keep is its dissipation, which heats the air
    heating = column_values(cl.ĉᵖΠ) .* Gᶿ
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

#####
##### Printing, and the methods for the cases without a distribution, a time scale or a moisture dependence
#####

@testset "Closure printing" begin
    shoc = sprint(show, SimplifiedHigherOrderClosure(Float64))
    for line in ("SimplifiedHigherOrderClosure{VerticallyImplicitTimeDiscretization}", "BlendedMixingLength{Float64}",
                 "ℂˡ₅ = 400", "ColumnStabilityDamping{Float64}", "ℂᴾ: 0.1", "SaturationWeightedStaticStability(CondensateFluxFraction(",
                 "MeanLiquidStratification()", "ReturnToIsotropyTimeScale()", "DoubleGaussianPDF", "minimum_tke: 1.0e-6")
        @test occursin(line, shoc)
    end
    @test summary(DoubleGaussian()) == "DoubleGaussian(DoubleGaussianPDF, third moment: AlgebraicThirdMoment)"
    @test sprint(show, ReturnToIsotropyTimeScale()) == "ReturnToIsotropyTimeScale()"
    clipping = sprint(show, Breeze.TurbulenceClosures.SmoothClipping(Float64))
    @test occursin("SmoothClipping{Float64}:", clipping) && occursin("width = 0.01", clipping)
    @test sprint(show, Breeze.TurbulenceClosures.PerColumnCoefficient(zeros(2, 3))) ==
          "PerColumnCoefficient of 2×3 Matrix{Float64}"
end

@testset "Closure methods without a distribution or a moisture dependence" begin
    TC = Breeze.TurbulenceClosures
    @test_throws ArgumentError SimplifiedHigherOrderClosure(stability_functions = ConstantStabilityFunctions())
    sf = ConstantStabilityFunctions()
    @test TC.neutral_wall_length_coefficient(sf) ≈ 0.4 * (sf.ℂᴰ / sf.ℂᵘ^3)^(1/4)

    grid = RectilinearGrid(default_arch; size = 4, z = (0, 1), topology = (Flat, Flat, Bounded))
    statistics = Breeze.AtmosphereModels.supersaturation_statistics(TurbulenceClosureStatistics(), 1, 1, 1, grid,
                                                                    nothing, nothing, nothing)
    @test statistics == (; μ = 0, σ = 0, skewness = 0, f⁺ = 0)
    @test Breeze.AtmosphereModels.closure_fields_kernel_parameters(grid, [TKEBasedTurbulenceClosure()]) === :xyz
    @test TC.exner_exponent_moisture_derivative(Breeze.Thermodynamics.DryExponent(), 290.0, 1005.0, 287.0, 461.0, 1005.0, 1850.0) === 0.0
    @test TC.bottom_boundary_flux(ValueBoundaryCondition(1), 1, 1, grid, nothing) === 0.0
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
