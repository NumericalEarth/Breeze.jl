include(joinpath(@__DIR__, "setup.jl"))

#####
##### The energy that a closure takes from the momentum next to an open boundary: the boundary's momentum is prescribed,
##### so neither its change in time nor a value of another time is a source of TKE or of heat
#####

using Breeze
using Oceananigans
using Oceananigans.BoundaryConditions: BoundaryConditions
using Oceananigans.Grids: Closed, Connected, TwoSided
using Test

# A momentum that grows in time. Without a clock it gives its first value, as a time series of boundary values does
struct GrowingMomentum
    first_value :: Float64
    rate :: Float64
end

@inline BoundaryConditions.getbc(ρU::GrowingMomentum, i::Integer, j::Integer, grid) = ρU.first_value
@inline BoundaryConditions.getbc(ρU::GrowingMomentum, i::Integer, j::Integer, grid, clock, args...) =
    ρU.first_value * (1 + ρU.rate * clock.time)

# A uniform flow without shear through a box, open with the momentum `(ρU, ρV)` at its sides or periodic
function uniform_flow_box(timestepper, open_momentum = nothing)
    side = isnothing(open_momentum) ? Periodic : Bounded
    grid = RectilinearGrid(default_arch, Float64; size = (6, 6, 6), halo = (5, 5, 5), x = (0, 18e3), y = (0, 18e3), z = (0, 1200),
                           topology = (side, side, Bounded))
    dynamics = timestepper === :SSPRungeKutta3 ? AnelasticDynamics(ReferenceState(grid; potential_temperature = 300)) :
               CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature = 300)
    boundary_conditions = isnothing(open_momentum) ? NamedTuple() :
        (ρu = FieldBoundaryConditions(west = NormalFlowBoundaryCondition(open_momentum[1]),
                                      east = NormalFlowBoundaryCondition(open_momentum[1])),
         ρv = FieldBoundaryConditions(south = NormalFlowBoundaryCondition(open_momentum[2]),
                                      north = NormalFlowBoundaryCondition(open_momentum[2])))
    return AtmosphereModel(grid; dynamics, boundary_conditions, timestepper, closure = SimplifiedHigherOrderClosure(Float64))
end

function step_uniform_flow!(model, ρU, ρV; time = 0)
    model.clock.time = time
    density = model.dynamics isa AnelasticDynamics ? NamedTuple() : (; ρ = model.dynamics.reference_state.density)
    set!(model; θ = 300, ρu = ρU, ρv = ρV, ρe = 0.1, density...)
    foreach(_ -> time_step!(model, 2), 1:3)
    return (ρe = Array(interior(model.tracers.ρe)), θ = Array(interior(model.formulation.potential_temperature)))
end

# With the TKE solved first, the internal energy takes the difference of the conversions of a stage
function test_same_flow(a, b)
    @test a.ρe ≈ b.ρe rtol = 1e-3
    @test maximum(abs, a.θ .- b.θ) < 1e-3
end

timesteppers = (:SSPRungeKutta3, :AcousticRungeKutta3, :MultirateInfinitesimalStep)

@testset "A steady flow through open boundaries ($timestepper)" for timestepper in timesteppers
    model = uniform_flow_box(timestepper, (10.0, 5.0))
    test_same_flow(step_uniform_flow!(model, 10, 5), step_uniform_flow!(uniform_flow_box(timestepper), 10, 5))

    # The momentum before the solves borrows the tendencies: none of it stays on the last faces, which no tendency
    # overwrites and which the vertical momentum over terrain reads
    Gρu, Gρv = model.timestepper.Gⁿ.ρu, model.timestepper.Gⁿ.ρv
    @test all(iszero, Array(interior(Gρu))[end, :, :]) && all(iszero, Array(interior(Gρv))[:, end, :])
end

@testset "A flow through open boundaries that changes in time ($timestepper)" for timestepper in timesteppers
    # Half as strong again as its first value when the steps begin
    model = uniform_flow_box(timestepper, (GrowingMomentum(10, 1e-6), GrowingMomentum(5, 1e-6)))
    test_same_flow(step_uniform_flow!(model, 15, 7.5; time = 5e5), step_uniform_flow!(uniform_flow_box(timestepper), 15, 7.5))
end

# The stage kernels store the momentum of the start of the step on the faces that they update, which leaves out the last
# face of an open direction and the halos of a periodic one. The energy budget of a stage interpolates from both
@testset "The initial momentum on boundary faces with a normal flow ($timestepper, open = $open)" for
        timestepper in (:SSPRungeKutta3, :MultirateInfinitesimalStep), open in (true, false)

    model = uniform_flow_box(timestepper, open ? (5.0, 5.0) : nothing)
    step_uniform_flow!(model, 5, 5)
    step_start = timestepper === :SSPRungeKutta3 ? model.timestepper.U⁰ : model.timestepper.Uⁿ

    for step in 1:2
        ρu = Array(interior(model.momentum.ρu))
        ρv = Array(interior(model.momentum.ρv))
        fill!(parent(step_start.ρu), NaN)
        fill!(parent(step_start.ρv), NaN)
        time_step!(model, 2)
        @test Array(interior(step_start.ρu)) == ρu
        @test Array(interior(step_start.ρv)) == ρv
        @test all(isfinite, Array(interior(model.tracers.ρe)))
    end
end

@testset "Only the faces on a boundary of the domain are left out" begin
    left_out(topology) = [i for i in 1:7 if Breeze.TurbulenceClosures.on_boundary(topology, i, 6)]
    @test left_out(Bounded) == [1, 7]
    @test left_out(TwoSided{Closed, Connected}) == [1]
    @test left_out(TwoSided{Connected, Closed}) == [7]
    @test isempty(left_out(TwoSided{Connected, Connected}))
    @test isempty(left_out(Periodic)) && isempty(left_out(Flat))
end
