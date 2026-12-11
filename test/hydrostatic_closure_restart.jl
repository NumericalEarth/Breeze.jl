include(joinpath(@__DIR__, "setup.jl"))

#####
##### Restart of the closure of moist HydrostaticDynamics (`ColumnClosureFields`): the closure's diagnosed fields (the
##### subgrid cloud, the diffusivities, lengths, stabilities, heights, the trial velocities and the ledger) are state
##### across steps (McICA and P3 read the subgrid cloud before the first closure solve of a step), so the restart state
##### carries them. A run of 6 + 4 steps is compared with 6 steps, a restart state taken as the AMIP driver takes it
##### (`prognostic_state` and `diagnostic_restart_state` to the host, both restored into a model built from scratch,
##### no `update_state!`, which re-diagnoses the state only to rounding),
##### and 4 more steps. Expected: every closure field restored bitwise, and the restarted run equal to the uninterrupted
##### one bitwise in every prognostic and closure field. Single column, Float64, CPU.
#####

using Breeze
using Breeze.HydrostaticMoistTurbulence: ColumnClosureFields
using Breeze.PressureLevelDiscretization: PressureLevelVerticalDiscretization
using Breeze.TurbulenceClosures: SimplifiedHigherOrderClosure
using Breeze.HydrostaticEquations: VerletSubsteps
using Breeze.Utils: restart_fields
using Oceananigans
using Oceananigans.Architectures: on_architecture
using Oceananigans.TimeSteppers: update_state!
using Breeze.AtmosphereModels: diagnostic_restart_state, restore_diagnostic_restart_state!
using Test

include("hydrostatic_moist_utils.jl")

function restart_column(; Nz = 24, top_pressure = 2e4, p₀ = 1e5, e = 0.5)
    η = range(1, top_pressure / p₀, length = Nz + 1)
    B = [max(0, (x - 0.4) / 0.6) for x in η]
    A = [x * p₀ - b * p₀ for (x, b) in zip(η, B)]
    A[1] = 0; B[1] = 1; B[end] = 0; A[end] = top_pressure
    grid = RectilinearGrid(CPU(), Float64; size = Nz, x = 0, y = 0, z = PressureLevelVerticalDiscretization(A, B),
                           topology = (Flat, Flat, Bounded))
    model = AtmosphereModel(grid; dynamics = HydrostaticDynamics(), microphysics = mixed_phase_microphysics(),
                            closure = SimplifiedHigherOrderClosure(Float64), formulation = moist_formulation(),
                            momentum_advection = VectorInvariant(),
                            timestepper = :GravityWaveMultirateInfinitesimalStep,
                            timestepper_kwargs = (; tableau = :ConvexLinearMIS6, inner_solver = VerletSubsteps(),
                                                    moist_gravity_wave_operator = true))
    set!(model; pˢ = p₀, θ = z -> 290 + 4e-3 * z, qᵗ = z -> 0.016 * exp(-z / 2200), u = z -> 2 + 6e-3 * z)
    interior(model.tracers.ρe) .= Array(interior(model.dynamics.density)) .* e
    update_state!(model)
    return model
end

closure_snapshot(model) = Dict(string(name) => Array(parent(field)) for (name, field) in restart_fields(model.closure_fields))
prognostic_snapshot(model) = Dict(string(name) => Array(interior(field)) for (name, field) in pairs(Oceananigans.prognostic_fields(model)))

@testset "Restart of the closure of moist HydrostaticDynamics" begin
    Δt = 600
    continuous = restart_column()
    @test continuous.closure_fields isa ColumnClosureFields
    foreach(_ -> time_step!(continuous, Δt), 1:6)
    saved = deepcopy(on_architecture(CPU(), Oceananigans.prognostic_state(continuous)))
    diagnosed = deepcopy(on_architecture(CPU(), diagnostic_restart_state(continuous)))
    at_checkpoint = closure_snapshot(continuous)
    foreach(_ -> time_step!(continuous, Δt), 1:4)

    @test haskey(saved.closure_fields, :closure_state)
    @test maximum(at_checkpoint["mixing.closure_fields.subgrid_cloud.cloud.aᶜ"]) > 0

    restarted = restart_column()
    Oceananigans.restore_prognostic_state!(restarted, deepcopy(saved))
    restored = closure_snapshot(restarted)
    @test keys(restored) == keys(at_checkpoint)
    @test all(restored[name] == at_checkpoint[name] for name in keys(at_checkpoint)) # bitwise, halos included
    @test restarted.closure_fields.ledger_weight[] == continuous.closure_fields.ledger_weight[]

    restore_diagnostic_restart_state!(restarted, deepcopy(diagnosed))
    foreach(_ -> time_step!(restarted, Δt), 1:4)
    @test restarted.clock.iteration == continuous.clock.iteration == 10

    for snapshot in (prognostic_snapshot, closure_snapshot)
        a, b = snapshot(continuous), snapshot(restarted)
        @test keys(a) == keys(b)
        for name in sort(collect(keys(a)))
            a[name] == b[name] || @info "Closure restart: $name differs by $(maximum(abs, a[name] .- b[name]))"
            @test a[name] == b[name] # bitwise
        end
    end
end
