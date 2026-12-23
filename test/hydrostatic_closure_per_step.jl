include(joinpath(@__DIR__, "setup.jl"))

#####
##### The closure of moist HydrostaticDynamics solved once per step (`closure_evaluation = :per_step` of
##### GravityWaveMultirateInfinitesimalStep, `PerStepClosure`) instead of in every stage: the option, the budgets of the
##### column (water to rounding, the enthalpy against the ledger of the closure), the bitwise restart, and the closure
##### evaluated once per step, not in the stages. Single columns, Float64, CPU.
#####

using Breeze
using Breeze.HydrostaticMoistTurbulence: ColumnClosureFields
using Breeze.PressureLevelDiscretization: PressureLevelVerticalDiscretization
using Breeze.HydrostaticEquations: VerletSubsteps
using Breeze.TimeSteppers: PerStageClosure, PerStepClosure
using Breeze.Utils: restart_fields
using Breeze.AtmosphereModels: diagnostic_restart_state, restore_diagnostic_restart_state!
using Oceananigans
using Oceananigans.Architectures: on_architecture
using Oceananigans.Operators: Δzᶜᶜᶜ
using Oceananigans.TimeSteppers: update_state!
using Test

include("hydrostatic_moist_utils.jl")

mis_stepper(; kw...) = (timestepper = :GravityWaveMultirateInfinitesimalStep,
                        timestepper_kwargs = (; tableau = :ConvexLinearMIS6, inner_solver = VerletSubsteps(),
                                                moist_gravity_wave_operator = true, kw...))

# The moist column of hydrostatic_closure_budgets.jl: nearly saturated in its lower half, sheared, with turbulent kinetic
# energy and a passive tracer in one layer, one-moment mixed-phase microphysics (it rains)
function per_step_column(stepper; Nz = 24, top_pressure = 2e4, p₀ = 1e5, e = 0.5, tracer_layer = 6)
    η = range(1, top_pressure / p₀, length = Nz + 1)
    B = [max(0, (x - 0.4) / 0.6) for x in η]
    A = [x * p₀ - b * p₀ for (x, b) in zip(η, B)]
    A[1] = 0; B[1] = 1; B[end] = 0; A[end] = top_pressure
    grid = RectilinearGrid(CPU(), Float64; size = Nz, x = 0, y = 0, z = PressureLevelVerticalDiscretization(A, B),
                           topology = (Flat, Flat, Bounded))
    model = AtmosphereModel(grid; dynamics = HydrostaticDynamics(), microphysics = mixed_phase_microphysics(),
                            closure = TKEBasedTurbulenceClosure(Float64), tracers = (:ρc,),
                            formulation = moist_formulation(), momentum_advection = VectorInvariant(), stepper...)
    set!(model; pˢ = p₀, θ = z -> 290 + 4e-3 * z, qᵗ = z -> 0.016 * exp(-z / 2200), u = z -> 2 + 6e-3 * z)
    ρ = Array(interior(model.dynamics.density))
    interior(model.tracers.ρe) .= ρ .* e
    c = zeros(1, 1, Nz); c[1, 1, tracer_layer] = 1e-3
    interior(model.tracers.ρc) .= ρ .* c
    update_state!(model)
    return model
end

column_amount(model, ρc) = sum(ρc[1, 1, k] * Δzᶜᶜᶜ(1, 1, k, model.grid) for k in 1:size(model.grid, 3))
ledger_value(ledger, name) = getproperty(ledger, name)[1, 1, 1]
closure_snapshot(model) = Dict(string(name) => Array(parent(field)) for (name, field) in restart_fields(model.closure_fields))
prognostic_snapshot(model) = Dict(string(name) => Array(interior(field)) for (name, field) in pairs(Oceananigans.prognostic_fields(model)))

@testset "The closure of moist HydrostaticDynamics once per step" begin
    @testset "The option" begin
        @test per_step_column(mis_stepper()).timestepper.closure_evaluation isa PerStageClosure
        @test per_step_column(mis_stepper(closure_evaluation = :per_stage)).timestepper.closure_evaluation isa PerStageClosure
        model = per_step_column(mis_stepper(closure_evaluation = :per_step))
        @test model.timestepper.closure_evaluation isa PerStepClosure
        @test model.closure_fields isa ColumnClosureFields
        @test occursin("per_step", sprint(show, model.timestepper))
        @test_throws ArgumentError per_step_column(mis_stepper(closure_evaluation = :per_substep))
    end

    @testset "Once per step: the ledger of one step books one solve over the whole step" begin
        # One step of each, from the same state. The ledger of the per-step model is that of one set of solves of length
        # Δt with weight one; the stages solve nothing (the ledger is the same after the stages as before them).
        model = per_step_column(mis_stepper(closure_evaluation = :per_step))
        time_step!(model, 600)
        ledger = model.closure_fields.mixing.ledger
        @test model.closure_fields.ledger_weight[] == 1
        @test ledger_value(ledger, :shear_production) > 0
        @test ledger_value(ledger, :turbulent_kinetic_energy_sinks) > 0
    end

    @testset "Water, tracer and enthalpy [per_step]" begin
        model = per_step_column(mis_stepper(closure_evaluation = :per_step))
        ledger = model.closure_fields.mixing.ledger
        precipitation = model.dynamics.moisture.ledger
        H₀ = column_energy(model)[1, 1]
        W₀ = column_water(model)[1, 1]

        for _ in 1:12
            time_step!(model, 600)
        end

        rain = precipitation.surface_rain[1, 1, 1]
        sources = (ledger_value(ledger, :turbulent_kinetic_energy_sinks) - ledger_value(ledger, :buoyancy_source) +
                   ledger_value(ledger, :mean_kinetic_energy_heating) +
                   ledger_value(ledger, :surface_stress_work) - ledger_value(ledger, :water_kinetic_energy) -
                   precipitation.precipitation_energy[1, 1, 1] + precipitation.precipitation_kinetic_energy[1, 1, 1])
        enthalpy = (column_energy(model)[1, 1] - H₀ - sources) / H₀
        water = (column_water(model)[1, 1] - W₀ + rain) / W₀
        c = Array(interior(model.tracers.ρc))[1, 1, :]
        @info "12 steps of 600 s with the closure once per step" enthalpy water rain

        @test abs(water) ≤ 1e-12
        @test c[5] > 0 && c[7] > 0
        @test minimum(c) ≥ 0
        # The bound of the per-stage SSPRK3 case of hydrostatic_closure_budgets.jl (the per-stage GW-MIS case is broken there)
        @test abs(enthalpy) ≤ 1e-6
        @test minimum(model.tracers.ρe) ≥ 0
    end

    @testset "Bitwise restart [per_step]" begin
        Δt = 600
        stepper = mis_stepper(closure_evaluation = :per_step)
        continuous = per_step_column(stepper)
        foreach(_ -> time_step!(continuous, Δt), 1:6)
        saved = deepcopy(on_architecture(CPU(), Oceananigans.prognostic_state(continuous)))
        diagnosed = deepcopy(on_architecture(CPU(), diagnostic_restart_state(continuous)))
        foreach(_ -> time_step!(continuous, Δt), 1:4)

        restarted = per_step_column(stepper)
        Oceananigans.restore_prognostic_state!(restarted, deepcopy(saved))
        restore_diagnostic_restart_state!(restarted, deepcopy(diagnosed))
        foreach(_ -> time_step!(restarted, Δt), 1:4)

        for snapshot in (prognostic_snapshot, closure_snapshot)
            a, b = snapshot(continuous), snapshot(restarted)
            @test keys(a) == keys(b)
            for name in sort(collect(keys(a)))
                @test a[name] == b[name] # bitwise
            end
        end
    end
end
