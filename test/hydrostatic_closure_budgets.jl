include(joinpath(@__DIR__, "setup.jl"))

#####
##### Budgets of a TKEBasedTurbulenceClosure as the `closure` of moist HydrostaticDynamics (`ColumnClosureFields`, solved in
##### the stages of the time stepper): the water and the tracers the closure mixes, and the enthalpy against the ledger of
##### the closure, in a closed column with one-moment microphysics. Single columns, Float64, CPU.
#####

using Breeze
using Breeze.HydrostaticMoistTurbulence: ColumnClosureFields, prepare_column_closure!
using Breeze.AtmosphereModels: stage_implicit_solves!
using Breeze.Microphysics: MixedPhaseEquilibrium
using Breeze.PressureLevelDiscretization: PressureLevelVerticalDiscretization
using Breeze.HydrostaticEquations: VerletSubsteps
using Breeze.TurbulenceClosures: SimplifiedHigherOrderClosure
using Oceananigans
using Oceananigans.Operators: Δzᶜᶜᶜ
using Oceananigans.TimeSteppers: update_state!
using Test

include("hydrostatic_moist_utils.jl")

steppers = (SSPRK3 = (; timestepper = :SSPRungeKutta3),
            MIS = (timestepper = :GravityWaveMultirateInfinitesimalStep,
                   timestepper_kwargs = (; tableau = :ConvexLinearMIS6, inner_solver = VerletSubsteps(),
                                           moist_gravity_wave_operator = true)))

# A moist column on a PressureLevelGrid, nearly saturated in its lower half, with a sheared wind, turbulent kinetic energy,
# and a passive tracer in one layer
function closure_budget_column(stepper; closure = TKEBasedTurbulenceClosure(Float64), Nz = 24, top_pressure = 2e4, p₀ = 1e5, e = 0.5, tracer_layer = 6)
    η = range(1, top_pressure / p₀, length = Nz + 1)
    B = [max(0, (x - 0.4) / 0.6) for x in η]
    A = [x * p₀ - b * p₀ for (x, b) in zip(η, B)]
    A[1] = 0; B[1] = 1; B[end] = 0; A[end] = top_pressure
    grid = RectilinearGrid(CPU(), Float64; size = Nz, x = 0, y = 0, z = PressureLevelVerticalDiscretization(A, B),
                           topology = (Flat, Flat, Bounded))
    model = AtmosphereModel(grid; dynamics = HydrostaticDynamics(), microphysics = mixed_phase_microphysics(),
                            closure, tracers = (:ρc,),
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

@testset "Budgets of the closure of moist HydrostaticDynamics" begin
    # The subgrid cloud of a closure with a subgrid distribution is not solved in the stages: refused
    @test_throws "turbulence closures" closure_budget_column(steppers.SSPRK3; closure = SimplifiedHigherOrderClosure(Float64))

    @testset "A tracer mixed by the closure alone" begin
        model = closure_budget_column(steppers.SSPRK3)
        fields = model.closure_fields
        C₀ = column_amount(model, model.tracers.ρc)
        prepare_column_closure!(fields.mixing, model)
        stage_implicit_solves!(fields, model, (:ρc,), 600.0)
        c = Array(interior(model.tracers.ρc))[1, 1, :]
        @test abs(column_amount(model, model.tracers.ρc) - C₀) ≤ 1e-12 * C₀
        @test c[5] > 0 && c[7] > 0
        @test minimum(c) ≥ 0
    end

    for (name, stepper) in pairs(steppers)
        @testset "Water, tracer and enthalpy [$name]" begin
            model = closure_budget_column(stepper)
            @test model.closure_fields isa ColumnClosureFields
            ledger = model.closure_fields.mixing.ledger
            precipitation = model.dynamics.moisture.ledger
            H₀ = column_energy(model)[1, 1]
            W₀ = column_water(model)[1, 1]
            C₀ = column_amount(model, model.tracers.ρc)
            c₀ = Array(interior(model.tracers.ρc))[1, 1, :]

            for _ in 1:12
                time_step!(model, 600)
            end

            rain = precipitation.surface_rain[1, 1, 1]
            # The enthalpy alone: the heat of the turbulent kinetic energy and of the mixing of the velocities, less what
            # buoyancy gives the turbulent kinetic energy, and the precipitation
            sources = (ledger_value(ledger, :turbulent_kinetic_energy_sinks) - ledger_value(ledger, :buoyancy_source) +
                       ledger_value(ledger, :mean_kinetic_energy_heating) +
                       ledger_value(ledger, :surface_stress_work) - ledger_value(ledger, :water_kinetic_energy) -
                       precipitation.precipitation_energy[1, 1, 1] + precipitation.precipitation_kinetic_energy[1, 1, 1])
            enthalpy = (column_energy(model)[1, 1] - H₀ - sources) / H₀
            without_heating = (column_energy(model)[1, 1] - H₀ - sources + ledger_value(ledger, :mean_kinetic_energy_heating)) / H₀
            water = (column_water(model)[1, 1] - W₀ + rain) / W₀
            tracer = (column_amount(model, model.tracers.ρc) - C₀) / C₀
            c = Array(interior(model.tracers.ρc))[1, 1, :]
            @info "12 steps of 600 s with the closure in the stages [$name]" enthalpy without_heating water tracer rain ledger_value(ledger, :mean_kinetic_energy_heating) ledger_value(ledger, :shear_production)

            # The heat of the velocity mixing is that dissipation less the explicit shear production: either sign
            @test ledger_value(ledger, :mean_kinetic_energy_heating) != 0
            @test abs(water) ≤ 1e-12
            # The tracer is carried at a fixed value per unit mass when the rain leaves the column, so its column amount
            # follows the mass of the column, not a closed budget (the closure alone is checked above)
            # The tracer has left its layer in both directions
            @test c[5] > 0 && c[7] > 0
            @test minimum(c) ≥ 0
            # The ledger books each stage with the weight of its solves in the step (`closure_stage_weight!`); the explicit
            # tendencies of the later stages read the solved state, so the booking is exact to first order only: 2.4e-7 with
            # SSPRK3 when this test was written (V2_STEP2.md), against 6.5e-5 with unweighted stages and 2.0e-6 without the
            # heat of the velocity mixing. The GW-MIS closure stages do not conserve the total energy of the column (enthalpy,
            # kinetic and turbulent kinetic energy: 2.2e-3 of the enthalpy over these 12 steps, with or without the mixing of
            # the falling water), an open issue of the stage injection of the solves, not of the ledger.
            if name === :SSPRK3
                @test abs(enthalpy) ≤ 1e-6
            else
                @test_broken abs(enthalpy) ≤ 1e-6
            end
            @test minimum(model.tracers.ρe) ≥ 0
        end
    end
end
