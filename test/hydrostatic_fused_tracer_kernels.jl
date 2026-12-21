include(joinpath(@__DIR__, "setup.jl"))

using Breeze
using Oceananigans
using Test

include("hydrostatic_moist_utils.jl")

using Oceananigans: Callback, TracerTendencyCallsite
using Oceananigans.MultiRegion: YinYangGrid
using Oceananigans.TimeSteppers: time_step!
using Oceananigans.Utils: getregion
using Breeze.AtmosphereModels: SeparateTracerKernels, FusedTracerKernels
using Breeze.HydrostaticEquations: VerletSubsteps, HydrostaticConservationFixer
using Breeze.PressureLevelDiscretization: PressureLevelVerticalDiscretization

#####
##### FusedTracerKernels, the default of HydrostaticDynamics on a GPU, against SeparateTracerKernels on the CPU:
##### the convex GravityWaveMultirateInfinitesimalStep of a moist model with condensates and a tracer steps the
##### same state with either. This steps the fused velocity and substepped scalar sums, the fused stage
##### perturbations and forcing, the fused stage transport of the scalars and, on the Yin-Yang grid, the fused
##### returns of the convex-stage budgets of the conservation fixer. The grids are small and the models take two
##### time steps, so that the test is dominated by compilation: each kind of grid compiles one model of each choice.
#####

function fused_kernels_coefficients(Nz; top_pressure = 2.5e4, p₀ = 1e5)
    η = range(1, top_pressure / p₀, length = Nz + 1)
    B = [max(0, (e - 0.4) / 0.6) for e in η]
    A = [e * p₀ - b * p₀ for (e, b) in zip(η, B)]
    A[1] = 0; B[1] = 1; B[end] = 0; A[end] = top_pressure
    return A, B
end

function fused_kernels_grid(kind; Nz = 4)
    z = PressureLevelVerticalDiscretization(fused_kernels_coefficients(Nz)...)
    kind === :yin_yang && return YinYangGrid(CPU(), Float64; size = (48, 16, Nz), halo = (4, 4, 3), z)
    return LatitudeLongitudeGrid(CPU(), Float64; size = (16, 8, Nz), halo = (4, 4, 3),
                                 longitude = (0, 360), latitude = (-60, 60), z)
end

# Mixed-phase one-moment microphysics (not P3, whose stage transport falls back to separate kernels),
# so that vapor, rain, snow and a tracer are advanced together with ρθ
function fused_kernels_model(kind, tendency_kernels)
    grid = fused_kernels_grid(kind)
    water = WENO(order = 5, bounds = (0, 1))
    model = AtmosphereModel(grid; dynamics = HydrostaticDynamics(), microphysics = mixed_phase_microphysics(),
                            formulation = moist_formulation(), tracers = (:c,), tendency_kernels,
                            momentum_advection = WENO(order = 5),
                            scalar_advection = (ρθ = WENO(order = 5), ρqᵛ = water, ρqʳ = water, ρqˢⁿ = water, c = water),
                            timestepper = :GravityWaveMultirateInfinitesimalStep,
                            timestepper_kwargs = (; tableau = :ConvexLinearMIS3, inner_solver = VerletSubsteps(),
                                                    moist_gravity_wave_operator = true))
    set!(model; pˢ = (λ, φ) -> 1e5 + 500 * cosd(φ) * sind(λ), θ = (λ, φ, z) -> 285 + 4e-3 * z + 2 * cosd(φ) * sind(2λ),
                u = (λ, φ, z) -> 20 * cosd(φ), v = (λ, φ, z) -> 5 * sind(2λ) * cosd(φ))
    set!(model; qᵗ = (λ, φ, z) -> 0.006 * exp(-z / 2500) * cosd(φ),
                qʳ = (λ, φ, z) -> (z < 2000) * 2e-4 * cosd(φ),
                qˢⁿ = (λ, φ, z) -> (1000 < z < 4000) * 2e-4 * cosd(φ),
                c = (λ, φ, z) -> 1 + cosd(φ) * cosd(λ))
    return model
end

function fused_kernels_state(model, regions)
    fields = merge(Oceananigans.prognostic_fields(model), (; pˢ = model.dynamics.surface_pressure))
    return Dict((name, r) => Array(interior(getregion(field, r))) for (name, field) in pairs(fields)
                                                               for r in regions)
end

# The largest difference relative to the largest magnitude of the field
relative_difference(a, b) = maximum(abs, a .- b) / max(maximum(abs, b), floatmin(Float64))

const fused_kernels_rtol = 1e-10

@testset "FusedTracerKernels against SeparateTracerKernels [$kind]" for kind in (:latitude_longitude, :yin_yang)
    separate = fused_kernels_model(kind, SeparateTracerKernels())
    fused = fused_kernels_model(kind, FusedTracerKernels())
    @test separate.tendency_kernels isa SeparateTracerKernels
    @test fused.tendency_kernels isa FusedTracerKernels

    # The convex fixer on the Yin-Yang grid, whose seam it corrects (with its fused budget returns)
    with_fixer = kind === :yin_yang
    separate_callbacks = with_fixer ? [Callback(HydrostaticConservationFixer(separate); callsite = TracerTendencyCallsite())] : []
    fused_callbacks = with_fixer ? [Callback(HydrostaticConservationFixer(fused); callsite = TracerTendencyCallsite())] : []

    Δt = 120
    for _ in 1:2
        time_step!(separate, Δt; callbacks = separate_callbacks)
        time_step!(fused, Δt; callbacks = fused_callbacks)
    end

    @test fused.clock.iteration == separate.clock.iteration == 2
    @test fused.clock.time == separate.clock.time

    regions = kind === :yin_yang ? (1:2) : (1:1)
    reference = fused_kernels_state(separate, regions)
    state = fused_kernels_state(fused, regions)
    @test keys(state) == keys(reference)
    for key in sort!(collect(keys(reference)); by = string)
        @test all(isfinite, reference[key])
        difference = relative_difference(state[key], reference[key])
        difference > 0 && @info "FusedTracerKernels [$kind] $(key): relative difference $difference"
        @test difference ≤ fused_kernels_rtol
    end
end

#####
##### The fused diagnosis of the columns of a moist pressure-level model (`_diagnose_moist_pressure_level_columns!`)
##### against the separate kernels: the same checks and stamps of the density (`DensityStamp`), so that both
##### diagnose the same state to the last bit, and an `update_state!` of a state that did not change diagnoses nothing.
#####

function fused_diagnosis_state(model)
    dynamics = model.dynamics
    fields = merge(Oceananigans.prognostic_fields(model),
                   (; pˢ = dynamics.surface_pressure, ρ = dynamics.density, Φ = dynamics.geopotential,
                      θᵨ = dynamics.moisture.density_potential_temperature, ρw = dynamics.vertical_mass_flux,
                      w = model.velocities.w, T = model.temperature, θ = model.formulation.potential_temperature,
                      Π = dynamics.exner_function, stamp_cells = dynamics.density_stamp.cells,
                      stamp_changed = dynamics.density_stamp.changed),
                   NamedTuple(Symbol(:microphysics_, name) => field
                              for (name, field) in pairs(model.microphysical_fields) if field isa Field))
    return Dict(name => Array(interior(field)) for (name, field) in pairs(fields))
end

function test_identical_diagnoses(separate, fused)
    reference = fused_diagnosis_state(separate)
    state = fused_diagnosis_state(fused)
    @test keys(state) == keys(reference)
    for key in sort!(collect(keys(reference)); by = string)
        identical = state[key] == reference[key]
        identical || @info "Fused moist pressure-level diagnosis: $key differs"
        @test identical
    end
    @test fused.dynamics.density_stamp.generation[] == separate.dynamics.density_stamp.generation[]
    return nothing
end

@testset "Fused moist pressure-level diagnosis against SeparateTracerKernels" begin
    separate = fused_kernels_model(:latitude_longitude, SeparateTracerKernels())
    fused = fused_kernels_model(:latitude_longitude, FusedTracerKernels())
    models = (separate, fused)

    # The state as set
    test_identical_diagnoses(separate, fused)

    # Again with the same state: nothing is diagnosed again, and the stamps stay as they were
    before = map(fused_diagnosis_state, models)
    foreach(Oceananigans.TimeSteppers.update_state!, models)
    test_identical_diagnoses(separate, fused)
    for (model, state) in zip(models, before)
        @test fused_diagnosis_state(model) == state
        @test Array(interior(model.dynamics.density_stamp.changed))[1] != model.dynamics.density_stamp.generation[]
    end

    # A changed state is diagnosed again by both, to the same bits, and then kept
    for model in models
        interior(Oceananigans.prognostic_fields(model).ρθ) .*= 1.001
        Oceananigans.TimeSteppers.update_state!(model)
    end
    test_identical_diagnoses(separate, fused)
    @test fused_diagnosis_state(fused)[:stamp_cells] != before[2][:stamp_cells]

    changed = map(fused_diagnosis_state, models)
    foreach(Oceananigans.TimeSteppers.update_state!, models)
    for (model, state) in zip(models, changed)
        @test fused_diagnosis_state(model) == state
    end
end
