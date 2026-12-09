include(joinpath(@__DIR__, "setup.jl"))

#####
##### SimplifiedHigherOrderClosure as the `closure` of moist HydrostaticDynamics, against the same closure of an anelastic
##### single column, stage by stage: the closure's state (TKE, diffusivities), its fluxes and the mean state (θ, qᵗ, u).
#####
#
# A BOMEX-like trade-cumulus column (the cases of the calibration's AMIP-levels check were not available when this test
# was written), Float32, on levels with the near-surface spacing of the AMIP configuration, truncated at 550 hPa. The
# hydrostatic column is integrated on a PressureLevelGrid; the anelastic column on a height grid whose faces are the heights
# of the hydrostatic interfaces at the start, so that layer k of one is layer k of the other. Both have the zero-moment
# microphysics and prescribed surface fluxes, and the same tableau of the multirate infinitesimal step (and, as a second
# pair, SSPRungeKutta3), at Δt = 360 s and 720 s.
#
# The two dynamics differ (the anelastic reference density against the hydrostatic total density, a height coordinate
# against a mass coordinate, the gravity-wave substeps), so the columns differ by more than rounding. The bounds are
# regression guards with a margin over the differences of the first implementation (see V2_STEP2.md); the differences
# themselves are printed per stage.

using Breeze
using Breeze.AtmosphereModels: specific_prognostic_moisture
using Breeze.HydrostaticMoistTurbulence: ColumnClosureFields, prepare_column_closure!, compute_physical_heights!
using Breeze.Microphysics: MixedPhaseEquilibrium
using Breeze.PressureLevelDiscretization: PressureLevelVerticalDiscretization
using Breeze.TurbulenceClosures: SimplifiedHigherOrderClosure
using Breeze.HydrostaticEquations: VerletSubsteps
using Oceananigans
using Oceananigans: UpdateStateCallsite
using Oceananigans.Grids: znodes
using Test

const p₀ = 101500.0
const ρ₀ = 1.17
const w′θ′ = 8e-3    # K m s⁻¹
const w′q′ = 5.2e-5  # m s⁻¹
const u★² = 0.08     # m² s⁻²

θ_bomex(z) = z < 520 ? 298.7 : z < 1480 ? 298.7 + (z - 520) * 3.7 / 960 :
             z < 2000 ? 302.4 + (z - 1480) * 5.8 / 520 : 308.2 + (z - 2000) * 3.65e-3
q_bomex(z) = 1e-3 * (z < 520 ? 17.0 - z * 0.7 / 520 : z < 1480 ? 16.3 - (z - 520) * 5.6 / 960 :
                     z < 2000 ? 10.7 - (z - 1480) * 6.5 / 520 : max(1.0, 4.2 - (z - 2000) * 1.2e-3))
u_bomex(z) = z < 700 ? -8.75 : -8.75 + (z - 700) * 1.8e-3
e_bomex(z) = 0.6 * exp(-z / 500)

# σ interfaces from the ground to 550 hPa, the lowest layer 5 hPa thick (about 40 m) and each 12 % thicker than the one below
function amip_like_levels(; σᵗ = 0.55, Δσ₁ = 0.005, r = 1.12)
    σ = [1.0]
    while σ[end] - Δσ₁ * r^(length(σ) - 1) > σᵗ
        push!(σ, σ[end] - Δσ₁ * r^(length(σ) - 1))
    end
    push!(σ, σᵗ)
    B = copy(σ); A = zeros(length(σ))
    A[end] = σᵗ * p₀; B[end] = 0
    return A, B
end

shoc(FT) = SimplifiedHigherOrderClosure(FT)
zero_moment(FT) = Breeze.Microphysics.InstantaneousPrecipitation(FT; equilibrium = MixedPhaseEquilibrium(FT))

hydrostatic_steppers = (MIS = (timestepper = :GravityWaveMultirateInfinitesimalStep,
                               timestepper_kwargs = (; tableau = :ConvexLinearMIS6, inner_solver = VerletSubsteps(),
                                                       moist_gravity_wave_operator = true)),
                        SSPRK3 = (; timestepper = :SSPRungeKutta3))

anelastic_steppers = (MIS = (timestepper = :MultirateInfinitesimalStep, timestepper_kwargs = (; coefficients = :ConvexLinearMIS6)),
                      SSPRK3 = (; timestepper = :SSPRungeKutta3))

function hydrostatic_column(FT, stepper)
    A, B = amip_like_levels()
    grid = RectilinearGrid(CPU(), FT; size = length(A) - 1, x = 0, y = 0, z = PressureLevelVerticalDiscretization(A, B),
                           topology = (Flat, Flat, Bounded))
    model = AtmosphereModel(grid; dynamics = HydrostaticDynamics(), microphysics = zero_moment(FT), closure = shoc(FT),
                            formulation = LiquidIcePotentialTemperatureFormulation(exner_exponent = DryExponent()),
                            momentum_advection = VectorInvariant(), scalar_advection = WENO(FT; order = 5), stepper...)
    # The functions of `set!` on a PressureLevelGrid take a height of the coordinate, not the physical height of the
    # layers: the profiles are set at the physical heights of the layers, which depend on them, by a few iterations
    set!(model; pˢ = p₀, θ = θ_bomex, qᵗ = q_bomex, u = u_bomex)
    mixing = model.closure_fields.mixing
    zᶠ = zeros(size(grid, 3) + 1)
    for _ in 1:4
        prepare_column_closure!(mixing, model)
        zᶠ = Float64.(Array(interior(mixing.heights.interface_height))[1, 1, :])
        zᶜ = (zᶠ[1:end-1] .+ zᶠ[2:end]) ./ 2
        profile(f) = reshape(FT.(f.(zᶜ)), 1, 1, :)
        set!(model; pˢ = p₀, θ = profile(θ_bomex), qᵗ = profile(q_bomex), u = profile(u_bomex))
    end
    prepare_column_closure!(mixing, model)
    zᶠ = Float64.(Array(interior(mixing.heights.interface_height))[1, 1, :])
    ρ = Array(interior(model.dynamics.density))
    interior(model.tracers.ρe) .= ρ .* reshape(FT.(e_bomex.((zᶠ[1:end-1] .+ zᶠ[2:end]) ./ 2)), 1, 1, :)

    # The surface fluxes of the anelastic boundary conditions: stress and vapor as they are, and the sensible heat
    # as the enthalpy flux cᵖ Π ρ w′θ′ of the lowest layer
    fluxes = mixing.surface_fluxes
    constants = model.thermodynamic_constants
    Π₁ = Array(interior(model.dynamics.exner_function))[1, 1, 1]
    fill!(fluxes.x_stress, ρ₀ * u★²)
    fill!(fluxes.vapor_flux, ρ₀ * w′q′)
    fill!(fluxes.sensible_heat_flux, constants.dry_air.heat_capacity * Π₁ * ρ₀ * w′θ′)
    fill!(fluxes.surface_temperature, 300)
    Oceananigans.TimeSteppers.update_state!(model)
    return model, zᶠ
end

function anelastic_column(FT, stepper, zᶠ)
    grid = RectilinearGrid(CPU(), FT; size = length(zᶠ) - 1, z = zᶠ, topology = (Flat, Flat, Bounded))
    constants = ThermodynamicConstants(FT)
    reference_state = ReferenceState(grid, constants; base_pressure = p₀, potential_temperature = 299)
    boundary_conditions = (ρθ = FieldBoundaryConditions(bottom = FluxBoundaryCondition(FT(ρ₀ * w′θ′))),
                           ρqᵗ = FieldBoundaryConditions(bottom = FluxBoundaryCondition(FT(ρ₀ * w′q′))),
                           ρu = FieldBoundaryConditions(bottom = FluxBoundaryCondition(FT(ρ₀ * u★²))))
    model = AtmosphereModel(grid; dynamics = AnelasticDynamics(reference_state), thermodynamic_constants = constants,
                            microphysics = zero_moment(FT), closure = shoc(FT), boundary_conditions,
                            scalar_advection = WENO(FT; order = 5), stepper...)
    set!(model; θ = θ_bomex, qᵗ = q_bomex, u = u_bomex)
    ρ = Array(interior(reference_state.density))
    zᶜ = (zᶠ[1:end-1] .+ zᶠ[2:end]) ./ 2
    interior(model.tracers.ρe) .= ρ .* reshape(FT.(e_bomex.(zᶜ)), 1, 1, :)
    Oceananigans.TimeSteppers.update_state!(model)
    return model
end

column(f) = Float64.(Array(interior(f))[1, 1, :])

# The closure state, its fluxes and the mean state of a column, with the closure's fields of that state
function column_record(model, Kᵘ, Kᶜ, zᶠ)
    ρ = column(Breeze.AtmosphereModels.total_density(model.dynamics))
    e = column(model.tracers.ρe) ./ ρ
    θ = column(model.formulation.potential_temperature)
    q = column(specific_prognostic_moisture(model))
    u = column(model.velocities.u)
    Kᵘ = column(Kᵘ)[2:end-1]
    Kᶜ = column(Kᶜ)[2:end-1]
    Δh = diff((zᶠ[1:end-1] .+ zᶠ[2:end]) ./ 2)
    return (; e, Kᵘ, Kᶜ, θ, q, u, Fθ = -Kᶜ .* diff(θ) ./ Δh, Fq = -Kᶜ .* diff(q) ./ Δh, Fu = -Kᵘ .* diff(u) ./ Δh)
end

function hydrostatic_record(model)
    mixing = model.closure_fields.mixing
    prepare_column_closure!(mixing, model)
    zᶠ = column(mixing.heights.interface_height)
    return column_record(model, mixing.closure_fields.Kᵘ, mixing.closure_fields.Kᶜ, zᶠ)
end

anelastic_record(model) = column_record(model, model.closure_fields.Kᵘ, model.closure_fields.Kᶜ, collect(znodes(model.grid, Face())))

# One record per completed stage (the update of the state that follows it) and one at the end of every step
function run_stages!(model, record, Δt, steps)
    records = []
    callback = Callback(m -> push!(records, record(m)), IterationInterval(1); callsite = UpdateStateCallsite())
    for _ in 1:steps
        time_step!(model, Δt; callbacks = [callback])
    end
    return records
end

relative_difference(a, b) = maximum(abs, a .- b) / max(maximum(abs, b), eps())

@testset "SHOC closure of HydrostaticDynamics vs the anelastic single column [$name, Δt = $Δt]" for
        name in (:MIS, :SSPRK3), Δt in (360, 720)
    FT = Float32
    hydrostatic, zᶠ = hydrostatic_column(FT, hydrostatic_steppers[name])
    @test hydrostatic.closure_fields isa ColumnClosureFields
    @test !isnothing(hydrostatic.closure_fields.subgrid_cloud)
    anelastic = anelastic_column(FT, anelastic_steppers[name], zᶠ)

    steps = round(Int, 3600 / Δt)
    records_h = run_stages!(hydrostatic, hydrostatic_record, Δt, steps)
    records_a = run_stages!(anelastic, anelastic_record, Δt, steps)
    @test length(records_h) == length(records_a)

    variables = (:e, :Kᵘ, :Kᶜ, :Fθ, :Fq, :Fu, :θ, :q, :u)
    worst = Dict(v => 0.0 for v in variables)
    for (stage, (h, a)) in enumerate(zip(records_h, records_a))
        differences = map(v -> v => (absolute = maximum(abs, getproperty(h, v) .- getproperty(a, v)),
                                     relative = relative_difference(getproperty(h, v), getproperty(a, v))), variables)
        line = join([string(v, " ", round(d.absolute, sigdigits = 3), " (", round(d.relative, sigdigits = 3), ")")
                     for (v, d) in differences], ", ")
        @info "stage $stage [$name, Δt = $Δt]: max |hydrostatic - anelastic| (relative) $line"
        for (v, d) in differences
            worst[v] = max(worst[v], d.relative)
            @test all(isfinite, getproperty(h, v))
        end
    end
    @info "worst relative differences [$name, Δt = $Δt]" worst...

    # The first record is the state both columns start from (the update before the first step): the same column, and
    # the closure evaluated on it by the two paths. The difference of the diffusivities there is that of the closure
    # path alone (the moist static stability and the total density of the hydrostatic columns), not of the dynamics.
    h₀, a₀ = first(records_h), first(records_a)
    @test relative_difference(h₀.θ, a₀.θ) < 1e-6
    @test relative_difference(h₀.q, a₀.q) < 1e-6
    @test relative_difference(h₀.e, a₀.e) < 0.02
    @test relative_difference(h₀.Kᶜ, a₀.Kᶜ) < 0.15

    # The mean state stays within half a degree and a percent of the water and of the wind
    @test maximum(abs, records_h[end].θ .- records_a[end].θ) < 0.5
    @test worst[:q] < 0.01
    @test worst[:u] < 0.02
    # The closure's state and fluxes stay of the same size and shape. The flux of θ changes sign in the column, so it is
    # bounded in absolute value (K m s⁻¹), against a surface flux of 8e-3
    @test worst[:e] < 0.75
    @test worst[:Kᶜ] < 0.6
    @test maximum(r -> maximum(abs, r[2].Fθ .- r[1].Fθ), zip(records_a, records_h)) < 0.02
end
