include(joinpath(@__DIR__, "setup.jl"))

using Breeze
using Breeze.HydrostaticEquations: spectral_column_grid
using Breeze.PressureLevelDiscretization: PressureLevelVerticalDiscretization
using Oceananigans
using Oceananigans: UpdateStateCallsite
using Oceananigans.TimeSteppers: time_step!, update_state!
using SpeedyWeather: SpeedyWeather
using CloudMicrophysics: CloudMicrophysics
import CloudMicrophysics.Parameters as CMP
import ClimaParams
using Test

# Under SISL, the `update_state!`s without tendencies (the split of the microphysics and the end of the step) leave out the
# spectral derivatives, the vertical mass flux and `w`, the deferred mass flux W and their halos, when the microphysics does not
# read `w` (AtmosphereModels.reads_vertical_velocity, decided once, when the stepper is built). Nothing reads them before the next
# `update_state!` with tendencies computes them again: NaN written into all of them right after each such call must change nothing.

const EXT = Base.get_extension(Breeze, :BreezeSpeedyWeatherExt)
const CMEXT = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)
const FT = Float64
const σ_faces = range(1, 0, length = 9)

function microphysics_1m(overrides = (;))
    override_file = Dict(string(name) => Dict("value" => value) for (name, value) in pairs(overrides))
    parameters = CMP.Microphysics1MParams(ClimaParams.create_toml_dict(FT; override_file))
    categories = CMEXT.one_moment_cloud_microphysics_categories(FT; parameters)
    equilibrium = Breeze.Microphysics.MixedPhaseEquilibrium(FT)
    return CMEXT.OneMomentCloudMicrophysics(FT; categories, cloud_formation = SaturationAdjustment(FT; equilibrium))
end

# A cloudy column flow on a hybrid grid (T21, 8 layers): saturated low levels, so that the rain autoconversion is active
function cloudy_sisl_model(microphysics; timestepper_kwargs = NamedTuple(), timestepper = nothing,
                           stepper = isnothing(timestepper) ? (; advection = EXT.SemiLagrangian()) : (; timestepper))
    σ = collect(σ_faces)
    grid = spectral_column_grid(CPU(), FT; truncation = 21, z = PressureLevelVerticalDiscretization(200 .* (1 .- σ), σ))
    model = AtmosphereModel(grid; dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5),
                            coriolis = nothing, stepper..., timestepper_kwargs, microphysics,
                            formulation = LiquidIcePotentialTemperatureFormulation(exner_exponent = DryExponent()))
    N, _, Nz = size(grid)
    φ = [grid.φᶜᶜᵃ[i, 1] for i in 1:N]
    λ = [grid.λᶜᶜᵃ[i, 1] for i in 1:N]
    set!(model; pˢ = 1e5, θ = 300)
    Π = Array(interior(model.dynamics.exner_function))
    p = Array(interior(model.dynamics.pressure))
    T = [max(288 * (p[i, 1, k] / 1e5)^0.19, 210) + 3 * cosd(φ[i])^2 * cosd(2λ[i]) for i in 1:N, j in 1:1, k in 1:Nz]
    u = [25 * cosd(φ[i]) * (0.5 + k / Nz) for i in 1:N, j in 1:1, k in 1:Nz]
    v = [5 * sind(2φ[i]) * cosd(λ[i]) for i in 1:N, j in 1:1, k in 1:Nz]
    qᵗ = [p[i, 1, k] > 7e4 ? 0.02 * cosd(φ[i])^2 : 1e-5 for i in 1:N, j in 1:1, k in 1:Nz]
    set!(model; u, v, θ = T ./ Π, qᵗ)
    return model
end

# Everything the derivative block writes, halos included: NaN in ρw, W and the derivative scratch (D, ∇Φ, ∇Π), and a wrong finite
# value in w. Not NaN in w: the Kessler autoconversion evaluates (fast - slow) * blend(w), exactly 0 for finite w when fast == slow,
# but 0 * NaN = NaN. The claim is that the value of a finite w does not matter.
function poison!(model)
    op = model.dynamics.discretization
    fill!(parent(model.velocities.w), 37)
    for a in (parent(model.dynamics.vertical_mass_flux), op.implicit_advection.mass_flux, op.transform.scratch.derivatives)
        fill!(a, NaN)
    end
    return nothing
end

# Steps as the AMIP driver does: the end of the step without tendencies (SISL_SKIP_END_TENDENCIES), then update_state! with them.
# With `poison`, NaN after each update_state! without tendencies that SISL makes (split sources, split fall, end of step: the
# update-state callbacks see only those). Not before the step: here the last update_state! with tendencies is the driver-like one
# after the step, whose W the next SISL step reads (in the AMIP the turbulence's update_state! with tendencies comes in between).
function run_steps!(model, nsteps; poison)
    calls = Ref(0)
    callback = Oceananigans.Callback(m -> (calls[] += 1; poison!(m)), IterationInterval(1); callsite = UpdateStateCallsite())
    time_step!(model, 1200); update_state!(model)            # the first step: full, never poisoned
    for _ in 2:nsteps
        time_step!(model, 1200; callbacks = poison ? [callback] : [])
        update_state!(model)
    end
    return Dict(name => copy(Array(interior(f))) for (name, f) in pairs(Oceananigans.prognostic_fields(model))), calls[]
end

@testset "SISL derivative mode is decided by value at construction" begin
    @test EXT.sisl_derivative_mode(true) isa EXT.SISLDerivativeMode{false}
    @test EXT.sisl_derivative_mode(false) isa EXT.SISLDerivativeMode{true}
    EXT.SISL_SPLIT_PHYSICS[] = false
    try
        @test EXT.sisl_derivative_mode(false) isa EXT.SISLDerivativeMode{false}
    finally
        EXT.SISL_SPLIT_PHYSICS[] = true
    end

    @test Breeze.AtmosphereModels.reads_vertical_velocity(microphysics_1m()) === false
    @test Breeze.AtmosphereModels.reads_vertical_velocity(microphysics_1m((; rain_autoconversion_timescale_stratiform_scale = 2.0))) === true
    @test Breeze.AtmosphereModels.reads_vertical_velocity(
        microphysics_1m((; cloud_liquid_water_specific_humidity_autoconversion_threshold_stratiform_scale = 0.5))) === true
    @test Breeze.AtmosphereModels.reads_vertical_velocity(Breeze.Microphysics.InstantaneousPrecipitation(FT)) === true  # no method: true

    # The keyword reaches only the SISL stepper: the other steppers of the spectral core build as before
    for timestepper in (:SSPRungeKutta3, :ExponentialMultirateInfinitesimalStep)
        model = cloudy_sisl_model(microphysics_1m(); timestepper)
        @test !(model.timestepper isa EXT.SemiLagrangianSemiImplicitStep)
        time_step!(model, 300)
        @test all(isfinite, interior(model.dynamics.surface_pressure))
    end
end

@testset "SISL leaves out the derivatives of update_state! without tendencies [$case]" for case in (:skip, :w_reader)
    skip_end = EXT.SISL_SKIP_END_TENDENCIES[]
    EXT.SISL_SKIP_END_TENDENCIES[] = true
    try
        microphysics = case === :skip ? microphysics_1m() : microphysics_1m((; rain_autoconversion_timescale_stratiform_scale = 0.25))
        deferred = case === :skip
        build(; kw...) = cloudy_sisl_model(microphysics; kw...)

        model = build()
        @test model.timestepper.derivative_mode isa EXT.SISLDerivativeMode{deferred}
        @test EXT.defers_transport_derivatives(EXT.SemiLagrangianTransport(), model.timestepper) === deferred
        clean, _ = run_steps!(model, 6; poison = false)
        @test all(all(isfinite, a) for a in values(clean))
        @test maximum(abs, clean[:ρqʳ]) > 0                    # it rains: the autoconversion is active

        # the full path, forced: the same state, to the bit
        full, _ = run_steps!(build(; timestepper_kwargs = (; derivative_mode = EXT.SISLDerivativeMode{false}())), 6; poison = false)
        for name in keys(clean)
            @test full[name] == clean[name]
        end

        poisoned, calls = run_steps!(build(), 6; poison = true)
        @test calls >= 3 * 5                                    # each split sub-step (sources, fall), end of step; 5 poisoned steps
        if deferred
            for name in keys(clean)
                @test poisoned[name] == clean[name]
            end
        else
            # the full path computes w again and its microphysics reads it: the wrong w changes the state
            @test any(poisoned[name] != clean[name] for name in keys(clean))
        end
    finally
        EXT.SISL_SKIP_END_TENDENCIES[] = skip_end
    end
end
