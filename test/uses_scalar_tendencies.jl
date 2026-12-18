include(joinpath(@__DIR__, "setup.jl"))

using Breeze
using Breeze.HydrostaticEquations: spectral_column_grid
using Oceananigans
using Oceananigans.TimeSteppers: AbstractTimeStepper, update_state!
using SpeedyWeather: SpeedyWeather
using CloudMicrophysics: CloudMicrophysics
using Test

# `uses_scalar_tendencies(timestepper) = false` skips the moisture, microphysical and tracer tendency
# kernels of `update_state!` and changes nothing else: the other tendencies and the state are bitwise
# those of the same model with a time stepper that keeps the default (`true`).

const AM = Breeze.AtmosphereModels
const HE = Breeze.HydrostaticEquations
const CMExt = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)
const SWExt = Base.get_extension(Breeze, :BreezeSpeedyWeatherExt)
const FT = Oceananigans.defaults.FloatType

# A dummy time stepper: the one it wraps, but declaring that it never reads the scalar tendencies
struct NoScalarTendencies{T} <: AbstractTimeStepper
    inner :: T
end

Base.getproperty(w::NoScalarTendencies, name::Symbol) = getproperty(getfield(w, :inner), name)
AM.uses_scalar_tendencies(::NoScalarTendencies) = false
# what the update of the state asks of the wrapped time stepper
SWExt.sedimentation_in_stages(w::NoScalarTendencies) = SWExt.sedimentation_in_stages(getfield(w, :inner))
HE.stage_tendency_weights(w::NoScalarTendencies) = HE.stage_tendency_weights(getfield(w, :inner))
HE.validates_state(w::NoScalarTendencies) = HE.validates_state(getfield(w, :inner))

with_timestepper(model, ts) =
    AM.AtmosphereModel((name === :timestepper ? ts : getfield(model, name) for name in fieldnames(typeof(model)))...)

copy_all(fields) = map(f -> copy(parent(f)), fields)

@testset "uses_scalar_tendencies: the scalar tendencies are skipped, nothing else changes" begin
    grid = spectral_column_grid(CPU(), FT; truncation = 21, σ_faces = range(1, 0, length = 9))
    microphysics = CMExt.OneMomentCloudMicrophysics(FT;
        cloud_formation = SaturationAdjustment(FT; equilibrium = Breeze.Microphysics.MixedPhaseEquilibrium(FT)))
    model = AtmosphereModel(grid; dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5),
                            coriolis = nothing, microphysics, timestepper = :ExponentialMultirateInfinitesimalStep,
                            formulation = LiquidIcePotentialTemperatureFormulation(exner_exponent = DryExponent()),
                            tracers = :c)
    N = size(grid, 1)
    φ = reshape([grid.φᶜᶜᵃ[i, 1] for i in 1:N], N, 1, 1)
    λ = reshape([grid.λᶜᶜᵃ[i, 1] for i in 1:N], N, 1, 1)
    set!(model; pˢ = 1e5, θ = 300 .+ 2 .* cosd.(φ) .* cosd.(λ) .* ones(1, 1, size(grid, 3)),
         u = 20 .* cosd.(φ) .* ones(1, 1, size(grid, 3)), v = 0, qᵗ = 1.5e-2, c = 1)

    skipping = with_timestepper(model, NoScalarTendencies(model.timestepper))
    @test AM.uses_scalar_tendencies(model.timestepper)
    @test !AM.uses_scalar_tendencies(skipping.timestepper)

    G = model.timestepper.Gⁿ
    prognostic = Oceananigans.prognostic_fields(model)
    x₀ = copy_all(prognostic)
    sentinel = FT(12345)

    for f in G; fill!(parent(f), sentinel); end
    update_state!(model; compute_tendencies = true)
    G_all = copy_all(G)
    x_all = copy_all(prognostic)

    for (f, a) in zip(prognostic, x₀); copyto!(parent(f), a); end
    for f in G; fill!(parent(f), sentinel); end
    update_state!(skipping; compute_tendencies = true)

    scalar_names = (AM.moisture_prognostic_name(model.microphysics), AM.prognostic_field_names(model.microphysics)..., keys(model.tracers)...)
    for name in keys(G)
        if name in scalar_names
            @test all(==(sentinel), parent(G[name]))                    # skipped: untouched
            @test any(!=(sentinel), G_all[name])                        # computed by the default
        else
            same = isequal(parent(G[name]), G_all[name])                # bitwise unchanged (NaN-aware)
            same || @info "differs" name count(.!isequal.(parent(G[name]), G_all[name])) maximum(abs, filter(isfinite, parent(G[name]) .- G_all[name]))
            @test same
        end
    end
    for (name, f) in pairs(prognostic)
        @test isequal(parent(f), x_all[name])
    end
end
