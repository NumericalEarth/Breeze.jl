include(joinpath(@__DIR__, "setup.jl"))

using Breeze
using Breeze.HydrostaticEquations: spectral_column_grid
using Breeze.PressureLevelDiscretization: PressureLevelVerticalDiscretization
using Oceananigans
using Oceananigans.Operators: Δzᶜᶜᶜ
using Oceananigans.TimeSteppers: time_step!, update_state!
using SpeedyWeather: SpeedyWeather
using CloudMicrophysics: CloudMicrophysics
using Test

# With the multirate stepper (MIS) the transported scalars (the water, the other moments of the microphysics,
# the tracers) are spectral prognostics as θ is: at the end of every step their specific values are damped by
# the implicit hyperdiffusion and truncated below the last degree, and their global masses are restored. The
# semi-Lagrangian stepper keeps them on the grid. `MIS_SPECTRAL_SCALARS` (internal) selects what is projected.

const EXT = Base.get_extension(Breeze, :BreezeSpeedyWeatherExt)
const AM = Breeze.AtmosphereModels
const CMExt = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)
const FT = Float64
const σ_faces = range(1, 0, length = 9)

grid = spectral_column_grid(CPU(), FT; truncation = 21, σ_faces)
N, _, Nz = size(grid)
area = [grid.Azᶜᶜᵃ[i, 1] for i in 1:N]
Δz = reshape([Δzᶜᶜᶜ(1, 1, k, grid) for k in 1:Nz], 1, 1, Nz)
λ = reshape([grid.λᶜᶜᵃ[i, 1] for i in 1:N], N, 1, 1)
φ = reshape([grid.φᶜᶜᵃ[i, 1] for i in 1:N], N, 1, 1)

one_moment() = CMExt.OneMomentCloudMicrophysics(FT;
    cloud_formation = SaturationAdjustment(FT; equilibrium = Breeze.Microphysics.MixedPhaseEquilibrium(FT)))

# The semi-Lagrangian stepper runs on the hybrid grid with its top at p = 0
sl_grid = spectral_column_grid(CPU(), FT; truncation = 21, z = PressureLevelVerticalDiscretization(zero(collect(σ_faces)), collect(σ_faces)))

function moist_model(; timestepper = :ExponentialMultirateInfinitesimalStep, tracers = (:c,), advection = nothing,
                       microphysics = one_moment(), closure = nothing)
    formulation = LiquidIcePotentialTemperatureFormulation(exner_exponent = DryExponent())
    dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5)
    isnothing(advection) || return AtmosphereModel(sl_grid; dynamics, coriolis = nothing, microphysics, formulation, tracers, advection)
    isnothing(closure) || return AtmosphereModel(grid; dynamics, coriolis = nothing, microphysics, formulation, tracers, timestepper, closure)
    return AtmosphereModel(grid; dynamics, coriolis = nothing, microphysics, formulation, tracers, timestepper)
end

function with_switches(f; scalars = EXT.MIS_SPECTRAL_SCALARS[], transform = EXT.SPECTRAL_TRANSFORM[])
    old = (EXT.MIS_SPECTRAL_SCALARS[], EXT.SPECTRAL_TRANSFORM[])
    EXT.MIS_SPECTRAL_SCALARS[] = scalars
    EXT.SPECTRAL_TRANSFORM[] = transform
    try
        return f()
    finally
        EXT.MIS_SPECTRAL_SCALARS[], EXT.SPECTRAL_TRANSFORM[] = old
    end
end

# A zonal flow with waves, and water that condenses and rains, with a cloudy band; a tracer per unit of dry air
function set_cloudy_flow!(model; flow = true, noise = true, q = nothing)
    dynamics = model.dynamics
    set!(model; pˢ = 1e5, θ = 300)
    p = Array(interior(dynamics.pressure))
    Π = Array(interior(dynamics.exner_function))
    T = max.(288 .* (p ./ 1e5) .^ 0.19, 210) .+ flow .* 2 .* cosd.(φ) .^ 2 .* cosd.(λ)
    u = flow .* (20 .* cosd.(φ) .* ones(1, 1, Nz) .+ 3 .* sind.(3 .* λ) .* cosd.(φ) .^ 2)
    # grid-scale noise in the water: power up to the last degree
    wiggle = noise ? (1 .+ 0.3 .* sind.(37 .* λ) .* cosd.(φ) .* sind.(29 .* φ)) : 1
    qᵗ = isnothing(q) ? 2e-2 .* (p ./ 1e5) .^ 2 .* (1 .+ cosd.(φ) .* sind.(2 .* λ) ./ 2) .* wiggle : q
    if model.dynamics.moisture === nothing
        set!(model; u, v = 0, θ = T ./ Π)
    else
        set!(model; u, v = 0, θ = T ./ Π, qᵗ)
    end
    ρ = interior(dynamics.density)
    interior(model.tracers.c) .= (2 .+ sind.(23 .* λ) .* cosd.(φ)) .* ρ
    update_state!(model)
    return nothing
end

projected_names(model) = Tuple(EXT.transported_scalar_names(model))
densities(model) = map(name -> Oceananigans.prognostic_fields(model)[name], projected_names(model))
global_mass(ρc) = sum(interior(ρc) .* area .* Δz)
negative_mass(ρc) = -sum(min.(interior(ρc), 0) .* area .* Δz)

# The coefficients of the columns of `c` (N × n) with the batched transform of the model
function coefficients(model, c)
    T = model.dynamics.discretization.transform
    n = size(c, 2)
    EXT.ensure_columns!(T, n)
    T.scratch.grid[:, 1:n] .= c
    EXT.analysis!(T.scratch.spectral, T.scratch.grid, T, CPU(), n)
    return copy(T.scratch.spectral[:, 1:n]), T.degrees, T.lmax
end

specific(model, ρc) = interior(ρc)[:, 1, :] ./ interior(model.dynamics.density)[:, 1, :]

@testset "MIS spectral scalars: which scalars are projected, and by which stepper" begin
    model = moist_model()
    names = projected_names(model)
    water = Tuple(EXT.water_mass_names(model))
    @test :c ∈ names
    @test with_switches(() -> EXT.spectral_scalar_names(model); scalars = :all) ==
          (filter(∈(water), names)..., filter(∉(water), names)...)
    @test with_switches(() -> EXT.spectral_scalar_names(model); scalars = :vapour) == EXT.moisture_density_names(model)
    @test with_switches(() -> EXT.spectral_scalar_names(model); scalars = :vapour_tracers) ==
          (EXT.moisture_density_names(model)..., :c)
    @test with_switches(() -> EXT.spectral_scalar_names(model); scalars = :none) == ()
    @test_throws ArgumentError with_switches(() -> EXT.spectral_scalar_names(model); scalars = :bogus)

    # SSPRK3 and the semi-Lagrangian stepper never project their scalars, whatever the switch
    rk = moist_model(timestepper = :SSPRungeKutta3)
    @test !EXT.projects_transported_scalars(rk)
    @test EXT.spectral_scalar_names(rk) == ()
    sl = moist_model(advection = EXT.SemiLagrangian())
    @test sl.timestepper isa EXT.SemiLagrangianSemiImplicitStep
    @test !EXT.projects_transported_scalars(sl)
    @test with_switches(() -> EXT.spectral_scalar_names(sl); scalars = :all) == ()
end

# The turbulent kinetic energy of a TKE closure is a tracer of the model (`ρe`) that the closure steps with its own
# equation: it is not passive, so `:vapour_tracers` leaves it on the grid, with the water that is not vapour
@testset "MIS spectral scalars: the TKE of a closure is not a passive tracer" begin
    model = moist_model(closure = Breeze.TurbulenceClosures.TKEBasedTurbulenceClosure(FT))
    tke = Breeze.TurbulenceClosures.TKE_NAME
    @test tke ∈ keys(model.tracers)
    @test :c ∈ keys(model.tracers)
    @test EXT.passive_tracer_names(model) == (:c,)
    @test :c ∈ projected_names(model)
    @test tke ∈ projected_names(model)    # transported like every density
    @test with_switches(() -> EXT.spectral_scalar_names(model); scalars = :vapour_tracers) ==
          (EXT.moisture_density_names(model)..., :c)
    @test tke ∉ with_switches(() -> EXT.spectral_scalar_names(model); scalars = :vapour_tracers)
    # the grid-scale structure of the TKE survives a step of :vapour_tracers as it does of :vapour
    function tke_after(scalars)
        m = moist_model(closure = Breeze.TurbulenceClosures.TKEBasedTurbulenceClosure(FT))
        set_cloudy_flow!(m)
        interior(m.tracers[tke]) .= (1 .+ 0.5 .* sind.(37 .* λ) .* cosd.(φ)) .* interior(m.dynamics.density) .* 0.1
        update_state!(m)
        with_switches(() -> time_step!(m, 600); scalars)
        return Array(interior(m.tracers[tke]))
    end
    @test tke_after(:vapour_tracers) == tke_after(:vapour)
end

# (a) A uniform mass fraction of water, and a tracer uniform per unit of dry air, stay uniform: bit for bit
# through the projection of a state of uniform surface pressure, to rounding in a flow
@testset "MIS spectral scalars: uniform scalars stay uniform [$transform]" for transform in (:batched, :fft)
    with_switches(; scalars = :all, transform) do
        model = moist_model()
        set!(model; pˢ = 1e5, θ = 280, qᵗ = 1e-5)
        interior(model.tracers.c) .= 3 .* interior(model.dynamics.density)
        update_state!(model)
        EXT.spectral_projection!(model, 1200)
        for ρc in densities(model), k in 1:Nz
            @test all(==(interior(ρc)[1, 1, k]), interior(ρc)[:, 1, k])
        end

        default = EXT.STAGE_MICROPHYSICS[]
        EXT.STAGE_MICROPHYSICS[] = :none
        try
            for flow in (false, true)
                model = moist_model()
                set_cloudy_flow!(model; flow, noise = false, q = 1e-5)
                ρ = model.dynamics.density
                interior(model.tracers.c) .= 3 .* interior(ρ)
                update_state!(model)
                ρqᵗ = model.moisture_density
                for _ in 1:6
                    time_step!(model, 1200)
                end
                spread = maximum(abs, specific(model, ρqᵗ) ./ 1e-5 .- 1)
                @info "uniform water after 6 MIS steps [$transform, flow = $flow]" spread
                @test spread < (flow ? 1e-11 : 1e-14)
                @test maximum(abs, specific(model, model.tracers.c) ./ 3 .- 1) < (flow ? 1e-11 : 1e-14)
            end
        finally
            EXT.STAGE_MICROPHYSICS[] = default
        end
    end
end

# (b) The end of the step (the projection and the fill after it) keeps the global mass of every scalar,
# over 20 MIS steps of a cloudy flow that rains. (c) After it the specific values have no power at the last
# degree, and the coefficients below it are those before it times the damping.
@testset "MIS spectral scalars: masses, truncation and damping [$transform, $scalars]" for transform in (:batched, :fft),
        scalars in (:all, :vapour, :vapour_tracers)

    with_switches(; scalars, transform) do
        model = moist_model()
        set_cloudy_flow!(model)
        @test maximum(interior(model.microphysical_fields.qˡ)) > 0   # it is cloudy
        Δt = 1200
        worst = zeros(length(projected_names(model)))
        filled = zeros(length(projected_names(model)))
        for step in 1:20
            time_step!(model, Δt)
            # the step's end once more on the state the step has left, measured
            M⁰ = map(global_mass, densities(model))
            EXT.spectral_projection!(model, Δt)
            filled .+= map(negative_mass, densities(model)) ./ abs.(M⁰)
            EXT.fill_negative_water!(model)
            M = map(global_mass, densities(model))
            worst .= max.(worst, abs.(M ./ M⁰ .- 1))
            update_state!(model)
        end
        @info "relative change of the global masses through the end of the step, worst of 20 [$transform, $scalars]" projected_names(model) worst filled
        @test all(worst .< 1e-12)
        @test all(isfinite, interior(model.moisture_density))

        # (c), with the transform of the model when it is batched (the field-by-field one has the same coefficients)
        transform === :batched || return nothing
        names = EXT.spectral_scalar_names(model)
        fields = Oceananigans.prognostic_fields(model)
        # on the σ grid the layer density is pˢ / g
        g = model.thermodynamic_constants.gravitational_acceleration
        ρ() = interior(model.dynamics.surface_pressure)[:, 1, 1] ./ g
        water = EXT.all_water_densities(model)
        ρᵈ() = ρ() .- sum(interior(w)[:, 1, :] for w in water)
        value(name) = interior(fields[name])[:, 1, :] ./ (name ∈ EXT.water_mass_names(model) ? ρ() : ρᵈ())
        # power at the last degrees, which the projection takes out
        for name in names
            interior(fields[name]) .*= 1 .+ 1e-3 .* sind.(21 .* λ) .* cosd.(φ) .^ 21
        end
        before = Dict(name => value(name) for name in names)
        EXT.spectral_projection!(model, Δt)
        op = model.dynamics.discretization
        for name in names
            ĉ⁻, degrees, lmax = coefficients(model, before[name])
            ĉ, _, _ = coefficients(model, value(name))
            top = degrees .== lmax
            higher = (degrees .> 1) .& .!top
            scale = maximum(abs, ĉ⁻[higher, :])
            @test maximum(abs, ĉ⁻[top, :]) > 1e-6 * scale   # there was power to take out
            @test maximum(abs, ĉ[top, :]) < 1e-12 * scale
            # below it, the damped coefficients times the factor of the mass fixer
            damped = ĉ⁻[higher, :] .* op.damping[higher, 1]
            factor = real(sum(conj(damped) .* ĉ[higher, :]) / sum(abs2, damped))
            @info "projection of $name [$scalars]" factor - 1 maximum(abs, ĉ[top, :]) / scale maximum(abs, ĉ[higher, :] .- factor .* damped) / scale
            @test abs(factor - 1) < 1e-4
            @test maximum(abs, ĉ[higher, :] .- factor .* damped) < 1e-11 * scale
            @test maximum(abs, ĉ[higher, :]) < maximum(abs, ĉ⁻[higher, :])
        end
    end
end

# The batched and the field-by-field projections of the scalars agree to rounding
@testset "MIS spectral scalars: batched and field-by-field transforms agree" begin
    states = map((:batched, :fft)) do transform
        with_switches(; scalars = :all, transform) do
            model = moist_model()
            set_cloudy_flow!(model)
            for _ in 1:3
                time_step!(model, 1200)
            end
            map(ρc -> copy(interior(ρc)), densities(model))
        end
    end
    for (a, b) in zip(states...)
        @test maximum(abs, a .- b) < 1e-9 * maximum(abs, a)
    end
end

# (d), (e) `:none` is the stepper of before (the projection takes no scalar, the fill comes first); the
# semi-Lagrangian stepper is the same whatever the switch, moist and dry (with a tracer)
@testset "MIS spectral scalars: :none, and the semi-Lagrangian stepper unchanged" begin
    stepped(scalars; kw...) = with_switches(; scalars) do
        model = moist_model(; kw...)
        set_cloudy_flow!(model)
        for _ in 1:3
            time_step!(model, 1200)
        end
        map(f -> copy(parent(f)), Oceananigans.prognostic_fields(model))
    end
    none = stepped(:none)
    projected = stepped(:all)
    @test any(name -> none[name] != projected[name], keys(none))   # the switch changes MIS
    @test stepped(:none) == none                                    # deterministic
    # The semi-Lagrangian stepper takes the path of before whatever the switch (its bitwise identity with the
    # code before the switch is checked across processes, since two SISL models of one process differ at rounding)
    for microphysics in (one_moment(), nothing), scalars in (:all, :vapour, :vapour_tracers)
        with_switches(; scalars) do
            model = moist_model(; advection = EXT.SemiLagrangian(), microphysics)
            @test EXT.spectral_scalar_names(model) == ()
            set_cloudy_flow!(model)
            time_step!(model, 1200)
            @test all(f -> all(isfinite, interior(f)), Oceananigans.prognostic_fields(model))
        end
    end
end
