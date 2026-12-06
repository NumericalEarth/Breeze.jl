using Breeze
using Oceananigans
using Test

include("hydrostatic_moist_utils.jl")

using Oceananigans.TimeSteppers: update_state!
using Breeze.AtmosphereModels: AtmosphereModels, prognostic_field_names, grid_moisture_fractions
using Breeze.HydrostaticEquations: HydrostaticEquations, surface_precipitation_flux, water_densities,
                                   transported_water_densities, sedimenting_moment_names
using Breeze.HydrostaticMoistTurbulence: MoistTurbulentMixing, moist_turbulent_mixing_step!
using Breeze.Microphysics.PredictedParticleProperties: PredictedParticlePropertiesMicrophysics
using Breeze.PressureLevelDiscretization: PressureLevelVerticalDiscretization

#####
##### P3 on moist HydrostaticDynamics (h2p3): columns from warm to cold, supersaturated aloft, with
##### ice seeded aloft, stepped with the time stepper and the water advection of the AMIP driver.
#####

function p3_columns(; FT = Float64, Nx = 6, Nz = 20, top_pressure = 2e4, p₀ = 1e5, tracers = (),
                      timestepper = :SSPRungeKutta3, timestepper_kwargs = (;))
    η = range(1, top_pressure / p₀, length = Nz + 1)
    B = [max(0, (e - 0.4) / 0.6) for e in η]
    A = [e * p₀ - b * p₀ for (e, b) in zip(η, B)]
    A[1] = 0; B[1] = 1; B[end] = 0; A[end] = top_pressure
    grid = RectilinearGrid(CPU(), FT; size = (Nx, Nz), x = (0, 6e5), y = 0, z = PressureLevelVerticalDiscretization(A, B),
                           topology = (Periodic, Flat, Bounded), halo = (4, 4))
    microphysics = PredictedParticlePropertiesMicrophysics(FT)
    water() = WENO(FT; order = 5, bounds = (0, 1))
    moment() = WENO(FT; order = 5, bounds = (0.0, 1e20))
    scalar_advection = (ρθ = WENO(FT; order = 5), ρqᵛ = water(), ρqᶜˡ = water(), ρqʳ = water(), ρnʳ = moment(), ρqⁱ = water(),
                        ρnⁱ = moment(), ρqᶠ = water(), ρbᶠ = moment(), ρqʷⁱ = water(),
                        (isempty(tracers) ? (;) : (; ρe = WENO(FT; order = 5)))...)
    model = AtmosphereModel(grid; dynamics = HydrostaticDynamics(), microphysics, tracers, timestepper, timestepper_kwargs,
                            formulation = moist_formulation(), momentum_advection = VectorInvariant(), scalar_advection)
    θᵢ(x, z) = 262 + 14 * x / 6e5 + 3.5e-3 * z
    set!(model; pˢ = p₀, θ = θᵢ, qᵗ = (x, z) -> 0.012 * exp(-z / 2500), u = 10)
    # Ice aloft: 1e-4 kg/kg with 1e5 kg⁻¹, unrimed
    ρ = model.dynamics.density
    μ = model.microphysical_fields
    ρh = Array(interior(ρ))
    zc = znodes(grid, Center())
    ice = [z > 4000 ? 1e-4 : 0.0 for x in 1:Nx, y in 1:1, z in zc]
    interior(μ.ρqⁱ) .= ρh .* ice
    interior(μ.ρnⁱ) .= ρh .* ice .* 1e9   # 1e5 kg⁻¹ where qⁱ = 1e-4
    update_state!(model)
    return model
end

layer_depths(model) = reshape([Oceananigans.Operators.Δzᶜᶜᶜ(1, 1, k, model.grid) for k in 1:size(model.grid, 3)], 1, 1, :)
mass_per_area(model, f) = sum(Array(interior(f)) .* layer_depths(model))
# per column: on a PressureLevelGrid every column has its own layer depths
total_water(model) = sum(column_water(model))

@testset "P3 on moist HydrostaticDynamics" begin
    @testset "interface" begin
        model = p3_columns()
        names = prognostic_field_names(model.microphysics)
        @test HydrostaticEquations.supports_hydrostatic_dynamics(model.microphysics)
        @test HydrostaticEquations.requires_pressure_level_grid(model.microphysics)
        # only the masses are water; every prognostic is carried
        @test length(water_densities(model)) == 1 + 4
        @test length(transported_water_densities(model)) == 1 + length(names)
        @test Set(keys(model.sedimentation)) == Set((:ρqᶜˡ, :ρqʳ, :ρqⁱ, :ρqʷⁱ))
        @test Set(sedimenting_moment_names(model.microphysics, model.microphysical_fields)) == Set((:ρnʳ, :ρnⁱ, :ρqᶠ, :ρbᶠ))
        # what radiation sees: liquid = cloud + rain + liquid on ice, ice = qⁱ
        time_step!(model, 120.0)   # cloud liquid forms in the supersaturated layers
        μ = model.microphysical_fields
        i, k = 5, 3
        ρᵏ = model.dynamics.density[i, 1, k]
        q = grid_moisture_fractions(i, 1, k, model.grid, model.microphysics, ρᵏ, μ.qᵛ[i, 1, k], μ)
        @test q.liquid ≈ μ.qᶜˡ[i, 1, k] + μ.qʳ[i, 1, k] + μ.qʷⁱ[i, 1, k]
        @test q.ice ≈ μ.qⁱ[i, 1, k]
        @test maximum(Array(interior(μ.qᶜˡ))) > 0
        k = 18
        q = grid_moisture_fractions(i, 1, k, model.grid, model.microphysics, model.dynamics.density[i, 1, k], μ.qᵛ[i, 1, k], μ)
        @test q.ice ≈ μ.qⁱ[i, 1, k] > 0
    end

    # SSPRK3 is unstable at Δt = 600 s on these columns for 1M as well (diagnostic h2p3 job 25302): it steps at 120 s
    for (label, ts, kw, Δt, steps) in (("SSPRK3", :SSPRungeKutta3, (;), 120.0, 180),
                            ("GW-MIS (driver)", :GravityWaveMultirateInfinitesimalStep,
                             (; tableau = :ConvexLinearMIS6, inner_solver = Breeze.HydrostaticEquations.VerletSubsteps(), moist_gravity_wave_operator = true), 600.0, 36))
        @testset "stepping, positivity, water ledger, moments: $label" begin
            model = p3_columns(; timestepper = ts, timestepper_kwargs = kw)
            μ = model.microphysical_fields
            rain = model.dynamics.moisture.ledger.surface_rain
            flux = surface_precipitation_flux(model.dynamics)
            W₀ = total_water(model) + sum(Array(interior(rain)))
            nⁱ₀ = mass_per_area(model, μ.ρnⁱ)
            ground = 0.0; frozen = 0.0; worst = 0.0
            for n in 1:steps
                before = Array(interior(rain))
                time_step!(model, Δt)
                increment = Array(interior(rain)) .- before
                @test all(isfinite, Array(interior(flux.total)))
                @test sum(Array(interior(flux.total))) * Δt ≈ sum(increment) rtol = 1e-10 atol = 1e-14
                ground += sum(increment); frozen += sum(Array(interior(flux.frozen))) * Δt
                for name in prognostic_field_names(model.microphysics)
                    a = Array(interior(μ[name]))
                    @test all(isfinite, a)
                    worst = min(worst, minimum(a) / max(maximum(abs, a), 1e-30))
                end
            end
            W = total_water(model) + sum(Array(interior(rain)))
            residual = (W - W₀) / W₀
            @info "P3 hydrostatic $label: ground $ground kg/m² (frozen $frozen), water residual $residual, worst relative negative $worst, " *
                  "column ice number $(mass_per_area(model, μ.ρnⁱ)) (start $nⁱ₀), max sedimentation Courant $(maximum(model.dynamics.moisture.ledger.maximum_sedimentation_courant))"
            @test ground > 0
            @test frozen > 0
            @test abs(residual) < 1e-9
            @test worst > -5e-3   # GW-MIS is not positivity-preserving (moist_bounded_water_advection.jl); 1M reaches -2e-5 on these columns
            # the rime is part of the ice, and the moments fall with the masses: no ice number without ice
            qi = Array(interior(μ.ρqⁱ)); ni = Array(interior(μ.ρnⁱ)); qf = Array(interior(μ.ρqᶠ))
            @test all(qf .≤ qi .* (1 + 1e-6) .+ 1e-14)
            @test all((qi .> 1e-12) .| (ni .< 1e3))
        end
    end

    @testset "TKE column physics (MoistTurbulentMixing) with P3" begin
        model = p3_columns(; tracers = (:ρe,), timestepper = :GravityWaveMultirateInfinitesimalStep,
                             timestepper_kwargs = (; tableau = :ConvexLinearMIS6, inner_solver = Breeze.HydrostaticEquations.VerletSubsteps(), moist_gravity_wave_operator = true))
        mixing = MoistTurbulentMixing(model)
        set!(mixing.surface_fluxes.vapor_flux, 5e-5)
        W₀ = total_water(model)
        for n in 1:6
            time_step!(model, 600.0)
            moist_turbulent_mixing_step!(mixing, model, 600.0)
            for name in prognostic_field_names(model.microphysics)
                @test all(isfinite, Array(interior(model.microphysical_fields[name])))
            end
            @test all(isfinite, Array(interior(model.formulation.potential_temperature_density)))
        end
        @test all(isfinite, Array(interior(model.tracers.ρe)))
        @test minimum(Array(interior(model.tracers.ρe))) ≥ 0
    end
end
