# Run with julia --project=/path/to/patched/Breeze.jl -O1 compare.jl
using Oceananigans, Breeze, Printf, Statistics, Test
using Oceananigans.Operators: Vᶜᶜᶜ, Vᶠᶜᶜ, Vᶜᶜᶠ
using Breeze.Thermodynamics: dry_air_gas_constant
using Breeze.CompressibleEquations: AdjointPressureFlux
using Breeze.TerrainFollowingDiscretization: TerrainFollowingVerticalDiscretization, LinearDecay,
                                             materialize_terrain!, SlopeOutsideInterpolation, SlopeInsideInterpolation

const schemes = (outside=SlopeOutsideInterpolation(), inside=SlopeInsideInterpolation(), matched=AdjointPressureFlux())
const mis = get(ENV, "TERRAIN_MIS", "false") == "true"
const stepper = mis ? :MultirateInfinitesimalStep : :SSPRungeKutta3
time_scheme() = mis ? SplitExplicitTimeDiscretization(; substeps=4, forward_weight=0.5, damping=NoDivergenceDamping()) : ExplicitTimeStepping()
const output = get(ENV, "TERRAIN_OUTPUT", mis ? joinpath(@__DIR__, "mis") : @__DIR__)
mkpath(output)

function terrain_grid(n, hill)
    faces = collect(range(0.0, 16000.0, length=n÷2+1))
    z = TerrainFollowingVerticalDiscretization(faces; formulation=LinearDecay())
    grid = RectilinearGrid(CPU(); size=(n, n÷2), halo=(4, 4), x=(-16000.0, 16000.0), z,
                           topology=(Periodic, Flat, Bounded))
    materialize_terrain!(grid, hill)
    return grid
end

function sound_model(stencil, n, wavelength, amplitude)
    hill(x) = 500 + 250cospi(2x/wavelength)
    grid = terrain_grid(n, hill)
    constants = ThermodynamicConstants(Float64; gravitational_acceleration=0)
    dynamics = CompressibleDynamics(time_scheme(); terrain_discretization=stencil,
                                    base_pressure=1e5, reference_state=nothing)
    model = AtmosphereModel(grid; dynamics, timestepper=stepper, thermodynamic_constants=constants, advection=Centered(order=2))
    R = dry_air_gas_constant(constants)
    γ = 1 / (1 - R / constants.dry_air.heat_capacity)
    ρ₀ = 1e5 / (R * 300)
    ρ(x, z) = ρ₀ * (1 + amplitude * exp(-((x+1100)/1150)^2 - ((z-3500)/1150)^2))
    set!(model; ρ, θ=300.0, enforce_mass_conservation=false)
    return model, ρ₀, γ
end

function volumes(g)
    nx, _, nz = size(g)
    c = [Vᶜᶜᶜ(i, 1, k, g) for i in 1:nx, j in 1:1, k in 1:nz]
    u = [Vᶠᶜᶜ(i, 1, k, g) for i in 1:nx, j in 1:1, k in 1:nz]
    w = [Vᶜᶜᶠ(i, 1, k, g) for i in 1:nx, j in 1:1, k in 1:nz+1]
    w[:, :, 1] .= c[:, :, 1] ./ 2
    w[:, :, end] .= c[:, :, end] ./ 2
    return (; c, u, w)
end

function diagnostics(m, V, ρ₀, γ)
    ρ = interior(m.dynamics.dry_density)
    p = interior(m.dynamics.pressure)
    U = interior(m.momentum.ρu)
    W = interior(m.momentum.ρw)
    potential = sum(@. V.c * (p - 1e5)^2) / (2γ * 1e5)
    kinetic = (sum(@. V.u * U^2) + sum(@. V.w * W^2)) / (2ρ₀)
    mass = sum(V.c .* ρ)
    normal = maximum(abs, interior(m.dynamics.contravariant_vertical_momentum)[:, :, 1])
    return potential + kinetic, mass, normal
end

function pulse(io, name, stencil; dt, wavelength=4000, amplitude=1e-6, n=64, stop=120)
    m, ρ₀, γ = sound_model(stencil, n, wavelength, amplitude)
    V = volumes(m.grid)
    E₀, M₀, _ = diagnostics(m, V, ρ₀, γ)
    error = mass = normal = 0.0
    for step in 0:round(Int, stop/dt)
        step > 0 && time_step!(m, dt)
        step % round(Int, 1/dt) == 0 || continue
        E, M, w = diagnostics(m, V, ρ₀, γ)
        error = max(error, abs(E/E₀ - 1))
        mass = max(mass, abs(M/M₀ - 1))
        normal = max(w, normal)
        @printf(io, "%s,%d,%.6g,%.6g,%.2f,%.13e,%.13e,%.6g\n", name, wavelength, amplitude, dt, step*dt, E/E₀-1, M/M₀-1, w)
    end
    flush(io)
    @printf("pulse %-8s λ=%d amp=%.1e dt=%.4f max|ΔE/E|=%.6e max|ΔM/M|=%.3e wall=%.3e\n",
            name, wavelength, amplitude, dt, error, mass, normal)
    flush(stdout)
    return (; error, mass, normal)
end

function mountain_model(stencil, n)
    hill(x) = 250exp(-(x/4000)^2) * cospi(x/4000)^2
    grid = terrain_grid(n, hill)
    θ(z) = 300exp(1e-4z/9.80665)
    θ(x, z) = θ(z)
    dynamics = CompressibleDynamics(time_scheme(); terrain_discretization=stencil,
                                    base_pressure=1e5, reference_potential_temperature=θ)
    model = AtmosphereModel(grid; dynamics, timestepper=stepper, advection=Centered(order=2))
    set!(model; ρ=model.dynamics.reference_state.density, θ, u=10.0, w=0.0, enforce_mass_conservation=false)
    return model
end

function mountain(name, stencil, n; stop=120)
    m = mountain_model(stencil, n)
    dt = 0.25 * 64/n
    time_step!(m, dt)
    steps = round(Int, stop/dt) - 1
    elapsed = @elapsed for _ in 1:steps
        time_step!(m, dt)
    end
    w = Array(interior(m.velocities.w))[:, 1, :]
    @printf("mountain %-8s n=%3d t=%.2f s wmax=%.5f m/s %.4f ms/step\n",
            name, n, m.clock.time, maximum(abs, w), 1e3elapsed/steps)
    flush(stdout)
    return w
end

function compare_mountain()
    coarse = Dict(name=>mountain(name, st, 64) for (name, st) in pairs(schemes))
    open(joinpath(output, "mountain.csv"), "w") do io
        println(io, "name,reference,ratio,rms_all,rms_interior,rms_ground,maximum")
        for ratio in (3, 5), ref in (:outside, :matched)
            fine = mountain(ref, schemes[ref], ratio*64)
            truth = fine[1+ratio÷2:ratio:end, 1:ratio:end]
            for name in keys(schemes)
                e = coarse[name] .- truth
                rms(a) = sqrt(mean(abs2, a))
                err = (rms(e), rms(e[:, 2:end-1]), rms(e[:, 1]), maximum(abs, e))
                @printf(io, "%s,%s,%d,%.10e,%.10e,%.10e,%.10e\n", name, ref, ratio, err...)
                @printf("  %-8s vs %s ×%d RMS all/interior/wall, max (m/s) %.5g %.5g %.5g %.5g\n", name, ref, ratio, err...)
            end
            flush(io)
            flush(stdout)
        end
    end
end

function compare_pulse()
    open(joinpath(output, "pulse.csv"), "w") do io
        println(io, "name,wavelength,amplitude,dt,t,relative_energy_change,relative_mass_change,max_wall_mass_flux")
        for (λ, amp, dt) in ((4000, 1e-6, 0.25), (4000, 1e-6, 0.125), (4000, 1e-6, 0.0625),
                             (4000, 1e-5, 0.0625), (8000, 1e-6, 0.0625))
            interval = mis ? 4dt : dt
            r = map(st -> pulse(io, st, schemes[st]; dt=interval, wavelength=λ, amplitude=amp), keys(schemes))
            @test all(s -> s.mass < 1e-11 && s.normal < 1e-12, r)
            if mis
                @test all(s -> s.error < 0.1, r)
            else
                @test r[3].error < min(r[1].error, r[2].error)
            end
        end
    end
end

function benchmark()
    open(joinpath(output, "timing.csv"), "w") do io
        println(io, "name,n,trial,ms_per_step")
        for n in (64, 128)
            m = map(st -> mountain_model(st, n), schemes)
            dt = 0.2 * 64/n
            for model in m
                advance!(model, dt, 5)
            end
            for trial in 1:7, name in circshift(collect(keys(schemes)), trial)
                model = m[name]
                t = @elapsed advance!(model, dt, 80)
                println(io, name, ",", n, ",", trial, ",", t*1000/80)
            end
        end
    end
end

function advance!(m, dt, n)
    for _ in 1:n
        time_step!(m, dt)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    isempty(ARGS) || "pulse" in ARGS ? (@testset "Acoustic pulse" compare_pulse()) : nothing
    (isempty(ARGS) || "mountain" in ARGS) && compare_mountain()
    (isempty(ARGS) || "timing" in ARGS) && benchmark()
end
