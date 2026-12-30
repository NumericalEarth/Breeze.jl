# Compare production damping to a time-refinement test with damping disabled.
# Compare against the explicit default and matched references by evaluating
# both solutions on exactly the same coarse grid, with centered advection.
include("compare.jl")


function wind_model(st, td, ts)
    g = terrain_grid(64, x -> 250exp(-(x/4000)^2) * cospi(x/4000)^2)
    θ(z) = 300exp(1e-4z/9.80665)
    θ(x, z) = θ(z)
    dynamics = CompressibleDynamics(td; terrain_discretization=st, base_pressure=1e5, reference_potential_temperature=θ)
    m = AtmosphereModel(g; dynamics, timestepper=ts, advection=Centered(order=2))
    set!(m; ρ=m.dynamics.reference_state.density, θ, u=10., w=0., enforce_mass_conservation=false)
    return m
end

function run_wind(st, td, ts, dt)
    m = wind_model(st, td, ts)
    V = volumes(m.grid).c
    M₀ = sum(V .* interior(m.dynamics.dry_density))
    advance!(m, dt, round(Int,120/dt))
    M = sum(V .* interior(m.dynamics.dry_density))
    w = Array(interior(m.velocities.w))
    flux = maximum(abs, interior(m.dynamics.contravariant_vertical_momentum)[:,:,1])
    @test abs(M/M₀-1) < 1e-11
    @test flux < 1e-12
    @test m.clock.time ≈ 120
    @test 1.0 < maximum(abs,w) < 3.0
    @printf("%-26s %-26s dt=%7.4f  max|w|=%.5f  mass=%.2e  ground=%.2e\n",
            nameof(typeof(st)),ts,dt,maximum(abs,w),abs(M/M₀-1),flux)
    flush(stdout)
    return w
end

@testset "Stratified wind over a ridge with MIS" begin
    for s in (schemes.matched,schemes.outside,schemes.inside)
        explicit = run_wind(s, ExplicitTimeStepping(), :SSPRungeKutta3, 0.125)
        # With the default damping, the effective diffusivity scales as
        # Δx²/Δτ. Record this sensitivity separately from the refinement test.
        defaults = SplitExplicitTimeDiscretization(; substeps=4)
        damped1 = run_wind(s, defaults, :MultirateInfinitesimalStep, 1.0)
        damped2 = run_wind(s, defaults, :MultirateInfinitesimalStep, 0.5)
        @printf("Default damping RMS differences, in m/s  %.6g -> %.6g\n",
                sqrt(mean(abs2,damped1-explicit)),sqrt(mean(abs2,damped2-explicit)))
        acoustic = SplitExplicitTimeDiscretization(; substeps=4, damping=NoDivergenceDamping())
        coarse = run_wind(s, acoustic, :MultirateInfinitesimalStep, 1.0)
        fine = run_wind(s, acoustic, :MultirateInfinitesimalStep, 0.5)
        e₁,e₂ = (sqrt(mean(abs2,w-explicit)) for w in (coarse,fine))
        @printf("Damping off RMS differences, in m/s  %.6g -> %.6g\n",e₁,e₂)
        flush(stdout)
        @test e₂ < e₁
    end
end
