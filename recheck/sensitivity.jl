# Hold the mean height, width of the pulse and horizontal wavelength fixed.
include(joinpath(@__DIR__, "..", "compare.jl"))

function run_case(io, name, st, h, dt, n)
    hill(x) = 500 + h*cospi(2x/4000)
    g = terrain_grid(64, hill)
    tc = ThermodynamicConstants(Float64; gravitational_acceleration=0)
    td = SplitExplicitTimeDiscretization(; substeps=n, forward_weight=0.5, damping=NoDivergenceDamping())
    dyn = CompressibleDynamics(td; terrain_discretization=st, base_pressure=1e5, reference_state=nothing)
    m = AtmosphereModel(g; dynamics=dyn, timestepper=:MultirateInfinitesimalStep, thermodynamic_constants=tc, advection=Centered(order=2))
    R = dry_air_gas_constant(tc)
    γ = 1 / (1 - R / tc.dry_air.heat_capacity)
    ρ₀ = 1e5 / (R * 300)
    ρ(x,z) = ρ₀ * (1 + 1e-6 * exp(-((x+1100)/1150)^2 - ((z-3500)/1150)^2))
    set!(m; ρ, θ=300., enforce_mass_conservation=false)
    V = volumes(g)
    E₀, M₀, _ = diagnostics(m, V, ρ₀, γ)
    peak = mass = wall = 0.
    for s in 0:round(Int,120/dt)
        s > 0 && time_step!(m,dt)
        s % max(1,round(Int,1/dt)) == 0 || continue
        E,M,w = diagnostics(m,V,ρ₀,γ)
        peak = max(peak,abs(E/E₀-1))
        mass = max(mass,abs(M/M₀-1))
        wall = max(w,wall)
        println(io,join((name,h,dt,n,s*dt,E/E₀-1,M/M₀-1,w),","))
    end
    flush(io)
    @printf("%-8s  h=%3d m dt=%4.2f s n=%2d  max|ΔE|/E₀=%10.6f%%   mass=%.2e  wall=%.2e\n",name,h,dt,n,100peak,mass,wall)
    flush(stdout)
    @test isfinite(peak) && mass < 1e-10 && wall == 0.
    return peak
end
@testset "MIS over flat and corrugated terrain" begin
    open(joinpath(@__DIR__,"sensitivity.csv"),"w") do io
        println(io,"name,height,dt,substeps,time,relative_energy_change,relative_mass_change,wall_flux")
        for (h,dt,n) in ((250,2.,4),(0,1.,4),(500,1.,4),(125,1.,4),
                         (250,1.,8),(250,1.,16),(0,0.25,4),(125,0.25,4),(500,0.25,4))
            peaks = [run_case(io,name,schemes[name],h,dt,n) for name in keys(schemes)]
            h == 0 && @test maximum(peaks) - minimum(peaks) < 1e-10
        end
    end
end
