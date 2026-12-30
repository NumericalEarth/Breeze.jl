# Run with julia -O1 --project=/path/to/patched/Breeze.jl reflection.jl
# Optional arguments are explicit, standard, undamped and adaptive.
include(joinpath(@__DIR__, "..", "compare.jl"))

function reflection(stencil, td, dt, ratio)
    hill(x) = 500 + 250cospi(2x/4000)
    g = terrain_grid(64ratio, hill)
    tc = ThermodynamicConstants(Float64; gravitational_acceleration=0)
    dyn = CompressibleDynamics(td; terrain_discretization=stencil, base_pressure=1e5, reference_state=nothing)
    ts = td isa ExplicitTimeStepping ? :SSPRungeKutta3 : :MultirateInfinitesimalStep
    m = AtmosphereModel(g; dynamics=dyn, timestepper=ts, thermodynamic_constants=tc, advection=Centered(order=2))
    R = dry_air_gas_constant(tc)
    γ = 1 / (1 - R / tc.dry_air.heat_capacity)
    ρ₀ = 1e5 / (R * 300)
    ρ(x,z) = ρ₀ * (1 + 1e-6 * exp(-((x+1100)/1150)^2 - ((z-3500)/1150)^2))
    set!(m; ρ, θ=300., enforce_mass_conservation=false)
    V = volumes(g)
    E₀, M₀, _ = diagnostics(m, V, ρ₀, γ)
    peak = 0.
    samples = Array{Float64,3}(undef,64,32,7)
    for t in 0:(ratio == 1 ? 120 : 30)
        t > 0 && advance!(m, dt, round(Int,1/dt))
        if t % 5 == 0 && t <= 30
            mid = (1+ratio÷2):ratio
            samples[:,:,1+t÷5] = interior(m.dynamics.pressure)[first(mid):ratio:end,1,first(mid):ratio:end] .- 1e5
        end
        E,M,w = diagnostics(m,V,ρ₀,γ)
        @assert abs(M/M₀-1) < 1e-10 && w == 0 && isfinite(E)
        peak = max(peak,abs(E/E₀-1))
    end
    return samples,peak
end

function record(mode, name, td, dt, r)
    p,peak = reflection(schemes[name],td,dt,r)
    file = joinpath(@__DIR__, "$(mode)_$(name)_$(r)_$(dt).bin")
    write(file,p)
    @printf("%-9s %-8s ratio=%d dt=%.6f  peak_change_pct=%.8f\n",mode,name,r,dt,100peak)
    flush(stdout)
end

for mode in (isempty(ARGS) ? ("standard","explicit","undamped","adaptive") : ARGS)
    if mode == "explicit"
        for name in (:outside,:matched,:inside)
            record(mode,name,ExplicitTimeStepping(),0.0625,1)
            if name != :inside
                for r in (3,5)
                    record(mode,name,ExplicitTimeStepping(),0.25/r,r)
                end
            end
        end
    else
        td = mode == "standard" ? SplitExplicitTimeDiscretization(;substeps=4) :
             mode == "adaptive" ? SplitExplicitTimeDiscretization() :
             mode == "undamped" ? SplitExplicitTimeDiscretization(;substeps=4,forward_weight=0.5,damping=NoDivergenceDamping()) :
             error("unexpected mode")
        for name in keys(schemes), dt in (mode == "undamped" ? (0.25,) : (0.25,1.0))
            record(mode,name,td,dt,1)
        end
    end
end
