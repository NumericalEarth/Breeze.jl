# The OLD cube momentum scheme (no new option) stepped from one state; the fields are saved for
# comparison between the baseline packages and the ported ones. Usage: julia old_scheme_dump.jl out.jls [configuration]
using Breeze, Oceananigans, Serialization, Printf
using Oceananigans.Utils: getregion
using Oceananigans.TimeSteppers: update_state!, time_step!

const N, Nz, H = 12, 8, 16e3
results = Dict{String, Any}()
for (name, scheme, kw) in (
        ("default_explicit",  MomentumCoupledVelocityWENOVectorInvariant(order=5), (;)),
        ("coupled_aiva_mis", MomentumCoupledVelocityWENOVectorInvariant(order=5,
                                 cross_scheme = Centered(order=2),
                                 divergence_split = Breeze.Advection.VelocityDifference(Breeze.Advection.SelfUpwindedCornerDivergence()),
                                 time_discretization = AdaptiveVerticallyImplicitDiscretization(cfl=0.5)),
                             (; timestepper = :MultirateInfinitesimalStep)))
    length(ARGS) > 1 && name != ARGS[2] && continue
    println("CONFIG ", name); flush(stdout)
    grid = ConformalCubedSphereGrid(CPU(); panel_size = (N, N, Nz), z = (0, H), horizontal_direction_halo = 6, z_halo = 5)
    model = AtmosphereModel(grid; dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature = 300),
                            momentum_advection = scheme, coriolis = SphericalCoriolis(), kw...)
    set!(model; ρ = (λ, φ, z) -> 1.2 * exp(-z / 8.8e3),
                θ = (λ, φ, z) -> 300 * exp(z * 1e-4 / 9.81) + 2 * exp(-((λ - 40)^2 + (φ - 30)^2) / 400),
                u = (λ, φ, z) -> 30 * cosd(φ) + 10 * sind(2φ)^2 * z / H)
    for n in 1:5
        time_step!(model, 60)
    end
    fields = (; ρu = model.momentum.ρu, ρv = model.momentum.ρv, ρw = model.momentum.ρw,
                ρ = model.dynamics.dry_density, θ = model.formulation.potential_temperature)
    results[name] = map(f -> [Array(interior(getregion(f, p))) for p in 1:6], fields)
    for (key, f) in pairs(results[name])
        @printf("DUMP %s %s maxabs %.17g sum %.17g\n", name, key, maximum(a -> maximum(abs, a), f), sum(sum, f))
    end
    flush(stdout)
    grid1 = getregion(grid, 2)
    results[name * "_metrics"] = (; Az = Array(grid1.Azᶜᶜᵃ[1:N, 1:N]), Δx = Array(grid1.Δxᶠᶜᵃ[1:N, 1:N]), Δy = Array(grid1.Δyᶜᶠᵃ[1:N, 1:N]))
end
serialize(ARGS[1], results)
