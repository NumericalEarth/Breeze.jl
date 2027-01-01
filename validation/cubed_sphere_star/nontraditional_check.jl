# The 2Ω cos φ terms beside vertex frames that hold f.
# Usage: julia nontraditional_check.jl N
using Test
include(joinpath(@__DIR__, "dry_prototype.jl"))
using Oceananigans.Coriolis: x_f_cross_U, y_f_cross_U, z_f_cross_U
using Oceananigans.Operators: Δzᶠᶜᶜ, Δzᶜᶠᶜ, Δzᶜᶜᶠ, ℑzᵃᵃᶠ, Azᶜᶜᶠ
const AM = Breeze.AtmosphereModels

N = parse(Int, ARGS[1])
const U = 30.0
case = case_definition("rotation")

# The prototype model without its Coriolis force, and with the terms asked for
function with_coriolis(model_N, coriolis)
    model = build_model("new", case, model_N)
    return AtmosphereModel(model.grid; dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization();
                               reference_potential_temperature = z -> T₀ * exp(g * z / (cᵖ * T₀))),
                           momentum_advection = MomentumCoupledVelocityWENOVectorInvariant(order = 5, upwinding = KineticEnergyUpwinding(),
                               reconstruction_geometry = VertexFrames(planetary_vorticity = HydrostaticSphericalCoriolis())),
                           coriolis, timestepper = :MultirateInfinitesimalStep)
end

function state!(model)
    set!(model; ρ = (λ, φ, z) -> density(case, λ, φ, z), θ = (λ, φ, z) -> T₀ * (p₀ / pressure(case, λ, φ, z))^(Rᵈ / cᵖ))
    set_line_mean_velocity!(model.velocities, case.wind)
    set_momentum_from_velocities!(model)
    set!(model.momentum.ρw, (λ, φ, z) -> cosd(3λ) * cosd(φ)^2 * sin(π * z / H))
    update_state!(model)
    return model
end

@testset "nontraditional Coriolis terms" begin
    @test_throws ArgumentError state!(with_coriolis(N, HydrostaticSphericalCoriolis()))

    bare = state!(with_coriolis(N, nothing))
    model = state!(with_coriolis(N, NontraditionalSphericalCoriolis()))
    term = AM.momentum_coriolis(model.advection.momentum, model.coriolis)
    full = SphericalCoriolis()

    # The tendencies differ by the terms alone: f is counted once, by the frames
    errors = zeros(3); sizes = zeros(3); power = zeros(2); z_error = zeros(2, 2); z_size = 0.0
    for p in 1:6
        g′ = getregion(model.grid, p)
        G, G₀ = model.timestepper.Gⁿ, bare.timestepper.Gⁿ
        gu, gv, gw = getregion(G.ρu, p) , getregion(G.ρv, p), getregion(G.ρw, p)
        gu₀, gv₀, gw₀ = getregion(G₀.ρu, p), getregion(G₀.ρv, p), getregion(G₀.ρw, p)
        m = (getregion(model.momentum.ρu, p), getregion(model.momentum.ρv, p), getregion(model.momentum.ρw, p))
        V = (getregion(model.velocities.u, p), getregion(model.velocities.v, p), getregion(model.velocities.w, p))
        Su = getregion(term.normal_u, p); Sv = getregion(term.normal_v, p)
        ρ = getregion(model.dynamics.dry_density, p)
        t = getregion(term, p)
        for k in 2:Nz-1, j in 1:N, i in 1:N
            x = x_f_cross_U(i, j, k, g′, t, m); y = y_f_cross_U(i, j, k, g′, t, m)
            z = AM.z_coriolis_termᶜᶜᶠ(i, j, k, g′, t, m, V, getregion(model.dynamics, p))
            for (n, (d, term_value)) in enumerate(((gu[i, j, k] - gu₀[i, j, k], x), (gv[i, j, k] - gv₀[i, j, k], y), (gw[i, j, k] - gw₀[i, j, k], z)))
                errors[n] = max(errors[n], abs(d + term_value)); sizes[n] = max(sizes[n], abs(term_value))
            end
            # Against -2Ω cos φ times the eastward wind: the new term and the model's own z term with line-mean values
            φ = g′.φᶜᶜᵃ[i, j]
            exact = -2Ω * U * cosd(φ)^2 * ℑzᵃᵃᶠ(i, j, k, g′, ρ)
            own = ℑzᵃᵃᶠ(i, j, k, g′, ρ) * z_f_cross_U(i, j, k, g′, full, V)
            where_ = ring(i, j, N) <= 2 ? 1 : 2
            z_error[1, where_] = max(z_error[1, where_], abs(z - exact))
            z_error[2, where_] = max(z_error[2, where_], abs(own - exact))
            z_size = max(z_size, abs(exact))
        end
    end

    # Energy exchange of the pair with uniform density, all levels: Σ Δx Δy Δz (S u) F_u + Σ Az Δz w F_w
    for p in 1:6
        fill!(parent(getregion(model.dynamics.dry_density, p)), 1)
        parent(getregion(model.momentum.ρw, p)) .= parent(getregion(model.velocities.w, p))
    end
    for p in 1:6
        g′ = getregion(model.grid, p)
        t = getregion(term, p)
        m = (getregion(model.momentum.ρu, p), getregion(model.momentum.ρv, p), getregion(model.momentum.ρw, p))
        V = (getregion(model.velocities.u, p), getregion(model.velocities.v, p), getregion(model.velocities.w, p))
        Su = getregion(term.normal_u, p); Sv = getregion(term.normal_v, p)
        for k in 1:Nz, j in 1:N, i in 1:N
            pu = -Δxᶠᶜᶜ(i, j, k, g′) * Δyᶠᶜᶜ(i, j, k, g′) * Δzᶠᶜᶜ(i, j, k, g′) * Su[i, j, k] * x_f_cross_U(i, j, k, g′, t, m)
            pv = -Δxᶜᶠᶜ(i, j, k, g′) * Δyᶜᶠᶜ(i, j, k, g′) * Δzᶜᶠᶜ(i, j, k, g′) * Sv[i, j, k] * y_f_cross_U(i, j, k, g′, t, m)
            pw = k == 1 ? 0.0 : -Azᶜᶜᶠ(i, j, k, g′) * Δzᶜᶜᶠ(i, j, k, g′) * V[3][i, j, k] *
                                AM.z_coriolis_termᶜᶜᶠ(i, j, k, g′, t, m, V, getregion(model.dynamics, p))
            power[1] += pu + pv + pw
            power[2] += abs(pu) + abs(pv) + abs(pw)
        end
    end

    @printf("NONTRADITIONAL C%d tendency difference minus terms %.2e %.2e %.2e of %.2e %.2e %.2e\n", N, errors..., sizes...)
    @printf("NONTRADITIONAL C%d energy exchange %.2e of %.2e\n", N, power...)
    @printf("NONTRADITIONAL C%d z term error against exact, relative: new %.2e near vertices, %.2e elsewhere; present formula %.2e, %.2e\n",
            N, z_error[1, 1] / z_size, z_error[1, 2] / z_size, z_error[2, 1] / z_size, z_error[2, 2] / z_size)
    @test all(errors .< 1e-10 .* max.(sizes, 1e-3))
    @test abs(power[1]) < 1e-12 * power[2]
end
