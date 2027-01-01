# Uniform potential temperature and uniform water vapor under a strongly unbalanced jet: both stay uniform if every
# mass flux the multirate step hands to heat and water, the moisture content of the substeps included, is the same one.
# Usage: julia theta_test.jl N DAYS PLACE...   (PLACE none, or a mountain: vertex | edge | middle)
include(joinpath(@__DIR__, "moist_tests.jl"))

const θ₀, q₀ = 300.0, parse(Float64, get(ENV, "PROTO_VAPOR", "1e-3"))

function uniformity(model, N)
    θ = 0.0; q = 0.0; w = 0.0
    for p in 1:6
        θᵖ = getregion(model.formulation.potential_temperature, p)
        ρ = getregion(model.dynamics.total_density, p); ρq = getregion(model.moisture_density, p)
        wᵖ = getregion(model.velocities.w, p)
        for k in 1:Nz, j in 1:N, i in 1:N
            θ = max(θ, abs(θᵖ[i, j, k] / θ₀ - 1))
            q = q₀ == 0 ? 0.0 : max(q, abs(ρq[i, j, k] / ρ[i, j, k] / q₀ - 1))
            w = max(w, abs(wᵖ[i, j, k]))
        end
    end
    return (; θ, q, w)
end

N, days = parse(Int, ARGS[1]), parse(Float64, ARGS[2])
case = case_definition("jet")
Δt = parse(Float64, get(ENV, "PROTO_DT", "600"))
for place in ARGS[3:end], scheme in ("new", "old")
    topography = place == "none" ? nothing : mountain(mountain_center(place, N), 2000.0)
    model = build_model(scheme, case, N; topography)
    set!(model; θ = (λ, φ, z) -> θ₀, qᵛ = (λ, φ, z) -> q₀, ρ = (λ, φ, z) -> density(case, λ, φ, z),
         u = (λ, φ, z) -> east_north(case, λ, φ)[1], v = (λ, φ, z) -> east_north(case, λ, φ)[2])
    for n in 0:round(Int, days * 86400 / Δt)
        n > 0 && time_step!(model, Δt)
        if n % round(Int, 0.25 * 86400 / Δt) == 0 || n == 1
            d = uniformity(model, N)
            @printf("THETA %s C%d %s day %5.2f  max|θ/θ₀-1| %.2e max|q/q₀-1| %.2e max|w| %.3f m/s\n",
                    place, N, scheme, n * Δt / 86400, d.θ, d.q, d.w)
            flush(stdout)
        end
    end
end
