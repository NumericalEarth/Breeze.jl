# Wall time of one outer step on one GPU, Float32, moist, new against present scheme, on the flat and the
# terrain-following cube. Usage: julia time_steps.jl N PLACE...   (PLACE none, or a mountain: vertex | edge | middle)
include(joinpath(@__DIR__, "moist_tests.jl"))
using CUDA, Statistics

N = parse(Int, ARGS[1])
case = case_definition("jet")
Δt = parse(Float64, get(ENV, "PROTO_DT", "600"))
for place in ARGS[2:end], scheme in ("old", "new", "old", "new")
    topography = place == "none" ? nothing : mountain(mountain_center(place, N), 2000.0)
    model = build_model(scheme, case, N; topography, microphysics = one_moment(Float32), FT = Float32, arch = GPU())
    set!(model; ρ = (λ, φ, z) -> density(case, λ, φ, z), θ = (λ, φ, z) -> T₀ * (p₀ / pressure(case, λ, φ, z))^(Rᵈ / cᵖ),
         qᵛ = moisture("jet", case), u = (λ, φ, z) -> east_north(case, λ, φ)[1], v = (λ, φ, z) -> east_north(case, λ, φ)[2])
    for n in 1:5
        time_step!(model, Float32(Δt))
    end
    CUDA.synchronize()
    times = map(1:5) do block
        t = time_ns()
        for n in 1:10
            time_step!(model, Float32(Δt))
        end
        CUDA.synchronize()
        (time_ns() - t) / 1e7
    end
    substepper = model.timestepper.substepper
    @printf("TIME %s C%d Nz%d %-6s %s: ms/step median %.1f (min %.1f max %.1f), Δt %.0f s, substeps per stage %s, finite %s, %s\n",
            place, N, Nz, scheme, topography === nothing ? "flat grid" : "terrain", median(times), minimum(times), maximum(times), Δt,
            [Breeze.CompressibleEquations.stage_substep_count_and_size(substepper.substep_distribution, β, Float32(Δt),
                substepper.minimum_horizontal_spacing, model.thermodynamic_constants, substepper.acoustic_cfl, substepper.substeps)[1] for β in model.timestepper.tableau.d],
            all(isfinite, Array(parent(getregion(model.velocities.u, 1)))), CUDA.name(CUDA.device()))
    flush(stdout)
end
