# The same 20 steps over a mountain with the production halos (5, 5, 4) and with (6, 6, 5)
include(joinpath(@__DIR__, "moist_tests.jl"))
N = 24
case = case_definition("jet")
results = map((("6", "5"), ("5", "4"))) do (H, Hz)
    ENV["PROTO_HALO"] = H; ENV["PROTO_ZHALO"] = Hz
    model = build_model("new", case, N; topography = mountain(mountain_center("vertex", N), 2000.0), microphysics = one_moment(Float64))
    initialize_moist!(model, case, "jet", "new")
    for n in 1:20
        time_step!(model, 600.0)
    end
    map(f -> [getregion(f, p)[i, j, k] for i in 1:N, j in 1:N, k in 1:Nz, p in 1:6],
        (model.momentum.ρu, model.momentum.ρv, model.momentum.ρw, model.dynamics.dry_density, model.moisture_density))
end
for (name, a, b) in zip(("ρu", "ρv", "ρw", "ρᵈ", "ρqᵛ"), results...)
    @printf("HALO %-4s largest difference %.3e of %.3e\n", name, maximum(abs, a .- b), maximum(abs, a))
end
