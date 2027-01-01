# Terrain on the cubed sphere, dry, "new" (star volume flux and vertex frames) against "old" (the present scheme).
# Usage: julia terrain_tests.jl TEST N DAYS PLACE...
#   TEST    flat      zero terrain on a terrain-following grid against the flat grid, jet
#           rest      resting atmosphere 30 K warmer than the reference state, over a mountain
#           tracer    sheared jet over a mountain with a tracer of mixing ratio one: tracer and mass
#   PLACE   vertex | edge | middle (of a panel), where the mountain stands; ignored by `flat`
include(joinpath(@__DIR__, "dry_prototype.jl"))

const mountain_height = parse(Float64, get(ENV, "PROTO_MOUNTAIN", "2000"))
const mountain_width = 1500e3

function mountain_center(place, N)
    grid = ConformalCubedSphereGrid(CPU(); panel_size = (N, N, 1), z = (0, 1), horizontal_direction_halo = 6, mapping_options()...)
    g′ = getregion(grid, 1)
    place == "vertex" && return cartesian(g′.λᶠᶠᵃ[1, 1], g′.φᶠᶠᵃ[1, 1])
    place == "edge" && return cartesian(g′.λᶠᶠᵃ[1, N ÷ 2 + 1], g′.φᶠᶠᵃ[1, N ÷ 2 + 1])
    place == "middle" && return cartesian(g′.λᶠᶠᵃ[N ÷ 2 + 1, N ÷ 2 + 1], g′.φᶠᶠᵃ[N ÷ 2 + 1, N ÷ 2 + 1])
    error("unknown place $place")
end

function mountain(center, height)
    return (λ, φ) -> height * exp(-(a * acos(clamp(dot³(cartesian(λ, φ), center), -1, 1)) / mountain_width)^2)
end

largest(field, N) = maximum(maximum(abs, view(getregion(field, p), 1:N, 1:N, 1:Nz)) for p in 1:6)
total(ρ, grid, N) = sum(sum(getregion(ρ, p)[i, j, k] * Vᶜᶜᶜ(i, j, k, getregion(grid, p)) for i in 1:N, j in 1:N, k in 1:Nz) for p in 1:6)


function integrate(model, N, days, label; every_days = 0.25)
    Δt = parse(Float64, get(ENV, "PROTO_DT", "300"))
    steps = round(Int, days * 86400 / Δt); every = max(1, round(Int, every_days * 86400 / Δt))
    ρ = model.dynamics.dry_density
    mass₀ = total(ρ, model.grid, N)
    has_tracer = haskey(model.tracers, :ρc)
    tracer₀ = has_tracer ? total(model.tracers.ρc, model.grid, N) : 0.0
    t₀ = time()
    for n in 0:steps
        n > 0 && time_step!(model, Δt)
        (n == 0 || n == 1 || n % every == 0 || n == steps) || continue
        d = diagnostics(model, surface_pressure(model))
        u = max(largest(model.velocities.u, N), largest(model.velocities.v, N))
        extra = ""
        if has_tracer
            error_c = maximum(maximum(abs(getregion(model.tracers.ρc, p)[i, j, k] / getregion(ρ, p)[i, j, k] - 1)
                                      for i in 1:N, j in 1:N, k in 1:Nz) for p in 1:6)
            extra = @sprintf("  max|c-1| %.2e  tracer %+.2e", error_c, total(model.tracers.ρc, model.grid, N) / tracer₀ - 1)
        end
        @printf("TERRAIN %s day %5.2f  max|u| m/s %10.3e  max|w| mm/s ring0 %9.3f ring1 %9.3f ring2-4 %9.3f rest %9.3f  mass %+.2e%s  (%.0f s)\n",
                label, n * Δt / 86400, u, (1000 .* d.w)..., total(ρ, model.grid, N) / mass₀ - 1, extra, time() - t₀)
        flush(stdout)
        all(isfinite, d.w) || break
    end
    return model
end

function terrain_case(test)
    test == "rest" && return case_definition("rest")
    return case_definition("jet")
end

function set_state!(model, test, scheme)
    case = terrain_case(test)
    how = scheme == "new" ? "line" : "set"
    if test == "rest"
        T = 280.0
        pressure_at(z) = p₀ * exp(-g * z / (Rᵈ * T))
        set!(model; ρ = (λ, φ, z) -> pressure_at(z) / (Rᵈ * T), θ = (λ, φ, z) -> T * (p₀ / pressure_at(z))^(Rᵈ / cᵖ))
        update_state!(model)
    else
        initialize!(model, case, how)
    end
    if test == "tracer"
        parent_ρ = model.dynamics.dry_density
        for p in 1:6
            parent(getregion(model.tracers.ρc, p)) .= parent(getregion(parent_ρ, p))
        end
        update_state!(model)
    end
    return case
end

# The two grids build reference states that differ by tens of pascals, by different integrations; give both the same
function same_reference!(A, B)
    for name in (:pressure, :density, :exner_function), p in 1:6
        a, b = A.dynamics.reference_state, B.dynamics.reference_state
        hasproperty(a, name) && parent(getregion(getproperty(a, name), p)) .= parent(getregion(getproperty(b, name), p))
    end
    update_state!(A)
    return nothing
end

function compare(A, B, N)
    for (name, f) in (("ρ", m -> m.dynamics.dry_density), ("ρu", m -> m.momentum.ρu), ("ρv", m -> m.momentum.ρv),
                      ("ρw", m -> m.momentum.ρw), ("ρθ", m -> m.formulation.potential_temperature_density))
        difference = maximum(maximum(abs, view(getregion(f(A), p), 1:N, 1:N, 1:Nz) .- view(getregion(f(B), p), 1:N, 1:N, 1:Nz)) for p in 1:6)
        @printf("  FLAT %-3s largest difference %.3e of %.3e\n", name, difference, largest(f(B), N))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    test, N, days = ARGS[1], parse(Int, ARGS[2]), parse(Float64, ARGS[3])
    for place in ARGS[4:end], scheme in ("new", "old")
        label = "$test $place C$N $scheme"
        try
            if test == "flat"
                flat = build_model(scheme, terrain_case(test), N)
                terrain = build_model(scheme, terrain_case(test), N; topography = (λ, φ) -> 0.0)
                same_reference!(terrain, flat)
                set_state!(flat, test, scheme); set_state!(terrain, test, scheme)
                integrate(flat, N, days, label * " flat-grid"); integrate(terrain, N, days, label * " zero-terrain")
                println("COMPARE ", label); compare(terrain, flat, N)
            else
                topography = mountain(mountain_center(place, N), mountain_height)
                model = build_model(scheme, terrain_case(test), N; topography, tracers = test == "tracer" ? (:ρc,) : ())
                set_state!(model, test, scheme)
                integrate(model, N, days, label)
            end
        catch e
            println("FAILED ", label); showerror(stdout, e, catch_backtrace()); println()
        end
        flush(stdout)
    end
end
