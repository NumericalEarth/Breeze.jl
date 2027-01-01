# Moist air on the cubed sphere with the coupled model's one-moment mixed-phase microphysics and bounded water
# advection, "new" (star volume flux and vertex frames) against "old" (the present scheme), multirate time step.
# Usage: julia moist_tests.jl TEST N DAYS PLACE...
#   TEST    constant  uniform, unsaturated total water fraction and a passive tracer in the jet: both must stay uniform
#           jet       moist jet with clouds and precipitation
#   PLACE   none | vertex | edge | middle   (a mountain of PROTO_MOUNTAIN meters, terrain-following grid)
include(joinpath(@__DIR__, "terrain_tests.jl"))
using CloudMicrophysics
using Oceananigans.Operators: Azᶜᶜᶜ

function one_moment(FT)
    extension = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)
    categories = extension.one_moment_cloud_microphysics_categories(FT)
    cloud_formation = NonEquilibriumCloudFormation(nothing, categories.parameters.cloud.ice)
    return extension.OneMomentCloudMicrophysics(FT; cloud_formation, categories)
end

saturation_fraction(T, p) = 0.622 * 611.2 * exp(17.67 * (T - 273.15) / (T - 29.65)) / p

function moisture(test, case)
    test == "constant" && return (λ, φ, z) -> 1e-4
    RH = parse(Float64, get(ENV, "PROTO_HUMIDITY", "0.85"))
    depth = parse(Float64, get(ENV, "PROTO_MOIST_DEPTH", "3000"))
    return (λ, φ, z) -> RH * saturation_fraction(T₀, pressure(case, λ, φ, z)) * cosd(φ)^2 * exp(-z / depth)
end

function initialize_moist!(model, case, test, scheme)
    ρ(λ, φ, z) = density(case, λ, φ, z)
    θ(λ, φ, z) = T₀ * (p₀ / pressure(case, λ, φ, z))^(Rᵈ / cᵖ)
    set!(model; ρ, θ, qᵛ = moisture(test, case))
    if scheme == "new"
        set_line_mean_velocity!(model.velocities, case.wind)
        set_momentum_from_velocities!(model)
    else
        set!(model; u = (λ, φ, z) -> east_north(case, λ, φ)[1], v = (λ, φ, z) -> east_north(case, λ, φ)[2])
    end
    if test == "constant"
        for p in 1:6
            parent(getregion(model.tracers.ρc, p)) .= parent(getregion(model.dynamics.total_density, p))
        end
    end
    update_state!(model)
    return nothing
end

water_names(model) = filter(n -> startswith(string(n), "ρq"), collect(keys(Oceananigans.prognostic_fields(model))))

function moist_diagnostics(model, N, q₀)
    water = 0.0; dry = 0.0; q_error = 0.0; c_error = 0.0; lowest = 0.0; condensate = 0.0; w = zeros(4)
    fields = Oceananigans.prognostic_fields(model)
    names = water_names(model)
    for p in 1:6
        g′ = getregion(model.grid, p)
        ρ = getregion(model.dynamics.total_density, p); ρᵈ = getregion(model.dynamics.dry_density, p)
        wᵖ = getregion(model.velocities.w, p)
        waters = [getregion(fields[n], p) for n in names]
        c = haskey(model.tracers, :ρc) ? getregion(model.tracers.ρc, p) : nothing
        for k in 1:Nz, j in 1:N, i in 1:N
            V = Vᶜᶜᶜ(i, j, k, g′)
            ρq = sum(f[i, j, k] for f in waters)
            water += ρq * V
            dry += ρᵈ[i, j, k] * V
            w[ring(i, j, N)] = max(w[ring(i, j, N)], abs(wᵖ[i, j, k]))
            for (n, f) in zip(names, waters)
                q = f[i, j, k] / ρ[i, j, k]
                lowest = min(lowest, q)
                n === :ρqᵛ || (condensate = max(condensate, q))
            end
            isnothing(c) || (q_error = max(q_error, abs(ρq / ρ[i, j, k] / q₀ - 1));
                             c_error = max(c_error, abs(c[i, j, k] / ρ[i, j, k] - 1)))
        end
    end
    return (; water, dry, q_error, c_error, lowest, condensate, w)
end

# The mass of water that the sedimenting species take through the bottom, per second
function precipitation_rate(model, N)
    isempty(model.sedimentation) && return 0.0
    flux = Field(KernelFunctionOperation{Center, Center, Nothing}(Breeze.Advection.bottom_precipitation_flux_kernel, model.grid,
                 values(model.sedimentation), Breeze.AtmosphereModels.total_density(model.dynamics),
                 Breeze.AtmosphereModels.transport_velocities(model).w))
    compute!(flux)
    return sum(getregion(flux, p)[i, j, 1] * Azᶜᶜᶜ(i, j, 1, getregion(model.grid, p)) for p in 1:6, j in 1:N, i in 1:N)
end

function integrate_moist(model, N, days, label)
    Δt = parse(Float64, get(ENV, "PROTO_DT", "600"))
    steps = round(Int, days * 86400 / Δt)
    every = max(1, round(Int, 0.25 * 86400 / Δt))
    first = moist_diagnostics(model, N, 1e-4)
    rained = 0.0
    t₀ = time()
    for n in 0:steps
        if n > 0
            time_step!(model, Δt)
            rained += abs(precipitation_rate(model, N)) * Δt
        end
        if n % every == 0 || n == steps || n == 1
            d = moist_diagnostics(model, N, 1e-4)
            @printf("MOIST %s day %5.2f  water %+.3e rained/water %.3e dry mass %+.2e  max|q/q0-1| %.2e max|c-1| %.2e  min q %.2e max condensate %.2e  max|w| mm/s %8.2f %8.2f %8.2f %8.2f  (%.0f s)\n",
                    label, n * Δt / 86400, d.water / first.water - 1, rained / first.water, d.dry / first.dry - 1,
                    d.q_error, d.c_error, d.lowest, d.condensate, (1000 .* d.w)..., time() - t₀)
            flush(stdout)
        end
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    test, N, days = ARGS[1], parse(Int, ARGS[2]), parse(Float64, ARGS[3])
    case = case_definition("jet")
    for place in ARGS[4:end], scheme in ("new", "old")
        label = "$test $place C$N $scheme"
        try
            topography = place == "none" ? nothing : mountain(mountain_center(place, N), parse(Float64, get(ENV, "PROTO_MOUNTAIN", "2000")))
            model = build_model(scheme, case, N; topography, microphysics = one_moment(Float64),
                                tracers = test == "constant" ? (:ρc,) : ())
            initialize_moist!(model, case, test, scheme)
            println("MODEL ", label, " waters ", water_names(model), " sedimenting ", keys(model.sedimentation))
            integrate_moist(model, N, days, label)
        catch e
            println("FAILED ", label)
            showerror(stdout, e, catch_backtrace())
            println()
        end
    end
end
