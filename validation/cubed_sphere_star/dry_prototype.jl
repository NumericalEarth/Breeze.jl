# Dry compressible prototype on the cubed sphere: MIS6, adaptive implicit vertical advection, momentum-coupled WENO5.
# "new": StarVolumeFlux mass fluxes, vertex frames with f, KineticEnergyUpwinding. "old": the production scheme.
# Usage: julia dry_prototype.jl CASE N DAYS SCHEME:INITIALIZATION...
#   CASE          rest | rotation | tilted (no Coriolis) | jet
#   INITIALIZATION  line (line means, new only) | set (set!) | flux (exact face mass fluxes, old only)
using Breeze, Oceananigans, Printf, Serialization
using Oceananigans.Utils: getregion
using Oceananigans.TimeSteppers: update_state!, time_step!
using Oceananigans.Advection: KineticEnergyUpwinding
using Oceananigans.MultiRegion: StarVolumeFlux, VertexFrames, set_line_mean_velocity!
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Operators: ℑxᶠᵃᵃ, ℑyᵃᶠᵃ, Δyᶠᶜᶜ, Δxᶜᶠᶜ, Vᶜᶜᶜ, Δxᶠᶜᶜ, Δyᶜᶠᶜ, Δxᶜᶜᶜ, Δyᶜᶜᶜ, Δzᶜᶜᶜ

# Courant numbers of the outer step Δt: advective (line-mean velocities over the spacing), acoustic c Δt / Δmin, and N Δt
function courant_numbers(model, Δt)
    advective = 0.0; Δmin = Inf
    for p in 1:6
        g′ = getregion(model.grid, p)
        N = size(g′, 1)
        u, v = getregion(model.velocities.u, p), getregion(model.velocities.v, p)
        for j in 1:N, i in 1:N
            advective = max(advective, Δt * (abs(u[i, j, 1]) / Δxᶠᶜᶜ(i, j, 1, g′) + abs(v[i, j, 1]) / Δyᶜᶠᶜ(i, j, 1, g′)))
            Δmin = min(Δmin, Δxᶜᶜᶜ(i, j, 1, g′), Δyᶜᶜᶜ(i, j, 1, g′))
        end
    end
    c = sqrt(cᵖ / (cᵖ - Rᵈ) * Rᵈ * T₀)
    return (; advective, acoustic = c * Δt / Δmin, Δmin, buoyancy = g / sqrt(cᵖ * T₀) * Δt)
end

const a = Oceananigans.defaults.planet_radius
const Ω = Oceananigans.defaults.planet_rotation_rate
const g = 9.80665
const Rᵈ = 8.314462618 / 0.02897
const cᵖ = 1005.0
const T₀ = 250.0
const p₀ = 1e5
# PROTO_STRETCHED=1: the production vertical grid (64 levels to 30 km, 30 m lowest layer) and implicit vertical
# advection of the potential temperature besides the momentum
const stretched = get(ENV, "PROTO_STRETCHED", "0") == "1"
const H = stretched ? 30e3 : 16e3
function stretched_faces(; Nz = 64, top = 30e3, h = 2e3, nb = 20, Δz₁ = 30.0)
    geometric(a, r, n) = a * (r^n - 1) / (r - 1)
    function ratio(target, n, first)
        lo, hi = 1 + 1e-9, 3.0
        for _ in 1:200
            mid = (lo + hi) / 2
            geometric(first(mid), mid, n) < target ? (lo = mid) : (hi = mid)
        end
        return lo
    end
    r = ratio(h, nb, _ -> Δz₁)
    Δb = [Δz₁ * r^(k - 1) for k in 1:nb]
    s = ratio(top - h, Nz - nb, s -> Δb[end] * s)
    z = vcat(0.0, cumsum(vcat(Δb, [Δb[end] * s^k for k in 1:Nz-nb])))
    z[nb+1] = h; z[end] = top
    return z
end
const Nz = parse(Int, get(ENV, "PROTO_NZ", "8"))
const acoustic_cfl = parse(Float64, get(ENV, "PROTO_ACOUSTIC_CFL", "0.5"))
# Production: UpperSponge(damping_rate = 0.2, depth = 8e3). The prototype default is none
const sponge = get(ENV, "PROTO_SPONGE", "0") == "1"
# The horizontal grid. "elliptic" is the coupled model's grid; "geometric" is its other spacing and "conformal" the
# unmodified conformal mapping (non_uniform_conformal_mapping = false), whose vertex cells are much smaller
const grid_name = get(ENV, "PROTO_GRID", "elliptic")
function mapping_options(name = grid_name)
    name == "conformal" && return (; non_uniform_conformal_mapping = false)
    OSSG = Oceananigans.OrthogonalSphericalShellGrids
    spacing = name == "elliptic" ? OSSG.EllipticSpacing() : name == "geometric" ? OSSG.GeometricSpacing() : error("PROTO_GRID = $name")
    return (; non_uniform_conformal_mapping = true, spacing)
end

cartesian(λ, φ) = (cosd(φ) * cosd(λ), cosd(φ) * sind(λ), sind(φ))
dot³(a, b) = a[1]b[1] + a[2]b[2] + a[3]b[3]
cross³(a, b) = (a[2]b[3] - a[3]b[2], a[3]b[1] - a[1]b[3], a[1]b[2] - a[2]b[1])

# The zonal jet: its speed and the geopotential that balances it, (1/ρ)∇p = -∇Φ at constant temperature
jet(φ) = 30 * sin(2φ)^2
function jet_geopotential(φ)
    n = 200
    dφ = φ / n
    return sum((2Ω * sin(s) * jet(s) + jet(s)^2 * tan(s) / a) * a * dφ for s in ((k - 1/2) * dφ for k in 1:n))
end

const axis = (sin(π/4) * cos(0.3), sin(π/4) * sin(0.3), cos(π/4))

function case_definition(case)
    U = 30.0
    case == "rest"     && return (; rotating = true,  axis = (0.0, 0.0, 1.0), Φ = r -> 0.0, wind = r -> (0.0, 0.0, 0.0))
    case == "rotation" && return (; rotating = true,  axis = (0.0, 0.0, 1.0), Φ = r -> (Ω * a * U + U^2 / 2) * r[3]^2,
                                    wind = r -> U .* cross³((0.0, 0.0, 1.0), r))
    case == "tilted"   && return (; rotating = false, axis, Φ = r -> U^2 / 2 * dot³(axis, r)^2, wind = r -> U .* cross³(axis, r))
    case == "jet"      && return (; rotating = true,  axis = (0.0, 0.0, 1.0), Φ = r -> jet_geopotential(asin(clamp(r[3], -1, 1))),
                                    wind = r -> (φ = asin(clamp(r[3], -1, 1)); jet(φ) / max(cos(φ), 1e-12) .* cross³((0.0, 0.0, 1.0), r)))
    error("unknown case $case")
end

const TFD = Breeze.TerrainFollowingDiscretization

# As the coupled model installs terrain on the cube (its GESMReactant method): heights per panel, exchanged as a scalar,
# then each panel computes its own slopes
function materialize_cube_terrain!(grid, topography)
    h = Field{Center, Center, Nothing}(grid)
    for r in 1:6
        set!(getregion(h, r), topography)
    end
    fill_halo_regions!(h)
    Oceananigans.Utils.@apply_regionally TFD.install_panel_terrain!(grid, h)
    return nothing
end

# `topography(λ, φ)` makes the grid terrain following, with the coupled model's SLEVE coordinate
function build_model(scheme, case, N; topography = nothing, tracers = (), microphysics = nothing, FT = Float64, arch = CPU())
    new = scheme == "new"
    faces = stretched ? stretched_faces(; Nz) : collect(range(0, H, length = Nz + 1))
    z = isnothing(topography) ? (stretched ? faces : (0, H)) :
        TFD.TerrainFollowingVerticalDiscretization(faces; formulation = TFD.SLEVEDecay(flat_fraction = 0.5, decay_scale = 10.0))
    grid = ConformalCubedSphereGrid(arch, FT; panel_size = (N, N, Nz), z, horizontal_direction_halo = parse(Int, get(ENV, "PROTO_HALO", "6")), z_halo = parse(Int, get(ENV, "PROTO_ZHALO", "5")),
                                    volume_flux_operator = new ? StarVolumeFlux() : nothing, mapping_options()...)
    isnothing(topography) || materialize_cube_terrain!(grid, topography)
    coriolis = case.rotating ? HydrostaticSphericalCoriolis() : nothing
    vertical = AdaptiveVerticallyImplicitDiscretization(cfl = 0.5)
    momentum_advection = new ?
        MomentumCoupledVelocityWENOVectorInvariant(order = 5, time_discretization = vertical, upwinding = KineticEnergyUpwinding(),
                                                   reconstruction_geometry = VertexFrames(planetary_vorticity = coriolis)) :
        MomentumCoupledVelocityWENOVectorInvariant(order = 5, time_discretization = vertical, cross_scheme = Centered(order = 2),
            divergence_split = Breeze.Advection.VelocityDifference(Breeze.Advection.SelfUpwindedCornerDivergence()))
    weno = stretched ? WENO(FT; order = 5, time_discretization = vertical) : WENO(FT; order = 5)
    upper = sponge ? (; sponge = Breeze.CompressibleEquations.UpperSponge(; damping_rate = 0.2, depth = 8e3)) : (;)
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(; acoustic_cfl, upper...);
                                    reference_potential_temperature = z -> T₀ * exp(g * z / (cᵖ * T₀)))
    # As the coupled model: every water density gets the bounded scheme
    scalar_advection = if isnothing(microphysics)
        weno
    else
        names = Breeze.AtmosphereModels.prognostic_field_names(dynamics, :LiquidIcePotentialTemperature, microphysics, tracers)
        scalars = filter(n -> !(n in (:ρ, :ρᵈ, :ρu, :ρv, :ρw)), names)
        bounded = WENO(FT; order = 5, bounds = (0, 1), time_discretization = vertical)
        NamedTuple(n => startswith(string(n), "ρq") ? bounded : weno for n in scalars)
    end
    return AtmosphereModel(grid; dynamics, momentum_advection, coriolis = new ? nothing : coriolis, microphysics,
                           scalar_advection, timestepper = :MultirateInfinitesimalStep, tracers,
                           timestepper_kwargs = (; coefficients = :ConvexLinearMIS6))
end

pressure(case, λ, φ, z) = p₀ * exp(-(case.Φ(cartesian(λ, φ)) + g * z) / (Rᵈ * T₀))
density(case, λ, φ, z) = pressure(case, λ, φ, z) / (Rᵈ * T₀)

function east_north(case, λ, φ)
    U = case.wind(cartesian(λ, φ))
    east = (-sind(λ), cosd(λ), 0.0)
    north = (-sind(φ) * cosd(λ), -sind(φ) * sind(λ), cosd(φ))
    return dot³(U, east), dot³(U, north)
end

# ρu = ρ at the face times u
function set_momentum_from_velocities!(model)
    ρ = model.dynamics.dry_density
    u, v = model.velocities.u, model.velocities.v
    fill_halo_regions!(ρ)
    for p in 1:6
        g′ = getregion(model.grid, p)
        N = size(g′, 1)
        ρᵖ, uᵖ, vᵖ = getregion(ρ, p), getregion(u, p), getregion(v, p)
        mu, mv = getregion(model.momentum.ρu, p), getregion(model.momentum.ρv, p)
        for k in 1:Nz, j in 1:N, i in 1:N
            mu[i, j, k] = ℑxᶠᵃᵃ(i, j, k, g′, ρᵖ) * uᵖ[i, j, k]
            mv[i, j, k] = ℑyᵃᶠᵃ(i, j, k, g′, ρᵖ) * vᵖ[i, j, k]
        end
    end
    fill_halo_regions!((model.momentum.ρu, model.momentum.ρv))
    return nothing
end

# Face mass fluxes that are exact differences of the streamfunction of the mass flux of a zonal or solid-body flow
function set_exact_fluxes!(model, case)
    n = case.axis
    # ψ(s), s = axis ⋅ position: dψ/ds = -a ρ(s) U(s) / cos(latitude about the axis)
    e = abs(n[3]) < 0.9 ? (0.0, 0.0, 1.0) : (1.0, 0.0, 0.0)
    e₁ = (e .- dot³(e, n) .* n); e₁ = e₁ ./ sqrt(dot³(e₁, e₁))
    function flux_density(s)
        r = s .* n .+ sqrt(max(1 - s^2, 1e-14)) .* e₁
        direction = cross³(n, r) ./ sqrt(max(dot³(cross³(n, r), cross³(n, r)), 1e-300))
        ρ = p₀ * exp(-case.Φ(r) / (Rᵈ * T₀)) / (Rᵈ * T₀)
        return ρ * dot³(case.wind(r), direction) / sqrt(max(1 - s^2, 1e-14))
    end
    function ψ(s)
        m = 100
        ds = s / m
        return -a * sum(flux_density((k - 1/2) * ds) for k in 1:m) * ds
    end
    for p in 1:6
        g′ = getregion(model.grid, p)
        N = size(g′, 1)
        Ψ = [ψ(dot³(n, cartesian(g′.λᶠᶠᵃ[i, j], g′.φᶠᶠᵃ[i, j]))) for i in 1:N+1, j in 1:N+1]
        mu, mv = getregion(model.momentum.ρu, p), getregion(model.momentum.ρv, p)
        for k in 1:Nz
            decay = exp(-g * (k - 1/2) * (H / Nz) / (Rᵈ * T₀))
            for j in 1:N, i in 1:N
                mu[i, j, k] = -(Ψ[i, j+1] - Ψ[i, j]) / Δyᶠᶜᶜ(i, j, k, g′) * decay
                mv[i, j, k] =  (Ψ[i+1, j] - Ψ[i, j]) / Δxᶜᶠᶜ(i, j, k, g′) * decay
            end
        end
    end
    fill_halo_regions!((model.momentum.ρu, model.momentum.ρv))
    return nothing
end

function initialize!(model, case, how)
    thermodynamics = (ρ = (λ, φ, z) -> density(case, λ, φ, z),
                      θ = (λ, φ, z) -> T₀ * (p₀ / pressure(case, λ, φ, z))^(Rᵈ / cᵖ))
    set!(model; thermodynamics...)
    if how == "line"
        set_line_mean_velocity!(model.velocities, case.wind)
        set_momentum_from_velocities!(model)
    elseif how == "set"
        set!(model; u = (λ, φ, z) -> east_north(case, λ, φ)[1], v = (λ, φ, z) -> east_north(case, λ, φ)[2])
    elseif how == "flux"
        set_exact_fluxes!(model, case)
    end
    update_state!(model)
    return nothing
end

# Rings of cells around the eight cube vertices
function ring(i, j, N)
    d = max(min(i - 1, N - i), min(j - 1, N - j))
    return d == 0 ? 1 : d == 1 ? 2 : d <= 4 ? 3 : 4
end

function diagnostics(model, p_initial)
    N = size(getregion(model.grid, 1), 1)
    w = zeros(4); Δp = zeros(4); mass = 0.0
    for p in 1:6
        g′ = getregion(model.grid, p)
        wᵖ = getregion(model.velocities.w, p); pᵖ = getregion(model.dynamics.pressure, p); ρᵖ = getregion(model.dynamics.dry_density, p)
        for j in 1:N, i in 1:N
            r = ring(i, j, N)
            for k in 1:Nz
                w[r] = max(w[r], abs(wᵖ[i, j, k]))
                mass += ρᵖ[i, j, k] * Vᶜᶜᶜ(i, j, k, g′)
            end
            Δp[r] = max(Δp[r], abs(pᵖ[i, j, 1] - p_initial[p][i, j]))
        end
    end
    return (; w, Δp, mass)
end

surface_pressure(model) = [(g′ = getregion(model.grid, p); q = getregion(model.dynamics.pressure, p);
                            [q[i, j, 1] for i in 1:size(g′, 1), j in 1:size(g′, 2)]) for p in 1:6]

function run(case_name, N, days, scheme, how)
    case = case_definition(case_name)
    model = build_model(scheme, case, N)
    initialize!(model, case, how)
    p_initial = surface_pressure(model)
    largest(f) = maximum(maximum(abs, view(getregion(f, p), 1:N, 1:N, 1)) for p in 1:6)
    @printf("INIT %s C%d %s:%s max|ρu| %.6f max|ρv| %.6f\n", case_name, N, scheme, how, largest(model.momentum.ρu), largest(model.momentum.ρv))
    Δt = parse(Float64, get(ENV, "PROTO_DT", string(900.0 * 48 / max(N, 48))))
    println("STEP Δt = ", Δt, " s")
    steps = round(Int, days * 86400 / Δt)
    every = max(1, round(Int, 0.25 * 86400 / Δt))
    mass₀ = diagnostics(model, p_initial).mass
    C = courant_numbers(model, Δt)
    @printf("COURANT C%d Δt %.0f s: advective %.3f, acoustic c Δt/Δmin %.2f, N Δt %.2f, Δmin %.1f km, Nz %d, acoustic_cfl %.2f, sponge %s\n",
            N, Δt, C.advective, C.acoustic, C.buoyancy, C.Δmin / 1000, Nz, acoustic_cfl, sponge)
    every_step = get(ENV, "PROTO_EVERY", "0") == "1"
    history = []
    t₀ = time()
    for n in 0:steps
        try
            n > 0 && time_step!(model, Δt)
        catch
            @printf("BLOWUP %s C%d %s:%s in step %d (day %.3f) at Δt %.0f s\n", case_name, N, scheme, how, n, n * Δt / 86400, Δt)
            rethrow()
        end
        if n == 0 || n % every == 0 || n == steps || n == 1 || every_step
            d = diagnostics(model, p_initial)
            push!(history, (; day = n * Δt / 86400, d...))
            @printf("PROTO %-8s C%d %s:%-4s day %5.2f  max|w| mm/s ring0 %8.3f ring1 %8.3f ring2-4 %8.3f rest %8.3f  max|Δps| Pa %8.2f %8.2f %8.2f %8.2f  mass %+.2e  (%.0f s)\n",
                    case_name, N, scheme, how, n * Δt / 86400, (1000 .* d.w)..., d.Δp..., d.mass / mass₀ - 1, time() - t₀)
            flush(stdout)
            all(isfinite, d.w) || break
        end
    end
    return history
end

if abspath(PROGRAM_FILE) == @__FILE__
    case_name, N, days = ARGS[1], parse(Int, ARGS[2]), parse(Float64, ARGS[3])
    for spec in ARGS[4:end]
        scheme, how = split(spec, ':')
        try
            history = run(case_name, N, days, String(scheme), String(how))
            serialize(joinpath(@__DIR__, "..", "out", "proto_$(case_name)_C$(N)_$(scheme)_$(how)_days$(days)_dt$(get(ENV, "PROTO_DT", "default"))_nz$(Nz)_cfl$(acoustic_cfl)_sponge$(Int(sponge))_str$(Int(stretched))_$(grid_name)$(get(ENV, "PROTO_TAG", "")).jls"), history)
        catch e
            println("FAILED ", spec); showerror(stdout, e, catch_backtrace()); println()
        end
        flush(stdout)
    end
end
