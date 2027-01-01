include(joinpath(@__DIR__, "setup.jl"))

#####
##### AtmosphereModel on a YinYangGrid:
#####
#####   - the reference column, the reductions behind the reference-state reset, the geographic
#####     components taken by `set!`, the paired halo fills of the momentum, and balanced flows
#####     crossing the panel boundary;
#####   - the mass fluxes through the faces between the panels;
#####   - conservation of the densities with and without the conservation fixer;
#####   - the TKEBasedTurbulenceClosure next to the panel boundaries.
#####
##### Kernels are compiled for the size and halo of a grid, and the Yin-Yang ones are slow to compile, so
##### every Yin-Yang test here uses the one size and halo of `yin_yang_grid`. Each model type that is stepped
##### is slow to compile too, so tests that do not depend on the configuration share one.
#####

using Breeze
using Breeze.AtmosphereModels: ConservationFixer, fill_bounded_halo_regions!
using Breeze.CompressibleEquations: AdjointPressureFlux, seed_time_averaged_velocities!
using Breeze.Thermodynamics: reference_column_grid
using Breeze.TurbulenceClosures: TKE_NAME
using GPUArraysCore: @allowscalar
using Oceananigans
using Oceananigans: instantiated_location, prognostic_fields
using Oceananigans.Architectures: on_architecture
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Grids: λnode, φnode, halo_size
using Oceananigans.MultiRegion: YinYangGrid
using Oceananigans.OrthogonalSphericalShellGrids: rotated_basis_angle
using Oceananigans.TimeSteppers: update_state!
using Oceananigans.Units
using Oceananigans.Utils: getregion
using Test

# The halo holds the WENO stencil, one wider in the horizontal for the bounded WENO of the
# conservation tests, and `Nφ ≥ 2 (overlap + Hφ + 1)` keeps the panels off their poles
yin_yang_grid(arch, FT; z=(0, 10kilometers)) = YinYangGrid(arch, FT; size=(48, 16, 8), z, halo=(4, 4, 3))

north_pole(panel) = panel.conformal_mapping.north_pole

# The `component` (1 for u, 2 for v) of the geographic vector `flow(λ, φ, z)` in the basis of the panel with `pole`
function panel_component(flow, component, λ, φ, z, pole)
    uᵍ, vᵍ = flow(λ, φ, z)
    ψ = rotated_basis_angle(λ, φ, pole...)
    return (uᵍ * cos(ψ) - vᵍ * sin(ψ), uᵍ * sin(ψ) + vᵍ * cos(ψ))[component]
end

# Test that `field` is the `component` of `flow`, to `rtol` of the largest magnitude over the points
# each panel owns, which are the points the reductions of a Yin-Yang grid consider
function test_panel_components(field, flow, component; rtol)
    exact = Field(instantiated_location(field), field.grid)
    for r in 1:2
        pole = north_pole(getregion(field.grid, r))
        set!(getregion(exact, r), (λ, φ, z) -> panel_component(flow, component, λ, φ, z, pole))
    end
    @test maximum(abs, field - exact) ≤ rtol * maximum(abs, exact)
end

# As `test_panel_components`, for the halo cells beside each edge of the panels at the lowest level,
# where the flow must not depend on `z`; the halo corners are left out
function test_halo_components(field, flow, component; rtol)
    ℓx, ℓy, ℓz = instantiated_location(field)
    Hx, Hy, Hz = halo_size(field.grid)

    for r in 1:2
        panel = on_architecture(CPU(), getregion(field.grid, r))
        data = on_architecture(CPU(), parent(getregion(field, r)))
        Nx, Ny, _ = size(getregion(field, r))
        pole = north_pole(panel)

        for (is, js) in ((1-Hx:0, 1:Ny), (Nx+1:Nx+Hx, 1:Ny), (1:Nx, 1-Hy:0), (1:Nx, Ny+1:Ny+Hy))
            λ = λnode.(is, permutedims(js), 1, Ref(panel), Ref(ℓx), Ref(ℓy), Ref(ℓz))
            φ = φnode.(is, permutedims(js), 1, Ref(panel), Ref(ℓx), Ref(ℓy), Ref(ℓz))
            exact = panel_component.(Ref(flow), component, λ, φ, 0, Ref(pole))
            @test maximum(abs, data[is .+ Hx, js .+ Hy, 1 + Hz] .- exact) ≤ rtol * maximum(abs, exact)
        end
    end
end

#####
##### Solid-body rotation about an axis tilted by α from the pole, with angular speed ω, in cyclostrophic
##### (α ≠ 0, non-rotating) or geostrophic-cyclostrophic (α = 0, rotating) balance with an isothermal
##### atmosphere. The flow has geographic components (Williamson et al. 1992)
#####
#####     u = ω a (cos φ cos α + sin φ cos λ sin α),    v = - ω a sin λ sin α,
#####
##### With sin φ′ = n ⋅ r̂ the latitude from the tilted axis n = (-sin α, 0, cos α), the flow is steady when
##### the pressure balances the centripetal (and, for α = 0, Coriolis) acceleration through the potential
#####
#####     Φ = g z - (ω² / 2 + Ω ω) a² cos² φ′,
#####
##### so that an isothermal atmosphere at T₀ has p = p₀ exp(-Φ / (Rᵈ T₀)): an exact steady solution of the
##### shallow-atmosphere equations with the traditional Coriolis force.
#####

function solid_body_rotation(grid, constants; α = π / 4, rotating = false, U = 40, T₀ = 300, p₀ = 1e5)
    a = getregion(grid, 1).radius
    Ω = rotating ? Oceananigans.defaults.planet_rotation_rate : 0.0
    Rᵈ = dry_air_gas_constant(constants)
    κ = Rᵈ / constants.dry_air.heat_capacity
    return (; α = float(α), ω = U / a, Ω, a, T₀, p₀, g = constants.gravitational_acceleration, Rᵈ, κ)
end

function geopotential(s, λ, φ, z)
    sinφ′ = cos(s.α) * sind(φ) - sin(s.α) * cosd(φ) * cosd(λ)
    return s.g * z - (s.ω^2 / 2 + s.Ω * s.ω) * s.a^2 * (1 - sinφ′^2)
end

pressure(s, λ, φ, z) = s.p₀ * exp(-geopotential(s, λ, φ, z) / (s.Rᵈ * s.T₀))
potential_temperature(s, λ, φ, z) = s.T₀ * (s.p₀ / pressure(s, λ, φ, z))^s.κ
velocity(s, λ, φ, z) = (s.ω * s.a * (cosd(φ) * cos(s.α) + sind(φ) * cosd(λ) * sin(s.α)), - s.ω * s.a * sind(λ) * sin(s.α))

# The balanced state, with the density integrated in discrete hydrostatic balance from the analytic
# surface pressure, so that the only imbalance is the horizontal discretization error
function balanced_flow_model(grid, s)
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); base_pressure = s.p₀, reference_temperature = s.T₀)
    coriolis = HydrostaticSphericalCoriolis(rotation_rate = s.Ω) # zero for a flow that is not rotating
    model = AtmosphereModel(grid; dynamics, coriolis, advection = WENO(order=5))

    pˢ = Field{Center, Center, Nothing}(grid)
    set!(pˢ, (λ, φ) -> pressure(s, λ, φ, 0))
    fill_halo_regions!(pˢ)

    set!(model; θ = (λ, φ, z) -> potential_temperature(s, λ, φ, z),
                u = (λ, φ, z) -> velocity(s, λ, φ, z)[1],
                v = (λ, φ, z) -> velocity(s, λ, φ, z)[2],
                ρ = HydrostaticallyBalancedDensity(surface_pressure = pˢ))

    return model
end

@testset "Yin-Yang AtmosphereModel [$(FT)]" for FT in test_float_types()
    previous_float_type = Oceananigans.defaults.FloatType
    Oceananigans.defaults.FloatType = FT

    try
        grid = yin_yang_grid(default_arch, FT)
        constants = ThermodynamicConstants(FT)
        rounding = sqrt(eps(FT))
        dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); base_pressure = 1e5, reference_potential_temperature = 300)

        @testset "Construction and reference column" begin
            column_grid = reference_column_grid(grid)
            @test size(column_grid) == (1, 1, size(grid, 3))
            @test znodes(column_grid, Center()) == znodes(getregion(grid, 1), Center())

            forcing = (; E = TemperatureForcing((λ, φ, z, t) -> -2 / 86400 * cosd(φ)))
            model = AtmosphereModel(grid; dynamics, advection = WENO(order=5), forcing)
            @test size(model.dynamics.reference_state.pressure) == (1, 1, size(grid, 3))

            @test_throws ArgumentError AtmosphereModel(ImmersedBoundaryGrid(grid, GridFittedBottom((λ, φ) -> -1)))
            @test_throws ArgumentError AtmosphereModel(grid; dynamics = AnelasticDynamics(ReferenceState(grid)))
            @test_throws ArgumentError AtmosphereModel(grid; dynamics = PrescribedDynamics(ReferenceState(grid)))
        end

        @testset "Reference state from owned-cell means" begin
            # The same mean profile with and without a zero-mean perturbation antisymmetric about the equator
            θ̄ᵢ(z) = 300 + 3e-3 * z

            function reset_exner_function(θᵢ)
                model = AtmosphereModel(grid; dynamics, advection = WENO(order=5))
                set!(model; θ = θᵢ, ρ = 1, compute_reference_state = true)
                return model.dynamics.reference_state.exner_function
            end

            uniform = reset_exner_function((λ, φ, z) -> θ̄ᵢ(z))
            perturbed = reset_exner_function((λ, φ, z) -> θ̄ᵢ(z) + 5 * sind(φ) * cosd(φ)^2 * cosd(λ))
            @test interior(perturbed) ≈ interior(uniform) rtol=rounding

            # The reset reference is in hydrostatic balance with the mean profile, ∂z π = - g / (cᵖᵈ θ̄),
            # from the surface Exner function 1 of the base pressure, to the vertical discretization error
            g = constants.gravitational_acceleration
            cᵖᵈ = constants.dry_air.heat_capacity
            exner_function = Field{Nothing, Nothing, Center}(reference_column_grid(grid))
            set!(exner_function, z -> 1 - g / (cᵖᵈ * 3e-3) * log(θ̄ᵢ(z) / 300))
            @test interior(perturbed) ≈ interior(exner_function) rtol=1e-3
        end

        @testset "HydrostaticallyBalancedDensity anchors at the reference column" begin
            g = constants.gravitational_acceleration
            cᵖᵈ = constants.dry_air.heat_capacity
            θᵣ(z) = 250 * exp(g * z / (cᵖᵈ * 250))
            θᵢ(λ, φ, z) = (280 - 30 * sind(φ)^2) * exp(g * z / (cᵖᵈ * 300))

            function balanced_density(ρ)
                dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); base_pressure = 1e5, reference_potential_temperature = θᵣ)
                model = AtmosphereModel(grid; dynamics, thermodynamic_constants = constants, advection = WENO(order=5))
                set!(model; θ = θᵢ, ρ)
                return model.dynamics.dry_density
            end

            # The default anchor is the pressure of the reference column at z = 0, which is `base_pressure`
            default = balanced_density(HydrostaticallyBalancedDensity())
            explicit = balanced_density(HydrostaticallyBalancedDensity(surface_pressure = 1e5))
            @test maximum(abs, default - explicit) ≤ rounding * maximum(abs, explicit)
        end

        @testset "Geographic set! and paired halo fills" begin
            model = AtmosphereModel(grid; dynamics, advection = WENO(order=5))
            s = solid_body_rotation(grid, constants)
            flow(λ, φ, z) = velocity(s, λ, φ, z)
            set!(model; θ = 300, ρ = 1, u = (λ, φ, z) -> flow(λ, φ, z)[1], v = (λ, φ, z) -> flow(λ, φ, z)[2])
            test_panel_components(model.velocities.u, flow, 1; rtol=rounding)
            test_panel_components(model.velocities.v, flow, 2; rtol=rounding)

            # The halos of the momentum pair are filled from the other panel with the rotation: they agree
            # with the rotated analytic flow to the interpolation error
            test_halo_components(model.momentum.ρu, flow, 1; rtol=1e-4)
            test_halo_components(model.momentum.ρv, flow, 2; rtol=1e-4)

            # Momentum is set from geographic components too, and panel components are taken as they are
            flow²(λ, φ, z) = 2 .* flow(λ, φ, z)
            set!(model; ρu = (λ, φ, z) -> flow²(λ, φ, z)[1], ρv = (λ, φ, z) -> flow²(λ, φ, z)[2])
            test_panel_components(model.momentum.ρu, flow², 1; rtol=rounding)
            test_panel_components(model.momentum.ρv, flow², 2; rtol=rounding)

            set!(model; u = 1, v = 0, intrinsic_velocities = true)
            @test all(x -> x ≈ 1, interior(getregion(model.velocities.u, 2)))
        end

        # One model carries a subsidence forcing, an upper sponge and an Oceananigans closure, which the
        # step takes through different terms, on the default advection scheme
        @testset "Subsidence, upper sponge, Oceananigans closure, and set! from temperature" begin
            sponge = UpperSponge(damping_rate = 1/100, depth = 2000)
            sponged = CompressibleDynamics(SplitExplicitTimeDiscretization(; sponge); base_pressure = 1e5,
                                           reference_potential_temperature = 300)
            forcing = (; θ = SubsidenceForcing(z -> -FT(0.01)))
            model = AtmosphereModel(grid; dynamics = sponged, forcing, closure = SmagorinskyLilly())

            set!(model; T = 300, ρ = 1)
            @test all(x -> x ≈ 300, interior(getregion(model.temperature, 2)))

            θᵇ(λ, φ, z) = 300 + 3z / 1000
            set!(model; θ = (λ, φ, z) -> θᵇ(λ, φ, z) + 2cosd(φ), ρ = 1, w = 1)

            # The mean over the sphere counts every point once: the area mean of cos φ is π / 4
            θ̄ = model.forcing.ρθ.forcing.averaged_field
            compute!(θ̄)
            zᶜ = znodes(grid, Center())
            @test Array(interior(θ̄, 1, 1, :)) ≈ θᵇ.(0, 0, zᶜ) .+ 2 * π / 4 rtol=1e-3

            time_step!(model, 1)
            for r in 1:length(grid)
                @test all(isfinite, interior(getregion(model.velocities.w, r)))
                @test all(isfinite, interior(getregion(model.closure_fields.νₑ, r)))
            end
        end

        # The flows stay balanced to a fraction of a percent after a few hours, on the rotated Yang panel too
        @testset "Balanced solid-body rotation [$(name)]" for (name, s, Nsteps, rtol) in
                (("tilted axis", solid_body_rotation(grid, constants; α = π / 4), 18, 1e-3),
                 ("rotating zonal flow", solid_body_rotation(grid, constants; α = 0, rotating = true), 12, 5e-3))

            model = balanced_flow_model(grid, s)
            for _ in 1:Nsteps
                time_step!(model, 600)
            end

            flow(λ, φ, z) = velocity(s, λ, φ, z)
            test_panel_components(model.velocities.u, flow, 1; rtol)
            test_panel_components(model.velocities.v, flow, 2; rtol)
        end
    finally
        Oceananigans.defaults.FloatType = previous_float_type
    end
end

# The model of the seam-flux and the conservation tests: every term that moves a scalar horizontally, and a
# scalar of every kind. A uniform mass fraction has no diffusive flux, so the closure leaves it uniform.
function seam_crossing_model(grid, time_discretization; reference_potential_temperature = nothing)
    return AtmosphereModel(grid; tracers = :c,
                           dynamics = CompressibleDynamics(time_discretization; reference_potential_temperature),
                           coriolis = SphericalCoriolis(),
                           closure = ScalarDiffusivity(HorizontalFormulation(); ν = 1e5, κ = 1e5),
                           momentum_advection = WENO(order=5),
                           scalar_advection = (; ρθ = WENO(order=5), ρqᵛ = WENO(order=5, bounds=(0, 1)), c = WENO(order=5)))
end

#####
##### The mass fluxes through the faces between the panels of a YinYangGrid. The east and north faces of a
##### panel are halo nodes, so their velocities come from a halo fill. The dry density is carried through them
##### by the momentum ρu and every scalar by ℑ(ρ) u, so a uniform mass fraction is steady only where the two
##### agree: the velocities at those faces must be the halo-filled momentum divided by the density.
#####

const θ₀ = 300
const c₀ = 2

panel_data(field, r) = Array(parent(getregion(field, r)))
panel_interior(field, r) = Array(interior(getregion(field, r)))

# The largest |ℑ(ρ) u - ρu| over the east faces and |ℑ(ρ) v - ρv| over the north faces of both panels,
# relative to the largest momentum there
function seam_flux_mismatch(u, v, ρu, ρv, ρ)
    Hx, Hy, Hz = halo_size(ρ.grid)
    mismatch = zero(eltype(ρ))

    for r in 1:2
        Nx, Ny, Nz = size(getregion(ρ, r))
        ρʳ, uʳ, vʳ, ρuʳ, ρvʳ = map(f -> panel_data(f, r), (ρ, u, v, ρu, ρv))
        is, js, ks = Hx+1:Hx+Nx, Hy+1:Hy+Ny, Hz+1:Hz+Nz
        iᵉ, jⁿ = Hx + Nx + 1, Hy + Ny + 1

        ρᵉ = (ρʳ[iᵉ-1, js, ks] .+ ρʳ[iᵉ, js, ks]) ./ 2
        ρⁿ = (ρʳ[is, jⁿ-1, ks] .+ ρʳ[is, jⁿ, ks]) ./ 2
        δᵉ = maximum(abs, ρᵉ .* uʳ[iᵉ, js, ks] .- ρuʳ[iᵉ, js, ks]) / maximum(abs, ρuʳ[iᵉ, js, ks])
        δⁿ = maximum(abs, ρⁿ .* vʳ[is, jⁿ, ks] .- ρvʳ[is, jⁿ, ks]) / maximum(abs, ρvʳ[is, jⁿ, ks])
        mismatch = max(mismatch, δᵉ, δⁿ)
    end

    return mismatch
end

# The largest |G - χ Gρ| over both panels: the tendency that the mass fraction χ = (ρχ) / ρ of a density
# with tendency `G` gains where it is uniform. It is measured against the largest flux divergence of one face.
function uniform_fraction_tendency(G, Gρ, χ, flux_divergence_scale)
    residual = maximum(maximum(abs, panel_interior(G, r) .- χ .* panel_interior(Gρ, r)) for r in 1:2)
    return residual / (χ * flux_divergence_scale)
end

uniform_fraction_error(ρχ, ρ, χ) =
    maximum(maximum(abs, panel_interior(ρχ, r) ./ panel_interior(ρ, r) .- χ) for r in 1:2) / χ

function seam_flow_model(grid, time_discretization)
    model = seam_crossing_model(grid, time_discretization; reference_potential_temperature = θ₀)

    # A divergent flow across the panel boundaries, with a density that varies along them
    ρᵢ(λ, φ, z) = (1 + cosd(φ) * sind(λ) / 20) * exp(-z / 8000)
    uᵢ(λ, φ, z) = 10 * cosd(φ) + 2 * sind(2λ)
    vᵢ(λ, φ, z) = 3 * cosd(λ) * cosd(φ)
    set!(model; ρ = ρᵢ, θ = θ₀, u = uᵢ, v = vᵢ)

    # The tracer is a density: a uniform mass fraction c₀ of the air
    set!(model; c = (λ, φ, z) -> c₀ * ρᵢ(λ, φ, z))

    return model
end

# The stage-entry density ρᴸ = ρ − ρ′ of the last acoustic loop, and the mean momentum ⟨u⟩ ℑ(ρᴸ) that the loop
# moved the density with, filled across the panels as a momentum
function time_averaged_momentum(model)
    grid = model.grid
    substepper = model.timestepper.substepper
    ū, v̄, _ = substepper.time_averaged_velocities
    ρᴸ = CenterField(grid)
    ρu, ρv = XFaceField(grid), YFaceField(grid)

    set!(ρᴸ, model.dynamics.dry_density - substepper.density_perturbation)
    fill_halo_regions!(ρᴸ)
    set!(ρu, ū * ρᴸ)
    set!(ρv, v̄ * ρᴸ)
    fill_halo_regions!((ρu, ρv))

    return ū, v̄, ρu, ρv, ρᴸ
end

@testset "Yin-Yang seam fluxes [$(FT), $(nameof(typeof(time_discretization)))]" for FT in test_float_types(),
        (time_discretization, Δt) in ((SplitExplicitTimeDiscretization(), 60), (ExplicitTimeStepping(), 1))

    previous_float_type = Oceananigans.defaults.FloatType
    Oceananigans.defaults.FloatType = FT

    try
        grid = yin_yang_grid(default_arch, FT)
        model = seam_flow_model(grid, time_discretization)
        rounding = 100 * eps(FT)

        ρᵈ = model.dynamics.dry_density
        ρθ = model.formulation.potential_temperature_density
        ρc = model.tracers.c
        (; u, v) = model.velocities
        (; ρu, ρv) = model.momentum
        Gⁿ = model.timestepper.Gⁿ

        # The largest flux divergence of one face, ρ u / Δx at the highest latitude of a panel
        Δx = getregion(grid, 1).radius * cosd(45) * deg2rad(270 / 48)
        flux_divergence_scale = maximum(abs, ρu) / Δx

        if time_discretization isa SplitExplicitTimeDiscretization
            # The tracers advect with the time-averaged velocities, which start from the velocities
            seed_time_averaged_velocities!(model.timestepper.substepper, model)
        end

        update_state!(model)
        @test seam_flux_mismatch(u, v, ρu, ρv, ρᵈ) ≤ rounding
        @test uniform_fraction_tendency(Gⁿ.ρθ, Gⁿ.ρᵈ, θ₀, flux_divergence_scale) ≤ rounding
        @test uniform_fraction_tendency(Gⁿ.c, Gⁿ.ρᵈ, c₀, flux_divergence_scale) ≤ rounding

        for _ in 1:5
            time_step!(model, Δt)
        end

        @test seam_flux_mismatch(u, v, ρu, ρv, ρᵈ) ≤ rounding
        @test uniform_fraction_error(ρθ, ρᵈ, θ₀) ≤ rounding

        if time_discretization isa SplitExplicitTimeDiscretization
            @test seam_flux_mismatch(time_averaged_momentum(model)...) ≤ rounding
        else
            # The time-averaged velocities of the acoustic loop divide the mean momentum by the density at
            # the entry of a stage, so they keep a mass fraction uniform to the change of the density over it
            @test uniform_fraction_error(ρc, ρᵈ, c₀) ≤ rounding
        end
    finally
        Oceananigans.defaults.FloatType = previous_float_type
    end
end

#####
##### Conservation of the densities across the panel boundaries
#####

function crossing_flow_model(grid, time_discretization)
    model = seam_crossing_model(grid, time_discretization)

    θᵢ(λ, φ, z) = 300 + 3z / 1000 + 2cosd(φ) * cosd(λ)
    qᵢ(λ, φ, z) = 0.01 * exp(-((λ - 30)^2 + φ^2) / 400 - z / 3000)
    cᵢ(λ, φ, z) = exp(-((λ + 60)^2 + (φ - 20)^2) / 400)
    uᵢ(λ, φ, z) = 20cosd(φ) + 5sind(λ)
    set!(model; θ = θᵢ, qᵗ = qᵢ, c = cᵢ, u = uᵢ, ρ = HydrostaticallyBalancedDensity())

    return model
end

# ρᵈ, ρθ, ρqᵛ and c
densities(model) = values(Base.structdiff(prognostic_fields(model), model.momentum))

# Integrals on a Yin-Yang grid weight every cell by the fraction of it that its panel owns
content(c) = @allowscalar Field(Integral(c))[1, 1, 1]
contents(model) = map(content, densities(model))

# The explicit time step resolves the vertical sound waves
time_step_size(::ExplicitTimeStepping) = 2
time_step_size(::SplitExplicitTimeDiscretization) = 5minutes

conservation_grid = yin_yang_grid(default_arch, Float64)

@testset "Yin-Yang conservation [$(nameof(typeof(td)))]" for td in (SplitExplicitTimeDiscretization(), ExplicitTimeStepping())
    Δt = time_step_size(td)

    model = crossing_flow_model(conservation_grid, td)
    M₀ = contents(model)
    simulation = Simulation(model; Δt, stop_iteration=5, verbose=false)
    add_conservation_fixer!(simulation)
    run!(simulation)
    @test simulation.callbacks[:conservation_fixer].func isa ConservationFixer
    @test all(isapprox.(contents(model), M₀; rtol=1e-13))

    # Without the fixer the contents drift by far more than rounding error
    drifting = crossing_flow_model(conservation_grid, td)
    for _ in 1:5
        time_step!(drifting, Δt)
    end
    @test all(abs.(contents(drifting) .- M₀) .> 1e-10 .* abs.(M₀))
end

#####
##### TKEBasedTurbulenceClosure on a YinYangGrid: the halos of the diffusivities, interpolated from the
##### other panel, stay nonnegative next to a sharp jump in the TKE, and a sheared, heated state steps
##### stably, with the panel edges like the interior and like a latitude-longitude twin.
#####

function tke_model(grid)
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); base_pressure = 1e5,
                                    reference_potential_temperature = 300)
    boundary_conditions = (; ρθ = FieldBoundaryConditions(bottom = FluxBoundaryCondition(0.3)))
    model = AtmosphereModel(grid; dynamics, boundary_conditions, closure = TKEBasedTurbulenceClosure(),
                            advection = WENO(order=5))
    θᵢ(λ, φ, z) = 300 + 3e-3 * max(z - 1000, 0) + 0.01 * sind(3λ) * cosd(φ)
    uᵢ(λ, φ, z) = 10 * cosd(φ) * z / 3000
    set!(model; θ = θᵢ, u = uᵢ, ρ = HydrostaticallyBalancedDensity())
    return model
end

panel_minimum(field, r) = minimum(Array(parent(getregion(field, r))))

@testset "TKEBasedTurbulenceClosure on a YinYangGrid" begin
    grid = yin_yang_grid(default_arch, Float64; z=(0, 3kilometers))
    model = tke_model(grid)

    @testset "Nonnegative diffusivity halos next to a jump in the TKE" begin
        # Turbulent bands, 5 m²/s², separated by quiescent air: the 4 × 4 Lagrange interpolation that
        # fills the panel halos overshoots below zero next to each jump
        set!(model.tracers[TKE_NAME], (λ, φ, z) -> ifelse(mod(floor(λ / 10), 2) == 0, 6, 0))
        update_state!(model)

        Kᵘ = model.closure_fields.Kᵘ
        for K in (Kᵘ, model.closure_fields.Kᶜ, model.closure_fields.Kᵉ), r in 1:2
            @test panel_minimum(K, r) ≥ 0
        end

        # The unbounded interpolation does overshoot below zero, so the test above is not vacuous
        fill_halo_regions!(Kᵘ)
        @test min(panel_minimum(Kᵘ, 1), panel_minimum(Kᵘ, 2)) < 0
    end

    @testset "Bounded halo fill stays within the donor range" begin
        # A step between 0 and 6, bounded and unbounded, in the interior and above an immersed bottom
        bottom_grid = ImmersedBoundaryGrid(grid, GridFittedBottom((λ, φ) -> ifelse(sind(4λ) > 0.5, 500, 0)))
        for g in (grid, bottom_grid)
            c = CenterField(g)
            set!(c, (λ, φ, z) -> ifelse(mod(floor(λ / 10), 2) == 0, 6, 0))
            fill_bounded_halo_regions!(c)
            for r in 1:2
                data = Array(parent(getregion(c, r)))
                @test minimum(data) ≥ 0
                @test maximum(data) ≤ 6
            end
            fill_halo_regions!(c)
            @test min(panel_minimum(c, 1), panel_minimum(c, 2)) < 0
        end
    end

    @testset "Sheared, heated state steps stably; edges match the interior and lat-lon" begin
        model = tke_model(grid)
        twin = tke_model(LatitudeLongitudeGrid(default_arch; size=(96, 48, 8), longitude=(0, 360),
                                               latitude=(-80, 80), z=(0, 3kilometers), halo=(3, 3, 3)))
        for _ in 1:10
            time_step!(model, 60)
            time_step!(twin, 60)
        end

        ρe = model.tracers[TKE_NAME]
        for r in 1:2
            @test all(isfinite, Array(parent(getregion(ρe, r))))
            @test all(isfinite, Array(parent(getregion(model.velocities.u, r))))
        end
        @test minimum(ρe) ≥ -1e-6 * maximum(ρe)
        @test maximum(ρe) ≈ maximum(twin.tracers[TKE_NAME]) rtol=0.05

        # The surface TKE of the edge columns is that of the interior: the forcing is zonally uniform
        for r in 1:2
            e = Array(interior(getregion(ρe, r), :, :, 1))
            Nx, Ny = size(e)
            edges = vcat(e[1, :], e[Nx, :], e[:, 1], e[:, Ny])
            @test maximum(edges) ≤ 1.1 * maximum(e[4:Nx-3, 4:Ny-3])
        end
    end
end

@testset "ConvexLinearMIS6 on both Yin–Yang panels" begin
    grid = YinYangGrid(CPU(), Float64; size=(48, 16, 8), z=(0, 10000), halo=(4, 4, 3))
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature=300)
    model = AtmosphereModel(grid; dynamics, timestepper=:MultirateInfinitesimalStep,
                            timestepper_kwargs=(; coefficients=:ConvexLinearMIS6), advection=WENO(order=5))
    set!(model; θ=(λ, φ, z) -> 300 + 0.1 * sind(λ) * cosd(φ), ρ=HydrostaticallyBalancedDensity())
    time_step!(model, 1.0)
    for r in 1:2
        u = interior(getregion(model.velocities.u, r))
        @test all(isfinite, u)
        @test maximum(abs, u) > 0
    end
    TS = Breeze.TimeSteppers
    @test_throws ArgumentError TS.validate_stage_storage(TS.AccumulatorStorage(), grid, :unsupported)
end

@testset "SHOC on a Yin–Yang grid" begin
    grid = YinYangGrid(CPU(), Float64; size=(48, 16, 8), z=(0, 8000), halo=(4, 4, 3))
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature=300)
    closure = Breeze.TurbulenceClosures.SimplifiedHigherOrderClosure(Float64)
    model = AtmosphereModel(grid; dynamics, closure, advection=WENO(order=5))
    set!(model; θ=(λ, φ, z) -> 300 + 0.003z, ρ=HydrostaticallyBalancedDensity())
    time_step!(model, 1.0)
    for r in 1:2
        K = interior(getregion(model.closure_fields.Kᶜ, r))
        @test all(isfinite, K)
        @test minimum(K) ≥ 0
    end
end

#####
##### Terrain discretizations that are not available on a YinYangGrid
#####

@testset "AdjointPressureFlux is rejected on a YinYangGrid" begin
    z = TerrainFollowingVerticalDiscretization(collect(range(0, 10kilometers, length=9)); formulation = LinearDecay())
    grid = yin_yang_grid(default_arch, Float64; z)
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); terrain_discretization = AdjointPressureFlux())
    @test_throws "AdjointPressureFlux is not supported on a MultiRegionGrid" AtmosphereModel(grid; dynamics)
end
