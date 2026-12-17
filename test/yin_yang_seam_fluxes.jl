include(joinpath(@__DIR__, "setup.jl"))

#####
##### The mass fluxes through the faces between the panels of a YinYangGrid. The east and north faces of a
##### panel are halo nodes, so their velocities come from a halo fill. The dry density is carried through them
##### by the momentum ρu and every scalar by ℑ(ρ) u, so a uniform mass fraction is steady only where the two
##### agree: the velocities at those faces must be the halo-filled momentum divided by the density.
#####

using Breeze
using Breeze.AtmosphereModels: scalar_tendencies_in_update_state
using Breeze.CompressibleEquations: seed_time_averaged_velocities!
using Oceananigans
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Grids: halo_size
using Oceananigans.MultiRegion: YinYangGrid
using Oceananigans.TimeSteppers: update_state!
using Oceananigans.Units
using Oceananigans.Utils: getregion
using Test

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
    dynamics = CompressibleDynamics(time_discretization; reference_potential_temperature = θ₀)
    model = AtmosphereModel(grid; dynamics, tracers = :c, advection = WENO(order=5))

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

@testset "Yin-Yang seam fluxes [$(FT), $(nameof(typeof(time_discretization)))]" for FT in all_float_types(),
        (time_discretization, Δt) in ((SplitExplicitTimeDiscretization(), 60), (ExplicitTimeStepping(), 1))

    previous_float_type = Oceananigans.defaults.FloatType
    Oceananigans.defaults.FloatType = FT

    try
        grid = YinYangGrid(default_arch, FT; size=(48, 16, 8), z=(0, 10kilometers), halo=(3, 3, 3))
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

        # A stepper that builds the tracer tendencies after each acoustic loop leaves them out of `update_state!`
        pre_loop_tracer_tendencies = scalar_tendencies_in_update_state(model.timestepper)

        update_state!(model)
        @test seam_flux_mismatch(u, v, ρu, ρv, ρᵈ) ≤ rounding
        @test uniform_fraction_tendency(Gⁿ.ρθ, Gⁿ.ρᵈ, θ₀, flux_divergence_scale) ≤ rounding
        pre_loop_tracer_tendencies && @test uniform_fraction_tendency(Gⁿ.c, Gⁿ.ρᵈ, c₀, flux_divergence_scale) ≤ rounding

        for _ in 1:5
            time_step!(model, Δt)
        end

        @test seam_flux_mismatch(u, v, ρu, ρv, ρᵈ) ≤ rounding
        @test uniform_fraction_error(ρθ, ρᵈ, θ₀) ≤ rounding

        if time_discretization isa SplitExplicitTimeDiscretization
            @test seam_flux_mismatch(time_averaged_momentum(model)...) ≤ rounding
        end

        # Tracer tendencies built before the acoustic loop divide the mean momentum by the density at the entry
        # of a stage, so they keep a mass fraction uniform only to the change of the density over it. Those of
        # the explicit stepper, and those built after the loop with its own mass flux, keep it uniform.
        if time_discretization isa ExplicitTimeStepping || !pre_loop_tracer_tendencies
            @test uniform_fraction_error(ρc, ρᵈ, c₀) ≤ rounding
        end
    finally
        Oceananigans.defaults.FloatType = previous_float_type
    end
end
