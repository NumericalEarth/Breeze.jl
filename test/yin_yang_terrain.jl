include(joinpath(@__DIR__, "setup.jl"))

#####
##### Terrain-following coordinates on a YinYangGrid: the terrain of each panel is materialized from
##### heights given on the panel's whole parent layout, so the halos (the other panel's interior) carry
##### the same terrain as the cells they image.
#####

using Breeze
using Breeze.TerrainFollowingDiscretization: materialize_terrain_with_halos!, SLEVEDecay
using Oceananigans
using Oceananigans.Grids: znode, halo_size
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.MultiRegion: YinYangGrid
using Oceananigans.Units
using Oceananigans.Utils: getregion
using Test

const mountain_height = 2000
const mountain_width = 15 # degrees

# A Gaussian mountain centred on the Yin panel's eastern edge, so that it straddles the seam
mountain(λ, φ; λ₀=135, φ₀=30) = mountain_height * exp(-(rem(λ - λ₀, 360, RoundNearest)^2 + (φ - φ₀)^2) / mountain_width^2)

# Geographic gradient of `mountain`, in m/m
function mountain_gradient(λ, φ, radius; λ₀=135, φ₀=30)
    Δλ = rem(λ - λ₀, 360, RoundNearest)
    Δφ = φ - φ₀
    h = mountain(λ, φ; λ₀, φ₀)
    ∂h∂λ = -2Δλ / mountain_width^2 * h * 180 / π
    ∂h∂φ = -2Δφ / mountain_width^2 * h * 180 / π
    return ∂h∂λ / (radius * cosd(φ)), ∂h∂φ / radius
end

function terrain_yin_yang_grid(; Nφ=24, Nz=8, Lz=30kilometers, height=mountain,
                                formulation=TwoLevelDecay(large_scale_height=10kilometers, small_scale_height=3kilometers))
    z = TerrainFollowingVerticalDiscretization(collect(range(0, Lz, length=Nz+1)); formulation)
    grid = YinYangGrid(CPU(), Float64; size=(3Nφ, Nφ, Nz), z, halo=(4, 4, 3))
    for r in 1:2
        materialize_terrain_with_halos!(getregion(grid, r), height)
    end
    return grid
end

@testset "Yin-Yang terrain-following coordinates" begin
    grid = terrain_yin_yang_grid()

    @testset "Slopes on the rotated panel match the analytic gradient" begin
        # The magnitude of the slope vector is independent of the panel's basis, so the rotated (Yang)
        # panel can be checked against the geographic gradient without the basis angle.
        panel = getregion(grid, 2)
        f = panel.z.formulation
        ∂x = f.∂x_h₁
        ∂y = f.∂y_h₁
        Nx, Ny = size(panel, 1), size(panel, 2)
        errors = Float64[]
        gradients = Float64[]
        for j in 1:Ny, i in 1:Nx
            λ, φ = panel.λᶜᶜᵃ[i, j], panel.φᶜᶜᵃ[i, j]
            sx = (∂x[i, j, 1] + ∂x[i+1, j, 1]) / 2
            sy = (∂y[i, j, 1] + ∂y[i, j+1, 1]) / 2
            gx, gy = mountain_gradient(λ, φ, panel.radius)
            push!(errors, abs(hypot(sx, sy) - hypot(gx, gy)))
            push!(gradients, hypot(gx, gy))
        end
        @test maximum(gradients) > 1e-4 # the mountain reaches the Yang panel
        # Second order: the relative error is 5.6 %, 1.5 % and 0.39 % at Nφ = 24, 48 and 96 (ratios 3.7 and 3.9)
        @test maximum(errors) < 0.06 * maximum(gradients)
    end

    @testset "Halo terrain of each panel matches the other panel across the seam" begin
        # The halo heights are the analytic terrain at the halo nodes; the other panel's nearest interior
        # cell must agree within one cell of slope, for a mountain on the seam.
        for (r, other) in ((1, 2), (2, 1))
            panel = getregion(grid, r)
            image = getregion(grid, other)
            Nx, Ny = size(panel, 1), size(panel, 2)
            Hx = halo_size(panel)[1]
            hᵖ = panel.z.formulation.h₁
            hⁱ = image.z.formulation.h₁
            Δ = 2π * panel.radius / (4Ny) # nominal cell width
            maximum_mismatch = 0.0
            for j in 1:Ny, i in (1-Hx:0..., Nx+1:Nx+Hx...)
                λ, φ = panel.λᶜᶜᵃ[i, j], panel.φᶜᶜᵃ[i, j]
                @test hᵖ[i, j, 1] ≈ mountain(λ, φ)
                distances = [abs(cosd(φ) * rem(λ - image.λᶜᶜᵃ[m, n], 360, RoundNearest)) + abs(φ - image.φᶜᶜᵃ[m, n])
                             for m in 1:Nx, n in 1:Ny]
                m, n = Tuple(argmin(distances))
                maximum_mismatch = max(maximum_mismatch, abs(hᵖ[i, j, 1] - hⁱ[m, n, 1]))
            end
            gmax = maximum(hypot(mountain_gradient(panel.λᶜᶜᵃ[i, j], panel.φᶜᶜᵃ[i, j], panel.radius)...)
                           for i in 1:Nx, j in 1:Ny)
            @test 0 < maximum_mismatch < 2 * gmax * Δ
        end
    end

    @testset "SLEVE coordinate matches ClimaCore's SLEVEAdaption formula" begin
        ηₕ, s, Lz, Nz = 0.5, 10.0, 30kilometers, 12
        sleve_grid = terrain_yin_yang_grid(; Nz, Lz, formulation=SLEVEDecay(flat_fraction=ηₕ, decay_scale=s))
        panel = getregion(sleve_grid, 1)
        # ClimaCore: z = η z_top + h sinh((ηₕ - η) / s / ηₕ) / sinh(1 / s) for η ≤ ηₕ, else η z_top
        sleve_height(r, h) = (η = r / Lz; η <= ηₕ ? r + h * sinh((ηₕ - η) / s / ηₕ) / sinh(1 / s) : r)
        i, j = Tuple(argmax([panel.z.formulation.h[i, j, 1] for i in 1:size(panel, 1), j in 1:size(panel, 2)]))
        h = panel.z.formulation.h[i, j, 1]
        @test h > 1000
        for k in 1:Nz+1
            r = (k - 1) * Lz / Nz
            @test znode(i, j, k, panel, Center(), Center(), Face()) ≈ sleve_height(r, h)
        end
        # flat coordinate surfaces above ηₕ z_top, and the layer thickness from σ matches the face difference to second order
        @test znode(i, j, Nz, panel, Center(), Center(), Center()) ≈ (Nz - 1/2) * Lz / Nz
        Δz₁ = Oceananigans.Operators.Δzᶜᶜᶜ(i, j, 1, panel)
        exact = znode(i, j, 2, panel, Center(), Center(), Face()) - znode(i, j, 1, panel, Center(), Center(), Face())
        @test isapprox(Δz₁, exact; rtol=1e-3)

        # A compressible model builds and steps on SLEVE panels
        θ̄(z) = 300 * exp(1e-4 * z / 9.81)
        dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature=θ̄)
        model = AtmosphereModel(sleve_grid; dynamics)
        set!(model; θ=(λ, φ, z) -> θ̄(z), ρ=HydrostaticallyBalancedDensity())
        time_step!(model, 60)
        @test all(r -> all(isfinite, interior(getregion(model.velocities.w, r))), 1:2)
    end

    @testset "Seam halos hold a hydrostatic pressure at the receiver's physical heights" begin
        # A pressure linear in height (constant density): in the halo columns over the seam mountain the constant-r fill errs by
        # ∂p/∂z (h - h̃) b, and the correction, linear in z, must remove that error to rounding. (An exponential profile would
        # leave the linear interpolation error p″ δ (Δz - δ) / 2 of this coarse test grid, which is not what is tested here.)
        p₀, ρg = 1e5, 2.5
        hydrostatic(z) = p₀ - ρg * z
        errors = Dict{Bool, Float64}()
        for corrected in (false, true)
            Breeze.TerrainFollowingDiscretization.seam_correction_enabled[] = corrected
            p = CenterField(grid)
            for r in 1:2
                panel = getregion(grid, r)
                interior(getregion(p, r)) .= [hydrostatic(znode(i, j, k, panel, Center(), Center(), Center()))
                                              for i in 1:size(panel, 1), j in 1:size(panel, 2), k in 1:size(panel, 3)]
            end
            fill_halo_regions!(p)
            worst = 0.0
            for r in 1:2
                panel = getregion(grid, r); Nx, Ny, Nz = size(panel); Hx = halo_size(panel)[1]
                for j in 1:Ny, i in (2-Hx:0..., Nx+1:Nx+Hx-1...), k in 1:Nz
                    worst = max(worst, abs(getregion(p, r)[i, j, k] - hydrostatic(znode(i, j, k, panel, Center(), Center(), Center()))))
                end
            end
            errors[corrected] = worst
        end
        Breeze.TerrainFollowingDiscretization.seam_correction_enabled[] = true
        @test errors[false] > 1      # the constant-r fill is off by more than 1 Pa over the seam mountain
        @test errors[true] < 1e-6    # the physical-height halos are exact for a pressure linear in height

        # A realistic exponential profile: the corrected halo error is bounded, cell by cell, by the linear interpolation error
        # 1.2 p″ |δ| (Δz - |δ|) / 2 of the shift δ = z - z̃ between the receiver height and the donor height in a layer Δz,
        # and it falls by about 2× when Δz is halved (it is proportional to δ Δz for small δ).
        Hₚ = 8000.0
        exponential(z) = 1e5 * exp(-z / Hₚ)
        function corrected_exponential_error(test_grid)
            Breeze.TerrainFollowingDiscretization.seam_correction_enabled[] = true
            p = CenterField(test_grid)
            for r in 1:2
                panel = getregion(test_grid, r)
                interior(getregion(p, r)) .= [exponential(znode(i, j, k, panel, Center(), Center(), Center()))
                                              for i in 1:size(panel, 1), j in 1:size(panel, 2), k in 1:size(panel, 3)]
            end
            fill_halo_regions!(p)
            h̃ = Breeze.TerrainFollowingDiscretization.donor_terrain(test_grid, Center(), Center())
            worst = 0.0; within_bound = true; extrapolated = 0
            for r in 1:2
                panel = getregion(test_grid, r); f = panel.z.formulation; Nx, Ny, Nz = size(panel); Hx = halo_size(panel)[1]
                for j in 1:Ny, i in (2-Hx:0..., Nx+1:Nx+Hx-1...), k in 1:Nz-1
                    z = znode(i, j, k, panel, Center(), Center(), Center())
                    rₖ = Oceananigans.Grids.rnode(k, panel, Center())
                    z̃ = rₖ + getregion(h̃, r)[i, j, 1] * Breeze.TerrainFollowingDiscretization.seam_decay(rₖ, k, Center(), f)
                    δ = abs(z - z̃)
                    Δz = znode(i, j, k + 1, panel, Center(), Center(), Center()) - z
                    δ < Δz || (extrapolated += 1; continue)
                    error = abs(getregion(p, r)[i, j, k] - exponential(z))
                    bound = 1.2 * exponential(z) / Hₚ^2 * δ * (Δz - δ) / 2
                    within_bound &= error <= bound + 1e-9
                    worst = max(worst, error)
                end
            end
            return worst, within_bound, extrapolated
        end
        coarse, coarse_bounded, coarse_extrapolated = corrected_exponential_error(grid)
        fine, fine_bounded, fine_extrapolated = corrected_exponential_error(terrain_yin_yang_grid(; Nz=16))
        @test coarse_extrapolated == 0 # no halo cell is shifted by a whole layer (no extrapolation is left untested)
        @test fine_extrapolated == 0
        # per donor column: columns whose ground is above the receiver height are dropped, never used extrapolated
        for test_grid in (grid, terrain_yin_yang_grid(; Nz=16))
            census = Breeze.TerrainFollowingDiscretization.seam_stencil_census(test_grid)
            @info "seam stencil census" census
            @test census.extrapolated_receiver_levels == 0
        end
        @test coarse_bounded
        @test fine_bounded
        @test 1.6 < coarse / fine < 2.5
    end

    @testset "Moist rest is held over flat terrain and nearly held over a seam mountain" begin
        θ₀(λ, φ, z) = 300 * exp(1e-4 * z / 9.81) # N = 0.01 s⁻¹
        q₀(λ, φ, z) = 0.012 * exp(-z / 1500)     # subsaturated through the column
        θ̄(z) = θ₀(0, 0, z)
        q̄(z) = q₀(0, 0, z)
        microphysics = InstantaneousPrecipitation(equilibrium=MixedPhaseEquilibrium())

        for (height, umax, wmax) in (((λ, φ) -> 0.0, 1e-10, 1e-5), (mountain, 2e-2, 1e-3))
            grid = terrain_yin_yang_grid(; height)
            dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization();
                                            reference_potential_temperature=θ̄,
                                            reference_vapor_mass_fraction=q̄)
            model = AtmosphereModel(grid; dynamics, microphysics)
            set!(model; θ=θ₀, qᵗ=q₀, ρ=HydrostaticallyBalancedDensity())
            for _ in 1:5
                time_step!(model, 60)
            end
            u = maximum(r -> maximum(abs, interior(getregion(model.velocities.u, r))), 1:2)
            w = maximum(r -> maximum(abs, interior(getregion(model.velocities.w, r))), 1:2)
            @test u < umax
            @test w < wmax
        end
    end
end
