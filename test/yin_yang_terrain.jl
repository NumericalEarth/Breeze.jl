include(joinpath(@__DIR__, "setup.jl"))

#####
##### Terrain-following coordinates on a YinYangGrid: the terrain of each panel is materialized from
##### heights given on the panel's whole parent layout, so the halos (the other panel's interior) carry
##### the same terrain as the cells they image.
#####

using Breeze
using Breeze.TerrainFollowingDiscretization: materialize_terrain_with_halos!, SLEVEDecay
using Oceananigans
using Oceananigans.Grids: znode, halo_size, with_halo
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.MultiRegion: YinYangGrid, MultiRegion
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

    @testset "A grid rebuild cannot reuse Yin's terrain for both panels" begin
        rebuilt = with_halo(halo_size(grid), grid)
        @test getregion(rebuilt, 2).z.formulation.h₁ == getregion(grid, 2).z.formulation.h₁
        @test_throws ArgumentError with_halo(halo_size(grid) .+ 1, grid)
        @test_throws ArgumentError MultiRegion.remapped_field(CenterField(grid))
    end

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

    @testset "Halo terrain is the other panel's owned terrain, interpolated as fields are" begin
        Nφ, Nz = 24, 8
        z = TerrainFollowingVerticalDiscretization(collect(range(0, 30kilometers, length=Nz+1));
                                                  formulation=SLEVEDecay(flat_fraction=0.5, decay_scale=10.0))
        yy = YinYangGrid(CPU(), Float64; size=(3Nφ, Nφ, Nz), z, halo=(4, 4, 3))

        # Heights on each panel's parent layout, with garbage in the halos, which must be ignored
        heights = map(1:2) do r
            panel = getregion(yy, r)
            Hx, Hy = halo_size(panel)[1:2]
            parent_heights = fill(1e4, size(panel, 1) + 2Hx, size(panel, 2) + 2Hy)
            for j in 1:size(panel, 2), i in 1:size(panel, 1)
                parent_heights[i + Hx, j + Hy] = mountain(panel.λᶜᶜᵃ[i, j], panel.φᶜᶜᵃ[i, j])
            end
            parent_heights
        end
        materialize_terrain_with_halos!(yy, heights)

        # The reference: the owned heights in a field whose halos the Yin-Yang interpolation fills
        reference = Field{Center, Center, Nothing}(yy)
        for r in 1:2
            panel = getregion(yy, r)
            interior(getregion(reference, r)) .= [mountain(panel.λᶜᶜᵃ[i, j], panel.φᶜᶜᵃ[i, j]) for i in 1:size(panel, 1), j in 1:size(panel, 2)]
        end
        fill_halo_regions!(reference)

        table = MultiRegion.interpolation_table(MultiRegion.yin_yang_interpolation(yy), Center(), Center())
        @test length(table) > 0
        for r in 1:2
            panel = getregion(yy, r)
            h = panel.z.formulation.h
            href = getregion(reference, r)
            Nx, Ny = size(panel, 1), size(panel, 2)
            @test all(h[i, j, 1] == href[i, j, 1] for i in 1:Nx, j in 1:Ny)   # owned heights unchanged
            receivers = zip(table.receivers.i, table.receivers.j)
            @test all(h[i, j, 1] == href[i, j, 1] for (i, j) in receivers)      # halo heights are the neighbour interpolation
            @test maximum(h[i, j, 1] for (i, j) in receivers) < 1e4             # none of the halo garbage survives
        end

        # A function and a pair of arrays give the same terrain. If the second
        # panel is invalid, both panels must retain their old heights and slopes.
        terrain() = [copy(getproperty(getregion(yy, r).z.formulation, name))
                     for r in 1:2, name in (:h, :∂x_h, :∂y_h)]
        original = terrain()
        @test materialize_terrain!(yy, mountain) === yy
        @test terrain() == original
        dims = size(getregion(yy, 1))[1:2]
        yin, yang = fill(100, dims), fill(200, dims)
        yang[40, 15] = 16000
        @test_throws ArgumentError materialize_terrain!(yy, (yin, yang))
        @test terrain() == original
        @test_throws ArgumentError materialize_terrain_with_halos!(yy, nothing)
        @test terrain() == original
        @test_throws ArgumentError materialize_terrain!(yy, (yin,))
        @test_throws ArgumentError materialize_terrain!(yy, (yin, zeros(2, 2)))

        # The original spelling also accepted a separate function on each panel.
        materialize_terrain_with_halos!(yy, ((λ, φ) -> 100, (λ, φ) -> 200))
        separate = terrain()
        materialize_terrain!(yy, (yin, fill(200, dims)))
        @test terrain() == separate
    end

    @testset "An unused short scale cannot change the panel height" begin
        # With h₂ = 0 the short scale has no effect, even when sinh(30000 / 30) overflows.
        formulation = TwoLevelDecay(large_scale_height=10000, small_scale_height=30)
        yy = terrain_yin_yang_grid(; formulation, height=(λ, φ) -> 1000)
        @test znode(1, 1, 1, getregion(yy, 2), Center(), Center(), Face()) == 1000
        # The same overflow in the active scale must fail before installation.
        formulation = TwoLevelDecay(large_scale_height=30, small_scale_height=10)
        @test_throws ArgumentError terrain_yin_yang_grid(; formulation, height=(λ, φ) -> 1)
    end

    @testset "Reference profiles at common physical heights [$FT]" for FT in test_float_types()
        z = TerrainFollowingVerticalDiscretization(collect(range(0, FT(8000), length=9)))
        yy = YinYangGrid(default_arch, FT; size=(72, 24, 8), z, halo=(4, 4, 3))

        # The two panels share the same ownership weights. Yang alone sets the lowest
        # centers (400 m of terrain versus 800 m on Yin). Unowned cells sit at sea level.
        w = interior(getregion(MultiRegion.owned_weights(yy), 1))
        h = 400 .* (Array(w) .> 0)
        materialize_terrain!(yy, (2h, h))

        # Only Yang contributes at the first height. Above it, the perturbation 20w on
        # Yin contributes Σ(20w²) to the numerator and both panels contribute Σw each.
        θ = CenterField(yy)
        set!(θ, (λ, φ, z) -> 300 + z / 1000)
        interior(getregion(θ, 1)) .+= 20 .* w
        Δθ = 10 * sum(abs2, w) / sum(w)
        profile = Breeze.CompressibleEquations.horizontal_mean_profile(θ)
        @test eltype(profile.heights) == eltype(profile.values) == FT
        @test profile.heights ≈ 875:950:7525
        @test profile.values[1] ≈ FT(300.875)
        @test profile.values[2:end] ≈ 300 .+ Δθ .+ profile.heights[2:end] ./ 1000

        # Recover the dry reference θ from p = ρ Rᵈ θ Π at each panel's own heights.
        dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature=290)
        model = AtmosphereModel(yy; dynamics)
        set!(model; θ, ρ=1, compute_reference_state=true)
        ref = model.dynamics.reference_state
        Rᵈ = dry_air_gas_constant(model.thermodynamic_constants)
        i, j, _ = Tuple(argmax(h))
        for (r, surface) in enumerate((800, 400))
            column(field) = Array(interior(getregion(field, r), i, j, :))
            heights = surface .+ (500:1000:7500) .* (1 - FT(surface) / 8000)
            θᵣ = column(ref.pressure) ./ (Rᵈ .* column(ref.density) .* column(ref.exner_function))
            @test θᵣ ≈ profile.(heights)
        end
    end

    @testset "Single-scale SLEVE coordinate matches its analytic profile" begin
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
        # Flat surfaces above ηₕ z_top and a first layer that spans its two physical faces.
        @test znode(i, j, Nz, panel, Center(), Center(), Center()) ≈ (Nz - 1/2) * Lz / Nz
        Δz₁ = Oceananigans.Operators.Δzᶜᶜᶜ(i, j, 1, panel)
        exact = znode(i, j, 2, panel, Center(), Center(), Face()) - znode(i, j, 1, panel, Center(), Center(), Face())
        @test isapprox(Δz₁, exact; rtol=1e-3)

        # Build and step on the terrain exchanged by the assembled grid.
        materialize_terrain!(sleve_grid, mountain)
        θ̄(z) = 300 * exp(1e-4 * z / 9.81)
        dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature=θ̄)
        model = AtmosphereModel(sleve_grid; dynamics)
        set!(model; θ=(λ, φ, z) -> θ̄(z), ρ=HydrostaticallyBalancedDensity())
        time_step!(model, 60)
        @test all(r -> all(isfinite, interior(getregion(model.velocities.w, r))), 1:2)
    end

    @testset "Seam halos hold a hydrostatic pressure at the receiver's physical heights" begin
        correction = Breeze.TerrainFollowingDiscretization.seam_correction_enabled
        previous = correction[]
        try
            # A pressure linear in height (constant density): in the halo columns over the seam mountain the constant-r fill errs by
            # ∂p/∂z (h - h̃) b, and the correction, linear in z, must remove that error to rounding. (An exponential profile would
            # leave the linear interpolation error p″ δ (Δz - δ) / 2 of this coarse test grid, which is not what is tested here.)
            p₀, ρg = 1e5, 2.5
            hydrostatic(z) = p₀ - ρg * z
            errors = Dict{Bool, Float64}()
            for corrected in (false, true)
                correction[] = corrected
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
            @test errors[false] > 1      # the constant-r fill is off by more than 1 Pa over the seam mountain
            @test errors[true] < 1e-6    # the physical-height halos are exact for a pressure linear in height

            correction[] = true
            # For an exponential profile, bound horizontal mixing and vertical
            # interpolation separately. Use the actual donor bracket, including
            # extrapolation near the ends where a target can lie outside it.
            Hₚ = 8000.0
            exponential(z) = p₀ * exp(-z / Hₚ)
            curvature(z) = exponential(z) / Hₚ^2
            for yy in (grid, terrain_yin_yang_grid(; Nz=16))
                p = CenterField(yy)
                set!(p, (λ, φ, z) -> exponential(z))
                fill_halo_regions!(p)
                table = MultiRegion.interpolation_table(MultiRegion.yin_yang_interpolation(yy), Center(), Center())
                S = size(table.weights.x, 2)
                Nz = size(yy, 3)
                bounded = true
                small_shift_bound = true
                full_layer_shifts = 0
                for r in 1:2, n in 1:length(table)
                    panel, donor = getregion(yy, r), getregion(yy, 3 - r)
                    i, j = table.receivers.i[n], table.receivers.j[n]
                    i₀, j₀ = table.donors.i[n], table.donors.j[n]
                    w = table.weights.x[n, :] * table.weights.y[n, :]'
                    Hx, Hy = halo_size(panel)[1:2]
                    outer_ring = i in (1-Hx, size(panel, 1)+Hx) || j in (1-Hy, size(panel, 2)+Hy)
                    z̃, spread, mixing = zeros(Nz), zeros(Nz), zeros(Nz)
                    for k in 1:Nz
                        heights = [znode(i₀+a-1, j₀+b-1, k, donor, Center(), Center(), Center()) for a in 1:S, b in 1:S]
                        z̃[k] = sum(w .* heights)
                        # Taylor's remainder about the weighted height (weights may be negative).
                        M = curvature(min(z̃[k], minimum(heights)))
                        spread[k] = sum(abs.(w) .* (heights .- z̃[k]).^2)
                        mixing[k] = M * spread[k] / 2
                    end
                    for k in 1:Nz
                        z = znode(i, j, k, panel, Center(), Center(), Center())
                        error = abs(getregion(p, r)[i, j, k] - exponential(z))
                        # Retain the original, tighter small-shift regression
                        # on its original subset of receivers.
                        if k < Nz && !outer_ring
                            Δz = znode(i, j, k+1, panel, Center(), Center(), Center()) - z
                            δ = abs(z - z̃[k])
                            full_layer_shifts += δ ≥ Δz
                            p″ = curvature(z)
                            bound = 1.2 * (p″ * spread[k] / 2 + p″ * δ * (Δz - δ) / 2)
                            small_shift_bound &= error ≤ bound + 1e-9
                        end
                        m = clamp(searchsortedlast(z̃, z), 1, Nz-1)
                        z₁, z₂ = z̃[m], z̃[m+1]
                        α = (z - z₁) / (z₂ - z₁)
                        horizontal = abs(1 - α) * mixing[m] + abs(α) * mixing[m+1]
                        vertical = curvature(min(z, z₁)) * abs((z - z₁) * (z - z₂)) / 2
                        bounded &= error ≤ 1.2 * (horizontal + vertical) + 1e-9
                    end
                end
                @test small_shift_bound
                @test bounded
                @test full_layer_shifts == 0
            end
        finally
            correction[] = previous
        end
    end

    @testset "Vertical interpolation at a fixed height and beyond the end samples" begin
        # Yin at 576 m, Yang at sea level. Both have a 3456 m lid. The middle
        # Yin center is always at 2016 m, a quarter layer from a Yang sample.
        # The signed interpolation error for this quadratic is exactly
        # -(z - z₁)(z - z₂) / 1024, also outside the first or last pair.
        pressure(z) = 100000 - 10z + z^2 / 1024
        correction = Breeze.TerrainFollowingDiscretization.seam_correction_enabled
        previous = correction[]
        try
            correction[] = true
            for (Nz, expected) in ((3, 243), (9, 27), (27, 3))
                yy = terrain_yin_yang_grid(; Nz, Lz=3456, formulation=LinearDecay(), height=(λ, φ) -> 0)
                materialize_terrain_with_halos!(getregion(yy, 1), (λ, φ) -> 576)
                p = CenterField(yy)
                set!(p, (λ, φ, z) -> pressure(z))
                fill_halo_regions!(p)
                yin, yang = getregion(p, 1), getregion(p, 2)
                @test yin[0, 15, (Nz+1)÷2] - pressure(2016) ≈ expected
                @test yin[0, 15, 0] == yin[0, 15, 1]
                @test yin[0, 15, Nz+1] == yin[0, 15, Nz]

                # Yin's highest center lies above Yang's last sample and
                # Yang's lowest lies below Yin's first. Check both directions.
                yin_spacing, yang_spacing = 2880 / Nz, 3456 / Nz
                top = 3456 - yin_spacing / 2
                bottom = yang_spacing / 2
                above = top - (3456 - yang_spacing / 2)
                below = 576 + yin_spacing / 2 - bottom
                @test yin[0, 15, Nz] - pressure(top) ≈ -above * (above + yang_spacing) / 1024
                @test yang[0, 15, 1] - pressure(bottom) ≈ -below * (below + yin_spacing) / 1024

                # A vertical window has only the requested levels. Leave it to
                # the ordinary exchange even with the correction enabled.
                window = CenterField(yy; indices=(:, :, 2:3))
                interior(getregion(window, 2)) .= reshape([2, 3], 1, 1, 2)
                fill_halo_regions!(window)
                @test getregion(window, 1)[0, 15, 3] ≈ 3

                # Repeated fills share the static donor geometry. Replacing one
                # panel must invalidate just its outgoing interpolation.
                yin_cache, yang_cache = map(r -> getregion(yy, r).z.seam_heights, (1, 2))
                old_yin, old_yang = yin_cache[], yang_cache[]
                @test !isnothing(old_yin) && !isnothing(old_yang)
                fill_halo_regions!(p)
                @test yin_cache[] === old_yin && yang_cache[] === old_yang
                materialize_terrain_with_halos!(getregion(yy, 2), (λ, φ) -> 576)
                @test yin_cache[] === old_yin && isnothing(yang_cache[])
                set!(p, (λ, φ, z) -> pressure(z))
                fill_halo_regions!(p)
                @test yin[0, 15, (Nz+1)÷2] ≈ pressure(2016)

                # Reusing the grid must use the new donor heights.
                materialize_terrain!(yy, (λ, φ) -> 576)
                @test isnothing(yin_cache[]) && isnothing(yang_cache[])
                set!(p, (λ, φ, z) -> pressure(z))
                fill_halo_regions!(p)
                @test yin[0, 15, (Nz+1)÷2] ≈ pressure(2016)
            end

            # Signed cubic weights can move an interpolated donor above the
            # lid. A reversed column must keep the ordinary horizontal fill.
            yy = terrain_yin_yang_grid(; Nz=4, Lz=3456, formulation=LinearDecay(), height=(λ, φ) -> 0)
            panel = getregion(yy, 2)
            Hx, Hy = halo_size(panel)[1:2]
            heights = zeros(size(parent(panel.z.formulation.h)))
            heights[Hx+52:Hx+53, Hy+9:Hy+10, 1] .= 3000
            materialize_terrain_with_halos!(panel, heights)
            z = CenterField(yy)
            set!(z, (λ, φ, z) -> z)
            correction[] = false
            fill_halo_regions!(z)
            ordinary = [getregion(z, 1)[0, 27, k] for k in 1:4]
            @test ordinary[1] > 3456
            correction[] = true
            fill_halo_regions!(z)
            @test [getregion(z, 1)[0, 27, k] for k in 1:4] == ordinary
        finally
            correction[] = previous
        end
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

# A uniform mass fraction should move with the same mass flux as its carrier, even where
# the divergent flow crosses the panel boundary. Use the current acoustic loop's flux.
@testset "Post-loop scalar transport across Yin-Yang terrain" begin
    grid = terrain_yin_yang_grid(; Lz = 10kilometers, height = (λ, φ) -> 0.4 * mountain(λ, φ),
                                 formulation = SLEVEDecay(flat_fraction=0.5, decay_scale=10.0))
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature=300)
    build_model() = AtmosphereModel(grid; dynamics, tracers = :c, advection = WENO(order=5),
                                    timestepper_kwargs = (; post_loop_scalar_tendencies=true))
    ρᵢ(λ, φ, z) = (1 + cosd(φ) * sind(λ) / 20) * exp(-z / 8000)
    uᵢ(λ, φ, z) = 10 * cosd(φ) + 2 * sind(2λ)
    vᵢ(λ, φ, z) = 3 * cosd(λ) * cosd(φ)
    panel(field, r) = interior(getregion(field, r))

    for q in (0.0, 0.001)
        model = build_model()
        set!(model; ρ=ρᵢ, θ=300, qᵛ=q, u=uᵢ, v=vᵢ)
        set!(model; c=(λ, φ, z) -> 2 * ρᵢ(λ, φ, z))
        for _ in 1:5
            time_step!(model, 1)
        end
        for r in 1:2
            ρ = panel(model.dynamics.total_density, r)
            @test maximum(abs, panel(model.tracers.c, r) ./ ρ .- 2) < 1e-12
            @test maximum(abs, panel(model.moisture_density, r) ./ ρ .- q) < 1e-12
        end

        # The following stage needs the preceding moisture tendencies on both panels.
        restored = build_model()
        Oceananigans.restore_prognostic_state!(restored, deepcopy(Oceananigans.prognostic_state(model)))
        # Direct time_step! needs the diagnostics and tendencies normally rebuilt by Simulation.
        Oceananigans.TimeSteppers.update_state!(restored)
        time_step!(restored, 1)
        time_step!(model, 1)
        for name in keys(Oceananigans.prognostic_fields(model)), r in 1:2
            actual = panel(Oceananigans.prognostic_fields(restored)[name], r)
            expected = panel(Oceananigans.prognostic_fields(model)[name], r)
            @test actual ≈ expected
        end
    end
end

@testset "SHOC and ConvexLinearMIS6 over Yin–Yang terrain" begin
    grid = terrain_yin_yang_grid(; Nφ=16)
    θᵣ(z) = 300 + 0.003z
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature=θᵣ)
    closure = Breeze.TurbulenceClosures.SimplifiedHigherOrderClosure(Float64)
    model = AtmosphereModel(grid; dynamics, closure, advection=WENO(order=5),
                            timestepper=:MultirateInfinitesimalStep,
                            timestepper_kwargs=(; coefficients=:ConvexLinearMIS6, post_loop_scalar_tendencies=true))
    set!(model; θ=(λ, φ, z) -> θᵣ(z) + 0.1 * sind(λ) * cosd(φ), ρ=HydrostaticallyBalancedDensity())
    time_step!(model, 1.0)
    for r in 1:2
        K = interior(getregion(model.closure_fields.Kᶜ, r))
        u = interior(getregion(model.velocities.u, r))
        @test all(isfinite, K)
        @test minimum(K) ≥ 0
        @test all(isfinite, u)
        @test maximum(abs, u) > 0
    end
end
