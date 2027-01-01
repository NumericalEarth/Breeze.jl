include(joinpath(@__DIR__, "setup.jl"))

using Breeze
using Breeze.AtmosphereModels: x_pressure_gradient

using CUDA: @allowscalar

using Breeze.CompressibleEquations: compute_contravariant_velocity!, sponge_rhs, sponge_term_diag,
                                    sponge_slow_tendency, materialize_sponge
using Oceananigans
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Grids: rnode, xnode, znode, with_halo, XDirection, YDirection
using Oceananigans.Operators: divᶜᶜᶜ, Δzᶜᶜᶜ, Δzᶜᶜᶠ
using Breeze.TerrainFollowingDiscretization: SLEVEDecay, materialize_terrain_with_halos!
using Test

@allowscalar begin
@testset "TerrainFollowing metrics and explicit dynamics" begin
    @testset "SLEVE layer thickness and pressure gradient [$FT]" for FT in test_float_types()
        # The cutoff is either exactly on a face or inside the layer below it.
        faces = FT[0, 500, 2000, 5000, 6000, 8000, 10000]
        function sleve_grid(fraction, scale, levels=faces)
            formulation = SLEVEDecay(flat_fraction=fraction, decay_scale=scale)
            z = TerrainFollowingVerticalDiscretization(levels; formulation)
            return RectilinearGrid(default_arch, FT; size=(6, 6), x=(0, 6000), z,
                                   topology=(Periodic, Flat, Bounded), halo=(2, 2))
        end

        for fraction in (0.5, 0.4)
            grid = sleve_grid(fraction, 10)
            materialize_terrain!(grid, x -> 1000)
            p = CenterField(grid)
            set!(p, (x, z) -> 100000 - 2.5z)

            # A pressure linear in physical height must have the same gradient
            # across the kink as in the flat part of the column.
            z(k, ℓz) = znode(3, 1, k, grid, Center(), Center(), ℓz)
            Nz = size(grid, 3)
            thickness = [Δzᶜᶜᶜ(3, 1, k, grid) for k in 1:Nz]
            @test thickness ≈ diff([z(k, Face()) for k in 1:Nz+1])
            @test sum(thickness) ≈ FT(9000)
            @test [Δzᶜᶜᶠ(3, 1, k, grid) for k in 1:Nz+1] ≈ diff([z(k, Center()) for k in 0:Nz+1])
            for k in 2:Nz
                @test Breeze.CompressibleEquations.∂zTᶜᶜᶠ(3, 1, k, grid, p) ≈ FT(-2.5)
            end
        end

        # At s = 1/2 the ground Jacobian vanishes at about 2410 m.
        grid = sleve_grid(0.5, 0.5)
        materialize_terrain!(grid, x -> 2300)
        @test_throws ArgumentError materialize_terrain!(grid, x -> 3000)
        @test_throws ArgumentError materialize_terrain_with_halos!(grid, fill(3000, 10, 1))
        @test znode(3, 1, 1, grid, Center(), Center(), Face()) == 2300
        @test_throws ArgumentError with_halo((3, 0, 2), grid)

        # sinh(100) overflows in Float32 even though the ratio is finite.
        grid = sleve_grid(0.5, 0.01)
        materialize_terrain!(grid, x -> 10)
        @test znode(3, 1, 1, grid, Center(), Center(), Face()) == 10
        @test_throws ArgumentError sleve_grid(0, 1)
        @test_throws ArgumentError sleve_grid(1, Inf)
        @test_throws ArgumentError materialize_terrain!(grid, x -> NaN)

        # A positive continuous Jacobian can still give indistinguishable levels.
        grid = sleve_grid(1, 1e10)
        @test_throws ArgumentError materialize_terrain!(grid, x -> prevfloat(FT(10000)))

        # At 4982 m, the lowest two 8 m reference layers compress to about
        # 2.4 mm. Float32 resolves that gap with only five increments.
        grid = sleve_grid(0.5, 10, FT[0, 8, 16, 5000, 6000, 8000, 10000])
        if FT == Float32
            @test_throws ArgumentError materialize_terrain!(grid, x -> 4982)
        else
            materialize_terrain!(grid, x -> 4982)
            height = CenterField(grid)
            set!(height, (x, z) -> z)
            @test Breeze.CompressibleEquations.∂zTᶜᶜᶠ(3, 1, 2, grid, height) ≈ 1
        end
    end

    @testset "materialize_terrain! with function topography" begin
        Nx, Nz = 32, 10
        Lx, Lz = 100000.0, 5000.0

        z_faces = TerrainFollowingVerticalDiscretization(collect(range(0, Lz, length=Nz+1)); formulation = LinearDecay())
        grid = RectilinearGrid(default_arch; size=(Nx, Nz),
                               x=(-Lx/2, Lx/2), z=z_faces,
                               topology=(Periodic, Flat, Bounded))

        h₀ = 500.0
        a = 2000.0
        h(x) = h₀ * exp(-x^2 / a^2)

        materialize_terrain!(grid, h)
        metrics = build_terrain_metrics(grid, SlopeOutsideInterpolation())

        # Check that metrics are returned
        @test metrics isa TerrainMetrics
        @test occursin("SlopeOutsideInterpolation", summary(metrics))
        @test occursin(r"terrain_discretization: .*SlopeOutsideInterpolation", sprint(show, metrics))

        # Check z_top
        @test metrics.z_top ≈ Lz

        # Check that physical z-nodes reflect terrain (TFVD: z = r + h(x)·b(r)).
        # At the surface (k=1, Face), z should equal h(x).
        for i in 1:Nx
            x = xnode(i, grid, Center())
            h_expected = h₀ * exp(-x^2 / a^2)
            z_surface = znode(i, 1, 1, grid, Center(), Center(), Face())
            @test z_surface ≈ h_expected rtol=1e-10
        end

        # At the top (k=Nz+1, Face), z should equal Lz.
        for i in 1:Nx
            z_top_computed = znode(i, 1, Nz+1, grid, Center(), Center(), Face())
            @test z_top_computed ≈ Lz rtol=1e-10
        end
    end

    @testset "materialize_terrain! terrain slopes" begin
        Nx, Nz = 64, 10
        Lx, Lz = 100000.0, 5000.0

        z_faces = TerrainFollowingVerticalDiscretization(collect(range(0, Lz, length=Nz+1)); formulation = LinearDecay())
        grid = RectilinearGrid(default_arch; size=(Nx, Nz),
                               x=(-Lx/2, Lx/2), z=z_faces,
                               topology=(Periodic, Flat, Bounded))

        # Gaussian mountain: h(x) = h₀ * exp(-x² / a²), so ∂h/∂x = -2x/a² * h
        h₀ = 500.0
        a = 10000.0
        h(x) = h₀ * exp(-x^2 / a^2)

        materialize_terrain!(grid, h)
        metrics = build_terrain_metrics(grid, SlopeOutsideInterpolation())

        Δx = Lx / Nx

        # Check the slope ∂h/∂x via centered finite differences
        # Only test the interior where the Gaussian is well-resolved
        # (avoid near periodic boundary where the wrap-around contaminates)
        for i in Nx÷4:3Nx÷4
            x = xnode(i, grid, Face())
            analytical_slope = -2 * x / a^2 * h₀ * exp(-x^2 / a^2)
            @test metrics.∂x_h[i, 1, 1] ≈ analytical_slope rtol=0.05 atol=1e-4
        end
    end

    @testset "TwoLevelDecay smoothing is the same for x and y slices" begin
        z() = TerrainFollowingVerticalDiscretization(collect(range(0, 5000, length=9));
                                                     formulation = TwoLevelDecay(large_scale_height = 4000,
                                                                                 small_scale_height = 1000))
        h(ξ) = 300 * exp(-ξ^2 / 800^2)
        slice = (size = (16, 8), halo = (4, 4))
        x_slice = RectilinearGrid(default_arch; slice..., x = (-4000, 4000), z = z(), topology = (Periodic, Flat, Bounded))
        y_slice = RectilinearGrid(default_arch; slice..., y = (-4000, 4000), z = z(), topology = (Flat, Periodic, Bounded))
        materialize_terrain!(x_slice, h)
        materialize_terrain!(y_slice, h)
        x_parts = x_slice.z.formulation
        y_parts = y_slice.z.formulation
        @test maximum(parent(x_parts.h₂)) > 1
        @test vec(Array(parent(y_parts.h₁))) ≈ vec(Array(parent(x_parts.h₁)))
        @test vec(Array(parent(y_parts.h₂))) ≈ vec(Array(parent(x_parts.h₂)))
    end

    @testset "TwoLevelDecay smoothing separates y-dependent terrain" begin
        Nx, Ny, Nz = 8, 8, 4
        Lx, Ly, Lz = 10000.0, 10000.0, 5000.0

        z_faces = TerrainFollowingVerticalDiscretization(collect(range(0, Lz, length=Nz+1));
                                                          formulation = TwoLevelDecay(large_scale_height = 4000,
                                                                                      small_scale_height = 1000))
        grid = RectilinearGrid(default_arch; size=(Nx, Ny, Nz),
                               x=(-Lx/2, Lx/2), y=(-Ly/2, Ly/2), z=z_faces,
                               topology=(Periodic, Periodic, Bounded))

        h₀ = 100.0
        h(x, y) = h₀ * sin(2π * y / Ly)

        materialize_terrain!(grid, h)

        maximum_h₂ = 0.0
        maximum_∂y_h₂ = 0.0
        for i in 1:Nx, j in 1:Ny
            maximum_h₂ = max(maximum_h₂, abs(grid.z.formulation.h₂[i, j, 1]))
            maximum_∂y_h₂ = max(maximum_∂y_h₂, abs(grid.z.formulation.∂y_h₂[i, j, 1]))
        end

        @test maximum_h₂ > 0.1h₀
        @test maximum_∂y_h₂ > 0
    end

    @testset "Non-TFVD grid leaves terrain_metrics nothing" begin
        Nx, Nz = 16, 8
        Lx, Lz = 10000.0, 5000.0

        # Plain height-coordinate RectilinearGrid (no TFVD): `CompressibleDynamics`
        # should leave terrain_metrics === nothing regardless of any kwarg.
        grid = RectilinearGrid(default_arch; size=(Nx, Nz),
                               x=(-Lx/2, Lx/2), z=(0, Lz),
                               topology=(Periodic, Flat, Bounded))

        model = AtmosphereModel(grid; dynamics=CompressibleDynamics(ExplicitTimeStepping()))
        @test model isa AtmosphereModel
        @test model.dynamics.terrain_metrics === nothing
        @test model.dynamics.contravariant_vertical_velocity === nothing
        @test model.dynamics.contravariant_vertical_momentum === nothing

        θ₀ = 300.0
        p₀ = 101325.0
        pˢᵗ = 1e5
        constants = model.thermodynamic_constants
        ρᵢ(x, z) = adiabatic_hydrostatic_density(z, p₀, θ₀, pˢᵗ, constants)
        set!(model, ρ=ρᵢ, θ=θ₀)

        Δt = 0.1
        time_step!(model, Δt)
        @test isfinite(maximum(abs, model.velocities.w))
    end

    @testset "CompressibleDynamics auto-builds TerrainMetrics on TFVD grid" begin
        Nx, Nz = 16, 8
        Lx, Lz = 10000.0, 5000.0

        z_faces = TerrainFollowingVerticalDiscretization(collect(range(0, Lz, length=Nz+1)); formulation = LinearDecay())
        grid = RectilinearGrid(default_arch; size=(Nx, Nz),
                               x=(-Lx/2, Lx/2), z=z_faces,
                               topology=(Periodic, Flat, Bounded))
        materialize_terrain!(grid, x -> 200 * exp(-x^2 / 2000^2))

        # Default: stencil is SlopeOutsideInterpolation()
        model_default = AtmosphereModel(grid;
            dynamics=CompressibleDynamics(ExplicitTimeStepping()))
        @test model_default.dynamics.terrain_metrics isa TerrainMetrics
        @test model_default.dynamics.terrain_metrics.terrain_discretization isa SlopeOutsideInterpolation

        model_inside = AtmosphereModel(grid;
            dynamics=CompressibleDynamics(ExplicitTimeStepping(); terrain_discretization = SlopeInsideInterpolation()))
        @test model_inside.dynamics.terrain_metrics.terrain_discretization isa SlopeInsideInterpolation

        # Escape hatch: pass a pre-built TerrainMetrics; it should pass through verbatim
        pre_built = build_terrain_metrics(grid, SlopeInsideInterpolation())
        model_explicit = AtmosphereModel(grid;
            dynamics=CompressibleDynamics(ExplicitTimeStepping(); terrain_metrics = pre_built))
        @test model_explicit.dynamics.terrain_metrics === pre_built
    end

    @testset "Terrain-following CompressibleDynamics with terrain physics" begin
        Nx, Nz = 16, 8
        Lx, Lz = 10000.0, 5000.0

        z_faces = TerrainFollowingVerticalDiscretization(collect(range(0, Lz, length=Nz+1)); formulation = LinearDecay())
        grid = RectilinearGrid(default_arch; size=(Nx, Nz),
                               x=(-Lx/2, Lx/2), z=z_faces,
                               topology=(Periodic, Flat, Bounded))

        h(x) = 200 * exp(-x^2 / 2000^2)
        materialize_terrain!(grid, h)

        # With terrain_metrics, physics includes terrain corrections
        dynamics = CompressibleDynamics(ExplicitTimeStepping())
        model = AtmosphereModel(grid; dynamics)

        @test model isa AtmosphereModel
        @test model.dynamics.terrain_metrics isa TerrainMetrics
        @test model.dynamics.contravariant_vertical_velocity !== nothing
        @test model.dynamics.contravariant_vertical_momentum !== nothing

        θ₀ = 300.0
        p₀ = 101325.0
        pˢᵗ = 1e5
        constants = model.thermodynamic_constants
        ρᵢ(x, z) = adiabatic_hydrostatic_density(z, p₀, θ₀, pˢᵗ, constants)
        set!(model, ρ=ρᵢ, θ=θ₀)

        Δt = 0.1
        time_step!(model, Δt)
        @test isfinite(maximum(abs, model.velocities.w))
        @test isfinite(maximum(abs, model.dynamics.contravariant_vertical_velocity))
    end

    @testset "Contravariant velocity for horizontal flow over terrain" begin
        Nx, Nz = 16, 8
        Lx, Lz = 10000.0, 5000.0

        z_faces = TerrainFollowingVerticalDiscretization(collect(range(0, Lz, length=Nz+1)); formulation = LinearDecay())
        grid = RectilinearGrid(default_arch; size=(Nx, Nz),
                               x=(-Lx/2, Lx/2), z=z_faces,
                               topology=(Periodic, Flat, Bounded))

        h₀ = 200.0
        a = 2000.0
        h(x) = h₀ * exp(-x^2 / a^2)
        materialize_terrain!(grid, h)

        dynamics = CompressibleDynamics(ExplicitTimeStepping())
        model = AtmosphereModel(grid; dynamics)

        constants = model.thermodynamic_constants
        θ₀ = 300.0
        p₀ = 101325.0
        pˢᵗ = 1e5
        ρᵢ(x, z) = adiabatic_hydrostatic_density(z, p₀, θ₀, pˢᵗ, constants)

        U₀ = 10.0
        set!(model, ρ=ρᵢ, θ=θ₀, u=U₀)

        # Take one step to trigger computation of w̃
        time_step!(model, 0.1)

        # w̃ should be nonzero near the mountain (terrain slopes are nonzero)
        # and near zero far from the mountain (terrain slopes ≈ 0)
        w̃ = model.dynamics.contravariant_vertical_velocity
        @test maximum(abs, w̃) > 0

        # At the model top (k = Nz+1), terrain slopes decay to zero so w̃ ≈ w
        # (the decay factor is 1 - r/z_top = 0 at the top)
        w = model.velocities.w
        for i in 1:Nx
            @test w̃[i, 1, Nz+1] ≈ w[i, 1, Nz+1] atol=1e-10
        end
    end

    @testset "Zero terrain recovers Cartesian vertical transport" begin
        Nx, Nz = 8, 6
        Lx, Lz = 10000.0, 5000.0

        z_faces = TerrainFollowingVerticalDiscretization(collect(range(0, Lz, length=Nz+1)); formulation = LinearDecay())
        grid = RectilinearGrid(default_arch; size=(Nx, Nz),
                               x=(-Lx/2, Lx/2), z=z_faces,
                               topology=(Periodic, Flat, Bounded))

        materialize_terrain!(grid, x -> 0)

        dynamics = CompressibleDynamics(ExplicitTimeStepping())
        model = AtmosphereModel(grid; dynamics)

        constants = model.thermodynamic_constants
        θ₀ = 300.0
        p₀ = 101325.0
        pˢᵗ = 1e5
        ρᵢ(x, z) = adiabatic_hydrostatic_density(z, p₀, θ₀, pˢᵗ, constants)

        set!(model, ρ=ρᵢ, θ=θ₀, u=10, w=1)
        compute_contravariant_velocity!(model)

        # On TFVD with h ≡ 0, the basis functions still get evaluated but the
        # slope factor is zero, so ρw̃ ≈ ρw to machine precision (not bit-equal).
        w̃ = model.dynamics.contravariant_vertical_velocity
        ρw̃ = model.dynamics.contravariant_vertical_momentum
        @test isapprox(interior(w̃),  interior(model.velocities.w); atol = 1e-12)
        @test isapprox(interior(ρw̃), interior(model.momentum.ρw);  atol = 1e-12)
    end

    @testset "Terrain metric identities for constant fields" begin
        Nx, Nz = 16, 8
        Lx, Lz = 10000.0, 5000.0

        z_faces = TerrainFollowingVerticalDiscretization(collect(range(0, Lz, length=Nz+1)); formulation = LinearDecay())
        grid = RectilinearGrid(default_arch; size=(Nx, Nz),
                               x=(-Lx/2, Lx/2), z=z_faces,
                               topology=(Periodic, Flat, Bounded))

        h(x) = 200 * exp(-x^2 / 2000^2)
        materialize_terrain!(grid, h)
        # This testset checks raw metric identities of the PGF operator (e.g. a horizontally
        # constant *total* pressure has zero gradient), which hold for the full-pressure form.
        # Disable the terrain reference (on by default for terrain grids) so the operator
        # differences the full pressure rather than a perturbation about pᵣ(z).
        dynamics = CompressibleDynamics(ExplicitTimeStepping(); reference_state=nothing)
        model = AtmosphereModel(grid; dynamics)

        set!(model, ρ=1, θ=300, u=1, w=0)
        compute_contravariant_velocity!(model)

        maximum_interior_divergence = 0.0
        for i in 1:Nx, k in 2:Nz
            divergence = divᶜᶜᶜ(i, 1, k, grid,
                                 model.momentum.ρu,
                                 model.momentum.ρv,
                                 model.dynamics.contravariant_vertical_momentum)
            maximum_interior_divergence = max(maximum_interior_divergence, abs(divergence))
        end
        @test maximum_interior_divergence <= 1e-12

        fill!(parent(model.dynamics.pressure), 100000)
        maximum_pressure_gradient = 0.0
        for i in 1:Nx, k in 1:Nz
            pressure_gradient = x_pressure_gradient(i, 1, k, grid, model.dynamics)
            maximum_pressure_gradient = max(maximum_pressure_gradient, abs(pressure_gradient))
        end
        @test maximum_pressure_gradient == 0

        function terrain_pressure_gradient_error(pressure_function, expected_gradient, stencil)
            z_faces = TerrainFollowingVerticalDiscretization(collect(range(0, Lz, length=Nz+1)); formulation = LinearDecay())
            grid = RectilinearGrid(default_arch; size=(Nx, Nz),
                                   x=(-Lx/2, Lx/2), z=z_faces,
                                   topology=(Periodic, Flat, Bounded))
            materialize_terrain!(grid, h)
            dynamics = CompressibleDynamics(ExplicitTimeStepping();
                                            terrain_discretization = stencil,
                                            reference_state = nothing)
            model = AtmosphereModel(grid; dynamics)

            for i in 1:Nx, k in 1:Nz
                x = xnode(i, grid, Center())
                z = znode(i, 1, k, grid, Center(), Center(), Center())
                model.dynamics.pressure[i, 1, k] = pressure_function(x, z)
            end

            # Every level: the lowest and highest ones must not read the vertical halos (#1382)
            maximum_error = 0.0
            for i in 2:Nx-1, k in 1:Nz
                pressure_gradient = x_pressure_gradient(i, 1, k, grid, model.dynamics)
                maximum_error = max(maximum_error, abs(pressure_gradient - expected_gradient))
            end

            return maximum_error
        end

        for stencil in (SlopeOutsideInterpolation(), SlopeInsideInterpolation())
            @test terrain_pressure_gradient_error((x, z) -> x, 1, stencil) == 0
        end

        # For p = z, the physical horizontal pressure gradient at constant z is zero.
        # The outside-interpolation stencil delegates to Oceananigans' generalized
        # derivative and cancels this manufactured metric term to roundoff.
        @test terrain_pressure_gradient_error((x, z) -> z, 0,
                                              SlopeOutsideInterpolation()) <= 1e-12

        function slope_inside_metric_cancellation_error(Nx, Nz)
            Lx, Lz = 10000.0, 5000.0
            z_faces = TerrainFollowingVerticalDiscretization(collect(range(0, Lz, length=Nz+1)); formulation = LinearDecay())
            grid = RectilinearGrid(default_arch; size=(Nx, Nz),
                                   x=(-Lx/2, Lx/2), z=z_faces,
                                   topology=(Periodic, Flat, Bounded))

            h(x) = 200 * exp(-x^2 / 2000^2)
            materialize_terrain!(grid, h)
            dynamics = CompressibleDynamics(ExplicitTimeStepping();
                                            terrain_discretization = SlopeInsideInterpolation(),
                                            reference_state = nothing)
            model = AtmosphereModel(grid; dynamics)

            for i in 1:Nx, k in 1:Nz
                z = znode(i, 1, k, grid, Center(), Center(), Center())
                model.dynamics.pressure[i, 1, k] = z
            end

            maximum_error = 0.0
            for i in 3:Nx-2, k in 1:Nz
                pressure_gradient = x_pressure_gradient(i, 1, k, grid, model.dynamics)
                maximum_error = max(maximum_error, abs(pressure_gradient))
            end

            return maximum_error
        end

        coarse_error = slope_inside_metric_cancellation_error(16, 8)
        medium_error = slope_inside_metric_cancellation_error(32, 16)
        fine_error = slope_inside_metric_cancellation_error(64, 32)

        @test medium_error < coarse_error / 2
        @test fine_error < medium_error / 2

        function terrain_divergence_error(Nx, Nz)
            Lx, Lz = 10000.0, 5000.0
            h₀ = 200.0
            a = 2000.0

            h(x) = h₀ * exp(-x^2 / a^2)
            ∂x_h(x) = -2 * x / a^2 * h(x)
            σ(x) = (Lz - h(x)) / Lz
            ∂x_σ(x) = -∂x_h(x) / Lz

            z_faces = TerrainFollowingVerticalDiscretization(collect(range(0, Lz, length=Nz+1)); formulation = LinearDecay())
            grid = RectilinearGrid(default_arch; size=(Nx, Nz),
                                   x=(-Lx/2, Lx/2), z=z_faces,
                                   topology=(Periodic, Flat, Bounded))
            materialize_terrain!(grid, h)

            ρu = XFaceField(grid)
            ρv = YFaceField(grid)
            ρw̃ = ZFaceField(grid)

            for i in 1:Nx+1, k in 1:Nz
                x = xnode(i, grid, Face())
                ρu[i, 1, k] = sin(2π * x / Lx)
            end

            for i in 1:Nx, k in 1:Nz+1
                r = rnode(k, grid, Face())
                ρw̃[i, 1, k] = cos(π * r / Lz)
            end

            set!(ρv, 0)

            maximum_error = 0.0
            for i in 3:Nx-2, k in 2:Nz-1
                x = xnode(i, grid, Center())
                r = rnode(k, grid, Center())

                horizontal_flux = sin(2π * x / Lx)
                horizontal_flux_gradient = (2π / Lx) * cos(2π * x / Lx)
                vertical_flux_gradient = -(π / Lz) * sin(π * r / Lz)
                expected_divergence = (∂x_σ(x) * horizontal_flux +
                                       σ(x) * horizontal_flux_gradient +
                                       vertical_flux_gradient) / σ(x)

                divergence = divᶜᶜᶜ(i, 1, k, grid, ρu, ρv, ρw̃)
                maximum_error = max(maximum_error, abs(divergence - expected_divergence))
            end

            return maximum_error
        end

        coarse_divergence_error = terrain_divergence_error(16, 8)
        medium_divergence_error = terrain_divergence_error(32, 16)
        fine_divergence_error = terrain_divergence_error(64, 32)

        @test medium_divergence_error < coarse_divergence_error / 2
        @test fine_divergence_error < medium_divergence_error / 2
    end

    @testset "UpperSponge uses terrain-following vertical coordinate" begin
        Nx, Nz = 16, 8
        Lx, Lz = 10000.0, 5000.0

        z_faces = TerrainFollowingVerticalDiscretization(collect(range(0, Lz, length=Nz+1)); formulation = LinearDecay())
        grid = RectilinearGrid(default_arch; size=(Nx, Nz), halo=(5, 5),
                               x=(-Lx/2, Lx/2), z=z_faces,
                               topology=(Periodic, Flat, Bounded))

        h(x) = 500 * exp(-x^2 / 1000^2)
        materialize_terrain!(grid, h)

        sponge = materialize_sponge(grid, UpperSponge(damping_rate=0.2, depth=2000, ramp=LinearRamp()))
        δτᵐ⁺ = 3.0
        δτˢ⁻ = 2.0
        k = Nz
        i_flat = 1
        i_peak = Nx ÷ 2
        old_ρw = ZFaceField(grid)
        set!(old_ρw, 4)

        reference_z = rnode(k, grid, Face())
        expected_diag = δτᵐ⁺ * sponge.damping_rate *
                        sponge.ramp(reference_z, grid.Lz, sponge.depth)
        expected_rhs = δτˢ⁻ * sponge.damping_rate *
                       sponge.ramp(reference_z, grid.Lz, sponge.depth) * 4

        @test znode(i_flat, 1, k, grid, Center(), Center(), Face()) !=
              znode(i_peak, 1, k, grid, Center(), Center(), Face())
        @test sponge_term_diag(i_flat, 1, k, grid, sponge, δτᵐ⁺) ≈ expected_diag
        @test sponge_term_diag(i_peak, 1, k, grid, sponge, δτᵐ⁺) ≈ expected_diag
        @test sponge_rhs(i_flat, 1, k, grid, sponge, δτˢ⁻, old_ρw) ≈ expected_rhs
        @test sponge_rhs(i_peak, 1, k, grid, sponge, δτˢ⁻, old_ρw) ≈ expected_rhs
    end

    #####
    ##### The sponge must damp the CARTESIAN ρw, not the contravariant ρw̃. A horizontally uniform
    ##### wind over sloping coordinate surfaces has ρw = 0 but ρw̃ = -slope·ρu ≠ 0 well above the
    ##### terrain (0.4 m/s of w̃ at 10 km in the Schär setup), so a sponge targeting ρw̃ would drive
    ##### the mean flow to follow the coordinate surfaces and radiate a spurious terrain-locked
    ##### stationary wave down out of the layer. The give-away is that the spurious tendency is
    ##### slope-correlated where the physical vertical velocity is identically zero.
    #####

    @testset "UpperSponge slow tendency targets Cartesian ρw, not ρw̃" begin
        Nx, Nz = 32, 20
        Lx, Lz = 20000.0, 10000.0

        z_faces = TerrainFollowingVerticalDiscretization(collect(range(0, Lz, length=Nz+1));
                                                        formulation = TwoLevelDecay(large_scale_height = Lz/2,
                                                                                    small_scale_height = Lz/8))
        grid = RectilinearGrid(default_arch; size=(Nx, Nz), halo=(5, 5),
                               x=(-Lx/2, Lx/2), z=z_faces,
                               topology=(Periodic, Flat, Bounded))
        h(x) = 400 * exp(-x^2 / 2000^2)
        materialize_terrain!(grid, h)

        sponge = materialize_sponge(grid, UpperSponge(damping_rate = 0.2, depth = Lz/2, ramp = LinearRamp()))

        k = Nz          # a face well inside the sponge layer
        i_flat = 1      # far field
        i_peak = Nx ÷ 2 # over the summit, where the coordinate slope is largest

        # The coordinate really is still sloped at this height, so ρw̃ ≠ ρw here.
        @test znode(i_flat, 1, k, grid, Center(), Center(), Face()) !=
              znode(i_peak, 1, k, grid, Center(), Center(), Face())

        γ = sponge.damping_rate * sponge.ramp(rnode(k, grid, Face()), grid.Lz, sponge.depth)
        @test γ > 0

        # A uniform wind has Cartesian ρw = 0 but contravariant ρw̃ = -slope·ρu ≠ 0. The sponge
        # sees ρw, so it must return exactly zero and leave the mean flow alone.
        ρw = ZFaceField(grid)
        set!(ρw, 0)
        @test sponge_slow_tendency(i_peak, 1, k, grid, sponge, ρw, 1) == 0
        @test sponge_slow_tendency(i_flat, 1, k, grid, sponge, ρw, 1) == 0

        # A genuine vertical velocity is damped at the full local rate, and identically in the
        # sloped and flat columns (the ramp depends on the reference coordinate only).
        set!(ρw, 3)
        @test sponge_slow_tendency(i_peak, 1, k, grid, sponge, ρw, 1) ≈ -γ * 3
        @test sponge_slow_tendency(i_flat, 1, k, grid, sponge, ρw, 1) ≈ -γ * 3
    end

    @testset "3D TFVD with non-Flat y: explicit step + ∂y operators" begin
        Nx, Ny, Nz = 8, 8, 6
        Lx, Ly, Lz = 10000.0, 10000.0, 5000.0

        z_faces = TerrainFollowingVerticalDiscretization(collect(range(0, Lz, length=Nz+1));
                                                          formulation = LinearDecay())
        grid = RectilinearGrid(default_arch; size=(Nx, Ny, Nz), halo=(5, 5, 5),
                               x=(-Lx/2, Lx/2), y=(-Ly/2, Ly/2), z=z_faces,
                               topology=(Periodic, Periodic, Bounded))

        # 3D bell mountain — non-trivial slope in BOTH x and y so ∂y operators fire
        h₀, a = 200.0, 2000.0
        h(x, y) = h₀ / (1 + (x/a)^2 + (y/a)^2)^1.5
        materialize_terrain!(grid, h)
        metrics = build_terrain_metrics(grid, SlopeOutsideInterpolation())

        # Both ∂x_h and ∂y_h should have non-zero interior values
        @test maximum(abs, metrics.∂x_h) > 1e-3
        @test maximum(abs, metrics.∂y_h) > 1e-3

        dynamics = CompressibleDynamics(ExplicitTimeStepping();
                                        reference_potential_temperature = 300)
        model = AtmosphereModel(grid; dynamics)
        ρᵢ(x, y, z) = adiabatic_hydrostatic_density(z, 101325.0, 300.0, 1e5,
                                                    model.thermodynamic_constants)
        set!(model, ρ=ρᵢ, θ=300, u=1.0, v=0.5)

        @test model.dynamics.terrain_metrics isa TerrainMetrics
        @test model.dynamics.contravariant_vertical_velocity !== nothing

        Δt = 0.1
        time_step!(model, Δt)
        @test isfinite(maximum(abs, model.velocities.w))
        @test isfinite(maximum(abs, model.velocities.v))
        @test isfinite(maximum(abs, model.dynamics.contravariant_vertical_velocity))
    end

    @testset "terrain_amg_operators: full chain-rule dispatch coverage" begin
        # Drives every AMG-mirror operator on a TerrainFollowingGrid: the slope operators
        # (`∂x_z*`, `∂y_z*`), the `c::Number` disambiguators, and both the
        # Field-arg and Function-arg chain-rule overloads across every
        # supported stagger. The chain-rule identity says that for a field
        # equal to physical altitude z, `(∂ϕ/∂x)|_z = 0` because
        # constant-altitude surfaces are flat in physical x by definition.
        # With SlopeOutsideInterpolation the operators cancel discretely to
        # machine precision, so we can assert this directly.

        Nx, Ny, Nz = 8, 8, 6
        Lx, Ly, Lz = 10000.0, 10000.0, 5000.0
        z_faces = TerrainFollowingVerticalDiscretization(collect(range(0, Lz, length=Nz+1));
                                                          formulation = LinearDecay())
        grid = RectilinearGrid(default_arch; size=(Nx, Ny, Nz), halo=(5, 5, 5),
                               x=(-Lx/2, Lx/2), y=(-Ly/2, Ly/2), z=z_faces,
                               topology=(Periodic, Periodic, Bounded))
        materialize_terrain!(grid, (x, y) -> 200 * exp(-(x^2 + y^2) / 2000^2))

        # Pick an interior point well away from boundaries.
        i, j, k = 4, 4, 3
        tol = 1e-10 * Lz   # relative to typical znode magnitude

        # --- Slope operators (∂x_z*, ∂y_z*) — finite on a sloped grid ---
        slope_ops = (
            Oceananigans.Operators.∂x_zᶠᶜᶜ, Oceananigans.Operators.∂x_zᶜᶜᶜ,
            Oceananigans.Operators.∂x_zᶠᶜᶠ, Oceananigans.Operators.∂x_zᶜᶠᶜ,
            Oceananigans.Operators.∂x_zᶠᶠᶜ, Oceananigans.Operators.∂x_zᶜᶜᶠ,
            Oceananigans.Operators.∂y_zᶜᶠᶜ, Oceananigans.Operators.∂y_zᶜᶜᶜ,
            Oceananigans.Operators.∂y_zᶜᶠᶠ, Oceananigans.Operators.∂y_zᶠᶜᶜ,
            Oceananigans.Operators.∂y_zᶠᶠᶜ, Oceananigans.Operators.∂y_zᶜᶜᶠ,
        )
        for op in slope_ops
            @test isfinite(op(i, j, k, grid))
        end

        # --- Number disambiguators: derivative of a constant is exactly zero ---
        number_ops = (
            Oceananigans.Operators.∂xᶠᶜᶜ, Oceananigans.Operators.∂xᶜᶜᶜ,
            Oceananigans.Operators.∂xᶠᶜᶠ, Oceananigans.Operators.∂xᶜᶠᶜ,
            Oceananigans.Operators.∂xᶠᶠᶜ,
            Oceananigans.Operators.∂yᶜᶠᶜ, Oceananigans.Operators.∂yᶜᶜᶜ,
            Oceananigans.Operators.∂yᶜᶠᶠ, Oceananigans.Operators.∂yᶠᶜᶜ,
            Oceananigans.Operators.∂yᶠᶠᶜ,
        )
        for op in number_ops
            @test op(i, j, k, grid, 1.0) == 0
        end

        # --- Function-arg chain-rule overloads: ϕ = znode(physical) → ≈ 0 ---
        # Operand stagger is X-flipped from the operator's result stagger:
        # ∂xᶠ** ⇒ operand at C in x; ∂xᶜ** ⇒ operand at F in x; same for ∂y**.
        function_arg_cases = (
            (Oceananigans.Operators.∂xᶠᶜᶜ, Center(), Center(), Center()),
            (Oceananigans.Operators.∂xᶜᶜᶜ, Face(),   Center(), Center()),
            (Oceananigans.Operators.∂xᶠᶜᶠ, Center(), Center(), Face()),
            (Oceananigans.Operators.∂xᶜᶠᶜ, Face(),   Face(),   Center()),
            (Oceananigans.Operators.∂xᶠᶠᶜ, Center(), Face(),   Center()),
            (Oceananigans.Operators.∂yᶜᶠᶜ, Center(), Center(), Center()),
            (Oceananigans.Operators.∂yᶜᶜᶜ, Center(), Face(),   Center()),
            (Oceananigans.Operators.∂yᶜᶠᶠ, Center(), Center(), Face()),
            (Oceananigans.Operators.∂yᶠᶜᶜ, Face(),   Face(),   Center()),
            (Oceananigans.Operators.∂yᶠᶠᶜ, Face(),   Center(), Center()),
        )
        for (op, ℓx, ℓy, ℓz) in function_arg_cases
            v = op(i, j, k, grid, Oceananigans.Grids.znode, ℓx, ℓy, ℓz)
            @test abs(v) < tol
        end

        # --- Field-arg chain-rule overloads: build a Field at each operand
        # stagger, fill with physical z via set!, assert ≈ 0. ---
        value(i, j, k, grid, ϕ) = ϕ[i, j, k]
        field_cases = (
            (Oceananigans.Operators.∂xᶠᶜᶜ, Center, Center, Center),
            (Oceananigans.Operators.∂xᶜᶜᶜ, Face,   Center, Center),
            (Oceananigans.Operators.∂xᶠᶜᶠ, Center, Center, Face),
            (Oceananigans.Operators.∂xᶜᶠᶜ, Face,   Face,   Center),
            (Oceananigans.Operators.∂xᶠᶠᶜ, Center, Face,   Center),
            (Oceananigans.Operators.∂yᶜᶠᶜ, Center, Center, Center),
            (Oceananigans.Operators.∂yᶜᶜᶜ, Center, Face,   Center),
            (Oceananigans.Operators.∂yᶜᶠᶠ, Center, Center, Face),
            (Oceananigans.Operators.∂yᶠᶜᶜ, Face,   Face,   Center),
            (Oceananigans.Operators.∂yᶠᶠᶜ, Face,   Center, Center),
        )
        for (op, LX, LY, LZ) in field_cases
            ϕ = Field{LX, LY, LZ}(grid)
            # set! with (x, y, z) -> z evaluates `z` at physical altitude via
            # the TFVD `node()` override.
            set!(ϕ, (x, y, z) -> z)
            v = op(i, j, k, grid, ϕ)
            @test abs(v) < tol

            # The lowest and highest cells, where ∂z would read the zero-gradient halos (#1382)
            if LZ == Center
                fill_halo_regions!(ϕ)
                for k in (1, Nz)
                    @test abs(op(i, j, k, grid, ϕ)) < tol
                    @test abs(op(i, j, k, grid, value, ϕ)) < tol
                end
            end
        end
    end

    @testset "on_architecture round-trip preserves materialised terrain" begin
        # Mirrors the CPU mirror that `set_to_function!` builds when called on a
        # GPU TFVD grid. Without `cpu_face_constructor_z(::TerrainFollowingGrid)` + the
        # materialised-arrays branch of `allocate_formulation`, the rebuild
        # discards `formulation.h`/`∂x_h`/`∂y_h` and the `node()` override
        # returns r instead of physical altitude.
        Nx, Nz = 16, 8
        Lx, Lz = 10000.0, 5000.0

        z_faces = TerrainFollowingVerticalDiscretization(collect(range(0, Lz, length=Nz+1));
                                                          formulation = LinearDecay())
        grid = RectilinearGrid(default_arch; size=(Nx, Nz),
                               x=(-Lx/2, Lx/2), z=z_faces,
                               topology=(Periodic, Flat, Bounded))
        h₀ = 300.0
        materialize_terrain!(grid, x -> h₀ * exp(-x^2 / 2000^2))

        cpu_arch = Oceananigans.Architectures.CPU()
        rebuilt = Oceananigans.Architectures.on_architecture(cpu_arch, grid)

        @test rebuilt.z isa TerrainFollowingVerticalDiscretization
        @test rebuilt.z.formulation.h !== nothing
        @test rebuilt.z.formulation.∂x_h !== nothing

        # Compare znode (physical altitude) at the surface (k=1, Face) and at
        # the top (k=Nz+1, Face) against the analytic terrain.
        @allowscalar for i in 1:Nx
            x = xnode(i, rebuilt, Center())
            h_expected = h₀ * exp(-x^2 / 2000^2)
            @test znode(i, 1, 1,    rebuilt, Center(), Center(), Face()) ≈ h_expected rtol=1e-10
            @test znode(i, 1, Nz+1, rebuilt, Center(), Center(), Face()) ≈ Lz          rtol=1e-10
        end
    end

    @testset "TwoLevelDecay precomputed decay basis matches analytic bₙ(r)" begin
        TFD = Breeze.TerrainFollowingDiscretization
        Nx, Nz = 8, 16
        Lz = 10000.0
        s₁, s₂ = 6000.0, 1500.0
        z_faces = TerrainFollowingVerticalDiscretization(collect(range(0, Lz, length = Nz+1));
                      formulation = TwoLevelDecay(large_scale_height = s₁, small_scale_height = s₂))
        grid = RectilinearGrid(default_arch; size = (Nx, Nz), halo = (5, 5),
                               x = (0, 1000), z = z_faces, topology = (Periodic, Flat, Bounded))
        materialize_terrain!(grid, x -> 100.0)
        f = grid.z.formulation
        z_top = f.z_top

        # The materialized basis must reproduce the analytic bₙ(r), bₙ′(r) at the
        # Center and Face reference nodes (same b evaluated at the same r).
        for k in 1:Nz
            rc = rnode(k, grid, Center())
            @test @allowscalar(f.basis.b₁ᶜ[1, 1, k])  ≈ TFD.b_two_level(rc, z_top, s₁)  rtol=1e-5
            @test @allowscalar(f.basis.b₂ᶜ[1, 1, k])  ≈ TFD.b_two_level(rc, z_top, s₂)  rtol=1e-5
            @test @allowscalar(f.basis.∂b₁ᶜ[1, 1, k]) ≈ TFD.b′_two_level(rc, z_top, s₁) rtol=1e-5
            @test @allowscalar(f.basis.∂b₂ᶜ[1, 1, k]) ≈ TFD.b′_two_level(rc, z_top, s₂) rtol=1e-5
        end
        for k in 1:Nz+1
            rf = rnode(k, grid, Face())
            @test @allowscalar(f.basis.b₁ᶠ[1, 1, k])  ≈ TFD.b_two_level(rf, z_top, s₁)  rtol=1e-5
            @test @allowscalar(f.basis.∂b₂ᶠ[1, 1, k]) ≈ TFD.b′_two_level(rf, z_top, s₂) rtol=1e-5
        end

        # b(r) decays from 1 at the surface (r=0) toward 0 at the model top.
        @test @allowscalar(f.basis.b₁ᶠ[1, 1, 1]) ≈ 1 rtol=1e-6
        @test abs(@allowscalar(f.basis.b₁ᶠ[1, 1, Nz+1])) < 1e-6
    end

end
end

using Breeze.CompressibleEquations: AdjointPressureFlux
using Breeze.CompressibleEquations: adjoint_mass_flux, terrain_center, terrain_left, terrain_right,
                                    skip_edge, pressure_weights,
                                    pressure_coupling, wall_coefficient, wall_depth, ground_extrapolation
using Breeze.AtmosphereModels: y_pressure_gradient
using Oceananigans.Operators: Vᶜᶜᶜ, Vᶠᶜᶜ, Vᶜᶠᶜ, Vᶜᶜᶠ, Azᶜᶜᶠ, ∂zᶜᶜᶠ
using Oceananigans.TimeSteppers: update_state!
using LinearAlgebra: Diagonal, dot

# The transpose of the pressure reconstruction gathered edge by edge, straight from the geometry:
# the reference for the factored, cached `adjoint_mass_flux`.
function geometric_edge_flux(i, j, k, grid, u, axis, right)
    skip_edge(i, j, grid, axis) && return zero(grid)
    k == 1 && return wall_coefficient(i, j, grid, axis) * @inbounds(u[i, j, 1])
    l, m = terrain_left(i, j, grid, axis)
    ci, cj = right ? (l, m) : (i, j)
    # Gather the transpose of the pressure reconstruction. Only the first
    # and last rows can use a secant outside their two adjacent interfaces.
    flux = zero(grid)
    first_row = ifelse(k == 3, 1, k-1)
    last_row = ifelse(k == grid.Nz-1, grid.Nz, k)
    for r in first_row:last_row
        f, lower, upper = pressure_weights(ci, cj, r, grid)
        weight = ifelse(k == f, lower, upper)
        @inbounds flux += pressure_coupling(i, j, r, grid, axis) * weight * u[i, j, r]
    end
    # The projected pressure force already includes the extrapolated
    # vertical force at the wall. Remove that contribution from the dual
    # interior flux using the same half volume and native vertical metric.
    if k <= 3
        weight = grid.Nz == 2 ? one(grid) : ground_extrapolation(ci, cj, grid, k == 2, k == 3)
        response = ∂zᶜᶜᶠ(ci, cj, k, grid, terrain_center)
        wall = wall_coefficient(i, j, grid, axis) * wall_depth(ci, cj, grid)
        @inbounds flux -= wall * weight * response * u[i, j, 1]
    end
    return flux
end

function geometric_mass_flux(i, j, k, grid, u, v)
    flux = 0.0
    for (axis, momentum) in ((XDirection(), u), (YDirection(), v))
        ip, jp = terrain_right(i, j, grid, axis)
        flux += geometric_edge_flux(i, j, k, grid, momentum, axis, false)
        flux += geometric_edge_flux(ip, jp, k, grid, momentum, axis, true)
    end
    distance = k == 1 ? 1 : terrain_center(i, j, k, grid) - terrain_center(i, j, k-1, grid)
    return flux / (Azᶜᶜᶠ(i, j, k, grid) * distance)
end

@testset "AdjointPressureFlux pressure work and surface constraint" begin
    # Independently assemble the dense ground map R on a small, doubly periodic
    # domain. Unequal layer thicknesses and a diagonal ridge exercise both axes.
    nx, ny, nz = 9, 8, 6
    z = TerrainFollowingVerticalDiscretization([0., 80., 180., 300., 440., 600., 780.]; formulation=LinearDecay())
    grid = RectilinearGrid(CPU(); size=(nx, ny, nz), x=(0., 900.), y=(0., 800.), z)
    h(x, y) = 60 + 25sinpi(4x/900 + 2y/800) + 10cospi(6y/800)
    materialize_terrain!(grid, h)
    constants = ThermodynamicConstants(Float64; gravitational_acceleration=0)
    dynamics = CompressibleDynamics(ExplicitTimeStepping(); reference_state=nothing,
                                    terrain_discretization=AdjointPressureFlux())
    m = AtmosphereModel(grid; dynamics, thermodynamic_constants=constants, advection=Centered(order=2))
    d = m.dynamics
    G = m.timestepper.Gⁿ
    # Save the live mass tendency for a nontrivial velocity field.
    u(x, y, z) = cospi(8x/900 + z/200) * cospi(4y/800)
    v(x, y, z) = sinpi(4x/900 + 6y/800 - z/300)
    w(x, y, z) = sinpi(2x/900 + 4y/800 + z/100)
    set!(m; ρ=1, θ=300, u, v, w, enforce_mass_conservation=false)
    update_state!(m)
    # Check the cached transpose against the geometric reconstruction on every
    # face, including the one-sided rows at the ground and the lid.
    geometry = d.terrain_metrics.terrain_discretization.workspace.geometry
    for k in 1:nz, j in 1:ny, i in 1:nx
        expected = geometric_mass_flux(i, j, k, grid, m.momentum.ρu, m.momentum.ρv)
        actual = adjoint_mass_flux(i, j, k, grid, m.momentum.ρu, m.momentum.ρv, geometry)
        @test actual ≈ expected rtol=2e-13 atol=1e-13
    end
    U, V, W = map(f -> Array(interior(f)), m.momentum)
    D = Array(interior(G.ρᵈ))
    @test iszero(maximum(abs, interior(d.contravariant_vertical_momentum)[:, :, 1]))
    cell = [Vᶜᶜᶜ(i, j, k, grid) for i=1:nx, j=1:ny, k=1:nz]
    xvol = [Vᶠᶜᶜ(i, j, k, grid) for i=1:nx, j=1:ny, k=1:nz]
    yvol = [Vᶜᶠᶜ(i, j, k, grid) for i=1:nx, j=1:ny, k=1:nz]
    zvol = [Vᶜᶜᶠ(i, j, k, grid) for i=1:nx, j=1:ny, k=1:nz+1]
    zvol[:, :, 1] .= cell[:, :, 1] ./ 2
    @test abs(dot(D, cell)) ≤ 1e-13 * sum(abs, D .* cell)

    n = nx * ny
    index = LinearIndices((nx, ny))
    R = zeros(n, 2n)
    H = [h(100i-50, 100j-50) for i=1:nx, j=1:ny]
    for j in 1:ny, i in 1:nx
        a = index[i, j]
        b = index[mod1(i-1, nx), j]
        c = index[i, mod1(j-1, ny)]
        R[a, a] = R[b, a] = (H[a] - H[b]) / 200
        R[a, n+a] = R[c, n+a] = (H[a] - H[c]) / 200
    end
    bottom(A, B) = vcat(vec(A[:, :, 1]), vec(B[:, :, 1]))
    @test R * bottom(U, V) ≈ vec(W[:, :, 1]) atol=1e-13

    # The physical gradient must annihilate geometric height before projection.
    set!(d.pressure, (x, y, z) -> z)
    fill_halo_regions!(d.pressure)
    positions = CartesianIndices((nx, ny, nz))
    for gradient in (x_pressure_gradient, y_pressure_gradient)
        @test maximum(I -> abs(gradient(Tuple(I)..., grid, d)), positions) < 1e-13
    end

    # A horizontally varying signal superposed on a quadratic in physical
    # height must retain its flat-grid pressure difference, including both
    # one-sided stencils. This also rules out returning zero for every edge.
    signal(x, y) = 15sinpi(4x/900 + 2y/800)
    set!(d.pressure, (x, y, z) -> signal(x, y) + z * (1 + z / 780))
    fill_halo_regions!(d.pressure)
    for (gradient, dx, dy) in ((x_pressure_gradient, 100, 0), (y_pressure_gradient, 0, 100))
        error = maximum(positions) do I
            i, j, k = Tuple(I)
            x, y = 100i - 50, 100j - 50
            expected = (signal(x, y) - signal(x - dx, y - dy)) / 100
            abs(gradient(i, j, k, grid, d) - expected)
        end
        @test error < 1e-13
    end

    # Apply a general pressure with zero wind. This isolates the pressure term
    # in the model's projected momentum tendency, independently of transport.
    ρ(x, y, z) = 1 + 0.01sinpi(6x/900 + 2y/800 + z/140) + 0.02cospi(4y/800 - z/320)
    set!(m; ρ, θ=300, u=0, v=0, w=0, enforce_mass_conservation=false)
    update_state!(m)
    p = Array(interior(d.pressure))
    Gu, Gv, Gw = (Array(interior(f)) for f in (G.ρu, G.ρv, G.ρw))
    unprojected = [-grad(i, j, 1, grid, d) for i=1:nx, j=1:ny, grad in (x_pressure_gradient, y_pressure_gradient)]
    gb = vec(Gw[:, :, 2] .+ (80/100) .* (Gw[:, :, 2] .- Gw[:, :, 3]))
    M = Diagonal(bottom(xvol, yvol))
    B = Diagonal(vec(zvol[:, :, 1]))
    direct = (M + R' * B * R) \ (M * vec(unprojected) + R' * B * gb)
    @test bottom(Gu, Gv) ≈ direct rtol=2e-13
    Gw[:, :, 1] .= reshape(R * bottom(Gu, Gv), nx, ny)
    pressure_work = dot(D .* cell, p .- sum(p)/length(p))
    horizontal = dot(U .* xvol, Gu) + dot(V .* yvol, Gv)
    vertical = dot(W .* zvol, Gw)
    scale = sum(abs, (pressure_work, horizontal, vertical))
    @test abs(pressure_work + horizontal + vertical) < 1e-12 * scale
end

using Breeze.CompressibleEquations: adjoint_geometry, formed_pressure_gradient, geometry_form, edge_area, edge_volume,
                                    PointwiseGeometry, SeparableGeometry, LevelProduct
using Oceananigans.Grids: topology

function separable_test_grid(FT, kind, formulation)
    Nx, Ny, Nz = 7, 6, 8
    Lz = 3000
    z = TerrainFollowingVerticalDiscretization(FT[Lz * (0.2 * (k / Nz) + 0.8 * (k / Nz)^2.2)
                                                 for k in 0:Nz]; formulation)
    if kind === :sphere
        grid = LatitudeLongitudeGrid(CPU(), FT; size=(Nx, Ny, Nz), halo=(5, 5, 5),
                                     longitude=(-0.07, 0.07), latitude=(29.94, 30.06), z,
                                     topology=(Bounded, Bounded, Bounded))
        materialize_terrain!(grid, (λ, φ) -> 400 * (1 + sinpi(λ / 0.07) * cospi((φ - 30) / 0.03)) +
                                           900 * exp(-((λ - 0.02)^2 + (φ - 30.01)^2) / 0.03^2))
    else
        T = kind === :periodic ? Periodic : Bounded
        grid = RectilinearGrid(CPU(), FT; size=(Nx, Ny, Nz), halo=(5, 5, 5), x=(0, 14000),
                               y=(0, 12000), z, topology=(T, T, Bounded))
        materialize_terrain!(grid, (x, y) -> 400 * (1 + sinpi(x / 7000) * cospi(y / 3000)) +
                                           900 * exp(-((x - 5600)^2 + (y - 6600)^2) / 2100^2))
    end
    return grid
end

@testset "AdjointPressureFlux separable geometry under LinearDecay [$FT, $kind]" for FT in (Float64, Float32),
        kind in (:periodic, :bounded, :sphere)
    grid = separable_test_grid(FT, kind, LinearDecay())
    Nx, Ny, Nz = size(grid)
    @test geometry_form(grid) isa SeparableGeometry
    two_level_decay = TwoLevelDecay(large_scale_height=1500, small_scale_height=500)
    @test geometry_form(separable_test_grid(FT, kind, two_level_decay)) isa PointwiseGeometry

    # Under LinearDecay the model stores factors: no array of grid points for the weights and couplings
    points = adjoint_geometry(grid, PointwiseGeometry())
    factors = adjoint_geometry(grid)
    @test all(w -> w isa LevelProduct, (factors.row_below, factors.row_above, factors.ground_row, factors.lid_row,
                                       factors.x_coupling.levels, factors.y_coupling.levels))
    @test all(w -> ndims(w) == 3 && size(w, 3) > Nz, (points.row_below, points.row_above,
                                                       points.x_coupling.levels, points.y_coupling.levels))
    @test factors.wall == points.wall && factors.x_coupling.wall == points.x_coupling.wall &&
          factors.y_coupling.wall == points.y_coupling.wall

    # The weights of grid points take differences of heights, which cancel digits in proportion to
    # the height over the difference. The factors do not, so the two agree to that rounding.
    spacing = minimum(k -> rnode(k+1, grid, Face()) - rnode(k, grid, Face()), 1:Nz)
    tolerance = 8 * eps(FT) * grid.Lz / spacing
    @test tolerance < 2e-4
    ends = (topology(grid, 1) === Bounded, topology(grid, 2) === Bounded)
    for (pointwise, separable, extra, levels) in ((points.row_below, factors.row_below, (0, 0), 1:Nz),
                                                  (points.row_above, factors.row_above, (0, 0), 1:Nz),
                                      (points.ground_row, factors.ground_row, (0, 0), 1:1),
                                      (points.lid_row, factors.lid_row, (0, 0), 1:1),
                                      (points.x_coupling.levels, factors.x_coupling.levels, (ends[1], 0), 1:Nz),
                                      (points.y_coupling.levels, factors.y_coupling.levels, (0, ends[2]), 1:Nz))
        a = [pointwise[i, j, k] for i in 1:Nx+extra[1], j in 1:Ny+extra[2], k in levels]
        b = [separable[i, j, k] for i in 1:Nx+extra[1], j in 1:Ny+extra[2], k in levels]
        @test maximum(abs, a) > 0
        @test maximum(abs, a .- b) ≤ tolerance * maximum(abs, a)
    end

    # The terrain flux and the pressure gradient in the two forms
    u, v, p = XFaceField(grid), YFaceField(grid), CenterField(grid)
    set!(u, (x, y, z) -> cospi(x + z / 700) * sinpi(3y + 0.2))
    set!(v, (x, y, z) -> sinpi(2x - z / 900) + cospi(5y))
    set!(p, (x, y, z) -> 1e5 * exp(-z / 8000) + 30 * sinpi(4x + z / 500) * cospi(3y))
    fill_halo_regions!((u, v, p))
    flux(geometry) = [adjoint_mass_flux(i, j, k, grid, u.data, v.data, geometry) for i in 1:Nx, j in 1:Ny, k in 1:Nz]
    @test maximum(abs, flux(points) .- flux(factors)) ≤ tolerance * maximum(abs, flux(points))
    value(i, j, k, grid, p) = @inbounds p[i, j, k]
    for axis in (XDirection(), YDirection())
        gradient(form) = [formed_pressure_gradient(i, j, k, grid, form, axis, nothing, value, p.data)
                          for i in 1:Nx, j in 1:Ny, k in 1:Nz]
        pointwise, separable = gradient(PointwiseGeometry()), gradient(SeparableGeometry())
        # The terrain correction is the gradient less the difference along the level
        level = [skip_edge(i, j, grid, axis) ? zero(FT) :
                 edge_area(i, j, k, grid, axis) * (p[i, j, k] - p[terrain_left(i, j, grid, axis)..., k]) /
                 edge_volume(i, j, k, grid, axis)
                 for i in 1:Nx, j in 1:Ny, k in 1:Nz]
        @test maximum(abs, pointwise .- level) > 0
        @test maximum(abs, pointwise .- separable) ≤ tolerance * maximum(abs, pointwise .- level)
    end

    # The transpose with the factors, for the secant rows (the wall rows are those of the ground
    # constraint, tested above): Σ u V Gₕ(p) + Σ Az ρŵ(u) δz p = 0 over the terrain parts
    rows = merge(factors, (; wall = map(zero, factors.wall)))
    work = transport = magnitude = 0.0
    for k in 1:Nz, j in 1:Ny, i in 1:Nx
        for (axis, momentum) in ((XDirection(), u), (YDirection(), v))
            skip_edge(i, j, grid, axis) && continue
            l, m = terrain_left(i, j, grid, axis)
            G = Float64(formed_pressure_gradient(i, j, k, grid, SeparableGeometry(), axis, nothing, value, p.data))
            G -= Float64(edge_area(i, j, k, grid, axis)) * (Float64(p[i, j, k]) - Float64(p[l, m, k])) /
                 Float64(edge_volume(i, j, k, grid, axis))
            term = Float64(momentum[i, j, k]) * Float64(edge_volume(i, j, k, grid, axis)) * G
            work += term
            magnitude += abs(term)
        end
        if k > 1
            B = Float64(adjoint_mass_flux(i, j, k, grid, u.data, v.data, rows))
            transport += B * Float64(Azᶜᶜᶠ(i, j, k, grid)) * (Float64(p[i, j, k]) - Float64(p[i, j, k-1]))
        end
    end
    @test magnitude > 0
    @test abs(work + transport) ≤ 100 * eps(FT) * magnitude
end
