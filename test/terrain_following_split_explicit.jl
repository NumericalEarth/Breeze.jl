include(joinpath(@__DIR__, "setup.jl"))

using Breeze
using Breeze.AtmosphereModels: compute_velocities!, continuity_density, dynamics_mass_fractionᶜᶜᶠ,
                               fill_horizontal_velocity_halos!, transport_velocities, thermodynamic_density
using Breeze.BoundaryConditions: BulkDrag, BulkSensibleHeatFlux, BulkVaporFlux

using CUDA: @allowscalar

using Breeze.CompressibleEquations: acoustic_recovered_vertical_momentum, assemble_slow_vertical_momentum_tendency!, compute_acoustic_substeps, compute_contravariant_velocity!, freeze_linearization_state!, δpᴸ, terrain_horizontal_linearized_pressure_gradient_correction, terrain_slope_x_ccf, terrain_slope_y_ccf, vertical_pressure_force′
using Breeze.CompressibleEquations: store_perturbation_pressure_gradients!, stored_horizontal_linearized_pressure_gradient_correction
using Breeze.CompressibleEquations: predict_stress!, prepare_acoustic_cache!, remove_predicted_stress!
using Breeze.CompressibleEquations: dρθ′, ∇ˣp′, ∇ʸp′, dry_mass_weightedᶠᶜᶜ, dry_mass_weightedᶜᶠᶜ,
                                    terrain_x_linearized_pressure_gradient, terrain_y_linearized_pressure_gradient,
                                    ∂xTᶠᶜᶜ, ∂yTᶜᶠᶜ, ∂zTᶜᶜᶠ, ℑzTᵃᵃᶠ, ℑxTᶜᵃᵃ, ℑyTᵃᶜᵃ
using Breeze.TerrainFollowingDiscretization: ℑzEᵃᵃᶜ
using Oceananigans
using Oceananigans.Advection: AdaptiveVerticallyImplicitDiscretization
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Grids: xnode, znode
using Oceananigans.Operators: ∂zᶜᶜᶠ, ∂xᶠᶜᶜ, ∂yᶜᶠᶜ, δxᶠᶜᶜ, δyᶜᶠᶜ, Δx⁻¹ᶠᶜᶜ, Δy⁻¹ᶜᶠᶜ,
                              ℑxᶠᵃᵃ, ℑyᵃᶠᵃ, ℑxᶜᵃᵃ, ℑyᵃᶜᵃ, ℑzᵃᵃᶠ
using Oceananigans.Models: boundary_condition_args
using Oceananigans.TimeSteppers: update_state!, compute_flux_bc_tendencies!, maybe_prepare_first_time_step!
using Breeze.TimeSteppers: implicit_substep!, implicit_center_requests,
                           implicit_vertical_momentum_request, implicit_vertical_momentum_substep!,
                           run_implicit_substep_requests!, advecting_state, cache_advecting_state!, store_initial_state!
using Breeze.Thermodynamics: dry_air_gas_constant
using Test

# The terrain physics testsets that close the TwoLevelDecay-through-substepper gap are
# parametrized over both formulations. Both are skeleton instances (terrain components
# filled per-grid by materialize_terrain!), so the same constant is reused across grids.
const TERRAIN_FORMULATIONS = (LinearDecay(),
                              TwoLevelDecay(large_scale_height = 2500.0,
                                            small_scale_height = 1250.0))

# The acoustic CFL number that takes 6 substeps for a step of 0.1 s and a spacing of 1250 m. Whether the number of
# substeps is fixed or follows from the CFL number is part of the type of the model: the tests that could do either
# derive it, so that they share the model of the tests of the adaptive substeps.
const six_substeps_cfl = 0.005

@allowscalar begin
@testset "TerrainFollowing split-explicit dynamics" begin
    @testset "Terrain acoustic recovery cancels the stage-base horizontal momenta" begin
        Nx, Ny, Nz = 8, 8, 6
        Lx, Ly, Lz = 10000.0, 10000.0, 5000.0

        z_faces = TerrainFollowingVerticalDiscretization(collect(range(0, Lz, length=Nz+1));
                                                         formulation = LinearDecay())
        grid = RectilinearGrid(default_arch;
                               size = (Nx, Ny, Nz),
                               halo = (5, 5, 5),
                               x = (0, Lx),
                               y = (0, Ly),
                               z = z_faces,
                               topology = (Periodic, Periodic, Bounded))
        materialize_terrain!(grid, (x, y) -> 200 * sin(2π * x / Lx) * sin(2π * y / Ly))

        # Recovery dispatches on the terrain metrics, not on the time discretization.
        dynamics = CompressibleDynamics(ExplicitTimeStepping())
        model = AtmosphereModel(grid; dynamics)

        ρwᴸ_ccf = 3
        ρu′, ρv′, ρw̃′ = XFaceField(grid), YFaceField(grid), ZFaceField(grid)
        set!(ρu′, 1)
        set!(ρv′, 2)
        set!(ρw̃′, 4)

        # An interior point on a slope: the ℑ stencils span i:i+1, j:j+1, k-1:k, which stays
        # off the halos that `set!(::Field, ::Number)` leaves at zero.
        i, j, k = 3, 3, 3
        slope_x = terrain_slope_x_ccf(i, j, k, grid)
        slope_y = terrain_slope_y_ccf(i, j, k, grid)
        @test slope_x != 0
        @test slope_y != 0

        # ρw = ρwᴸ + ρw̃′ + slopeₓ ℑρu′ + slopeᵧ ℑρv′, the stage-base horizontal momenta
        # having cancelled against those buried in ρw̃ᴸ.
        recovered = acoustic_recovered_vertical_momentum(i, j, k, grid, model.dynamics,
                                                         ρwᴸ_ccf, ρu′, ρv′, ρw̃′)
        @test recovered ≈ ρwᴸ_ccf + 4 + slope_x * 1 + slope_y * 2
    end

    @testset "Split-explicit zero terrain matches height coordinates" begin
        Nx, Nz = 8, 6
        Lx, Lz = 10000.0, 5000.0

        function flat_split_explicit_model(terrain; damping=NoDivergenceDamping())
            # `terrain=false`: plain RectilinearGrid (no TFVD) → terrain_metrics === nothing
            #                  via the auto-build path (only triggers on TFVD grids).
            # `terrain=true`:  TFVD grid with h ≡ 0 → metrics auto-built; terrain physics
            #                  runs but the slope factor is zero, so output should match.
            grid = if terrain
                z_faces = TerrainFollowingVerticalDiscretization(collect(range(0, Lz, length=Nz+1)); formulation = LinearDecay())
                g = RectilinearGrid(default_arch; size=(Nx, Nz), halo=(5, 5),
                                    x=(-Lx/2, Lx/2), z=z_faces,
                                    topology=(Periodic, Flat, Bounded))
                materialize_terrain!(g, x -> 0)
                g
            else
                RectilinearGrid(default_arch; size=(Nx, Nz), halo=(5, 5),
                                x=(-Lx/2, Lx/2), z=(0, Lz),
                                topology=(Periodic, Flat, Bounded))
            end
            time_discretization = SplitExplicitTimeDiscretization(substeps=6,
                                                                  damping=damping)
            # Isolate the pure slope-term reduction: disable the terrain reference (on by default
            # for terrain grids) so both branches difference the full pressure and the flat
            # (h ≡ 0) terrain path matches the height path to machine precision.
            dynamics = CompressibleDynamics(time_discretization; reference_state=nothing)
            model = AtmosphereModel(grid; dynamics)
            set!(model,
                 ρ=1,
                 θ=300,
                 u=(x, z) -> 0.1 * sin(2π * x / Lx),
                 w=(x, z) -> 0.01 * sin(π * z / Lz))
            return model
        end

        height_substeps = compute_acoustic_substeps(flat_split_explicit_model(false).grid,
                                                    0.01, ThermodynamicConstants(), 0.5)
        terrain_substeps = compute_acoustic_substeps(flat_split_explicit_model(true).grid,
                                                     0.01, ThermodynamicConstants(), 0.5)
        @test height_substeps == terrain_substeps

        function assert_matching_prognostics(height_model, terrain_model)
            height_ρθ = Breeze.AtmosphereModels.thermodynamic_density(height_model.formulation)
            terrain_ρθ = Breeze.AtmosphereModels.thermodynamic_density(terrain_model.formulation)
            # The "height" branch uses a plain RectilinearGrid while the "terrain"
            # branch uses TFVD with h ≡ 0. The two grid types route through different
            # spacing/operator code paths whose floating-point results agree only to
            # ~machine precision (~10⁻²³ here in normalised units), so the comparison
            # tolerance is machine-precision-floor, not the exact-zero bound used when
            # both branches were the same TFVD grid.
            zero_terrain_tolerance = 1e-14

            @test isapprox(interior(height_model.dynamics.dry_density),
                           interior(terrain_model.dynamics.dry_density);
                           atol=zero_terrain_tolerance)
            @test isapprox(interior(height_ρθ),
                           interior(terrain_ρθ);
                           atol=zero_terrain_tolerance)
            @test isapprox(interior(height_model.momentum.ρu),
                           interior(terrain_model.momentum.ρu);
                           atol=zero_terrain_tolerance)
            @test isapprox(interior(height_model.momentum.ρv),
                           interior(terrain_model.momentum.ρv);
                           atol=zero_terrain_tolerance)
            @test isapprox(interior(height_model.momentum.ρw),
                           interior(terrain_model.momentum.ρw);
                           atol=zero_terrain_tolerance)
        end

        # One-step increment equivalence.
        height_model = flat_split_explicit_model(false)
        terrain_model = flat_split_explicit_model(true)
        time_step!(height_model, 0.01)
        time_step!(terrain_model, 0.01)
        assert_matching_prognostics(height_model, terrain_model)

        # Ten-step trajectory equivalence.
        height_model = flat_split_explicit_model(false)
        terrain_model = flat_split_explicit_model(true)
        for _ in 1:10
            time_step!(height_model, 0.01)
            time_step!(terrain_model, 0.01)
        end
        assert_matching_prognostics(height_model, terrain_model)

        # The vertical divergence damping path modifies the implicit column
        # coefficients; it should still reduce exactly to height coordinates
        # when the terrain is flat.
        damping = ThermalDivergenceDamping(coefficient=0.05, damp_vertical=true)
        height_model = flat_split_explicit_model(false; damping)
        terrain_model = flat_split_explicit_model(true; damping)
        time_step!(height_model, 0.01)
        time_step!(terrain_model, 0.01)
        assert_matching_prognostics(height_model, terrain_model)
    end

    @testset "Split-explicit terrain transport uses w̃ [$(nameof(typeof(formulation)))]" for formulation in TERRAIN_FORMULATIONS
        Nx, Nz = 8, 6
        Lx, Lz = 10000.0, 5000.0

        z_faces = TerrainFollowingVerticalDiscretization(collect(range(0, Lz, length=Nz+1)); formulation)
        grid = RectilinearGrid(default_arch; size=(Nx, Nz), halo=(5, 5),
                               x=(-Lx/2, Lx/2), z=z_faces,
                               topology=(Periodic, Flat, Bounded))

        h(x) = 100 * exp(-x^2 / 2000^2)
        materialize_terrain!(grid, h)

        dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(acoustic_cfl=six_substeps_cfl);
                                        reference_potential_temperature=300)
        model = AtmosphereModel(grid; dynamics)
        set!(model, θ=300, ρ=model.dynamics.reference_state.density, u=0, w=0)

        @test model.timestepper isa AcousticRungeKutta3
        @test transport_velocities(model).w === model.timestepper.substepper.time_averaged_velocities.w

        update_state!(model)
        substepper = model.timestepper.substepper
        freeze_linearization_state!(substepper, model)
        assemble_slow_vertical_momentum_tendency!(substepper, model)
        @test isapprox(maximum(abs, interior(substepper.slow_vertical_momentum_tendency)), 0; atol = 1e-12)

        initial_mass = sum(interior(model.dynamics.dry_density))
        time_step!(model, 0.1)
        final_mass = sum(interior(model.dynamics.dry_density))

        w̃ = model.dynamics.contravariant_vertical_velocity
        ρw̃ = model.dynamics.contravariant_vertical_momentum
        w̃_transport = transport_velocities(model).w

        @test isfinite(maximum(abs, model.velocities.w))
        @test isfinite(maximum(abs, w̃))
        @test isfinite(maximum(abs, ρw̃))
        @test isfinite(maximum(abs, w̃_transport))
        @test isapprox(maximum(abs, interior(model.velocities.w)), 0; atol = 1e-12)
        @test isapprox(maximum(abs, interior(w̃)), 0; atol = 1e-12)
        @test abs(final_mass - initial_mass) / initial_mass <= 1e-13

        # The kinematic terrain BC makes the contravariant w̃ vanish at the surface.
        # With the boundary-condition approach this is a computed cancellation
        # (ρw̃ = ρw - slope·ρu with ρw|₁ = slope·ρu): exact in CPU Float64, but at
        # machine epsilon on GPU (non-associative FP / FMA), so compare ≈ 0.
        for i in 1:Nx
            @test isapprox(w̃[i, 1, 1], 0; atol = 1e-12)
            @test isapprox(ρw̃[i, 1, 1], 0; atol = 1e-12)
            @test isapprox(w̃_transport[i, 1, 1], 0; atol = 1e-12)
        end

        bottom_w̃ = [w̃[i, 1, 1] for i in 1:Nx]
        bottom_ρw̃ = [ρw̃[i, 1, 1] for i in 1:Nx]
        fill_halo_regions!(w̃, ρw̃, w̃_transport)
        compute_contravariant_velocity!(model)

        @test sum(abs, [ρw̃[i, 1, 1] for i in 1:Nx]) / initial_mass <= 1e-13
        @test [w̃[i, 1, 1] for i in 1:Nx] == bottom_w̃
        @test [ρw̃[i, 1, 1] for i in 1:Nx] == bottom_ρw̃
    end

    @testset "Adaptive acoustic substeps with terrain metrics" begin
        Nx, Nz = 8, 6
        Lx, Lz = 10000.0, 5000.0

        function adaptive_grid(terrain)
            z_faces = TerrainFollowingVerticalDiscretization(collect(range(0, Lz, length=Nz+1)); formulation = LinearDecay())
            grid = RectilinearGrid(default_arch; size=(Nx, Nz), halo=(5, 5),
                                   x=(-Lx/2, Lx/2), z=z_faces,
                                   topology=(Periodic, Flat, Bounded))
            terrain && materialize_terrain!(grid, x -> 100 * exp(-x^2 / 2000^2))
            return grid
        end

        height_grid = adaptive_grid(false)
        terrain_grid = adaptive_grid(true)
        constants = ThermodynamicConstants()
        Δt = 0.1
        acoustic_cfl = 0.5

        height_substeps = compute_acoustic_substeps(height_grid, Δt, constants, acoustic_cfl)
        terrain_substeps = compute_acoustic_substeps(terrain_grid, Δt, constants, acoustic_cfl)
        @test terrain_substeps == height_substeps
        @test terrain_substeps ≥ 1

        model_grid = adaptive_grid(false)
        materialize_terrain!(model_grid, x -> 100 * exp(-x^2 / 2000^2))
        dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(acoustic_cfl=acoustic_cfl);
                                        reference_potential_temperature=300)
        model = AtmosphereModel(model_grid; dynamics)
        set!(model, θ=300, ρ=model.dynamics.reference_state.density, u=0, w=0)

        @test model.timestepper.substepper.substeps === nothing
        time_step!(model, Δt)
        @test model.clock.iteration == 1
        @test isfinite(maximum(abs, interior(model.velocities.w)))
        @test isapprox(maximum(abs, interior(model.velocities.w)), 0; atol = 1e-12)
    end

    @testset "Split-explicit terrain acoustic stability diagnostics [$(nameof(typeof(formulation)))]" for formulation in TERRAIN_FORMULATIONS
        Nx, Nz = 8, 6
        Lx, Lz = 10000.0, 5000.0
        Δt = 2.0
        acoustic_cfl = 0.5
        constants = ThermodynamicConstants()
        Rᵈ = Breeze.dry_air_gas_constant(constants)
        cᵖᵈ = constants.dry_air.heat_capacity
        γᵈ = cᵖᵈ / (cᵖᵈ - Rᵈ)
        sound_speed = sqrt(γᵈ * Rᵈ * 300)

        for h₀ in (0.0, 100.0, 300.0)
            z_faces = TerrainFollowingVerticalDiscretization(collect(range(0, Lz, length=Nz+1)); formulation)
            grid = RectilinearGrid(default_arch; size=(Nx, Nz), halo=(5, 5),
                                   x=(-Lx/2, Lx/2), z=z_faces,
                                   topology=(Periodic, Flat, Bounded))
            materialize_terrain!(grid, x -> h₀ * exp(-x^2 / 2000^2))

            dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(acoustic_cfl=acoustic_cfl);
                                            reference_potential_temperature=300)
            model = AtmosphereModel(grid; dynamics)
            set!(model,
                 θ=300,
                 ρ=model.dynamics.reference_state.density,
                 u=(x, z) -> 1 + 0.1 * sin(2π * x / Lx),
                 w=0)

            Nτ = compute_acoustic_substeps(grid, Δt, constants, acoustic_cfl)
            acoustic_CFL = (Δt / Nτ) * sound_speed / (Lx / Nx)
            @test acoustic_CFL <= acoustic_cfl

            maximum_advective_CFL = 0.0
            maximum_contravariant_CFL = 0.0

            for _ in 1:3
                time_step!(model, Δt)
                w̃ = model.dynamics.contravariant_vertical_velocity

                advective_CFL = Δt * maximum(abs, interior(model.velocities.u)) / (Lx / Nx)
                contravariant_CFL = Δt * maximum(abs, interior(w̃)) / (Lz / Nz)
                maximum_advective_CFL = max(maximum_advective_CFL, advective_CFL)
                maximum_contravariant_CFL = max(maximum_contravariant_CFL, contravariant_CFL)

                @test isfinite(maximum(abs, interior(model.dynamics.dry_density)))
                @test isfinite(maximum(abs, interior(model.momentum.ρu)))
                @test isfinite(maximum(abs, interior(model.momentum.ρw)))
                @test isfinite(maximum(abs, interior(w̃)))
            end

            @test maximum_advective_CFL < acoustic_cfl
            @test maximum_contravariant_CFL < acoustic_cfl
        end
    end

    @testset "Cheap bell mountain-wave response smoke" begin
        Nx, Nz = 8, 4
        Lx, Lz = 100e3, 15e3
        Δt = 2.0
        U = 20.0
        N = 0.01
        h₀ = 1.0
        a = 10e3
        θ₀ = 300.0
        p₀ = 100000.0
        pˢᵗ = 1e5

        constants = ThermodynamicConstants(Float64)
        g = constants.gravitational_acceleration
        cᵖᵈ = constants.dry_air.heat_capacity
        Rᵈ = Breeze.dry_air_gas_constant(constants)
        β = g / (Rᵈ * θ₀)
        N² = N^2
        k★ = sqrt(max(0, N² / U^2 - β^2 / 4))
        horizontal_wavelength = 2π / k★

        θ_of_z(z) = θ₀ * exp(N² * z / g)
        hill(x) = h₀ / (1 + (x / a)^2)
        ĥ(k) = π * a * h₀ * exp(-a * abs(k))
        m²(k) = N² / U^2 - β^2 / 4 - k^2

        function w_linear(x, z; nk = 64)
            k_max = max(10 / a, 10 * k★)
            k = range(0, k_max, length = nk)
            Δk = step(k)

            integral = zero(Float64)
            for n in eachindex(k)
                kⁿ = k[n]
                weight = (n == firstindex(k) || n == lastindex(k)) ? 0.5 : 1.0
                m²ⁿ = m²(kⁿ)
                m_abs = sqrt(abs(m²ⁿ))
                phase = ifelse(m²ⁿ >= 0,
                               sin(m_abs * z + kⁿ * x),
                               exp(-m_abs * z) * sin(kⁿ * x))
                integral += weight * kⁿ * ĥ(kⁿ) * phase
            end

            return -(U / π) * exp(β * z / 2) * Δk * integral
        end

        z_faces = TerrainFollowingVerticalDiscretization(collect(range(0, Lz, length=Nz+1)); formulation = LinearDecay())
        grid = RectilinearGrid(default_arch; size=(Nx, Nz), halo=(5, 5),
                               x=(-Lx/2, Lx/2), z=z_faces,
                               topology=(Periodic, Flat, Bounded))
        materialize_terrain!(grid, hill)

        dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(acoustic_cfl=0.5,
                                                                        sponge=UpperSponge(damping_rate=0.1,
                                                                                           depth=Lz/3));
                                        slope_stencil = SlopeInsideInterpolation(),
                                        reference_potential_temperature=θ_of_z,
                                        base_pressure=p₀,
                                        standard_pressure=pˢᵗ)
        model = AtmosphereModel(grid; dynamics,
                                thermodynamic_constants=constants)

        set!(model,
             ρ = model.dynamics.reference_state.density,
             θ = (x, z) -> θ_of_z(z),
             u = U,
             v = 0,
             w = 0,
             enforce_mass_conservation = false)

        time_step!(model, Δt)

        squared_error = 0.0
        squared_reference = 0.0
        maximum_w = 0.0
        maximum_reference_w = 0.0
        maximum_w_x = 0.0
        maximum_reference_w_x = 0.0

        for i in 1:Nx, k in 2:Nz
            z = znode(i, 1, k, grid, Center(), Center(), Face())
            z > 0.75Lz && continue
            x = xnode(i, grid, Center())
            simulated_w = model.velocities.w[i, 1, k]
            reference_w = w_linear(x, z)

            squared_error += (simulated_w - reference_w)^2
            squared_reference += reference_w^2

            if abs(simulated_w) > maximum_w
                maximum_w = abs(simulated_w)
                maximum_w_x = x
            end

            if abs(reference_w) > maximum_reference_w
                maximum_reference_w = abs(reference_w)
                maximum_reference_w_x = x
            end
        end

        normalized_rmse = sqrt(squared_error / max(eps(), squared_reference))
        amplitude_error = abs(maximum_w - maximum_reference_w) / max(eps(), maximum_reference_w)
        phase_error_wavelengths = abs(maximum_w_x - maximum_reference_w_x) / horizontal_wavelength

        @test isfinite(normalized_rmse)
        @test isfinite(amplitude_error)
        @test isfinite(phase_error_wavelengths)
        @test maximum_w > 0
        @test maximum_reference_w > 0
        @test normalized_rmse < 1.2
        @test amplitude_error < 1.0
        # The phase metric uses the location of a single maximum on an 8×4
        # smoke grid, so it is much less robust than the RMSE/amplitude checks.
        @test phase_error_wavelengths < 2.5
    end

    @testset "Terrain acoustic substepper supports vertical divergence damping" begin
        Nx, Nz = 8, 6
        Lx, Lz = 10000.0, 5000.0

        z_faces = TerrainFollowingVerticalDiscretization(collect(range(0, Lz, length=Nz+1)); formulation = LinearDecay())
        grid = RectilinearGrid(default_arch; size=(Nx, Nz), halo=(5, 5),
                               x=(-Lx/2, Lx/2), z=z_faces,
                               topology=(Periodic, Flat, Bounded))
        materialize_terrain!(grid, x -> 100 * exp(-x^2 / 2000^2))

        damping = ThermalDivergenceDamping(coefficient=0.05, damp_vertical=true)
        dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(substeps=4,
                                                                        damping=damping);
                                        slope_stencil = SlopeInsideInterpolation(),
                                        reference_potential_temperature=300)
        model = AtmosphereModel(grid; dynamics)
        set!(model,
             θ=300,
             ρ=model.dynamics.reference_state.density,
             u=(x, z) -> 1 + 1e-3 * sin(2π * x / Lx),
             v=0,
             w=0)

        time_step!(model, 0.1)
        compute_contravariant_velocity!(model)

        @test isfinite(maximum(abs, model.velocities.u))
        @test isfinite(maximum(abs, model.velocities.w))
        @test isfinite(maximum(abs, model.dynamics.contravariant_vertical_velocity))

        # w̃ = 0 at the surface is a computed cancellation under the kinematic terrain
        # BC (exact in CPU Float64, machine-epsilon on GPU), so compare ≈ 0.
        for i in 1:Nx
            @test isapprox(model.dynamics.contravariant_vertical_velocity[i, 1, 1], 0; atol = 1e-12)
            @test isapprox(model.dynamics.contravariant_vertical_momentum[i, 1, 1], 0; atol = 1e-12)
        end
    end

    @testset "Split-explicit terrain supports slope-inside pressure-gradient stencil" begin
        Nx, Nz = 8, 6
        Lx, Lz = 10000.0, 5000.0

        z_faces = TerrainFollowingVerticalDiscretization(collect(range(0, Lz, length=Nz+1)); formulation = LinearDecay())
        grid = RectilinearGrid(default_arch; size=(Nx, Nz), halo=(5, 5),
                               x=(-Lx/2, Lx/2), z=z_faces,
                               topology=(Periodic, Flat, Bounded))
        materialize_terrain!(grid, x -> 100 * exp(-x^2 / 2000^2))

        dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(substeps=6);
                                        slope_stencil = SlopeInsideInterpolation(),
                                        reference_potential_temperature=300)
        model = AtmosphereModel(grid; dynamics)
        set!(model,
             θ=300,
             ρ=model.dynamics.reference_state.density,
             u=(x, z) -> 0.1 * sin(2π * x / Lx),
             w=0)

        @test model.dynamics.terrain_metrics.pressure_gradient_stencil isa SlopeInsideInterpolation
        time_step!(model, 0.01)
        @test model.clock.iteration == 1
        @test isfinite(maximum(abs, interior(model.momentum.ρu)))
        @test isfinite(maximum(abs, interior(model.dynamics.dry_density)))
    end

    @testset "Acoustic substep applies terrain ρw̃ slope correction [$(nameof(typeof(formulation)))]" for formulation in TERRAIN_FORMULATIONS
        # The contravariant vertical-momentum perturbation ρw̃ = ρw − slopeₓ·ρu − slopeᵧ·ρv
        # carries a horizontal slope correction slopeₓ·∂ₓ(Cᴸ(ρθ)′) in its acoustic
        # pressure-gradient force, so that force is qᵈ ∂z(Cᴸ(ρθ)′) minus that correction.
        Nx, Nz = 8, 6
        Lx, Lz = 10000.0, 5000.0

        z_faces = TerrainFollowingVerticalDiscretization(collect(range(0, Lz, length=Nz+1)); formulation)
        grid = RectilinearGrid(default_arch; size=(Nx, Nz), halo=(5, 5),
                               x=(-Lx/2, Lx/2), z=z_faces,
                               topology=(Periodic, Flat, Bounded))
        materialize_terrain!(grid, x -> 300 * exp(-x^2 / 2000^2))

        dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization();
                                        slope_stencil = SlopeOutsideInterpolation(),
                                        reference_potential_temperature = 300)
        model = AtmosphereModel(grid; dynamics)
        d = model.dynamics

        # Linearization coefficients and a non-constant ρθ′ perturbation (varies in x
        # so the horizontal slope correction is genuinely nonzero over the mountain).
        ρθ′ = CenterField(grid)
        Cᴸ  = CenterField(grid)
        for i in 1:Nx, k in 1:Nz
            x = xnode(i, grid, Center())
            z = znode(i, 1, k, grid, Center(), Center(), Center())
            ρθ′[i, 1, k] = sin(2π * x / Lx) * (1 + z / Lz)
            Cᴸ[i, 1, k]  = 287.0 * 1.4
        end
        fill_halo_regions!(ρθ′)
        fill_halo_regions!(Cᴸ)

        correction_seen = false
        for i in 3:Nx-2, k in 2:Nz-1
            ∂z_p′      = ∂zᶜᶜᶠ(i, 1, k, grid, δpᴸ, ρθ′, Cᴸ)
            correction = terrain_horizontal_linearized_pressure_gradient_correction(i, 1, k, grid, d, ρθ′, Cᴸ)

            qᵈ         = dynamics_mass_fractionᶜᶜᶠ(i, 1, k, grid, d)

            @test vertical_pressure_force′(i, 1, k, grid, d, ρθ′, Cᴸ) == qᵈ * ∂z_p′ - correction

            correction_seen = correction_seen || (abs(correction) > 1e-10)
        end

        # The slope correction is genuinely nonzero over the mountain.
        @test correction_seen
    end

    @testset "3D TFVD with non-Flat y: split-explicit + ∂y pressure gradient" begin
        Nx, Ny, Nz = 8, 8, 6
        Lx, Ly, Lz = 10000.0, 10000.0, 5000.0

        z_faces = TerrainFollowingVerticalDiscretization(collect(range(0, Lz, length=Nz+1));
                                                          formulation = LinearDecay())
        grid = RectilinearGrid(default_arch; size=(Nx, Ny, Nz), halo=(5, 5, 5),
                               x=(-Lx/2, Lx/2), y=(-Ly/2, Ly/2), z=z_faces,
                               topology=(Periodic, Periodic, Bounded))
        materialize_terrain!(grid, (x, y) -> 100 * exp(-(x^2 + y^2) / 2000^2))

        dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(acoustic_cfl=six_substeps_cfl);
                                        reference_potential_temperature = 300)
        model = AtmosphereModel(grid; dynamics)
        ρᵢ(x, y, z) = adiabatic_hydrostatic_density(z, 101325.0, 300.0, 1e5,
                                                    model.thermodynamic_constants)
        set!(model, ρ=ρᵢ, θ=300,
             u=(x, y, z) -> 0.1 * sin(2π * x / Lx),
             v=(x, y, z) -> 0.1 * sin(2π * y / Ly))

        # Step the substepper. This routes through both ∂xᶠᶜᶜ and ∂yᶜᶠᶜ chain-rule
        # operators (the y branch is unreachable on the 2D Flat-y tests above).
        time_step!(model, 0.1)
        @test isfinite(maximum(abs, model.velocities.w))
        @test isfinite(maximum(abs, model.velocities.v))

        # Compare both pressure states on all interior z-faces, including cells on a seam.
        if default_arch isa CPU
            sub = model.timestepper.substepper
            P = sub.perturbation_pressure_gradient
            store_perturbation_pressure_gradients!(P, sub, model)
            Cᴸ = sub.linearization_pressure_coefficient
            for (stored, ρθ) in ((P.predictor, sub.density_potential_temperature_predictor),
                                  (P.old, sub.density_potential_temperature_perturbation))
                direct = [terrain_horizontal_linearized_pressure_gradient_correction(i, j, k, grid, model.dynamics, ρθ, Cᴸ)
                          for i in 1:Nx, j in 1:Ny, k in 2:Nz]
                cached = [stored_horizontal_linearized_pressure_gradient_correction(i, j, k, grid, stored)
                          for i in 1:Nx, j in 1:Ny, k in 2:Nz]
                @test all(isfinite, direct) && any(!iszero, direct)
                @test isequal(cached, direct)
            end
        end
    end

    # Terrain grids of every lateral topology the substep loop supports, with a hill in the middle
    # (the Bounded ones are 2D in a Flat direction, or 3D).
    function hill_grid(topology; Nx = 8, Ny = 8, Nz = 6, formulation = LinearDecay())
        Lx, Ly, Lz = 10000.0, 10000.0, 5000.0
        z = TerrainFollowingVerticalDiscretization(collect(range(0, Lz, length=Nz+1)); formulation)
        if topology[2] === Flat
            grid = RectilinearGrid(default_arch; size=(Nx, Nz), halo=(5, 5), x=(-Lx/2, Lx/2), z, topology)
            materialize_terrain!(grid, x -> 400 * exp(-x^2 / 2000^2))
        else
            grid = RectilinearGrid(default_arch; size=(Nx, Ny, Nz), halo=(5, 5, 5),
                                   x=(-Lx/2, Lx/2), y=(-Ly/2, Ly/2), z, topology)
            materialize_terrain!(grid, (x, y) -> 400 * exp(-(x^2 + y^2) / 2000^2))
        end
        return grid
    end

    lateral_topologies = ((Periodic, Flat, Bounded), (Bounded, Flat, Bounded),
                          (Periodic, Periodic, Bounded), (Bounded, Bounded, Bounded))

    @testset "Topology-aware terrain operators match the halo-reading ones on filled fields [$topology]" for topology in lateral_topologies
        grid = hill_grid(topology)
        Nx, Ny, Nz = size(grid)
        TX, TY, _ = topology
        dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature = 300)
        model = AtmosphereModel(grid; dynamics)
        d = model.dynamics

        # Non-separable fields, with halos filled by the default conditions of the substep fields
        # (zero gradient on bounded sides): what the halo-reading operators see in the loop.
        ρθ′, Cᴸ, δ = CenterField(grid), CenterField(grid), CenterField(grid)
        ρu′, ρv′ = XFaceField(grid), YFaceField(grid)
        set!(ρθ′, (x...) -> sinpi(x[1] / 3000) * cospi(x[end] / 2000) + x[end] / 5000)
        set!(Cᴸ, (x...) -> 400 + 10 * cospi(x[1] / 4000) * (1 + x[end] / 5000))
        set!(δ, (x...) -> cospi(x[1] / 2500) + 0.3 * sinpi(x[end] / 1500))
        set!(ρu′, (x...) -> 1 + 0.2 * cospi(x[1] / 3000) * sinpi(x[end] / 2000))
        set!(ρv′, (x...) -> 0.5 + 0.1 * sinpi(x[1] / 2000) * cospi(x[end] / 2500))
        fill_halo_regions!((ρθ′, Cᴸ, δ))
        fill_halo_regions!(ρu′)
        fill_halo_regions!(ρv′)

        xfaces = TX === Periodic ? (1:Nx) : (1:Nx+1)
        yfaces = TY === Flat ? (1:1) : TY === Periodic ? (1:Ny) : (1:Ny+1)
        js = TY === Flat ? (1:1) : (1:Ny)

        # A bounded grid needs the far east and north faces too. Poison the cache
        # so a missed write cannot pass just because the boundary gradient is zero.
        if default_arch isa CPU
            P = model.timestepper.substepper.perturbation_pressure_gradient
            for stored in (P.predictor, P.old), field in stored
                fill!(parent(field), NaN)
            end
            states = (; density_potential_temperature_predictor = ρθ′,
                        density_potential_temperature_perturbation = δ,
                        linearization_pressure_coefficient = Cᴸ)
            store_perturbation_pressure_gradients!(P, states, model)
            for (stored, state) in ((P.predictor, ρθ′), (P.old, δ))
                @test all(stored.x[i, j, k] == dry_mass_weightedᶠᶜᶜ(i, j, k, grid, d, ∇ˣp′, state, Cᴸ)
                          for k in 1:Nz, j in js, i in xfaces)
                @test all(stored.y[i, j, k] == dry_mass_weightedᶜᶠᶜ(i, j, k, grid, d, ∇ʸp′, state, Cᴸ)
                          for k in 1:Nz, j in yfaces, i in 1:Nx)
            end
        end

        # The old slope-inside correction, written with the halo-reading operators.
        slope_x_∂z(i, j, k, grid, ρθ′, Cᴸ) = terrain_slope_x_ccf(i, j, k, grid) * ∂zᶜᶜᶠ(i, j, k, grid, δpᴸ, ρθ′, Cᴸ)
        slope_y_∂z(i, j, k, grid, ρθ′, Cᴸ) = terrain_slope_y_ccf(i, j, k, grid) * ∂zᶜᶜᶠ(i, j, k, grid, δpᴸ, ρθ′, Cᴸ)
        inside_x(i, j, k) = δxᶠᶜᶜ(i, j, k, grid, δpᴸ, ρθ′, Cᴸ) * Δx⁻¹ᶠᶜᶜ(i, j, k, grid) - ℑzEᵃᵃᶜ(i, j, k, grid, ℑxᶠᵃᵃ, slope_x_∂z, ρθ′, Cᴸ)
        inside_y(i, j, k) = δyᶜᶠᶜ(i, j, k, grid, δpᴸ, ρθ′, Cᴸ) * Δy⁻¹ᶜᶠᶜ(i, j, k, grid) - ℑzEᵃᵃᶜ(i, j, k, grid, ℑyᵃᶠᵃ, slope_y_∂z, ρθ′, Cᴸ)

        # Both pressure-gradient stencils, and the divergence-damping gradients, at every x-face
        # of the domain including the walls, and every level.
        for k in 1:Nz, j in js, i in xfaces
            @test ∂xTᶠᶜᶜ(i, j, k, grid, δpᴸ, ρθ′, Cᴸ) == ∂xᶠᶜᶜ(i, j, k, grid, δpᴸ, ρθ′, Cᴸ)
            @test ∂xTᶠᶜᶜ(i, j, k, grid, δ) == ∂xᶠᶜᶜ(i, j, k, grid, δ)
            @test ∂xTᶠᶜᶜ(i, j, k, grid, dρθ′, ρθ′, δ) == ∂xᶠᶜᶜ(i, j, k, grid, dρθ′, ρθ′, δ)
            @test ∇ˣp′(i, j, k, grid, d, ρθ′, Cᴸ) == ∂xᶠᶜᶜ(i, j, k, grid, δpᴸ, ρθ′, Cᴸ)
            # The slope-inside stencil reads the slope's own halo at a wall face, which the terrain
            # never fills, so only the faces off the walls are reproduced.
            if TX === Periodic || 1 < i < Nx + 1
                @test terrain_x_linearized_pressure_gradient(i, j, k, grid, d, SlopeInsideInterpolation(), ρθ′, Cᴸ) == inside_x(i, j, k)
            end
        end

        for k in 1:Nz, j in yfaces, i in 1:Nx
            @test ∂yTᶜᶠᶜ(i, j, k, grid, δpᴸ, ρθ′, Cᴸ) == ∂yᶜᶠᶜ(i, j, k, grid, δpᴸ, ρθ′, Cᴸ)
            @test ∂yTᶜᶠᶜ(i, j, k, grid, δ) == ∂yᶜᶠᶜ(i, j, k, grid, δ)
            @test ∇ʸp′(i, j, k, grid, d, ρθ′, Cᴸ) == ∂yᶜᶠᶜ(i, j, k, grid, δpᴸ, ρθ′, Cᴸ)
            if TY !== Bounded || 1 < j < Ny + 1
                @test terrain_y_linearized_pressure_gradient(i, j, k, grid, d, SlopeInsideInterpolation(), ρθ′, Cᴸ) == inside_y(i, j, k)
            end
        end

        # The vertical solve's gradient (its boundary rows k = 1, Nz + 1 are discarded) and the
        # post-solve recovery, at every cell.
        for k in 1:Nz+1, j in js, i in 1:Nx
            @test ∂zTᶜᶜᶠ(i, j, k, grid, δpᴸ, ρθ′, Cᴸ) == ∂zᶜᶜᶠ(i, j, k, grid, δpᴸ, ρθ′, Cᴸ)
            if 1 < k < Nz + 1
                @test terrain_horizontal_linearized_pressure_gradient_correction(i, j, k, grid, d, ρθ′, Cᴸ) ==
                      terrain_slope_x_ccf(i, j, k, grid) * ℑzᵃᵃᶠ(i, j, k, grid, ℑxᶜᵃᵃ, dry_mass_weightedᶠᶜᶜ, d, ∇ˣp′, ρθ′, Cᴸ) +
                      terrain_slope_y_ccf(i, j, k, grid) * ℑzᵃᵃᶠ(i, j, k, grid, ℑyᵃᶜᵃ, dry_mass_weightedᶜᶠᶜ, d, ∇ʸp′, ρθ′, Cᴸ)
            end
            if k ≤ Nz
                @test ℑzTᵃᵃᶠ(i, j, k, grid, ℑxTᶜᵃᵃ, ρu′) == ℑzᵃᵃᶠ(i, j, k, grid, ℑxᶜᵃᵃ, ρu′)
                @test ℑzTᵃᵃᶠ(i, j, k, grid, ℑyTᵃᶜᵃ, ρv′) == ℑzᵃᵃᶠ(i, j, k, grid, ℑyᵃᶜᵃ, ρv′)
            end
        end
    end

    # A periodic channel has no preferred column, so the flow over a hill must not depend on where
    # the hill sits relative to the edge of the grid. The slow tendency of the contravariant
    # vertical momentum interpolates the horizontal momentum tendencies across the periodic edge,
    # where it read their halos, which nothing fills: with the hill across the edge, the last
    # column lost the tendency (Wicker–Skamarock, 10⁻⁵ of ρw in ten steps) or took the stage
    # combination of a multirate infinitesimal step without it (0.7 of ρw).
    @testset "Flow over a hill in a periodic channel is translation invariant [$timestepper]" for
            timestepper in (:AcousticRungeKutta3, :MultirateInfinitesimalStep)

        function translated_hill_state(shift)
            Nx, Nz, Lx, Lz = 16, 8, 32e3, 12e3
            Δx = Lx / Nx
            z_faces = TerrainFollowingVerticalDiscretization(collect(range(0, Lz, length = Nz + 1)); formulation = LinearDecay())
            grid = RectilinearGrid(default_arch; size = (Nx, Nz), halo = (5, 5), x = (0, Lx), z = z_faces,
                                   topology = (Periodic, Flat, Bounded))
            distance(x) = (d = mod(x - (Lx / 2 + shift * Δx), Lx); min(d, Lx - d))
            materialize_terrain!(grid, x -> 400 / (1 + (distance(x) / 3e3)^2))
            θᵣ(z) = 300 * exp(1e-5 * z)
            dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature = θᵣ)
            model = AtmosphereModel(grid; dynamics, timestepper)
            set!(model; θ = (x, z) -> θᵣ(z), u = 10, ρ = Breeze.HydrostaticallyBalancedDensity())
            for _ in 1:10
                time_step!(model, 2)
            end
            return map(field -> circshift(Array(interior(field)), (-shift, 0, 0)), Oceananigans.prognostic_fields(model))
        end

        centered = translated_hill_state(0)
        across_the_edge = translated_hill_state(8)
        @test maximum(abs, centered.ρw) > 0.1 # the hill forces a response

        for name in keys(centered)
            scale = maximum(abs, centered[name])
            @test maximum(abs, across_the_edge[name] .- centered[name]) ≤ 10 * eps(scale)
        end
    end

    # θ is ρθ / ρᵈ, and both move with ρw̃ over terrain: with the Cartesian ρw, or with a flux of ρθ that
    # the advection does not have, a uniform θ drifts where the terrain slopes.
    @testset "Uniform θ stays uniform over a hill [$label]" for (label, advection, timestepper, timestepper_kwargs) in
            (("no advection",   nothing,       :AcousticRungeKutta3,        (;)),
             ("MIS force remainder", WENO(order=5), :MultirateInfinitesimalStep, (; coefficients=:MIS4a)))
        z = TerrainFollowingVerticalDiscretization(collect(range(0, 8000, length=9)); formulation=LinearDecay())
        grid = RectilinearGrid(default_arch; size=(16, 8), halo=(5, 5), x=(-32000, 32000), z, topology=(Periodic, Flat, Bounded))
        materialize_terrain!(grid, x -> 500 / (1 + (x / 8000)^2))
        dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature=300)
        model = AtmosphereModel(grid; dynamics, advection, timestepper, timestepper_kwargs)
        set!(model; θ=300, u=10, ρ=HydrostaticallyBalancedDensity())
        time_step!(model, 5)
        @test maximum(abs, interior(model.velocities.w)) > 0.1 # the hill forces a response
        @test maximum(abs, interior(model.formulation.potential_temperature) .- 300) < 1e-10
    end

    # A sheared flow along the terrain has w̃ = 0, and most of its stress on ρw offsets the slope projection
    # of the stress on ρu. The acoustic loop has to feel what is left.
    @testset "Predicted stress on ρw̃ is that of an explicit closure" begin
        z = TerrainFollowingVerticalDiscretization(collect(range(0, 1600, length=17)); formulation=LinearDecay())
        grid = RectilinearGrid(default_arch; size=(16, 16), halo=(5, 5), x=(-16000, 16000), z, topology=(Periodic, Flat, Bounded))
        materialize_terrain!(grid, x -> 400 / (1 + (x / 4000)^2))
        factor = 0.5
        Δt = 1.0

        # The slow tendency of ρw̃ at the first stage of a step
        function first_stage(discretization, ν)
            time_discretization = SplitExplicitTimeDiscretization(vertical_momentum_tendency_factor=factor)
            dynamics = CompressibleDynamics(time_discretization; reference_potential_temperature=300)
            model = AtmosphereModel(grid; dynamics, advection=nothing, closure=VerticalScalarDiffusivity(discretization; ν, κ=0))
            shear(r) = 10 * (1 - exp(-r / 200))
            along(i, k) = shear(100 * (k - 1)) * terrain_slope_x_ccf(i, 1, k, grid)
            set!(model; θ=300, u = [shear(100 * (k - 0.5)) for i in 1:16, j in 1:1, k in 1:16],
                 w = [along(i, k) for i in 1:16, j in 1:1, k in 1:17], ρ=HydrostaticallyBalancedDensity())
            maybe_prepare_first_time_step!(model, Δt, ())
            store_initial_state!(model)
            ts = model.timestepper
            prepare_acoustic_cache!(ts.substepper, model)
            cache_advecting_state!(model)
            compute_flux_bc_tendencies!(model)
            predict_stress!(ts.substepper.predicted_stress, ts.substepper, model, ts.U⁰, Δt)
            assemble_slow_vertical_momentum_tendency!(ts.substepper, model, 1, Δt)
            return model, Array(interior(ts.substepper.slow_vertical_momentum_tendency))
        end

        _, unstressed = first_stage(ExplicitTimeDiscretization(), 0)
        _, explicit = first_stage(ExplicitTimeDiscretization(), 50)
        model, implicit = first_stage(VerticallyImplicitTimeDiscretization(), 50)
        stress = explicit .- unstressed
        @test maximum(abs, stress) > 1e-5
        @test implicit .- unstressed ≈ stress rtol=0.05

        # The loop scales the tendency of ρw̃ by a factor: it takes back what it applied.
        substepper = model.timestepper.substepper
        ρw′ = substepper.momentum_perturbation.w
        fill!(parent(ρw′), 0)
        remove_predicted_stress!(model, substepper, Δt)
        @test Array(interior(ρw′))[:, :, 2:16] ≈ -factor * Δt .* (implicit .- unstressed)[:, :, 2:16] rtol=1e-6
    end

    @testset "Split-explicit steep terrain with TKE closure, BulkDrag, and BulkSensibleHeatFlux [$adv_name]" for (adv_name, momentum_advection) in (
            ("WENO", WENO(order = 3)),
            ("AdaptiveVerticallyImplicit", WENO(order = 3; time_discretization = AdaptiveVerticallyImplicitDiscretization(cfl = 0.5))),
        )
        Nx, Nz = 16, 8
        Lx = 48e3
        z_faces = TerrainFollowingVerticalDiscretization([0.0, 8.0, 28.0, 75.0, 200.0, 500.0, 1400.0, 3500.0, 8000.0];
                                                         formulation = TwoLevelDecay(large_scale_height = 6000.0,
                                                                                     small_scale_height = 2000.0))
        grid = RectilinearGrid(default_arch; size = (Nx, Nz), halo = (5, 5), x = (0, Lx), z = z_faces,
                               topology = (Periodic, Flat, Bounded))
        materialize_terrain!(grid, x -> 1800 / (1 + ((x - Lx / 2) / 4500)^2))

        θᵣ(z) = 300 * exp(1e-5 * z)
        dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature = θᵣ)
        closure = TKEBasedTurbulenceClosure()
        drag = BulkDrag(coefficient = 5e-3, gustiness = 0.5, surface_temperature = 300.0)
        heat = BulkSensibleHeatFlux(coefficient = 5e-3, gustiness = 0.5, surface_temperature = 310.0)
        vapor = BulkVaporFlux(coefficient = 5e-3, gustiness = 0.5, surface_temperature = 310.0)
        boundary_conditions = (; ρu  = FieldBoundaryConditions(bottom = drag),
                                 ρE  = FieldBoundaryConditions(bottom = heat),
                                 ρqᵗ = FieldBoundaryConditions(bottom = vapor))
        model = AtmosphereModel(grid; dynamics, closure, momentum_advection, boundary_conditions)
        set!(model; θ = (x, z) -> θᵣ(z), u = 0, qᵗ = 0.004, ρ = HydrostaticallyBalancedDensity(), ρe = 0.5)

        Δt = 18.0
        for _ in 1:20
            time_step!(model, Δt)
        end
        compute_contravariant_velocity!(model)

        w̃ = model.dynamics.contravariant_vertical_velocity
        @test isfinite(maximum(abs, interior(model.dynamics.dry_density)))
        @test isfinite(maximum(abs, interior(thermodynamic_density(model.formulation))))
        @test isfinite(maximum(abs, interior(model.momentum.ρu)))
        @test isfinite(maximum(abs, interior(model.momentum.ρw)))
        @test isfinite(maximum(abs, interior(w̃)))

        # Thin bottom cells (Δr₁ = 8 m) over steep heated terrain with BulkDrag + BulkSensibleHeatFlux
        # spin up slope winds smoothly without driving a spurious downslope jet runaway. The wind at the
        # ground converges to 0.31 m/s as Δt → 0; a jet of 4 m/s is what a loop that misjudges the stress makes.
        u_host = Array(interior(model.velocities.u))
        w̃_host = Array(interior(w̃))
        @test 0.05 < maximum(abs, u_host[:, 1, 1]) < 1
        @test all(x -> isapprox(x, 0; atol = 1e-11), w̃_host[:, 1, 1])
    end

    @testset "Terrain implicit_substep! staggered density and bottom ρw kinematic ordering" begin
        Nx, Nz = 16, 6
        Lx = 32e3
        z_faces = TerrainFollowingVerticalDiscretization([0.0, 5.0, 15.0, 50.0, 200.0, 1000.0, 6000.0];
                                                         formulation = LinearDecay())
        grid = RectilinearGrid(default_arch; size = (Nx, Nz), halo = (5, 5), x = (0, Lx), z = z_faces,
                               topology = (Periodic, Flat, Bounded))
        materialize_terrain!(grid, x -> 1200 / (1 + ((x - Lx / 2) / 4000)^2))

        θᵣ(z) = 300 * exp(1e-5 * z)
        dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature = θᵣ)
        grid_cpu = Oceananigans.Architectures.on_architecture(CPU(), grid)
        U₀ = 10.0
        w_init = [U₀ * terrain_slope_x_ccf(i, 1, k, grid_cpu) for i in 1:Nx, j in 1:1, k in 1:(Nz + 1)]

        # 1. Staggered density consistency across all horizontal columns (including edge column i = 1,
        #    reading ρᵈ halo i = 0): without surface drag, a uniform wind u ≡ U₀ (ρu = U₀ ℑxᶠᵃᵃ(ρᵈ))
        #    is an exact eigenstate of implicit vertical viscosity over steep terrain.
        free_slip_closure = VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(); ν = 200.0, κ = 200.0)
        free_slip_model = AtmosphereModel(grid; dynamics, closure = free_slip_closure)
        set!(free_slip_model; θ = (x, z) -> θᵣ(z), u = U₀, w = w_init, ρ = HydrostaticallyBalancedDensity())
        update_state!(free_slip_model)
        implicit_substep!(free_slip_model, 20.0)
        compute_velocities!(free_slip_model)
        u_free_slip = Array(interior(free_slip_model.velocities.u))
        @test maximum(abs, u_free_slip .- U₀) < 1e-11

        # 2. Terrain kinematic ordering & row-1 invariance: moderate viscosity (L_diff = √(ν Δt) = 20 m)
        #    and stiff drag (Cᴰ = 0.2, Δt = 20 s) drop u₁ from 10 m/s to ~2 m/s while strongly coupling
        #    (ρw)₂ to (ρw)₁ (ν Δt / Δz₁² = 16). Compare terrain-ordered `implicit_substep!` against a
        #    simultaneous `[ρu, ρv, ρw, ρθ]` solve that diffuses (ρw)₂ toward stale pre-drag (ρw)₁⁻.
        closure = VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(); ν = 20.0, κ = 20.0)
        drag = BulkDrag(coefficient = 0.2, gustiness = 1.0, surface_temperature = 300.0)
        boundary_conditions = (; ρu = FieldBoundaryConditions(bottom = drag))

        model = AtmosphereModel(grid; dynamics, closure, boundary_conditions)
        unordered = AtmosphereModel(grid; dynamics, closure, boundary_conditions)
        for m in (model, unordered)
            set!(m; θ = (x, z) -> θᵣ(z), u = U₀, w = w_init, ρ = HydrostaticallyBalancedDensity())
            update_state!(m)
            compute_flux_bc_tendencies!(m)
        end

        Δt_sub = 20.0
        implicit_substep!(model, Δt_sub)

        # Immediately after `implicit_substep!` (without calling `update_state!` or `fill_halo_regions!`),
        # `(ρw)₁` already matches post-drag `ρu⁺`, and solving `ρw` again leaves row 1 bit-for-bit unchanged.
        ρw₁_after_substep = copy(Array(interior(model.momentum.ρw))[:, 1, 1])
        Oceananigans.Utils.@apply_regionally implicit_vertical_momentum_substep!(model, model.timestepper.implicit_solver, Δt_sub)
        @test Array(interior(model.momentum.ρw))[:, 1, 1] == ρw₁_after_substep

        # Reset `model` and run one clean `implicit_substep!` vs the unordered single-batch solve on `unordered`.
        set!(model; θ = (x, z) -> θᵣ(z), u = U₀, w = w_init, ρ = HydrostaticallyBalancedDensity())
        update_state!(model)
        compute_flux_bc_tendencies!(model)
        implicit_substep!(model, Δt_sub)

        w_adv, ρᵈ_adv = advecting_state(unordered)
        ρᵈ_live = continuity_density(unordered.dynamics)
        ρu_req, ρv_req, θ_req = implicit_center_requests(unordered, w_adv, ρᵈ_live)
        ρw_req = implicit_vertical_momentum_request(unordered, w_adv, ρᵈ_live)
        Oceananigans.Utils.@apply_regionally run_implicit_substep_requests!([ρu_req, ρv_req, ρw_req, θ_req], unordered,
                                                                            unordered.timestepper.implicit_solver, Δt_sub, ρᵈ_adv)
        fill_horizontal_velocity_halos!(unordered.momentum, boundary_condition_args(unordered)...)

        compute_contravariant_velocity!(model)
        compute_contravariant_velocity!(unordered)
        compute_velocities!(model)
        u₁_after = Array(interior(model.velocities.u))[:, 1, 1]
        @test maximum(u₁_after) < 4.0 # drag strongly decelerated the bottom layer

        w̃_ordered = Array(interior(model.dynamics.contravariant_vertical_velocity))
        w̃_unordered = Array(interior(unordered.dynamics.contravariant_vertical_velocity))
        @test all(x -> isapprox(x, 0; atol = 1e-11), w̃_ordered[:, 1, 1])
        @test maximum(abs, w̃_ordered[:, 1, 2]) < 0.25
        @test maximum(abs, w̃_unordered[:, 1, 2]) > 0.75
        @test maximum(abs, w̃_ordered[:, 1, 2]) < 0.35 * maximum(abs, w̃_unordered[:, 1, 2])
    end

    # A resting, stratified atmosphere over a steep ridge with a pressure reference that carries only
    # half of the stratification, so p′ and ρ′ are nonzero. Before the slope term of the pressure
    # gradient took the weight of ρ′ at cell centres (and extrapolated the hydrostatic residual at the
    # lowest and highest cells), spurious winds reached about 1 m/s within 30 minutes.
    @testset "Resting stratified atmosphere over a ridge with a mismatched reference" begin
        g = 9.80665
        θ₀, N² = 300, 1e-4
        θ_initial(z) = θ₀ * exp(N² * z / g)
        θ_mismatched(z) = θ₀ * exp(N² * z / 2g)
        Nx, Nz = 50, 20
        L, H = 50e3, 20e3

        z_faces = TerrainFollowingVerticalDiscretization(collect(range(0, H, length=Nz+1));
                                                         formulation = TwoLevelDecay(large_scale_height = H / 2,
                                                                                     small_scale_height = H / 8))
        grid = RectilinearGrid(default_arch; size = (Nx, Nz), halo = (5, 5),
                               x = (-L/2, L/2), z = z_faces,
                               topology = (Periodic, Flat, Bounded))
        materialize_terrain!(grid, x -> 1500 * exp(-(x / 2500)^2))

        function ridge_dynamics(θ_reference)
            time_discretization = SplitExplicitTimeDiscretization(acoustic_cfl = 0.5,
                                                                  sponge = UpperSponge(damping_rate = 0.1, depth = H / 4))
            return CompressibleDynamics(time_discretization; base_pressure = 1e5,
                                        reference_potential_temperature = θ_reference)
        end

        balanced = AtmosphereModel(grid; dynamics = ridge_dynamics(θ_initial), advection = WENO(order=5))
        model = AtmosphereModel(grid; dynamics = ridge_dynamics(θ_mismatched), advection = WENO(order=5))
        set!(model; ρ = balanced.dynamics.reference_state.density, θ = (x, z) -> θ_initial(z),
             enforce_mass_conservation = false)

        simulation = Simulation(model; Δt = 10, stop_time = 1800, verbose = false)
        run!(simulation)

        @test maximum(abs, interior(model.velocities.u)) < 0.1
    end
end
end
