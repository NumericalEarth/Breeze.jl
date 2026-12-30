include(joinpath(@__DIR__, "setup.jl"))

#####
##### Open-boundary tests for acoustic substepping in CompressibleDynamics
#####
##### These tests verify that the acoustic substepper handles open
##### (normal-flow) lateral boundaries correctly: the perturbation
##### fields must not inherit prognostic open BCs (issue #716), and the
##### per-substep open-boundary relaxation must pull the outermost cells
##### toward the prescribed wall values (issue #738).
#####
##### Component-level tests live in
##### `test/acoustic_substepping_components.jl`; longer time
##### integrations live in `test/acoustic_substepping_stability.jl`.
#####

using Breeze
using Breeze: AcousticSubstepper
using Breeze.TimeSteppers: rescale_boundary_scalars!, scalar_prognostic_names
using Breeze.CompressibleEquations: SplitExplicitTimeDiscretization,
                                    explicit_horizontal_step!, enforce_wall_impenetrability!,
                                    _build_predictors!, prepare_acoustic_cache!,
                                    factor_vertical_solver!, acoustic_substep_loop!,
                                    initialize_stage_perturbations!, finalize_time_averaged_velocity!
using Breeze.AtmosphereModels: thermodynamic_density
using Breeze.Microphysics: SaturationAdjustment, WarmPhaseEquilibrium
using Breeze.Thermodynamics: ExnerReferenceState
using GPUArraysCore: @allowscalar
using Oceananigans
using Oceananigans: prognostic_fields
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Units
using Oceananigans.Utils: launch!
using Statistics: mean
using Test
using Metal: Metal, MetalBackend

const arches = (Metal.functional() || get(ENV, "BREEZE_FORCE_METAL_FUNCTIONAL", "false") == "true") ? (default_arch, GPU(MetalBackend())) : (default_arch,)

as_test_float_types(arch) = arch isa GPU{MetalBackend} ? (Float32,) : test_float_types()

function open_boundary_momentum_model(arch, FT, damping)
    grid = RectilinearGrid(arch, FT; size=(6, 6, 4), halo=(5, 5, 5),
                           x=(0, 6kilometers), y=(0, 6kilometers), z=(0, 200),
                           topology=(Bounded, Bounded, Bounded))
    boundary_conditions = (
        ρu = FieldBoundaryConditions(west=NormalFlowBoundaryCondition(FT(2)),
                                     east=NormalFlowBoundaryCondition(FT(3))),
        ρv = FieldBoundaryConditions(south=NormalFlowBoundaryCondition(FT(4)),
                                     north=NormalFlowBoundaryCondition(FT(5))))
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(; damping))
    model = AtmosphereModel(grid; dynamics, boundary_conditions)
    set!(model; θ=300, qᵗ=0, ρ=model.dynamics.reference_state.density)
    return model
end

for arch in arches

    #####
    ##### Regression for issue #716: nonzero OBC on prognostic momentum must
    ##### not bleed onto the perturbation halo. Build a model with `Bounded`
    ##### x-topology and `NormalFlowBoundaryCondition(ρ·U)` on `ρu`, then confirm
    ##### that (1) the substepper's perturbation field uses topology defaults
    ##### on the open sides (not the inherited OBC), and (2) a forward step
    ##### does not produce a `DomainError` from runaway-acoustic amplification
    ##### at the wall.
    #####

    @testset "Nonzero momentum OBC: defaults on perturbation, stable step [$(arch), $(FT)]" for FT in as_test_float_types(arch)
        old_FT = Oceananigans.defaults.FloatType
        Oceananigans.defaults.FloatType = FT
        grid = RectilinearGrid(arch; size=(8, 8, 8), halo=(5, 5, 5),
                               x=(0, 8kilometers), y=(0, 8kilometers), z=(0, 8kilometers),
                               topology=(Bounded, Periodic, Bounded))

        dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization();
                                        reference_potential_temperature=300)

        # Representative low-altitude ρ·U; exact value is irrelevant — the test
        # just needs a nonzero scalar `NormalFlowBoundaryCondition` value.
        ρU = FT(6)

        ρu_bcs = FieldBoundaryConditions(west = NormalFlowBoundaryCondition(ρU),
                                         east = NormalFlowBoundaryCondition(ρU))
        boundary_conditions = (; ρu = ρu_bcs)

        model = AtmosphereModel(grid;
                                advection = WENO(),
                                dynamics,
                                boundary_conditions)

        # The perturbation field uses topology defaults — west/east sides on
        # a Bounded XFaceField default to `nothing`, so the prognostic's
        # `NormalFlowBoundaryCondition(ρU)` is not propagated.
        substepper = model.timestepper.substepper
        ρu_pert_bcs = substepper.momentum_perturbation.u.boundary_conditions
        @test ρu_pert_bcs.west === nothing
        @test ρu_pert_bcs.east === nothing

        ref = model.dynamics.reference_state
        set!(model; θ=300, u=0, qᵗ=0, ρ=ref.density)

        # One forward step must not throw DomainError (the failure mode of #716)
        # nor produce NaNs.
        simulation = Simulation(model; Δt=1, stop_iteration=1, verbose=false)
        run!(simulation)

        @test model.clock.iteration == 1
        @test !any(isnan, parent(model.momentum.ρu))
        @test !any(isnan, parent(model.momentum.ρw))
        @test !any(isnan, parent(model.dynamics.dry_density))
        Oceananigans.defaults.FloatType = old_FT
    end

    @testset "Open-face predictors match zero boundary perturbation flux [$(arch), $(FT)]" for FT in as_test_float_types(arch)
        old_FT = Oceananigans.defaults.FloatType
        Oceananigans.defaults.FloatType = FT
        try
            model = open_boundary_momentum_model(arch, FT, NoDivergenceDamping())
            grid = model.grid
            substepper = model.timestepper.substepper
            ρu′, ρv′, ρw′ = substepper.momentum_perturbation
            Gⁿ = model.timestepper.Gⁿ
            fill!(ρu′, 1)
            fill!(ρv′, 1)
            fill!(ρw′, 0)
            fill!(Gⁿ.ρu, 2)
            fill!(Gⁿ.ρv, 4)
            fill!(Gⁿ.ρᵈ, 0)
            fill!(Gⁿ.ρθ, 0)
            set!(substepper.linearization_potential_temperature, 300)
            set!(substepper.linearization_pressure_coefficient, 1)

            # Only west/south faces receive the explicit update; halo fills preserve all four faces.
            Δτ = FT(1//2)
            explicit_horizontal_step!(NoDivergenceDamping(), substepper, model, Δτ)
            ρu_explicit = Array(interior(ρu′))
            ρv_explicit = Array(interior(ρv′))
            @test all(==(FT(2)), ρu_explicit[1, :, :])
            @test all(==(FT(3)), ρv_explicit[:, 1, :])
            @test all(==(one(FT)), ρu_explicit[end, :, :])
            @test all(==(one(FT)), ρv_explicit[:, end, :])
            fill_halo_regions!((ρu′, ρv′))
            @test Array(interior(ρu′)) == ρu_explicit
            @test Array(interior(ρv′)) == ρv_explicit

            enforce_wall_impenetrability!(substepper, model)
            ρu_values = Array(interior(ρu′))
            ρv_values = Array(interior(ρv′))
            @test all(iszero, ρu_values[[1, end], :, :])
            @test all(iszero, ρv_values[:, [1, end], :])

            launch!(arch, grid, :xyz, _build_predictors!,
                    substepper.density_predictor,
                    substepper.density_potential_temperature_predictor,
                    substepper.previous_density_potential_temperature_perturbation,
                    substepper.density_perturbation,
                    substepper.density_potential_temperature_perturbation,
                    ρw′, ρu′, ρv′, grid, model.dynamics, Δτ, zero(FT),
                    Gⁿ.ρᵈ, Gⁿ.ρθ, one(FT), substepper.linearization_potential_temperature)

            # Compare every predictor cell with the finite-volume divergence of the actual face fluxes.
            divergence = (diff(ρu_values; dims=1) + diff(ρv_values; dims=2)) / FT(1kilometers)
            @test Array(interior(substepper.density_predictor)) ≈ -Δτ * divergence
            @test Array(interior(substepper.density_potential_temperature_predictor)) ≈ -Δτ * 300 * divergence
        finally
            Oceananigans.defaults.FloatType = old_FT
        end
    end

    @testset "Open-face momentum and transport increments vanish [$(arch), $(FT), $(Damping)]" for FT in as_test_float_types(arch),
                                                                                               Damping in (NoDivergenceDamping, ThermalDivergenceDamping, DirectDivergenceDamping)
        old_FT = Oceananigans.defaults.FloatType
        Oceananigans.defaults.FloatType = FT
        try
            model = open_boundary_momentum_model(arch, FT, Damping())
            grid = model.grid
            substepper = model.timestepper.substepper
            prepare_acoustic_cache!(substepper, model)
            fill!(substepper.momentum_perturbation.u, 1)
            fill!(substepper.momentum_perturbation.v, 1)
            fill!(model.timestepper.Gⁿ.ρu, FT(0.02))
            fill!(model.timestepper.Gⁿ.ρv, FT(0.03))

            Δτ = FT(1//4)
            ω = FT(substepper.forward_weight)
            stage = (; Δτ, δτᵐ⁺ = ω * Δτ, δτˢ⁻ = (1 - ω) * Δτ, Gˢρᵡ = model.timestepper.Gⁿ.ρθ, U⁰ = model.timestepper.U⁰,
                     forcing_interval = 3Δτ)
            factor_vertical_solver!(substepper, grid, model.dynamics, model.thermodynamic_constants, stage.δτᵐ⁺)
            acoustic_substep_loop!(3, model, substepper, stage, nothing)

            # Check momentum increments and the raw transport sum.
            for momentum in (substepper.momentum_perturbation, substepper.time_averaged_velocities)
                ρu_values = Array(interior(momentum.u))
                ρv_values = Array(interior(momentum.v))
                @test all(iszero, ρu_values[[1, end], :, :])
                @test all(iszero, ρv_values[:, [1, end], :])
                @test maximum(abs, ρu_values[2:end-1, :, :]) > 0
                @test maximum(abs, ρv_values[:, 2:end-1, :]) > 0
            end
            @test all(isfinite, Array(interior(substepper.density_perturbation)))
            @test all(isfinite, Array(interior(substepper.density_potential_temperature_perturbation)))
            @test all(==(FT(2)), Array(interior(model.momentum.ρu))[1, :, :])
            @test all(==(FT(3)), Array(interior(model.momentum.ρu))[end, :, :])
            @test all(==(FT(4)), Array(interior(model.momentum.ρv))[:, 1, :])
            @test all(==(FT(5)), Array(interior(model.momentum.ρv))[:, end, :])
        finally
            Oceananigans.defaults.FloatType = old_FT
        end
    end

    # The wall adds dry mass without a face flux. In a uniform mixture, the transport must leave
    # vapor and a passive tracer uniform per unit dry mass, also in boundary cells and corners.
    # MIS6 builds its scalar forcing from the stage-end state and preserves the ratios to round-off.
    # Acoustic RK3 transports scalars with the preceding stage's velocity, so every cell in
    # motion carries an O(Δt²) error that is independent of the walls (4e-4 here). Without the
    # boundary rescale the wall cells err by about 3.5e-2, two orders of magnitude more. With it,
    # they err at most twice as much as the interior, which they must not exceed by more than 4×.
    @testset "Open walls preserve scalar mixing ratios [$arch, $FT, $timestepper]" for FT in as_test_float_types(arch),
                                                                                       timestepper in (:MultirateInfinitesimalStep, :AcousticRungeKutta3)
        old_FT = Oceananigans.defaults.FloatType
        Oceananigans.defaults.FloatType = FT
        try
            grid = RectilinearGrid(arch, FT; size=(8, 6, 4), halo=(5, 5, 5),
                                   x=(0, 4000), y=(0, 3000), z=(0, 200),
                                   topology=(Bounded, Bounded, Bounded))
            flow = NormalFlowBoundaryCondition(FT(0))
            dense = ValueBoundaryCondition(FT(1.01))
            light = ValueBoundaryCondition(FT(0.96))
            boundary_conditions = (ρu = FieldBoundaryConditions(west=flow, east=flow),
                                   ρv = FieldBoundaryConditions(south=flow, north=flow),
                                   ρᵈ = FieldBoundaryConditions(west=dense, east=light, south=light, north=dense))
            dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(substeps=12))
            model = AtmosphereModel(grid; dynamics, boundary_conditions, tracers=(:c,), timestepper)
            set!(model; θ=300, ρ=FT(1), qᵗ=FT(0.01), c=FT(-2))
            dry = interior(model.dynamics.dry_density)
            vapor = interior(model.moisture_density)
            tracer = interior(model.tracers.c)
            rᵛ = Array(vapor ./ dry)
            rᶜ = Array(tracer ./ dry)

            relative_error(scalar, r) = abs.(Array(scalar ./ dry) ./ r .- 1)
            interior_error(e) = maximum(e[2:end-1, 2:end-1, :])
            tolerance(e) = timestepper == :MultirateInfinitesimalStep ? 50eps(FT) : 4 * interior_error(e) + 50eps(FT)

            for _ in 1:2
                time_step!(model, FT(0.1))
                @test minimum(dry) < FT(0.97)
                @test maximum(dry) > FT(1)
                eᵛ = relative_error(vapor, rᵛ)
                eᶜ = relative_error(tracer, rᶜ)
                @test maximum(eᵛ) < tolerance(eᵛ)
                @test maximum(eᶜ) < tolerance(eᶜ)
            end
        finally
            Oceananigans.defaults.FloatType = old_FT
        end
    end

    # A shortened step must reduce the pressure impulse, even when the imposed
    # thermodynamic boundary jump is independent of the step length (#1296).
    @testset "Short steps at open boundaries [$arch, $FT, $timestepper]" for FT in as_test_float_types(arch),
                                                                             timestepper in (:AcousticRungeKutta3, :MultirateInfinitesimalStep)
        old_FT = Oceananigans.defaults.FloatType
        Oceananigans.defaults.FloatType = FT
        try
            grid = RectilinearGrid(arch, FT; size=(8, 8, 4), halo=(5, 5, 5),
                                   x=(0, 4000), y=(0, 4000), z=(0, 200),
                                   topology=(Bounded, Bounded, Bounded))
            flow = NormalFlowBoundaryCondition(FT(0))
            wall = ValueBoundaryCondition(FT(302))
            boundary_conditions = (ρu = FieldBoundaryConditions(west=flow, east=flow),
                                   ρv = FieldBoundaryConditions(south=flow, north=flow),
                                   ρθ = FieldBoundaryConditions(west=wall, east=wall, south=wall, north=wall))

            function wind_after_step(Δt)
                dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization())
                model = AtmosphereModel(grid; dynamics, timestepper, boundary_conditions)
                set!(model; θ=300, ρ=FT(1), qᵗ=0)
                time_step!(model, FT(Δt))
                return maximum(abs, interior(model.velocities.u)), maximum(abs, interior(model.velocities.v))
            end

            u, v = wind_after_step(0.04)
            u′, v′ = wind_after_step(0.004)
            @test 0 < u′ < u / 5
            @test 0 < v′ < v / 5
        finally
            Oceananigans.defaults.FloatType = old_FT
        end
    end

    #####
    ##### Per-substep open-boundary enforcement (issue #738). Three tests:
    ##### (1) `open_boundary_relaxation` kwarg propagates and is validated;
    ##### (2) the relaxation is a no-op when no side carries an active open BC;
    ##### (3) the outermost open-boundary cell of `ρ` tracks the prescribed
    #####     wall value across the acoustic substeps.
    #####

    @testset "open_boundary_relaxation kwarg propagation [$(arch), $(FT)]" for FT in as_test_float_types(arch)
        old_FT = Oceananigans.defaults.FloatType
        Oceananigans.defaults.FloatType = FT
        grid = RectilinearGrid(arch; size=(4, 4, 8), x=(0, 100), y=(0, 100), z=(0, 1000))

        td_default = SplitExplicitTimeDiscretization()
        @test td_default.open_boundary_relaxation isa FT
        @test td_default.open_boundary_relaxation ≈ FT(0.5)
        acoustic_default = AcousticSubstepper(grid, td_default)
        @test acoustic_default.open_boundary_relaxation ≈ FT(0.5)

        td_custom = SplitExplicitTimeDiscretization(; open_boundary_relaxation = 0.25)
        @test td_custom.open_boundary_relaxation ≈ FT(0.25)
        acoustic_custom = AcousticSubstepper(grid, td_custom)
        @test acoustic_custom.open_boundary_relaxation ≈ FT(0.25)

        # α must lie in (0, 1]: 0 (would disable the relaxation), >1 (would
        # overshoot the prescribed value), and negative values are rejected.
        @test_throws ArgumentError SplitExplicitTimeDiscretization(; open_boundary_relaxation = 0)
        @test_throws ArgumentError SplitExplicitTimeDiscretization(; open_boundary_relaxation = 1.5)
        @test_throws ArgumentError SplitExplicitTimeDiscretization(; open_boundary_relaxation = -0.1)
        Oceananigans.defaults.FloatType = old_FT
    end

    # Without an active open boundary condition the relaxation is skipped: see
    # "NormalFlowBoundaryCondition(nothing) skips relaxation" below. Periodic and walled grids without
    # open boundaries are stepped throughout the compressible tests.

    @testset "Open-boundary relaxation pulls outermost cell toward prescribed ρ, ρθ [$(arch), $(FT)]" for FT in as_test_float_types(arch)
        old_FT = Oceananigans.defaults.FloatType
        Oceananigans.defaults.FloatType = FT

        # Thin column so the hydrostatic ρ_ref variation is small (<1%) compared
        # to the deliberate ρ_wall jump below — keeps the test discriminating.
        # All four lateral sides are bounded + open so both the x- and y-direction
        # relaxation kernels fire and both ρ′ and (ρθ)′ are exercised.
        grid = RectilinearGrid(arch; size=(8, 8, 4), halo=(5, 5, 5),
                               x=(0, 8kilometers), y=(0, 8kilometers), z=(0, 200),
                               topology=(Bounded, Bounded, Bounded))

        dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization();
                                        reference_potential_temperature=300)
        ref = ExnerReferenceState(grid; potential_temperature=FT(300))
        ρ_ref0 = @allowscalar interior(ref.density)[1, 1, 1]

        # Drive the lateral boundaries off the interior state by 5%: a
        # `ValueBoundaryCondition` sets ρ_wall = 1.05·ρ_ref on the open faces,
        # paired with `NormalFlowBoundaryCondition(ρ_wall·U)` / `NormalFlowBoundaryCondition(ρ_wall·V)`
        # for small inflows `U`, `V` on `ρu`, `ρv`. With the per-substep relaxation,
        # the outermost cell of ρ and (ρθ) is pulled toward the wall value each
        # substep; over the cumulative ~`Nτ` substeps per outer step the pull
        # saturates and the cell tracks the wall value closely.
        U       = FT(2)
        V       = FT(2)
        ρ_wall  = FT(1.05 * ρ_ref0)
        ρθ_wall = FT(ρ_wall * 300)
        ρu_val  = FT(ρ_wall * U)
        ρv_val  = FT(ρ_wall * V)
        ρu_bcs = FieldBoundaryConditions(west = NormalFlowBoundaryCondition(ρu_val),
                                         east = NormalFlowBoundaryCondition(ρu_val))
        ρv_bcs = FieldBoundaryConditions(south = NormalFlowBoundaryCondition(ρv_val),
                                         north = NormalFlowBoundaryCondition(ρv_val))
        ρ_bcs  = FieldBoundaryConditions(west  = ValueBoundaryCondition(ρ_wall),
                                         east  = ValueBoundaryCondition(ρ_wall),
                                         south = ValueBoundaryCondition(ρ_wall),
                                         north = ValueBoundaryCondition(ρ_wall))
        ρθ_bcs = FieldBoundaryConditions(west  = ValueBoundaryCondition(ρθ_wall),
                                         east  = ValueBoundaryCondition(ρθ_wall),
                                         south = ValueBoundaryCondition(ρθ_wall),
                                         north = ValueBoundaryCondition(ρθ_wall))
        boundary_conditions = (; ρu = ρu_bcs, ρv = ρv_bcs, ρᵈ = ρ_bcs, ρθ = ρθ_bcs)

        model = AtmosphereModel(grid; advection=WENO(), dynamics,
                                boundary_conditions)
        set!(model; θ=300, u=0, qᵗ=0, ρ=ρ_ref0)

        run!(Simulation(model; Δt=1, stop_iteration=3, verbose=false))
        @test model.clock.iteration == 3
        @test !any(isnan, parent(model.dynamics.dry_density))

        # After the relaxation has fired across ~`Nτ` substeps per outer step,
        # the cumulative pull `1 − (1−α)^Nτ` saturates and the outermost cell of
        # both ρ and (ρθ) should be much closer to the wall value than to the
        # deep interior. We sample the interior bulk at (Nx/2, Ny/2), away from
        # boundary influence in both horizontal directions.
        Nx = size(grid, 1)
        Ny = size(grid, 2)
        ρ_int  = interior(model.dynamics.dry_density)
        ρθ_int = interior(thermodynamic_density(model.formulation))

        ρ_west  = @allowscalar mean(ρ_int[1,    :, :])
        ρ_east  = @allowscalar mean(ρ_int[Nx,   :, :])
        ρ_south = @allowscalar mean(ρ_int[:, 1,    :])
        ρ_north = @allowscalar mean(ρ_int[:, Ny,   :])
        ρ_bulk  = @allowscalar mean(ρ_int[Nx÷2, Ny÷2, :])

        ρθ_west  = @allowscalar mean(ρθ_int[1,    :, :])
        ρθ_east  = @allowscalar mean(ρθ_int[Nx,   :, :])
        ρθ_south = @allowscalar mean(ρθ_int[:, 1,    :])
        ρθ_north = @allowscalar mean(ρθ_int[:, Ny,   :])
        ρθ_bulk  = @allowscalar mean(ρθ_int[Nx÷2, Ny÷2, :])

        # Require the outermost cell to be at least halfway from the bulk to the
        # prescribed wall value — a loose threshold that is comfortably met when
        # the relaxation is firing (cumulative pull > 0.9 in practice) and would
        # not be met if the boundary perturbation propagated only by interior
        # acoustic dynamics over 3 small steps.
        ρ_threshold  = ρ_bulk  + FT(0.5) * (ρ_wall  - ρ_bulk)
        ρθ_threshold = ρθ_bulk + FT(0.5) * (ρθ_wall - ρθ_bulk)

        @test ρ_west  ≥ ρ_threshold
        @test ρ_east  ≥ ρ_threshold
        @test ρ_south ≥ ρ_threshold
        @test ρ_north ≥ ρ_threshold

        @test ρθ_west  ≥ ρθ_threshold
        @test ρθ_east  ≥ ρθ_threshold
        @test ρθ_south ≥ ρθ_threshold
        @test ρθ_north ≥ ρθ_threshold
        Oceananigans.defaults.FloatType = old_FT
    end

    #####
    ##### With moisture the loop's (ρθ)′ is its pressure variable, which holds the moisture content
    ##### besides the perturbation of ρθ, and the end of the stage takes that content off every
    ##### cell. The relaxation target has to hold the same content, or the boundary cell ends
    ##### the stage biased by it. With α = 1 the outermost cell is its target after every substep,
    ##### so it must end the step at the prescribed ρθ to rounding: moist inflow makes the content
    ##### of the boundary cells about 10⁻⁴ of ρθ in unsaturated air, and several times that in
    ##### cloud, where the adjusted partition scales the loop variable as well.
    #####

    @testset "Moist open boundary ends at the prescribed ρθ [$(arch), $(FT), $(label)]" for FT in as_test_float_types(arch),
            (label, cloudy) in (("vapor", false), ("saturation adjustment", true))
        old_FT = Oceananigans.defaults.FloatType
        Oceananigans.defaults.FloatType = FT
        try
            grid = RectilinearGrid(arch; size=(8, 8, 4), halo=(5, 5, 5),
                                   x=(0, 800), y=(0, 800), z=(0, 200),
                                   topology=(Bounded, Bounded, Bounded))

            time_discretization = SplitExplicitTimeDiscretization(; open_boundary_relaxation = 1)
            dynamics = CompressibleDynamics(time_discretization; reference_potential_temperature=300)
            microphysics = cloudy ? SaturationAdjustment(FT; equilibrium = WarmPhaseEquilibrium()) : nothing
            ref = ExnerReferenceState(grid; potential_temperature=FT(300))
            ρ_ref0 = @allowscalar interior(ref.density)[1, 1, 1]

            # Air near 299 K, which the cloudy case saturates: air that is denser, warmer and moister than the interior flows in through the west
            # and south faces and out through the east and north ones.
            U = FT(10)
            qᵗ_interior, qᵗ_wall = cloudy ? (FT(0.026), FT(0.032)) : (FT(0.005), FT(0.015))
            ρᵈ_wall = FT(1.01 * ρ_ref0)
            ρθ_wall = FT(ρᵈ_wall * 286)
            ρqᵗ_wall = ρᵈ_wall * qᵗ_wall
            all_sides(value) = FieldBoundaryConditions(west  = ValueBoundaryCondition(value),
                                                       east  = ValueBoundaryCondition(value),
                                                       south = ValueBoundaryCondition(value),
                                                       north = ValueBoundaryCondition(value))
            ρu_bcs = FieldBoundaryConditions(west = NormalFlowBoundaryCondition(ρᵈ_wall * U),
                                             east = NormalFlowBoundaryCondition(ρᵈ_wall * U))
            ρv_bcs = FieldBoundaryConditions(south = NormalFlowBoundaryCondition(ρᵈ_wall * U),
                                             north = NormalFlowBoundaryCondition(ρᵈ_wall * U))
            boundary_conditions = (; ρu = ρu_bcs, ρv = ρv_bcs, ρᵈ = all_sides(ρᵈ_wall),
                                   ρθ = all_sides(ρθ_wall), ρqᵗ = all_sides(ρqᵗ_wall))

            model = AtmosphereModel(grid; advection=WENO(), dynamics, microphysics, boundary_conditions)
            set!(model; θ=285, u=U, v=U, qᵗ=qᵗ_interior, ρ=ρ_ref0)

            for _ in 1:3
                time_step!(model, FT(0.2))
            end

            if cloudy
                @test minimum(interior(model.microphysical_fields.qˡ)) > 0
            end

            ρθ = Array(interior(thermodynamic_density(model.formulation)))
            ρᵈ = Array(interior(model.dynamics.dry_density))
            relative_error(values, wall) = maximum(abs, values .- wall) / wall
            tolerance = 50 * eps(FT)

            for boundary_cells in (ρθ[1, :, :], ρθ[end, :, :], ρθ[:, 1, :], ρθ[:, end, :])
                @test relative_error(boundary_cells, ρθ_wall) < tolerance
            end

            for boundary_cells in (ρᵈ[1, :, :], ρᵈ[end, :, :], ρᵈ[:, 1, :], ρᵈ[:, end, :])
                @test relative_error(boundary_cells, ρᵈ_wall) < tolerance
            end

            # The interior is not relaxed, so the test is not vacuous.
            @test relative_error(ρθ[4:5, 4:5, :], ρθ_wall) > FT(1e-3)
        finally
            Oceananigans.defaults.FloatType = old_FT
        end
    end

    @testset "Asymmetric wall values: each side tracks its own prescribed ρ [$(arch), $(FT)]" for FT in as_test_float_types(arch)
        old_FT = Oceananigans.defaults.FloatType
        Oceananigans.defaults.FloatType = FT

        # Distinct ρ_wall on each side catches a kernel where east/west or
        # south/north indices are transposed: the symmetric test would still
        # pass under such a swap, but here each outermost cell must be
        # closer to its own prescribed value than to the opposite side's.
        grid = RectilinearGrid(arch; size=(8, 8, 4), halo=(5, 5, 5),
                               x=(0, 8kilometers), y=(0, 8kilometers), z=(0, 200),
                               topology=(Bounded, Bounded, Bounded))

        dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization();
                                        reference_potential_temperature=300)
        ref = ExnerReferenceState(grid; potential_temperature=FT(300))
        ρ_ref0 = @allowscalar interior(ref.density)[1, 1, 1]

        ρ_wall_west  = FT(1.05 * ρ_ref0)
        ρ_wall_east  = FT(0.97 * ρ_ref0)
        ρ_wall_south = FT(1.03 * ρ_ref0)
        ρ_wall_north = FT(0.96 * ρ_ref0)
        U = FT(2); V = FT(2)

        ρu_bcs = FieldBoundaryConditions(west = NormalFlowBoundaryCondition(FT(ρ_wall_west * U)),
                                         east = NormalFlowBoundaryCondition(FT(ρ_wall_east * U)))
        ρv_bcs = FieldBoundaryConditions(south = NormalFlowBoundaryCondition(FT(ρ_wall_south * V)),
                                         north = NormalFlowBoundaryCondition(FT(ρ_wall_north * V)))
        ρ_bcs  = FieldBoundaryConditions(west  = ValueBoundaryCondition(ρ_wall_west),
                                         east  = ValueBoundaryCondition(ρ_wall_east),
                                         south = ValueBoundaryCondition(ρ_wall_south),
                                         north = ValueBoundaryCondition(ρ_wall_north))
        ρθ_bcs = FieldBoundaryConditions(west  = ValueBoundaryCondition(FT(ρ_wall_west  * 300)),
                                         east  = ValueBoundaryCondition(FT(ρ_wall_east  * 300)),
                                         south = ValueBoundaryCondition(FT(ρ_wall_south * 300)),
                                         north = ValueBoundaryCondition(FT(ρ_wall_north * 300)))
        boundary_conditions = (; ρu = ρu_bcs, ρv = ρv_bcs, ρᵈ = ρ_bcs, ρθ = ρθ_bcs)

        model = AtmosphereModel(grid; advection=WENO(), dynamics,
                                boundary_conditions)
        set!(model; θ=300, u=0, qᵗ=0, ρ=ρ_ref0)
        run!(Simulation(model; Δt=1, stop_iteration=3, verbose=false))

        Nx = size(grid, 1); Ny = size(grid, 2)
        ρ_int = interior(model.dynamics.dry_density)
        ρ_west  = @allowscalar mean(ρ_int[1,    :, :])
        ρ_east  = @allowscalar mean(ρ_int[Nx,   :, :])
        ρ_south = @allowscalar mean(ρ_int[:, 1,    :])
        ρ_north = @allowscalar mean(ρ_int[:, Ny,   :])

        # Each side's outermost cell must be closer to its own prescribed wall
        # value than to the opposite side's. An index transposition would flip
        # one or both pairs.
        @test abs(ρ_west  - ρ_wall_west)  < abs(ρ_west  - ρ_wall_east)
        @test abs(ρ_east  - ρ_wall_east)  < abs(ρ_east  - ρ_wall_west)
        @test abs(ρ_south - ρ_wall_south) < abs(ρ_south - ρ_wall_north)
        @test abs(ρ_north - ρ_wall_north) < abs(ρ_north - ρ_wall_south)

        Oceananigans.defaults.FloatType = old_FT
    end

    @testset "Relaxation factor α controls pull strength [$(arch), $(FT)]" for FT in as_test_float_types(arch)
        old_FT = Oceananigans.defaults.FloatType
        Oceananigans.defaults.FloatType = FT

        # Two identical models differing only in α. With cumulative pull
        # 1 − (1−α)^Nτ saturating monotonically in α, the high-α run must
        # track ρ_wall more tightly than the low-α run. Catches bugs where
        # α is ignored or hard-coded downstream.
        function build_α_model(α)
            grid = RectilinearGrid(arch; size=(8, 8, 4), halo=(5, 5, 5),
                                   x=(0, 8kilometers), y=(0, 8kilometers), z=(0, 200),
                                   topology=(Bounded, Periodic, Bounded))
            td = SplitExplicitTimeDiscretization(; open_boundary_relaxation = FT(α))
            dynamics = CompressibleDynamics(td; reference_potential_temperature=300)
            ref = ExnerReferenceState(grid; potential_temperature=FT(300))
            ρ_ref0 = @allowscalar interior(ref.density)[1, 1, 1]
            ρ_wall = FT(1.05 * ρ_ref0)
            ρu_val = FT(ρ_wall * 2)
            ρu_bcs = FieldBoundaryConditions(west = NormalFlowBoundaryCondition(ρu_val),
                                             east = NormalFlowBoundaryCondition(ρu_val))
            ρ_bcs  = FieldBoundaryConditions(west = ValueBoundaryCondition(ρ_wall),
                                             east = ValueBoundaryCondition(ρ_wall))
            ρθ_bcs = FieldBoundaryConditions(west = ValueBoundaryCondition(FT(ρ_wall * 300)),
                                             east = ValueBoundaryCondition(FT(ρ_wall * 300)))
            boundary_conditions = (; ρu = ρu_bcs, ρᵈ = ρ_bcs, ρθ = ρθ_bcs)
            model = AtmosphereModel(grid; advection=WENO(), dynamics,
                                    boundary_conditions)
            set!(model; θ=300, u=0, qᵗ=0, ρ=ρ_ref0)
            run!(Simulation(model; Δt=1, stop_iteration=3, verbose=false))
            return model, ρ_wall
        end

        model_low,  ρ_wall = build_α_model(0.05)
        model_high, _      = build_α_model(1.0)

        ρ_west_low  = @allowscalar mean(interior(model_low.dynamics.dry_density)[1, :, :])
        ρ_west_high = @allowscalar mean(interior(model_high.dynamics.dry_density)[1, :, :])

        @test abs(ρ_west_high - ρ_wall) < abs(ρ_west_low - ρ_wall)
        Oceananigans.defaults.FloatType = old_FT
    end

    @testset "NormalFlowBoundaryCondition(nothing) skips relaxation [$(arch), $(FT)]" for FT in as_test_float_types(arch)
        old_FT = Oceananigans.defaults.FloatType
        Oceananigans.defaults.FloatType = FT

        # `is_active_open_bc` excludes `NormalFlowBoundaryCondition(nothing)` via its
        # `!(bc.condition isa Nothing)` clause. Verify the kernel is not
        # invoked in that case by setting ρ's `ValueBoundaryCondition` to a
        # value the relaxation would visibly track if it fired, and checking
        # the outermost cell stays near the initial state instead.
        grid = RectilinearGrid(arch; size=(8, 8, 4), halo=(5, 5, 5),
                               x=(0, 8kilometers), y=(0, 8kilometers), z=(0, 200),
                               topology=(Bounded, Periodic, Bounded))

        dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization();
                                        reference_potential_temperature=300)
        ref = ExnerReferenceState(grid; potential_temperature=FT(300))
        ρ_ref0 = @allowscalar interior(ref.density)[1, 1, 1]
        ρ_wall = FT(1.05 * ρ_ref0)

        ρu_bcs = FieldBoundaryConditions(west = NormalFlowBoundaryCondition(nothing),
                                         east = NormalFlowBoundaryCondition(nothing))
        ρ_bcs  = FieldBoundaryConditions(west = ValueBoundaryCondition(ρ_wall),
                                         east = ValueBoundaryCondition(ρ_wall))
        ρθ_bcs = FieldBoundaryConditions(west = ValueBoundaryCondition(FT(ρ_wall * 300)),
                                         east = ValueBoundaryCondition(FT(ρ_wall * 300)))
        boundary_conditions = (; ρu = ρu_bcs, ρᵈ = ρ_bcs, ρθ = ρθ_bcs)

        model = AtmosphereModel(grid; advection=WENO(), dynamics,
                                boundary_conditions)
        @test isnothing(model.timestepper.substepper.boundary_density_increments)
        set!(model; θ=300, u=0, qᵗ=0, ρ=ρ_ref0)
        run!(Simulation(model; Δt=1, stop_iteration=3, verbose=false))

        Nx = size(grid, 1)
        ρ_int = interior(model.dynamics.dry_density)
        ρ_west = @allowscalar mean(ρ_int[1,  :, :])
        ρ_east = @allowscalar mean(ρ_int[Nx, :, :])

        # Outermost cell must stay closer to the initial state than to ρ_wall;
        # if the relaxation fired despite the Nothing condition, the cells
        # would be pulled toward ρ_wall.
        @test abs(ρ_west - ρ_ref0) < abs(ρ_west - ρ_wall)
        @test abs(ρ_east - ρ_ref0) < abs(ρ_east - ρ_wall)
        Oceananigans.defaults.FloatType = old_FT
    end


    #####
    ##### The time-averaged velocity of a bounded grid has a face on either side of the domain. The
    ##### stage start must zero the sums of all of them, and the stage end turn every one into the
    ##### velocity of the momentum the loop moved mass with: at an open face the prescribed one.
    #####

    @testset "Stage start and end visit the east, north and top faces [$(arch), $(FT)]" for FT in as_test_float_types(arch)
        old_FT = Oceananigans.defaults.FloatType
        Oceananigans.defaults.FloatType = FT
        try
            model = open_boundary_momentum_model(arch, FT, NoDivergenceDamping())
            substepper = model.timestepper.substepper
            ū = substepper.time_averaged_velocities
            U = prognostic_fields(model)
            prepare_acoustic_cache!(substepper, model)

            foreach(u -> fill!(u, -91), ū)
            initialize_stage_perturbations!(substepper, model, U, 0)
            @test all(u -> all(iszero, Array(interior(u))), ū)

            finalize_time_averaged_velocity!(substepper, model, 1, U)
            ρᵈ = Array(interior(model.dynamics.dry_density))
            @test Array(interior(ū.u))[end, :, :] ≈ 3 ./ ρᵈ[end, :, :]
            @test Array(interior(ū.v))[:, end, :] ≈ 5 ./ ρᵈ[:, end, :]
            @test Array(interior(ū.u))[1, :, :] ≈ 2 ./ ρᵈ[1, :, :]
            @test Array(interior(ū.v))[:, 1, :] ≈ 4 ./ ρᵈ[:, 1, :]
            @test all(iszero, Array(interior(ū.w))[:, :, end])
        finally
            Oceananigans.defaults.FloatType = old_FT
        end
    end

    #####
    ##### A uniform flow of cloudy air through a channel with open ends is mirror-symmetric: reversing the
    ##### flow mirrors the solution. The east face is no different from the west one, both for the
    ##### velocity that transports the scalars and for the moisture content that the end of every stage
    ##### takes off the thermodynamic density with the flux of the loop.
    #####

    @testset "Open channel flow is mirror-symmetric [$(arch), $(FT)]" for FT in as_test_float_types(arch)
        old_FT = Oceananigans.defaults.FloatType
        Oceananigans.defaults.FloatType = FT
        try
            function open_channel(U)
                grid = RectilinearGrid(arch, FT; size=(8, 6), halo=(5, 5), x=(0, 8kilometers), z=(0, 3kilometers),
                                       topology=(Bounded, Flat, Bounded))
                ρ₀ = FT(1.1)
                ρu = FieldBoundaryConditions(west = NormalFlowBoundaryCondition(ρ₀ * U),
                                             east = NormalFlowBoundaryCondition(ρ₀ * U))
                dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); standard_pressure=1e5)
                microphysics = SaturationAdjustment(FT; equilibrium = WarmPhaseEquilibrium())
                model = AtmosphereModel(grid; dynamics, microphysics, boundary_conditions = (; ρu))
                set!(model; ρᵈ = ρ₀, ρθ = ρ₀ * 285, ρqᵉ = FT(0.02), u = U)
                foreach(_ -> time_step!(model, 2), 1:2)
                return model
            end

            eastward, westward = open_channel(FT(10)), open_channel(FT(-10))
            @test @allowscalar eastward.timestepper.substepper.fixed_composition_sensitivity[1, 1, 1] > 1

            mirrored(f) = reverse(Array(interior(f)); dims=1)
            ū(model) = model.timestepper.substepper.time_averaged_velocities.u
            ρθ(model) = thermodynamic_density(model.formulation)
            @test Array(interior(ū(eastward))) ≈ -mirrored(ū(westward)) rtol=sqrt(eps(FT))
            @test Array(interior(ρθ(eastward))) ≈ mirrored(ρθ(westward)) rtol=sqrt(eps(FT))
        finally
            Oceananigans.defaults.FloatType = old_FT
        end
    end

end

# Prescribe the accumulated mass changes directly to isolate the scalar update from
# P3 sources and sinks. Two open sides meet at one corner and the other two are closed.
@testset "Open walls carry all P3 moments" begin
    FT = Oceananigans.defaults.FloatType
    grid = RectilinearGrid(default_arch, FT; size=(8, 6, 4), halo=(5, 5, 5),
                           x=(0, 4000), y=(0, 3000), z=(0, 200),
                           topology=(Bounded, Bounded, Bounded))
    flow = NormalFlowBoundaryCondition(FT(0))
    boundary_conditions = (ρu = FieldBoundaryConditions(west=flow),
                           ρv = FieldBoundaryConditions(north=flow))
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization())
    microphysics = PredictedParticlePropertiesMicrophysics(FT)
    model = AtmosphereModel(grid; dynamics, boundary_conditions, microphysics)
    δρ = model.timestepper.substepper.boundary_density_increments
    interior(δρ.west) .= FT(1//4)
    interior(δρ.north) .= FT(-1//8)
    dry = ones(FT, size(grid))
    dry[1, :, :] .+= FT(1//4)
    dry[:, end, :] .-= FT(1//8)
    set!(model.dynamics.dry_density, dry)

    prognostic = prognostic_fields(model)
    moments = (:ρqᶜˡ, :ρqʳ, :ρnʳ, :ρqⁱ, :ρnⁱ, :ρqᶠ, :ρbᶠ, :ρqʷⁱ)
    for (n, name) in enumerate(moments)
        interior(prognostic[name]) .= FT(n)
    end
    rescale_boundary_scalars!(δρ, model, prognostic, scalar_prognostic_names(model))
    for (n, name) in enumerate(moments)
        @test Array(interior(prognostic[name])) == n .* dry
    end
end
