include(joinpath(@__DIR__, "setup.jl"))

using Test

using Breeze
using Breeze.AtmosphereModels: AtmosphereModels, condensate_liquid_fraction, microphysical_velocities,
                               sedimentation_velocity
using Breeze.Thermodynamics: MoistureMassFractions, LiquidIcePotentialTemperatureState
using Breeze.Utils: ApproximateDivision, divide, safe_divide, @withmath
using Breeze.Microphysics.PredictedParticleProperties: AerosolActivation,
                                                       AerosolMode,
                                                       FastArithmetic,
                                                       ComputedSpecificQuantities,
                                                       IEEEArithmetic,
                                                       PredictedParticlePropertiesMicrophysics,
                                                       StoredSpecificQuantities,
                                                       fastmath_architecture,
                                                       fastmath_device,
                                                       p3_grid_state_and_rime,
                                                       p3_kernel_architecture,
                                                       tendency_specific_quantities
using Breeze.ParcelModels: step_parcel_state!
using GPUArraysCore: @allowscalar

using Oceananigans: Bounded, CPU, GPU, Center, CenterField, Face, Field, Flat, GridFittedBottom,
                     ImmersedBoundaryGrid, RectilinearGrid, WENO, compute!, set!, time_step!
using Oceananigans.Architectures: on_architecture
using Oceananigans.BoundaryConditions: ImpenetrableBoundaryCondition
using Oceananigans.Fields: interior, location
using Oceananigans.Operators: ℑzᵃᵃᶠ
using Oceananigans.TimeSteppers: update_state!

# Stand-in for a KernelAbstractions backend with a fast-math option (CUDA.jl's `CUDABackend`).
struct FastMathCapableDevice
    prefer_blocks :: Bool
    always_inline :: Bool
    fastmath :: Bool
end

@testset "P3 atmosphere integration" begin
    @testset "Hallett–Mossop surface temperature follows the immersed bottom" begin
        FT = Float64
        underlying_grid = RectilinearGrid(default_arch, FT;
                                          size = (2, 1, 4),
                                          x = (0, 2), y = (0, 1), z = (0, 4))
        bottom_height = on_architecture(default_arch, reshape(FT[0, 2], 2, 1))
        grid = ImmersedBoundaryGrid(underlying_grid,
                                    GridFittedBottom(bottom_height))
        temperature = CenterField(grid)
        surface_temperature = Field{Center, Center, Nothing}(grid)
        set!(temperature, (x, y, z) -> FT(270) + z)

        Breeze.Microphysics.PredictedParticleProperties.compute_p3_surface_temperature!(
            surface_temperature, temperature, grid)

        @test vec(Array(interior(surface_temperature))) ≈ FT[270.5, 272.5]
    end

    @testset "Density reconciliation distinguishes specific inputs and preserved densities" begin
        p3 = PredictedParticlePropertiesMicrophysics(Float64)
        CE = Breeze.CompressibleEquations
        specific_input_names = (:qᶜˡ, :qᶠ, :nⁱ)
        density_weighted_input_names =
            CE.density_weighted_specific_input_names(specific_input_names)

        @test density_weighted_input_names == (:ρqᶜˡ, :ρqᶠ, :ρnⁱ)
        @test CE.specific_input_condensate_names(p3, density_weighted_input_names) ==
              (:ρqᶜˡ,)
        @test CE.preserved_condensate_density_names(p3, density_weighted_input_names) ==
              (:ρqʳ, :ρqⁱ, :ρqʷⁱ)
    end

    @testset "P3 contributes only physical condensate mass to total density" begin
        p3 = PredictedParticlePropertiesMicrophysics(Float64)
        condensate_names = (:ρqᶜˡ, :ρqʳ, :ρqⁱ, :ρqʷⁱ)

        @test AtmosphereModels.condensate_field_names(p3) == condensate_names

        grid = RectilinearGrid(CPU(), Float64; size = (1, 1, 1), extent = (1, 1, 1))
        dry_density = CenterField(grid)
        vapor_density = CenterField(grid)
        μ = AtmosphereModels.materialize_microphysical_fields(p3, grid, NamedTuple())

        set!(dry_density, 1.0)
        set!(vapor_density, 0.01)
        set!(μ.ρqᶜˡ, 0.001)
        set!(μ.ρqʳ, 0.002)
        set!(μ.ρqⁱ, 0.003)
        set!(μ.ρqʷⁱ, 0.004)

        expected_density = 1.02
        density = AtmosphereModels.total_density(1, 1, 1, dry_density, p3,
                                                  vapor_density, μ)
        @test density ≈ expected_density

        # These moments and properties are not independent material masses. In
        # particular, rime mass is already included in total ice mass. `ρnᶜˡ` and `ρnᵃ`
    # are absent in the prescribed-Nᶜˡ path, so they cannot be set here.
        set!(μ.ρnʳ, 2e12)
        set!(μ.ρnⁱ, 3e12)
        set!(μ.ρqᶠ, 0.5)
        set!(μ.ρbᶠ, 0.6)

        density_with_nonmass_moments =
            AtmosphereModels.total_density(1, 1, 1, dry_density, p3,
                                           vapor_density, μ)
        @test density_with_nonmass_moments ≈ expected_density
    end

    @testset "P3 tendencies and fall speeds follow the current RK-stage state" begin
        FT = Float64
        grid = RectilinearGrid(default_arch, FT; size = (2, 2, 2),
                               extent = (100, 100, 100))
        constants = ThermodynamicConstants(FT)
        reference_state = ReferenceState(grid, constants;
                                         base_pressure = FT(101325),
                                         potential_temperature = FT(285))
        dynamics = AnelasticDynamics(reference_state)
        p3 = PredictedParticlePropertiesMicrophysics(FT)
        model = AtmosphereModel(grid; dynamics, thermodynamic_constants = constants,
                                microphysics = p3)

        set!(model; θ = FT(285), qᵛ = FT(0.01), qᶜˡ = FT(0.003),
             enforce_mass_conservation = false)

        # Fall speeds live at z-Faces: index k is the bottom face of cell k, and the top
        # face (k = Nz+1) is held at zero by the impenetrable top boundary condition so
        # nothing sediments in from above the model top.
        Nz = size(grid, 3)

        # `set!` ends in `update_state!(model; compute_tendencies=false)`, so the fall
        # speeds have to be established by `update_microphysical_auxiliaries!` rather than
        # during tendency assembly. Diagnosing them at tendency time instead left them
        # zero here, one time level behind every other microphysical auxiliary.
        fall_speed_after_set = Array(interior(model.microphysical_fields.wᶜˡ, :, :, 1:Nz))
        @test all(fall_speed_after_set .< 0)

        update_state!(model)

        # `update_state!` is idempotent, so computing tendencies must not move them.
        @test Array(interior(model.microphysical_fields.wᶜˡ, :, :, 1:Nz)) == fall_speed_after_set

        # `ρqʳ = 0` here, so nothing sediments or advects and `Gⁿ.ρqʳ` is the
        # microphysics source alone.
        first_fall_speed = Array(interior(model.microphysical_fields.wᶜˡ, :, :, 1:Nz))
        first_rain_source = Array(interior(model.timestepper.Gⁿ.ρqʳ))
        @test all(Array(interior(model.microphysical_fields.ρqʳ)) .== 0)
        @test all(first_fall_speed .< 0)
        @test all(Array(interior(model.microphysical_fields.wᶜˡ, :, :, Nz+1:Nz+1)) .== 0)
        @test any(first_rain_source .> 0)

        set!(model; qᶜˡ = FT(0.006), enforce_mass_conservation = false)
        update_state!(model)

        second_fall_speed = Array(interior(model.microphysical_fields.wᶜˡ, :, :, 1:Nz))
        second_rain_source = Array(interior(model.timestepper.Gⁿ.ρqʳ))
        @test second_fall_speed != first_fall_speed
        @test second_rain_source != first_rain_source
    end

@testset "P3 numbers without mass decay to zero for any time step [$FT]" for FT in test_float_types()
    # Rain and ice number with no mass, in dry air: the only process acting is the
    # relaxation of each number towards its bound, which is zero without mass. Advanced
    # explicitly over τ = sink_limiting_timescale it overshoots through zero for Δt > τ
    # and is unstable for Δt ≳ 2.5 τ under Wicker–Skamarock RK3. Advanced implicitly over
    # each stage, the number stays positive and decays for any Δt.
    grid = RectilinearGrid(default_arch, FT; size = (6, 6, 6), halo = (5, 5, 5),
                           x = (0, 6e3), y = (0, 6e3), z = (0, 6e3))
    p3 = PredictedParticlePropertiesMicrophysics(FT; negative_moisture_correction = nothing)
    τ = p3.process_rates.sink_limiting_timescale

    compressible = CompressibleDynamics(SplitExplicitTimeDiscretization();
                                        reference_potential_temperature = 300)

    for (dynamics, Δt) in ((compressible, 5), (compressible, 45), (nothing, 45))
        model = if isnothing(dynamics)
            constants = ThermodynamicConstants(FT)
            reference_state = ReferenceState(grid, constants; base_pressure = FT(101325),
                                             potential_temperature = FT(300))
            AtmosphereModel(grid; dynamics = AnelasticDynamics(reference_state),
                            thermodynamic_constants = constants, microphysics = p3)
        else
            # Wicker–Skamarock RK3, whose last stage restarts from the step-start state (below)
            AtmosphereModel(grid; advection = WENO(), dynamics, microphysics = p3,
                            timestepper = :AcousticRungeKutta3)
        end

        if isnothing(dynamics)
            set!(model; θ = FT(300), qᵛ = FT(1e-4), enforce_mass_conservation = false)
        else
            set!(model; θ = 300, u = 0, qᵗ = FT(1e-4), ρ = model.dynamics.reference_state.density)
        end

        μ = model.microphysical_fields
        fill!(parent(μ.ρnʳ), 1)
        fill!(parent(μ.ρnⁱ), 1000)
        update_state!(model)

        time_step!(model, Δt)
        time_step!(model, Δt)

        ρnʳ₁ = Array(interior(μ.ρnʳ))
        ρnⁱ₁ = Array(interior(μ.ρnⁱ))
        time_step!(model, Δt)
        ρnʳ₂ = Array(interior(μ.ρnʳ))
        ρnⁱ₂ = Array(interior(μ.ρnⁱ))

        @test all(ρnʳ₂ .> 0)
        @test all(ρnⁱ₂ .> 0)

        # No overshoot, over steps shorter and longer than τ. The compressible stepper
        # restarts its last stage from the step-start state, so the decay over a step is
        # exactly backward Euler over Δt.
        @test Δt < τ || Δt > 2.5τ
        if !isnothing(dynamics)
            decay = FT(τ / (τ + Δt))
            @test all(isapprox.(ρnʳ₂ ./ ρnʳ₁, decay; rtol = 1e-3))
            @test all(isapprox.(ρnⁱ₂ ./ ρnⁱ₁, decay; rtol = 1e-3))
        else
            @test all(ρnʳ₂ .< ρnʳ₁)
            @test all(ρnⁱ₂ .< ρnⁱ₁)
        end
    end
end

@testset "P3 has no droplet-number state in the prescribed-Nᶜˡ path" begin
        # In the prescribed-Nᶜˡ path the droplet number is the scheme parameter at every
        # microphysics call, so it is not a state variable. Carrying `ρnᶜˡ`
        # anyway meant `compute_tendencies!` integrated the transport of `μ.nᶜˡ`, which
        # held that constant rather than `ρnᶜˡ / ρ`, so the field drifted with nothing to
        # restore it and diagnostics reported the drift.
        FT = Float64
        grid = RectilinearGrid(default_arch, FT; size = (2, 2, 2),
                               extent = (100, 100, 100))
        constants = ThermodynamicConstants(FT)
        reference_state = ReferenceState(grid, constants;
                                         base_pressure = FT(101325),
                                         potential_temperature = FT(285))
        dynamics = AnelasticDynamics(reference_state)

        prescribed = PredictedParticlePropertiesMicrophysics(FT)
        @test isnothing(prescribed.aerosol)
        @test :ρnᶜˡ ∉ AtmosphereModels.prognostic_field_names(prescribed)
        @test :ρnᵃ ∉ AtmosphereModels.prognostic_field_names(prescribed)
        @test :nᶜˡ ∉ AtmosphereModels.settable_specific_microphysical_names(prescribed)

        model = AtmosphereModel(grid; dynamics, thermodynamic_constants = constants,
                                microphysics = prescribed)
        μ = model.microphysical_fields
        cpu(field) = Array(interior(field))
        density() = cpu(AtmosphereModels.total_density(model.dynamics))

        # No droplet-number state is allocated or advected. The public diagnostic
        # still reports the prescribed volumetric number as a lazy constant field.
        for name in (:ρnᶜˡ, :nᶜˡ, :ρnᵃ, :nᵃ)
            @test !haskey(μ, name)
        end
        @test !hasproperty(model.timestepper.Gⁿ, :ρnᶜˡ)
        @test number_concentration(model, :cloud_liquid) !== nothing
        cloud_number_field = number_concentration_field(model, :cloud_liquid)
        compute!(cloud_number_field)
        @test all(≈(prescribed.cloud.number_concentration),
                  Array(interior(cloud_number_field)))

        set!(model; θ = FT(285), qᵛ = FT(0.01), qᶜˡ = FT(0.003),
             enforce_mass_conservation = false)
        update_state!(model)
        time_step!(model, FT(1))

        # The rates still see the prescribed parameter, so cloud processes are active.
        @test any(Array(interior(μ.ρqʳ)) .> 0)

        # With aerosol activation, the advected diagnostic must satisfy nᶜˡ = ρnᶜˡ / ρ.
        prognostic = PredictedParticlePropertiesMicrophysics(FT;
            aerosol = AerosolActivation(AerosolMode(FT)))
        @test :ρnᶜˡ ∈ AtmosphereModels.prognostic_field_names(prognostic)

        aerosol_model = AtmosphereModel(grid; dynamics,
                                        thermodynamic_constants = constants,
                                        microphysics = prognostic)
        μₐ = aerosol_model.microphysical_fields
        droplet_number = FT(5e8)
        set!(aerosol_model; θ = FT(285), qᵛ = FT(0.01), qᶜˡ = FT(0.003),
             nᶜˡ = droplet_number, enforce_mass_conservation = false)
        update_state!(aerosol_model)

        ρₐ = Array(interior(AtmosphereModels.total_density(aerosol_model.dynamics)))
        @test Array(interior(μₐ.nᶜˡ)) ≈ Array(interior(μₐ.ρnᶜˡ)) ./ ρₐ
        @test all(≈(droplet_number), Array(interior(μₐ.nᶜˡ)))
        @test number_concentration(aerosol_model, :cloud_liquid) === μₐ.ρnᶜˡ

        # Rime mass with no rime volume, or exceeding the dry ice mass, is not a
        # representable P3 state. The process rates see a consistent rime state, but it is
        # never written back: the prognostics keep what transport and the tendencies gave
        # them, and the advected specific fields are their raw ratios, so transport stays
        # consistent with the prognostics.
        set!(model; qⁱ = FT(0.002), qᶠ = FT(0.0005), enforce_mass_conservation = false)
        ρqᶠ_before = cpu(μ.ρqᶠ)
        update_state!(model)

        ρ = density()
        @test cpu(μ.ρqᶠ) == ρqᶠ_before
        @test all(>(0), cpu(μ.ρqᶠ))
        @test cpu(μ.qᶠ) ≈ cpu(μ.ρqᶠ) ./ ρ
        @test cpu(μ.bᶠ) ≈ cpu(μ.ρbᶠ) ./ ρ

        rime_density = FT(400)
        dry_ice = FT(1e-4)
        excess_rime = FT(1e-3)
        set!(model; qⁱ = dry_ice, qᶠ = excess_rime, bᶠ = excess_rime / rime_density,
             enforce_mass_conservation = false)
        density_before = density()
        ρqᶠ_before = cpu(μ.ρqᶠ)
        update_state!(model)

        ρ = density()
        @test ρ ≈ density_before
        @test cpu(μ.ρqᶠ) == ρqᶠ_before
        @test cpu(μ.qᶠ) ≈ cpu(μ.ρqᶠ) ./ ρ
        @test cpu(μ.bᶠ) ≈ cpu(μ.ρbᶠ) ./ ρ

        # What the rates see is the consistent state: rime capped at the dry ice mass.
        ℳ = @allowscalar AtmosphereModels.grid_microphysical_state(1, 1, 1, model.grid, model.microphysics,
                                                                   μ, ρ[1, 1, 1], nothing,
                                                                   model.velocities)
        @test ℳ.qᶠ ≈ dry_ice
    end

    @testset "P3 parcel substeps write back a consistent rime state" begin
        FT = Float64
        # The parcel state lives on the host and reads the environment through `interpolate`,
        # so parcel models run on the CPU regardless of the test architecture.
        grid = RectilinearGrid(CPU(), FT;
                               size = 4,
                               z = (0, 1000),
                               topology = (Flat, Flat, Bounded))
        p3 = PredictedParticlePropertiesMicrophysics(FT)
        model = AtmosphereModel(grid; dynamics = ParcelDynamics(FT), microphysics = p3)

        temperature_profile(z) = FT(285)
        pressure_profile(z) = FT(1e5) * exp(-z / FT(8000))
        density_profile(z) = pressure_profile(z) / (FT(287) * temperature_profile(z))
        set!(model; T = temperature_profile, p = pressure_profile, ρ = density_profile,
             qᵗ = FT(0.01), z = FT(0), w = FT(0))

        state = model.dynamics.state
        ρ = state.ρ
        dry_ice = FT(1e-4)
        excess_rime = FT(2e-4)
        rime_density = FT(400)
        state.μ = merge(state.μ,
                        (; ρqⁱ = ρ * dry_ice,
                           ρnⁱ = ρ * FT(1e5),
                           ρqᶠ = ρ * excess_rime,
                           ρbᶠ = ρ * excess_rime / rime_density))

        step_parcel_state!(model, FT(0))

        @test state.μ.ρqᶠ / state.ρ ≈ dry_ice
        @test state.μ.ρbᶠ / state.ρ ≈ dry_ice / rime_density
    end

    @testset "P3 surface precipitation boundary condition" begin
        FT = Float64
        Nz = 4

        function rain_model(precipitation_boundary_condition)
            grid = RectilinearGrid(default_arch, FT; size = (2, 2, Nz),
                                   extent = (100, 100, 200))
            constants = ThermodynamicConstants(FT)
            reference_state = ReferenceState(grid, constants;
                                             base_pressure = FT(101325),
                                             potential_temperature = FT(285))
            dynamics = AnelasticDynamics(reference_state)
            p3 = PredictedParticlePropertiesMicrophysics(FT; precipitation_boundary_condition)
            model = AtmosphereModel(grid; dynamics, thermodynamic_constants = constants,
                                    microphysics = p3)
            set!(model; θ = FT(285), qᵛ = FT(0.01), qʳ = FT(1e-3), nʳ = FT(1e6),
                 enforce_mass_conservation = false)
            update_state!(model)
            return model
        end

        total_water(μ, model) = sum(Array(interior(model.moisture_density))) +
                               sum(Array(interior(μ.ρqᶜˡ))) +
                               sum(Array(interior(μ.ρqʳ))) +
                               sum(Array(interior(μ.ρqⁱ))) +
                               sum(Array(interior(μ.ρqʷⁱ)))

        open_model = rain_model(nothing)
        closed_model = rain_model(ImpenetrableBoundaryCondition())

        open_bottom = Array(interior(open_model.microphysical_fields.wʳ, :, :, 1:1))
        closed_bottom = Array(interior(closed_model.microphysical_fields.wʳ, :, :, 1:1))

        # Open surface: rain falls out through the bottom face. Impenetrable: it cannot.
        @test all(open_bottom .< 0)
        @test all(closed_bottom .== 0)

        # Neither boundary condition may admit precipitation through the model top.
        for model in (open_model, closed_model)
            @test all(Array(interior(model.microphysical_fields.wʳ, :, :, Nz+1:Nz+1)) .== 0)
        end

        # With periodic sides, a zero top face and an impenetrable surface, the domain is
        # closed: total water must be conserved to round-off. The open surface must lose it.
        Δt = FT(1)
        closed_before = total_water(closed_model.microphysical_fields, closed_model)
        open_before = total_water(open_model.microphysical_fields, open_model)
        time_step!(closed_model, Δt)
        time_step!(open_model, Δt)
        closed_after = total_water(closed_model.microphysical_fields, closed_model)
        open_after = total_water(open_model.microphysical_fields, open_model)

        @test closed_after ≈ closed_before rtol = 1e-12
        @test open_after < open_before

        # P3 produces rain on its first RK step, and the cloud -> rain conversion conserves
        # water: this needs the closed domain, where nothing sediments out. Before the first
        # time step the stage interval is not known, so the first step is taken by a model that
        # has not been stepped yet (of the same type as `closed_model`, so nothing compiles).
        cloudy_model = rain_model(ImpenetrableBoundaryCondition())
        set!(cloudy_model; θ = FT(285), qᵛ = FT(0.01), qᶜˡ = FT(0.003), qʳ = 0, nʳ = 0,
             enforce_mass_conservation = false)
        @test all(Array(interior(cloudy_model.microphysical_fields.ρqʳ)) .== 0)
        cloud_before = total_water(cloudy_model.microphysical_fields, cloudy_model)
        time_step!(cloudy_model, FT(0.01))
        @test any(Array(interior(cloudy_model.microphysical_fields.ρqʳ)) .> 0)
        @test total_water(cloudy_model.microphysical_fields, cloudy_model) ≈ cloud_before rtol = 1e-12
    end

    @testset "P3 repairs negative densities left by advection" begin
        FT = Float64
        grid = RectilinearGrid(default_arch, FT; size = (1, 1, 1),
                               extent = (100, 100, 100))
        constants = ThermodynamicConstants(FT)
        reference_state = ReferenceState(grid, constants;
                                         base_pressure = FT(101325),
                                         potential_temperature = FT(285))
        dynamics = AnelasticDynamics(reference_state)
        # The repair is opt-in: P3's process tendencies are sign-preserving over each stage,
        # and a repair that overwrites the prognostics between stages breaks multistage
        # time integration.
        @test isnothing(AtmosphereModels.negative_moisture_correction(PredictedParticlePropertiesMicrophysics(FT)))

        p3 = PredictedParticlePropertiesMicrophysics(FT; negative_moisture_correction = AtmosphereModels.SpeciesBorrowing())
        model = AtmosphereModel(grid; dynamics, thermodynamic_constants = constants,
                                microphysics = p3)
        μ = model.microphysical_fields

        @test AtmosphereModels.negative_moisture_correction(p3) isa AtmosphereModels.SpeciesBorrowing
        @test AtmosphereModels.correction_moisture_fields(p3, μ) ===
              (μ.ρqʷⁱ, μ.ρqⁱ, μ.ρqʳ, μ.ρqᶜˡ)

        # Non-mass moments are clamped, never borrowed against. Supersaturation is
        # excluded because subsaturation is legitimately negative, and `ρnᶜˡ` is absent
        # in this path so there is nothing to repair.
        clamped = AtmosphereModels.correction_number_fields(p3, μ)
        @test clamped === (μ.ρnʳ, μ.ρnⁱ, μ.ρqᶠ, μ.ρbᶠ)

        @test AtmosphereModels.correction_number_mass_pairs(p3, μ) ===
              ((μ.ρnʳ, μ.ρqʳ), (μ.ρnⁱ, μ.ρqⁱ), (μ.ρqᶠ, μ.ρqⁱ), (μ.ρbᶠ, μ.ρqⁱ))

        total_water(μ) = sum(Array(interior(model.moisture_density))) +
                         sum(Array(interior(μ.ρqᶜˡ))) +
                         sum(Array(interior(μ.ρqʳ))) +
                         sum(Array(interior(μ.ρqⁱ))) +
                         sum(Array(interior(μ.ρqʷⁱ)))

        only_value(field) = only(Array(interior(field)))

        # Negative cloud liquid borrows from vapor; negative ice borrows from rain.
        set!(model.moisture_density, FT(1e-2))
        set!(μ.ρqᶜˡ, FT(-1e-4))
        set!(μ.ρqʳ, FT(5e-4))
        set!(μ.ρqⁱ, FT(-2e-4))
        set!(μ.ρqʷⁱ, 0)
        water_before = total_water(μ)
        AtmosphereModels.fix_negative_moisture!(model)

        # Borrowing zeroes the deficit up to the round-off of the ρ-weighting.
        @test only_value(μ.ρqᶜˡ) ≈ 0 atol = 1e-18
        @test only_value(μ.ρqⁱ) ≈ 0 atol = 1e-18
        @test only_value(μ.ρqʳ) ≈ FT(3e-4)
        @test only_value(model.moisture_density) ≈ FT(1e-2) - FT(1e-4)
        @test total_water(μ) ≈ water_before rtol = 1e-12

        # A deficit passes an empty immediate donor and reaches available water farther
        # down the chain.
        set!(μ.ρqʳ, 0)
        set!(μ.ρqⁱ, FT(-2e-4))
        water_before = total_water(μ)
        vapor_before = only_value(model.moisture_density)
        AtmosphereModels.fix_negative_moisture!(model)
        @test only_value(μ.ρqⁱ) ≈ 0 atol = 1e-18
        @test only_value(model.moisture_density) ≈ vapor_before - FT(2e-4)
        @test total_water(μ) ≈ water_before rtol = 1e-12

        # Numbers and rime properties orphaned by a vanished ice mass are zeroed, and
        # negative moments are clamped.
        set!(μ.ρqⁱ, 0)
        set!(μ.ρnⁱ, FT(1e5))
        set!(μ.ρqᶠ, FT(1e-5))
        set!(μ.ρbᶠ, FT(1e-8))
        set!(μ.ρnʳ, FT(-1e3))
        AtmosphereModels.fix_negative_moisture!(model)

        @test only_value(μ.ρnⁱ) == 0
        @test only_value(μ.ρqᶠ) == 0
        @test only_value(μ.ρbᶠ) == 0
        @test only_value(μ.ρnʳ) == 0

        # The prognostic vapor excess is left alone: subsaturation is legitimately negative.
        # The field exists only when the switch is on, so check it on such a model.
        supersaturation_p3 =
            PredictedParticlePropertiesMicrophysics(FT; vapor_excess = PrognosticVaporExcess())
        supersaturation_model = AtmosphereModel(
            grid; dynamics, thermodynamic_constants = constants,
            microphysics = supersaturation_p3)
        vapor_excess_fields = supersaturation_model.microphysical_fields
        @test !any(field === vapor_excess_fields.ρδqᵛ⁺ˡ for field in
                   AtmosphereModels.correction_number_fields(
                       supersaturation_p3, vapor_excess_fields))
        set!(vapor_excess_fields.ρδqᵛ⁺ˡ, FT(-1e-5))
        AtmosphereModels.fix_negative_moisture!(supersaturation_model)
        @test only_value(vapor_excess_fields.ρδqᵛ⁺ˡ) ≈ FT(-1e-5)
    end

    @testset "P3 initialization is consistent for total and dry density inputs" begin
        FT = Float64
        grid = RectilinearGrid(default_arch, FT; size = (5, 5, 5), halo = (5, 5, 5),
                               extent = (100, 100, 100))
        constants = ThermodynamicConstants(FT)

        function make_model()
            dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization();
                                            base_pressure = FT(1e5),
                                            standard_pressure = FT(1e5),
                                            reference_potential_temperature = z -> FT(280))
            return AtmosphereModel(grid; dynamics, thermodynamic_constants = constants,
                                   microphysics = PredictedParticlePropertiesMicrophysics(FT),
                                   timestepper = :AcousticRungeKutta3)
        end

        dry_density = FT(0.9)
        qᵛ = FT(0.05)
        qᶜˡ = FT(0.01)
        qʳ = FT(0.005)
        qⁱ = FT(0.002)
        qʷⁱ = FT(0.001)
        qᶠ = FT(0.0005)
        # Rime mass needs a rime volume to go with it, at a rime density inside
        # [minimum_rime_density, maximum_rime_density], to be a representable state.
        rime_density = FT(400)
        bᶠ = qᶠ / rime_density
        nⁱ = FT(1e4)
        total_water = qᵛ + qᶜˡ + qʳ + qⁱ + qʷⁱ
        total_density = dry_density / (1 - total_water)

        model_with_total = make_model()
        set!(model_with_total; ρ = total_density, T = FT(280), qᵛ, qᶜˡ, qʳ, qⁱ,
             qʷⁱ, qᶠ, bᶠ, nⁱ, enforce_mass_conservation = false)

        model_with_dry = make_model()
        set!(model_with_dry; ρᵈ = dry_density, T = FT(280), qᵛ, qᶜˡ, qʳ, qⁱ,
             qʷⁱ, qᶠ, bᶠ, nⁱ, enforce_mass_conservation = false)

        cpu(field) = Array(interior(field))
        @test all(≈(total_density), cpu(model_with_dry.dynamics.total_density))
        @test all(≈(dry_density), cpu(model_with_total.dynamics.dry_density))
        @test cpu(model_with_dry.dynamics.total_density) ≈
              cpu(model_with_total.dynamics.total_density)
        @test cpu(model_with_dry.dynamics.dry_density) ≈
              cpu(model_with_total.dynamics.dry_density)
        @test cpu(model_with_dry.temperature) ≈ cpu(model_with_total.temperature)

        for (name, specific_value) in ((:ρqᶜˡ, qᶜˡ), (:ρqʳ, qʳ), (:ρqⁱ, qⁱ),
                                       (:ρqʷⁱ, qʷⁱ), (:ρqᶠ, qᶠ), (:ρbᶠ, bᶠ),
                                       (:ρnⁱ, nⁱ))
            dry_field = model_with_dry.microphysical_fields[name]
            total_field = model_with_total.microphysical_fields[name]
            @test all(≈(total_density * specific_value), cpu(dry_field))
            @test cpu(dry_field) ≈ cpu(total_field)
        end

        @test all(≈(total_density * qᵛ), cpu(model_with_dry.moisture_density))
        @test cpu(model_with_dry.moisture_density) ≈ cpu(model_with_total.moisture_density)

        model_with_total_water = make_model()
        set!(model_with_total_water; ρᵈ = dry_density, T = FT(280), qᵗ = total_water,
             qᶜˡ, qʳ, qⁱ, qʷⁱ, qᶠ, nⁱ, enforce_mass_conservation = false)
        @test all(≈(total_density), cpu(model_with_total_water.dynamics.total_density))
        @test all(≈(qᵛ), cpu(model_with_total_water.microphysical_fields.qᵛ))
        @test all(≈(total_density * qᵛ), cpu(model_with_total_water.moisture_density))
        @test cpu(model_with_total_water.formulation.potential_temperature_density) ≈
              cpu(model_with_dry.formulation.potential_temperature_density)
        @test cpu(model_with_total_water.temperature) ≈ cpu(model_with_dry.temperature)

        model_with_total_and_total_water = make_model()
        set!(model_with_total_and_total_water; ρ = total_density, T = FT(280),
             qᵗ = total_water, qᶜˡ, qʳ, qⁱ, qʷⁱ, qᶠ, nⁱ,
             enforce_mass_conservation = false)
        @test all(≈(dry_density),
                  cpu(model_with_total_and_total_water.dynamics.dry_density))
        @test all(≈(qᵛ), cpu(model_with_total_and_total_water.microphysical_fields.qᵛ))

        model_without_repeated_density = make_model()
        set!(model_without_repeated_density; ρᵈ = dry_density, T = FT(280),
             qᵛ = FT(0), enforce_mass_conservation = false)
        set!(model_without_repeated_density; T = FT(280), qᵛ, qᶜˡ, qʳ, qⁱ,
             qʷⁱ, qᶠ, nⁱ, enforce_mass_conservation = false)
        @test cpu(model_without_repeated_density.dynamics.total_density) ≈
              cpu(model_with_dry.dynamics.total_density)
        @test cpu(model_without_repeated_density.moisture_density) ≈
              cpu(model_with_dry.moisture_density)

        conflicting_density_model = make_model()
        @test_throws ArgumentError set!(conflicting_density_model;
                                        ρ = total_density, ρᵈ = dry_density,
                                        enforce_mass_conservation = false)

        relative_humidity = FT(0.5)
        relative_humidity_cloud = FT(0.01)

        model_with_dry_and_relative_humidity = make_model()
        set!(model_with_dry_and_relative_humidity;
             ρᵈ = dry_density, T = FT(280), ℋ = relative_humidity,
             qᶜˡ = relative_humidity_cloud,
             enforce_mass_conservation = false)

        dry_relative_humidity_total =
            cpu(model_with_dry_and_relative_humidity.dynamics.total_density)
        dry_relative_humidity_fields = model_with_dry_and_relative_humidity.microphysical_fields
        @test all(≈(dry_density),
                  cpu(model_with_dry_and_relative_humidity.dynamics.dry_density))
        @test cpu(dry_relative_humidity_fields.ρqᶜˡ) ./ dry_relative_humidity_total ≈
              fill(relative_humidity_cloud, size(dry_relative_humidity_total))
        @test dry_relative_humidity_total ≈
              cpu(model_with_dry_and_relative_humidity.dynamics.dry_density) .+
              cpu(model_with_dry_and_relative_humidity.moisture_density) .+
              cpu(dry_relative_humidity_fields.ρqᶜˡ)
        @test all(≈(FT(280)), cpu(model_with_dry_and_relative_humidity.temperature))
        @test cpu(RelativeHumidityField(model_with_dry_and_relative_humidity)) ≈
              fill(relative_humidity, size(dry_relative_humidity_total)) rtol = 1e-10

        fixed_total_density = FT(1)
        model_with_total_and_relative_humidity = make_model()
        set!(model_with_total_and_relative_humidity;
             ρ = fixed_total_density, T = FT(280), ℋ = relative_humidity,
             qᶜˡ = relative_humidity_cloud,
             enforce_mass_conservation = false)

        total_relative_humidity_fields = model_with_total_and_relative_humidity.microphysical_fields
        @test all(≈(fixed_total_density),
                  cpu(model_with_total_and_relative_humidity.dynamics.total_density))
        @test cpu(total_relative_humidity_fields.ρqᶜˡ) ≈
              fill(fixed_total_density * relative_humidity_cloud,
                   size(dry_relative_humidity_total))
        @test cpu(model_with_total_and_relative_humidity.dynamics.dry_density) ≈
              fixed_total_density .-
              cpu(model_with_total_and_relative_humidity.moisture_density) .-
              cpu(total_relative_humidity_fields.ρqᶜˡ)
        @test all(≈(FT(280)), cpu(model_with_total_and_relative_humidity.temperature))
        @test cpu(RelativeHumidityField(model_with_total_and_relative_humidity)) ≈
              fill(relative_humidity, size(dry_relative_humidity_total)) rtol = 1e-10

        # Compressible relative-humidity initialization must not require the optional
        # hydrostatic reference state; it closes against prognostic total density and
        # the equation-of-state pressure. `reference_state = nothing` opts out of the
        # automatic standard-atmosphere reference so this exercises the no-reference path.
        dynamics_without_reference =
            CompressibleDynamics(SplitExplicitTimeDiscretization();
                                 base_pressure = FT(1e5),
                                 standard_pressure = FT(1e5),
                                 reference_state = nothing)
        model_without_reference =
            AtmosphereModel(grid; dynamics = dynamics_without_reference,
                            thermodynamic_constants = constants,
                            microphysics = PredictedParticlePropertiesMicrophysics(FT),
                            timestepper = :AcousticRungeKutta3)
        set!(model_without_reference; ρ = fixed_total_density, T = FT(280),
             ℋ = relative_humidity, enforce_mass_conservation = false)
        @test cpu(RelativeHumidityField(model_without_reference)) ≈
              fill(relative_humidity, size(dry_relative_humidity_total)) rtol = 1e-10

        conflicting_moisture_model = make_model()
        @test_throws ArgumentError set!(conflicting_moisture_model;
                                        ρᵈ = dry_density, T = FT(280),
                                        ℋ = relative_humidity, qᵛ = FT(0.01),
                                        enforce_mass_conservation = false)

        hydrostatic_total_water = FT(0.02)
        hydrostatic_model = make_model()
        set!(hydrostatic_model;
             ρ = HydrostaticallyBalancedDensity(surface_pressure = FT(1e5)),
             T = FT(280), qᵗ = hydrostatic_total_water,
             enforce_mass_conservation = false)

        hydrostatic_density = cpu(hydrostatic_model.dynamics.total_density)
        @test cpu(hydrostatic_model.moisture_density) ./ hydrostatic_density ≈
              fill(hydrostatic_total_water, size(hydrostatic_density))
        @test hydrostatic_density ≈
              cpu(hydrostatic_model.dynamics.dry_density) .+
              cpu(hydrostatic_model.moisture_density)

        hydrostatic_condensate_model = make_model()
        @test_throws ArgumentError set!(hydrostatic_condensate_model;
                                        ρ = HydrostaticallyBalancedDensity(surface_pressure = FT(1e5)),
                                        T = FT(280), qᵗ = hydrostatic_total_water,
                                        qᶜˡ = FT(0.005),
                                        enforce_mass_conservation = false)

        hydrostatic_relative_humidity_model = make_model()
        @test_throws ArgumentError set!(hydrostatic_relative_humidity_model;
                                        ρ = HydrostaticallyBalancedDensity(surface_pressure = FT(1e5)),
                                        T = FT(280), ℋ = relative_humidity,
                                        enforce_mass_conservation = false)
    end

    @testset "P3 runs under the acoustic RK stepper" begin
        FT = Float64
        grid = RectilinearGrid(
            CPU(), FT; size = (5, 5, 5), halo = (5, 5, 5),
            extent = (100, 100, 100))
        dynamics = CompressibleDynamics(
            SplitExplicitTimeDiscretization();
            base_pressure = FT(1e5),
            standard_pressure = FT(1e5),
            reference_potential_temperature = z -> FT(280))
        model = AtmosphereModel(
            grid; dynamics,
            microphysics = PredictedParticlePropertiesMicrophysics(FT),
            timestepper = :AcousticRungeKutta3)
        set!(model; ρᵈ = FT(1), T = FT(280), qᵛ = FT(0.01),
             qᶜˡ = FT(1e-4),
             enforce_mass_conservation = false)

        Δt = FT(0.01)
        time_step!(model, Δt)
        μ = model.microphysical_fields

        @test all(isfinite, Array(interior(μ.ρqᶜˡ)))
        @test all(isfinite, Array(interior(model.moisture_density)))
    end

    @testset "P3 sedimentation velocity interface" begin
        FT = Float64
        grid = RectilinearGrid(default_arch, FT; size = (2, 2, 4), extent = (100, 100, 100))
        constants = ThermodynamicConstants(FT)
        reference_state = ReferenceState(grid, constants;
                                         base_pressure = FT(101325),
                                         potential_temperature = FT(250))
        dynamics = AnelasticDynamics(reference_state)
        p3 = PredictedParticlePropertiesMicrophysics(FT)
        model = AtmosphereModel(grid; dynamics, thermodynamic_constants = constants,
                                microphysics = p3)
        μ = model.microphysical_fields

        # Every additive condensate mass declares the phase of the enthalpy it carries. Liquid
        # on ice falls with the ice (below) but is liquid: no fusion enthalpy has been released
        # for it. Rime mass `ρqᶠ` lives inside the dry ice mass `ρqⁱ` and rime volume `ρbᶠ` is
        # an ice property, so neither is a condensate mass and neither carries a phase.
        @test condensate_liquid_fraction(p3, Val(:ρqᶜˡ)) == 1
        @test condensate_liquid_fraction(p3, Val(:ρqʳ)) == 1
        @test condensate_liquid_fraction(p3, Val(:ρqʷⁱ)) == 1
        @test condensate_liquid_fraction(p3, Val(:ρqⁱ)) == 0
        @test isnothing(condensate_liquid_fraction(p3, Val(:ρqᶠ)))
        @test isnothing(condensate_liquid_fraction(p3, Val(:ρbᶠ)))
        @test isnothing(condensate_liquid_fraction(p3, Val(:ρnʳ)))

        # Every sedimenting prognostic reaches the advection operator through the generic
        # `microphysical_velocities` wrapper, which reads `sedimentation_velocity`.
        for (name, speed) in ((:ρqᶜˡ, :wᶜˡ), (:ρqʳ, :wʳ), (:ρnʳ, :wⁿʳ),
                              (:ρqⁱ, :wⁱ), (:ρnⁱ, :wⁿⁱ), (:ρqᶠ, :wⁱ),
                              (:ρbᶠ, :wⁱ), (:ρqʷⁱ, :wⁱ))
            @test sedimentation_velocity(p3, μ, Val(name)) === getproperty(μ, speed)
            @test microphysical_velocities(p3, μ, Val(name)).w === getproperty(μ, speed)
        end

        # `div_ρUc` reads the fall speeds as advecting velocities via `Az_qᶜᶜᶠ`, so they must be
        # located at (Center, Center, Face) like the resolved `w`.
        for name in (:wᶜˡ, :wⁿᶜˡ, :wʳ, :wⁿʳ, :wⁱ, :wⁿⁱ)
            @test location(μ[name]) === (Center, Center, Face)
            @test location(μ[name]) === location(model.velocities.w)
        end

        # Non-sedimenting prognostics stay stationary.
        @test isnothing(sedimentation_velocity(p3, μ, Val(:ρnᵃ)))
        @test isnothing(microphysical_velocities(p3, μ, Val(:ρnᵃ)))

        # The four condensate masses sediment: rime mass, rime volume and the number moments
        # fall too, but are not masses and carry no latent heat.
        sedimentation = model.sedimentation
        @test keys(sedimentation) == (:ρqᶜˡ, :ρqʳ, :ρqⁱ, :ρqʷⁱ)
        @test sedimentation.ρqᶜˡ.velocity === μ.wᶜˡ && sedimentation.ρqᶜˡ.specific_humidity === μ.qᶜˡ
        @test sedimentation.ρqᶜˡ.liquid_fraction == 1
        @test sedimentation.ρqʳ.velocity === μ.wʳ && sedimentation.ρqʳ.specific_humidity === μ.qʳ
        @test sedimentation.ρqʳ.liquid_fraction == 1
        @test sedimentation.ρqⁱ.velocity === μ.wⁱ && sedimentation.ρqⁱ.specific_humidity === μ.qⁱ
        @test sedimentation.ρqⁱ.liquid_fraction == 0
        @test sedimentation.ρqʷⁱ.velocity === μ.wⁱ && sedimentation.ρqʷⁱ.specific_humidity === μ.qʷⁱ
        @test sedimentation.ρqʷⁱ.liquid_fraction == 1
    end

    @testset "Sedimentation heat transport bins liquid on ice by phase" begin
        FT = Float64
        Nz = 6
        grid = RectilinearGrid(default_arch, FT; size = (1, 1, Nz), x = (0, 100), y = (0, 100), z = (0, 600))
        constants = ThermodynamicConstants(FT)
        reference_state = ReferenceState(grid, constants;
                                         base_pressure = FT(101325),
                                         potential_temperature = FT(250))
        dynamics = AnelasticDynamics(reference_state)
        model = AtmosphereModel(grid; dynamics, thermodynamic_constants = constants,
                                microphysics = PredictedParticlePropertiesMicrophysics(FT))

        # Wet ice aloft: cloud liquid, dry ice, and liquid carried on the ice. With no
        # winds, no closure, and no forcing, the only ρθ tendency is the sedimentation
        # transport of the condensate content.
        blob(x, y, z) = ifelse(200 < z < 400, FT(0.001), FT(0))
        set!(model; θ = FT(250), qᵛ = FT(0.0005),
             qᶜˡ = blob, qʷⁱ = blob, qⁱ = (x, y, z) -> 2 * blob(x, y, z),
             nⁱ = (x, y, z) -> 1e5 * (blob(x, y, z) > 0),
             enforce_mass_conservation = false)
        update_state!(model)

        μ = model.microphysical_fields
        column(f) = Array(interior(f, 1, 1, :))
        qᶜˡ = column(μ.qᶜˡ)
        qʳ = column(μ.qʳ)
        qʷⁱ = column(μ.qʷⁱ)
        qⁱ = column(μ.qⁱ)
        qᵛ = column(μ.qᵛ)
        wᶜˡ = column(μ.wᶜˡ)
        wʳ = column(μ.wʳ)
        wⁱ = column(μ.wⁱ)
        θ = column(model.formulation.potential_temperature)
        G = column(model.timestepper.Gⁿ.ρθ)
        pᵣ = column(model.dynamics.reference_state.pressure)
        pˢᵗ = reference_state.standard_pressure
        ρᵣ = model.dynamics.reference_state.density
        ρᵣᶠ = [(@allowscalar ℑzᵃᵃᶠ(1, 1, k, grid, ρᵣ)) for k in 1:Nz+1]

        # The content per unit falling mass of each phase is ∂θˡⁱ/∂qˣ at fixed temperature, the
        # enthalpy it carries the static-energy content hˣ − hᵈ, and the heating response ∂θˡⁱ/∂h
        # (see `condensate_content` and `heating_response` in setup.jl), at the temperature the
        # kernel diagnoses from θ and q; the thermodynamic liquid includes the liquid on ice.
        q = [MoistureMassFractions(qᵛ[k], qᶜˡ[k] + qʳ[k] + qʷⁱ[k], qⁱ[k]) for k in 1:Nz]
        T = [Breeze.Thermodynamics.temperature(LiquidIcePotentialTemperatureState(θ[k], q[k], pˢᵗ, pᵣ[k]), constants)
             for k in 1:Nz]
        content(phase) = [condensate_content(:LiquidIcePotentialTemperature, phase, T[k], q[k], pᵣ[k], pˢᵗ) for k in 1:Nz]
        enthalpy(phase) = [condensate_content(:StaticEnergy, phase, T[k], q[k], pᵣ[k], pˢᵗ) for k in 1:Nz]
        χˡ, χⁱ, hˡ, hⁱ = content(:liquid), content(:ice), enthalpy(:liquid), enthalpy(:ice)
        β = [heating_response(:LiquidIcePotentialTemperature, T[k], q[k], pᵣ[k], pˢᵗ) for k in 1:Nz]

        # Phase-resolved advective sedimentation mass fluxes: with zero resolved velocity
        # and the default Centered(order=2) scheme, each condensate's flux at face k is
        # its fall speed times its face-interpolated humidity. qʷⁱ contributes its
        # ice-speed flux to Φˡ; with no transport velocity every flux is downward, so the
        # flux through a cell's upper face brings the enthalpy of the cell above.
        face(q_field) = [(@allowscalar ℑzᵃᵃᶠ(1, 1, k, grid, q_field)) for k in 1:Nz+1]
        qᶜˡᶠ, qʳᶠ, qʷⁱᶠ, qⁱᶠ = face(μ.qᶜˡ), face(μ.qʳ), face(μ.qʷⁱ), face(μ.qⁱ)
        Φˡ = @. wᶜˡ * qᶜˡᶠ + wʳ * qʳᶠ + wⁱ * qʷⁱᶠ
        Φⁱ = @. wⁱ * qⁱᶠ

        Δz = FT(100)
        G_expected = expected_sedimentation_tendency(Nz, Δz, ρᵣᶠ, Φˡ, χˡ, hˡ, β) .+
                     expected_sedimentation_tendency(Nz, Δz, ρᵣᶠ, Φⁱ, χⁱ, hⁱ, β)

        @test maximum(abs.(G)) > 0
        @test G ≈ G_expected

        # Binning qʷⁱ as ice instead (the ice content at wⁱ) must not reproduce the model:
        # the difference is the fusion enthalpy of the liquid-on-ice flux.
        Φʷ = @. wⁱ * qʷⁱᶠ
        G_as_ice = G_expected .+ expected_sedimentation_tendency(Nz, Δz, ρᵣᶠ, Φʷ, χⁱ .- χˡ, hⁱ .- hˡ, β)
        @test !(G ≈ G_as_ice)
    end

    # `bottom_precipitation_flux` of P3 is checked against the sedimentation flux in
    # p3_condensation.jl ("Precipitation flux profile").

    @testset "P3 fast-math opt-in" begin
        FT = Float64
        @test PredictedParticlePropertiesMicrophysics(FT).arithmetic isa IEEEArithmetic
        @test PredictedParticlePropertiesMicrophysics(FT; fastmath = true).arithmetic isa FastArithmetic

        # The default arithmetic never changes the architecture; fast math rebuilds a GPU
        # device with its `fastmath` option set and leaves other architectures alone.
        device = FastMathCapableDevice(true, false, false)
        @test p3_kernel_architecture(IEEEArithmetic(), GPU(device)).device === device
        @test p3_kernel_architecture(FastArithmetic(), CPU()) === CPU()
        @test fastmath_device(device) == FastMathCapableDevice(true, false, true)
        @test (@test_logs (:warn, r"no `fastmath` option") fastmath_device(:no_fastmath_option)) === :no_fastmath_option
        @test fastmath_architecture(GPU(device)).device == FastMathCapableDevice(true, false, true)

        # A fast-math model steps, and stays close to the IEEE model.
        function stepped_rain(; options...)
            grid = RectilinearGrid(default_arch, FT; size = (2, 2, 4), extent = (100, 100, 100))
            constants = ThermodynamicConstants(FT)
            reference_state = ReferenceState(grid, constants;
                                             base_pressure = FT(101325),
                                             potential_temperature = FT(285))
            model = AtmosphereModel(grid; dynamics = AnelasticDynamics(reference_state),
                                    thermodynamic_constants = constants,
                                    microphysics = PredictedParticlePropertiesMicrophysics(FT; options...))
            set!(model; θ = FT(285), qᵛ = FT(0.01), qᶜˡ = FT(0.003), qʳ = FT(0.001),
                 enforce_mass_conservation = false)
            time_step!(model, 1)
            return Array(interior(model.microphysical_fields.qʳ))
        end
        qʳ_fast = stepped_rain(fastmath = true)
        qʳ_ieee = stepped_rain()
        @test all(isfinite, qʳ_fast)
        @test qʳ_fast ≈ qʳ_ieee rtol = 1e-3

        # Approximate division is a separate option: it changes Float32 divisions on GPUs and
        # nothing else, so the architecture is unchanged, and a Float64 model (or any model on a
        # CPU) reproduces the IEEE model exactly.
        approximate = PredictedParticlePropertiesMicrophysics(FT; arithmetic = ApproximateDivision())
        @test approximate.arithmetic isa ApproximateDivision
        @test occursin("approximate division", sprint(show, approximate))
        @test p3_kernel_architecture(ApproximateDivision(), GPU(device)).device === device
        @test stepped_rain(arithmetic = ApproximateDivision()) == qʳ_ieee
    end

    @testset "divide" begin
        for FT in (Float32, Float64), arithmetic in (IEEEArithmetic(), ApproximateDivision(), FastArithmetic())
            x, y = FT(3), FT(7)
            @test divide(arithmetic, x, y) isa FT
            @test divide(arithmetic, 1, y) isa FT
            @test divide(arithmetic, x, 2) isa FT
            @test safe_divide(x, zero(FT), y, arithmetic) === y
            @test safe_divide(x, y, zero(FT), arithmetic) === divide(arithmetic, x, y)
        end

        # IEEE arithmetic is `/` itself, and so is every arithmetic on a CPU: there the
        # approximate form has no faster instruction to select.
        xs = Float32[1, -1, 0, -0.0f0, 3, 1f-30, 1f30, 1f-42, Inf32, -Inf32, NaN32, floatmin(Float32), floatmax(Float32)]
        for x in xs, y in xs
            @test divide(IEEEArithmetic(), x, y) === x / y
            @test divide(ApproximateDivision(), x, y) === x / y
        end
        @test divide(ApproximateDivision(), 1, 3f0) === 1 / 3f0
        @test divide(ApproximateDivision(), 3f0, 7) === 3f0 / 7
        @test divide(ApproximateDivision(), 1.0, 3.0) === 1.0 / 3.0
    end

    @testset "@withmath" begin
        # Every division written in the expression becomes `divide`, and nothing else changes
        expansion = @macroexpand @withmath p3.arithmetic f(a / b) + c * (d / (e / 2))^2
        @test count("divide", string(expansion)) == 3 && !occursin("/", string(expansion))

        for arithmetic in (IEEEArithmetic(), ApproximateDivision(), FastArithmetic())
            x, y, z = 3f0, 7f0, 11f0
            @test (@withmath arithmetic (x + y) / max(y, z)) === divide(arithmetic, x + y, max(y, z))
            @test (@withmath arithmetic x * y / z / y) === divide(arithmetic, divide(arithmetic, x * y, z), y)
            @test (@withmath arithmetic x + y) === x + y
        end
    end

    @testset "P3 tendency kernel reads the stored specific quantities [$FT]" for FT in (Float32, Float64)
        grid = RectilinearGrid(default_arch, FT; size = (2, 2, 4), extent = (100, 100, 100))
        constants = ThermodynamicConstants(FT)
        reference_state = ReferenceState(grid, constants; base_pressure = FT(101325), potential_temperature = FT(260))
        for aerosol in (nothing, AerosolActivation(AerosolMode(FT)))
            p3 = PredictedParticlePropertiesMicrophysics(FT; aerosol)
            model = AtmosphereModel(grid; dynamics = AnelasticDynamics(reference_state), thermodynamic_constants = constants,
                                    microphysics = p3)
            set!(model; θ = FT(260), qᵛ = FT(0.003), qᶜˡ = FT(0.0007), qʳ = FT(0.0003), nʳ = FT(3e4), qⁱ = FT(0.0011),
                 nⁱ = FT(7e4), qᶠ = FT(0.0003), bᶠ = FT(7e-7), qʷⁱ = FT(0.00013), enforce_mass_conservation = false)
            aerosol === nothing || set!(model; nᶜˡ = FT(3e8), enforce_mass_conservation = false)
            μ = model.microphysical_fields
            ρ_field = AtmosphereModels.total_density(model.dynamics)
            velocities = model.velocities
            # The fields `update_state!` stored are the quotients the kernel would form, bit for bit
            @allowscalar for k in 1:4
                ρ = ρ_field[1, 1, k]
                computed = p3_grid_state_and_rime(ComputedSpecificQuantities(), 1, 1, k, grid, p3, μ, ρ, velocities)
                stored = p3_grid_state_and_rime(StoredSpecificQuantities(), 1, 1, k, grid, p3, μ, ρ, velocities)
                @test stored === computed
                @test first(stored).qⁱ > 0
            end
        end
        @test tendency_specific_quantities(IEEEArithmetic()) isa StoredSpecificQuantities
        @test tendency_specific_quantities(ApproximateDivision()) isa ComputedSpecificQuantities
        @test tendency_specific_quantities(FastArithmetic()) isa ComputedSpecificQuantities
    end
end
