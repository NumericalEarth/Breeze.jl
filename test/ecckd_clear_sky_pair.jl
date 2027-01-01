include(joinpath(@__DIR__, "setup.jl"))

#####
##### An all-sky ecCKD model and its clear-sky twin solved in one pass (`ClearSkyPair`): every flux
##### of both skies is bitwise that of the two separate solves
#####

using Breeze
using Breeze.AtmosphereModels: ClearSkyPair, clear_sky_fusion_mismatch, _update_radiation!
using Oceananigans
using Oceananigans.Units
using Oceananigans: prognostic_state, restore_prognostic_state!, prognostic_fields
using Test

using NCDatasets
using NumericalRadiation: NumericalRadiation

const NumericalRadiationExt = Base.get_extension(Breeze, :BreezeNumericalRadiationExt)

# A moist, sheared anelastic model of Nx × Ny columns whose upper layers are cold enough for ice.
# The model carries no radiation: the radiation models are solved by the test, as by a driver.
function pair_test_model(grid; humidity = 1, shear = 1)
    FT = eltype(grid)
    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants; base_pressure = 101325, potential_temperature = 290)
    microphysics = SaturationAdjustment(FT; equilibrium = MixedPhaseEquilibrium(FT))
    model = AtmosphereModel(grid; dynamics = AnelasticDynamics(reference_state), microphysics,
                            formulation = :LiquidIcePotentialTemperature)
    θ(x, y, z) = 290 + 3 * z / 1000 + 0.5 * x + 0.3 * y
    qᵗ(x, y, z) = humidity * (1 + 0.1 * x + 0.2 * y) * 0.014 * exp(-z / 2500) * (1 + 0.6 * exp(-((z - 7000) / 1500)^2) * 20)
    u(x, y, z) = shear * (3 + 0.5 * y)
    set!(model; θ, qᵗ, u)
    return model
end

pair_test_grid(FT; size = (3, 5, 12)) =
    RectilinearGrid(default_arch, FT; size, x = (0, size[1]), y = (0, size[2]), z = (0, 12kilometers),
                    topology = (Periodic, Periodic, Bounded))

# Surface fields that a pair shares, as a driver's coupled surface does
function shared_surface(grid)
    T₀ = Field{Center, Center, Nothing}(grid)
    α = Field{Center, Center, Nothing}(grid)
    set!(T₀, (x, y) -> 295 + 2x + y)
    set!(α, (x, y) -> 0.06 + 0.05y)
    return (surface_temperature = T₀, surface_albedo = α, surface_emissivity = 0.98)
end

function ecckd_model(grid, surface; clouds = true, kw...)
    optics = clouds ? EcCKDOptics(clouds = CloudScatteringTables()) : EcCKDOptics()
    return RadiativeTransferModel(grid, optics, ThermodynamicConstants(); surface..., kw...)
end

const PAIR_FLUXES = (:upwelling_longwave_flux, :downwelling_longwave_flux,
                     :upwelling_shortwave_flux, :downwelling_shortwave_flux, :flux_divergence)

host_fluxes(rtm) = map(name -> Array(interior(getfield(rtm, name))), PAIR_FLUXES)

# The number of differing values over the 4 fluxes and the flux divergence (NaN differs from NaN)
ndiff(a, b) = sum(map((x, y) -> count(.!isequal.(x, y)), host_fluxes(a), host_fluxes(b)))

function poison!(rtm)
    workspace = rtm.atmospheric_state
    for name in fieldnames(typeof(workspace))
        array = getfield(workspace, name)
        array isa AbstractArray{<:AbstractFloat} && fill!(array, NaN)
    end
    for name in PAIR_FLUXES
        fill!(parent(getfield(rtm, name)), NaN)
    end
    return rtm
end

# The fluxes of a fused pair and of the same two models solved separately, for one state
function fused_and_separate(grid, model; surface = shared_surface(grid), all_kw = (;), clear_kw = (;), poison = false)
    all_sky, clear_sky = ecckd_model(grid, surface; all_kw...), ecckd_model(grid, surface; clouds = false, clear_kw...)
    separate_all, separate_clear = ecckd_model(grid, surface; all_kw...), ecckd_model(grid, surface; clouds = false, clear_kw...)
    pair = ClearSkyPair(all_sky, clear_sky)
    poison && poison!(clear_sky)
    _update_radiation!(pair, model)
    _update_radiation!(separate_all, model)
    _update_radiation!(separate_clear, model)
    return pair, separate_all, separate_clear
end

@testset "ecCKD ClearSkyPair" begin
    @testset "Fused == separate [$FT]" for FT in test_float_types()
        Oceananigans.defaults.FloatType = FT
        grid = pair_test_grid(FT)
        model = pair_test_model(grid)
        @test maximum(Array(interior(model.microphysical_fields.qˡ))) > 0 # liquid clouds
        @test maximum(Array(interior(model.microphysical_fields.qⁱ))) > 0 # ice clouds

        # Columns at night, at the terminator and in the sun
        μ₀ = reshape(FT[-0.4, 0.0, 0.05, 0.5, 0.9, -0.1, 0.3, 1.0, 0.0, 0.2, 0.7, -1.0, 0.6, 0.01, 0.4], 3, 5)
        cases = (cloudy = (; solar_position = FixedCosineZenith(FT(0.5))),
                 terminator = (; solar_position = FixedCosineZenith(μ₀)),
                 row_batches = (; solar_position = FixedCosineZenith(μ₀), column_batches = 3),
                 no_extension = (; solar_position = FixedCosineZenith(μ₀), overlying_atmosphere = nothing))

        # These comparisons must stay bitwise (`ndiff == 0`), never `≈`. The shortwave gas terms of the
        # clear sky wait in its `stack_albedo` and `source` scratch, which is right only because
        # NumericalRadiation's `add_shortwave_gpoint_fluxes!` evaluates the optics of every layer before
        # its adding passes write those two arrays. A release that interleaves the passes would give
        # wrong clear-sky fluxes without an error, and this test is the only guard.
        for (name, kw) in pairs(cases), poison in (false, true)
            pair, separate_all, separate_clear = fused_and_separate(grid, model; all_kw = kw, clear_kw = kw, poison)
            @test pair.fused
            @test isnothing(clear_sky_fusion_mismatch(pair.all_sky, pair.clear_sky))
            @test ndiff(pair.all_sky, separate_all) == 0
            @test ndiff(pair.clear_sky, separate_clear) == 0
            @test all(isfinite, Array(interior(pair.clear_sky.flux_divergence)))
            # The clouds matter: the two skies differ
            @test host_fluxes(pair.all_sky)[1] != host_fluxes(pair.clear_sky)[1]
        end

        # Night columns have no shortwave fluxes in either sky
        pair, _, _ = fused_and_separate(grid, model; all_kw = cases.terminator, clear_kw = cases.terminator)
        night = vec(μ₀ .<= 0)
        for sky in (pair.all_sky, pair.clear_sky)
            sw = reshape(Array(interior(sky.downwelling_shortwave_flux)), 15, :)
            @test all(iszero, sw[night, :])
            @test all(<(0), sw[.!night, end])
        end

        # A cloud-free state
        dry = pair_test_model(grid; humidity = 0.01)
        @test maximum(Array(interior(dry.microphysical_fields.qˡ))) == 0
        pair, separate_all, separate_clear = fused_and_separate(grid, dry; all_kw = cases.terminator, clear_kw = cases.terminator)
        @test pair.fused
        @test ndiff(pair.all_sky, separate_all) == 0
        @test ndiff(pair.clear_sky, separate_clear) == 0
    end

    @testset "1-sky: the recording optics are the library solve's optics" begin
        # The all-sky solve of the fused kernel is NumericalRadiation's streaming solve through
        # `RecordingGasOptics`, which returns exactly what `LayerOptics` returns
        FT = Float64
        Oceananigans.defaults.FloatType = FT
        grid = RectilinearGrid(CPU(), FT; size = (3, 5, 12), x = (0, 3), y = (0, 5), z = (0, 12kilometers),
                               topology = (Periodic, Periodic, Bounded))
        model = pair_test_model(grid)
        surface = shared_surface(grid)
        sun = (; solar_position = FixedCosineZenith(FT(0.5)))
        all_sky, clear_sky = ecckd_model(grid, surface; sun...), ecckd_model(grid, surface; clouds = false, sun...)
        foreach(sky -> _update_radiation!(sky, model), (all_sky, clear_sky)) # fills the layer state of both
        workspace = all_sky.atmospheric_state
        gas_model = all_sky.longwave_solver.gas_model
        Ext = NumericalRadiationExt
        for (spectrum, Ng) in ((Ext.Longwave(), length(gas_model.longwave_weights)), (Ext.Shortwave(), length(gas_model.shortwave_weights)))
            identical = true
            for c in (1, 7, 15), g in 1:Ng
                optics = Ext.LayerOptics(spectrum, gas_model, workspace, all_sky.longwave_solver.mole_fractions,
                                         all_sky.longwave_solver.cloud, all_sky.liquid_effective_radius.radius,
                                         all_sky.ice_effective_radius.radius, c)
                clear_optics = Ext.LayerOptics(spectrum, gas_model, clear_sky.atmospheric_state, all_sky.longwave_solver.mole_fractions,
                                               nothing, clear_sky.liquid_effective_radius.radius,
                                               clear_sky.ice_effective_radius.radius, c)
                recording = Ext.RecordingGasOptics(optics, clear_sky.atmospheric_state, g)
                recorded = Ext.RecordedGasOptics(clear_optics, g)
                for k in 1:Ext.number_of_layers(workspace)
                    identical &= recording(g, k) === optics(g, k)
                    identical &= recorded(g, k) === clear_optics(g, k)
                end
            end
            @test identical
        end
    end

    @testset "Fallbacks keep the separate solves" begin
        FT = Float64
        Oceananigans.defaults.FloatType = FT
        grid = pair_test_grid(FT)
        model = pair_test_model(grid)
        surface = shared_surface(grid)
        sun = (; solar_position = FixedCosineZenith(FT(0.5)))

        # Equal but distinct surface temperature fields: not the same arrays
        other_surface = merge(surface, (; surface_temperature = deepcopy(surface.surface_temperature)))
        all_sky, clear_sky = ecckd_model(grid, surface; sun...), ecckd_model(grid, other_surface; clouds = false, sun...)
        pair = ClearSkyPair(all_sky, clear_sky)
        @test !pair.fused
        @test occursin("surface_temperature", clear_sky_fusion_mismatch(all_sky, clear_sky))

        # Different solar constants, clouds in the clear sky, no clouds in the all-sky model,
        # and approximate updates (with a longwave response)
        mismatched = (ClearSkyPair(ecckd_model(grid, surface; sun...), ecckd_model(grid, surface; clouds = false, solar_constant = 1300, sun...)),
                      ClearSkyPair(ecckd_model(grid, surface; sun...), ecckd_model(grid, surface; sun...)),
                      ClearSkyPair(ecckd_model(grid, surface; clouds = false, sun...), ecckd_model(grid, surface; clouds = false, sun...)),
                      ClearSkyPair(ecckd_model(grid, surface; schedule = IterationInterval(2), sun...),
                                   ecckd_model(grid, surface; clouds = false, schedule = IterationInterval(2), sun...)))
        @test !isnothing(mismatched[4].all_sky.approximate_updates)
        for p in (pair, mismatched...)
            @test !p.fused
            separate_all = deepcopy(p.all_sky)
            separate_clear = deepcopy(p.clear_sky)
            _update_radiation!(p, model)
            _update_radiation!(separate_all, model)
            _update_radiation!(separate_clear, model)
            @test ndiff(p.all_sky, separate_all) == 0
            @test ndiff(p.clear_sky, separate_clear) == 0
        end
    end

    @testset "Restart between solves, fused" begin
        # A driver solves the pair every 2nd step, checkpoints mid-interval (iteration 3) and restores
        # into new models; the run continues bitwise as the unbroken one
        FT = Float64
        Oceananigans.defaults.FloatType = FT
        grid = pair_test_grid(FT)
        Δt = 1.0
        interval = 2
        sun = (; solar_position = FixedCosineZenith(reshape(FT[-0.4, 0.0, 0.05, 0.5, 0.9, -0.1, 0.3, 1.0, 0.0, 0.2, 0.7, -1.0, 0.6, 0.01, 0.4], 3, 5)))

        function driver_setup()
            model = pair_test_model(grid; shear = 0) # at rest: the time steps stay well within the saturation adjustment's range
            surface = shared_surface(grid)
            pair = ClearSkyPair(ecckd_model(grid, surface; sun...), ecckd_model(grid, surface; clouds = false, sun...))
            return model, pair
        end

        function driver_step!(model, pair)
            model.clock.iteration % interval == 0 && _update_radiation!(pair, model)
            time_step!(model, Δt)
            return nothing
        end

        # The driver's checkpoint: every array of the model (a driver restores all reachable arrays; a
        # copy stands for that here), each sky's restart state, and every workspace array of the clear
        # sky (also its layer state, unused on the fused path)
        clear_workspace_arrays(pair) = (w = pair.clear_sky.atmospheric_state;
                                        NamedTuple(n => getfield(w, n) for n in fieldnames(typeof(w)) if getfield(w, n) isa AbstractArray))
        checkpoint(model, pair) = deepcopy((model = model,
                                            all_sky = prognostic_state(pair.all_sky),
                                            clear_sky = prognostic_state(pair.clear_sky),
                                            clear_workspace = map(Array, clear_workspace_arrays(pair))))

        function restore(saved)
            _, pair = driver_setup()
            model = deepcopy(saved.model)
            restore_prognostic_state!(pair.all_sky, saved.all_sky)
            restore_prognostic_state!(pair.clear_sky, saved.clear_sky)
            for (name, array) in pairs(clear_workspace_arrays(pair))
                copyto!(array, saved.clear_workspace[name])
            end
            return model, pair
        end

        unbroken = driver_setup()
        broken = driver_setup()
        @test unbroken[2].fused
        for _ in 1:3
            driver_step!(unbroken...)
            driver_step!(broken...)
        end
        @test unbroken[1].clock.iteration == 3

        # Two calls: restore once, checkpoint again before any solve and restore that
        restored = restore(checkpoint(broken...))
        restored = restore(checkpoint(restored...))
        @test restored[2].fused
        @test restored[1].clock.iteration == 3
        @test ndiff(restored[2].all_sky, unbroken[2].all_sky) == 0 # the mid-interval fluxes
        @test ndiff(restored[2].clear_sky, unbroken[2].clear_sky) == 0

        for _ in 4:7
            driver_step!(unbroken...)
            driver_step!(restored...)
            @test ndiff(restored[2].all_sky, unbroken[2].all_sky) == 0
            @test ndiff(restored[2].clear_sky, unbroken[2].clear_sky) == 0
        end
        @test restored[1].clock.iteration == 7
        for (a, b) in zip(prognostic_fields(unbroken[1]), prognostic_fields(restored[1]))
            @test Array(interior(a)) == Array(interior(b))
        end

        # The unbroken fused run equals separate solves of the same states
        model, pair = driver_setup()
        separate = (deepcopy(pair.all_sky), deepcopy(pair.clear_sky))
        for _ in 1:5
            if model.clock.iteration % interval == 0
                _update_radiation!(pair, model)
                foreach(sky -> _update_radiation!(sky, model), separate)
            end
            time_step!(model, Δt)
        end
        @test ndiff(pair.all_sky, separate[1]) == 0
        @test ndiff(pair.clear_sky, separate[2]) == 0
    end

    # The GPU's staged g-point sum, run here on the CPU, against the plain sum: a partial last block
    # (15 columns of a 128-column block) and g-point counts that are not multiples of the chunk of 8
    default_arch isa CPU && @testset "Staged g-point sum == plain sum [$FT]" for FT in test_float_types()
        Oceananigans.defaults.FloatType = FT
        grid = pair_test_grid(FT)
        rtm = ecckd_model(grid, shared_surface(grid); solar_position = FixedCosineZenith(FT(0.5)))
        workspace = rtm.atmospheric_state
        Nx, Ny = size(grid, 1), size(grid, 2)
        faces = NumericalRadiationExt.number_of_grid_faces(workspace)
        Nb = NumericalRadiationExt.batch_columns(workspace)
        workspace.upwelling .= rand(FT, size(workspace.upwelling))
        workspace.downwelling .= rand(FT, size(workspace.downwelling))
        weights = Array(rtm.longwave_solver.gas_model.longwave_weights)
        integration = DeferredWavelengthIntegration()
        columns = integration.summed_columns_per_workgroup
        tile = integration.g_points_per_tile
        device = Oceananigans.Architectures.device(CPU())

        for Ng in (1, 8, 13, length(weights))
            plain = (zeros(FT, Nx, Ny, faces), zeros(FT, Nx, Ny, faces))
            staged = (zeros(FT, Nx, Ny, faces), zeros(FT, Nx, Ny, faces))
            NumericalRadiationExt._sum_g_point_fluxes!(device, (16, 16), (Nx, Ny, faces))(plain..., workspace, Nx, 0, weights[1:Ng])
            padded = (cld(Nb, columns) * columns, faces)
            loop! = NumericalRadiationExt._staged_sum_g_point_fluxes!(device, (columns, 1), padded)
            loop!(staged..., workspace, Nx, 0, weights[1:Ng], Val(Ng), Val(columns), Val(tile))
            @test staged[1] == plain[1]
            @test staged[2] == plain[2]
        end
    end
end

Oceananigans.defaults.FloatType = Float64
