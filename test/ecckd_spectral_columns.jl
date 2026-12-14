include(joinpath(@__DIR__, "setup.jl"))

#####
##### ecCKD radiation on the column list of the spectral core
#####
##### The grid of the spectral `HydrostaticDynamics` is a list of columns, `(Nx, Ny) = (N, 1)`, which has one
##### row: the radiation batches it by `column_batch_size` consecutive columns. Tested here, on a
##### moist state, a surface pressure that varies and a sun that is up over half of the columns, on
##### the pressure-level grid of the spectral core with mixed-phase one-moment microphysics (cloud
##### liquid and ice; an overlying atmosphere above the model top) and on its pure-σ grid, whose
##### equations are those of dry air (the model top is at p = 0 and nothing lies above it):
#####
#####   1. the layer amounts and the level pressures the radiation reads are those of the hybrid levels;
#####   2. batches of any size solve the fluxes of one batch of all columns, bit for bit;
#####   3. the same columns presented as an `(Nx, Ny)` panel to the finite-volume `HydrostaticDynamics`
#####      on the same hybrid levels, batched by whole rows and by columns, have the same fluxes;
#####   4. the heating of the column is the flux that enters it, and it is in the tendency of `ρθ`.
#####
##### Tolerances, written before these tests were run. (1) `ρ Δz g = Δp` within 1e-12, relative: the
##### density is diagnosed as `Δp / (g Δz)`. Level pressures `A + B pˢ` within 1e-13 of `pˢ`. (2) Equal,
##### `==`: every column is solved by the same arithmetic whatever batch holds it. (3) The two dynamics
##### diagnose the pressure, the density and the temperature of the same prognostic state by the same
##### column formulas, so the states should agree within 1e-12, relative, and the fluxes within 1e-9
##### W m⁻² (rounding through the sums over 32 g points). (4) `Σ ∇·ℐ Δz` is the net flux through the
##### ends of the column within 1e-10 of the larger flux; the tendency of `ρθ` with radiation minus
##### the one without is `∇·ℐ / (cᵖᵈ Π)` within 5 % (the moist heat capacity is within 3 % of `cᵖᵈ`).
#####

using Breeze
using Breeze.AtmosphereModels: _update_radiation!
using Breeze.HydrostaticEquations: spectral_column_grid
using Breeze.PressureLevelDiscretization: PressureLevelVerticalDiscretization
using CloudMicrophysics: CloudMicrophysics
using Dates: DateTime
using NCDatasets
using NumericalRadiation: NumericalRadiation
using Oceananigans
using Oceananigans.Architectures: on_architecture
using Oceananigans.Grids: OrthogonalSphericalShellGrid
using Oceananigans.TimeSteppers: update_state!
using SpeedyWeather: SpeedyWeather
using Test

const OffsetArray = Oceananigans.Grids.OffsetArrays.OffsetArray
const NumericalRadiationExt = Base.get_extension(Breeze, :BreezeNumericalRadiationExt)
const CloudMicrophysicsExt = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)
using .NumericalRadiationExt: batch_columns, column_batches, column_atmosphere, number_of_layers,
                              ColumnState, grid_interface_pressure

# On the CPU by default, as the other tests of the spectral core. BREEZE_TEST_SPECTRAL_GPU=true runs
# the same tests on the GPU, where the test environment can build the spherical harmonic transforms.
const spectral_arch = get(ENV, "BREEZE_TEST_SPECTRAL_GPU", "false") == "true" ? default_arch : CPU()
const FT = Float64
const truncation = 10
const Nz = 12
const pᵗ = 200.0   # Pa, the model top of the pressure-level grid
const epoch = DateTime(2000, 3, 20, 6)

# Layers that thin toward the ground
const σ_faces = let η = range(0, 1, length = Nz + 1)
    σ = collect(reverse(@. 0.6 * η^2 + 0.4 * η))
    σ[1] = 1; σ[end] = 0
    σ
end

top_pressure(vertical) = vertical == :pressure_level ? pᵗ : 0.0

spectral_grid(vertical) = vertical == :pressure_level ?
    spectral_column_grid(spectral_arch, FT; truncation, z = PressureLevelVerticalDiscretization(pᵗ .* (1 .- σ_faces), σ_faces)) :
    spectral_column_grid(spectral_arch, FT; truncation, σ_faces)

# The columns of `grid` as an (Nx, Ny) panel: the same longitudes and latitudes, in the same linear order
function panel_grid(grid, vertical, Nx, Ny)
    cpu_grid = on_architecture(CPU(), grid)
    N = size(grid, 1)
    z = vertical == :pressure_level ? PressureLevelVerticalDiscretization(pᵗ .* (1 .- σ_faces), σ_faces) : 1 .- σ_faces
    z_grid = RectilinearGrid(spectral_arch, FT; size = Oceananigans.Grids.ColumnEnsembleSize(Nz = Nz, ensemble = (Nx, Ny), Hz = 3),
                             z, topology = (Flat, Flat, Bounded))
    column_array(values) = on_architecture(spectral_arch, OffsetArray(reshape(collect(FT, values), Nx, Ny), 0, 0))
    λ = column_array([cpu_grid.λᶜᶜᵃ[i, 1] for i in 1:N])
    φ = column_array([cpu_grid.φᶜᶜᵃ[i, 1] for i in 1:N])
    A = column_array(ones(N))
    return OrthogonalSphericalShellGrid{Flat, Flat, Bounded}(spectral_arch, Nx, Ny, Nz, 0, 0, 3, one(FT),
                                                             λ, λ, λ, λ, φ, φ, φ, φ, z_grid.z,
                                                             A, A, A, A, A, A, A, A, A, A, A, A, FT(6.371e6), nothing)
end

coordinates(grid) = (cpu_grid = on_architecture(CPU(), grid);
                     ([cpu_grid.λᶜᶜᵃ[i, j] for i in 1:size(grid, 1), j in 1:size(grid, 2)],
                      [cpu_grid.φᶜᶜᵃ[i, j] for i in 1:size(grid, 1), j in 1:size(grid, 2)]))

# The surface as a coupler delivers it: skin temperature, emissivity and albedo of every column
function surface_fields(grid)
    λ, φ = coordinates(grid)
    temperature = Field{Center, Center, Nothing}(grid)
    emissivity = Field{Center, Center, Nothing}(grid)
    albedo = Field{Center, Center, Nothing}(grid)
    set!(temperature, @. 300 - 45 * sind(φ)^2 + 3 * cosd(2λ))
    set!(emissivity, @. 0.96 + 0.03 * cosd(φ)^2)
    set!(albedo, @. 0.06 + 0.5 * sind(φ)^4 + 0.025 * (1 + sind(3λ)))
    return (; temperature, emissivity, albedo)
end

# On the pure-σ grid the model top is at p = 0 and holds the whole atmosphere: nothing lies above it
function ecckd_radiation(grid, constants, vertical; kw...)
    surface = surface_fields(grid)
    overlying = vertical == :pressure_level ? (;) : (; overlying_atmosphere = nothing)
    return RadiativeTransferModel(grid, EcCKDOptics(clouds = CloudScatteringTables()), constants;
                                  surface_temperature = surface.temperature,
                                  surface_emissivity = surface.emissivity,
                                  surface_albedo = surface.albedo,
                                  solar_position = ApparentSolarPosition(; epoch),
                                  overlying..., kw...)
end

# Moist `HydrostaticDynamics` reads the depth of the layers, which only the pressure-level grid has
column_microphysics(vertical) = vertical == :pressure_level ?
    CloudMicrophysicsExt.OneMomentCloudMicrophysics(FT; cloud_formation = SaturationAdjustment(FT; equilibrium = MixedPhaseEquilibrium(FT))) :
    nothing

function column_model(grid, dynamics, vertical; with_radiation = true, kw...)
    constants = ThermodynamicConstants(FT)
    radiation = with_radiation ? ecckd_radiation(grid, constants, vertical; kw...) : nothing
    return AtmosphereModel(grid; dynamics, coriolis = nothing, radiation,
                           microphysics = column_microphysics(vertical),
                           formulation = LiquidIcePotentialTemperatureFormulation(exner_exponent = DryExponent()),
                           thermodynamic_constants = constants, clock = Clock{FT}(time = 0))
end

spectral_model(grid, vertical; kw...) =
    column_model(grid, HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5), vertical; kw...)

# The finite-volume dynamics on the same hybrid levels: those of the pressure-level grid, or pure σ
panel_dynamics(vertical) = vertical == :pressure_level ? HydrostaticDynamics(; surface_pressure = 1e5) :
    HydrostaticDynamics(; pressure_coefficient = zeros(Nz + 1), surface_pressure_coefficient = σ_faces, surface_pressure = 1e5)

panel_model(grid, vertical; kw...) = column_model(grid, panel_dynamics(vertical), vertical; kw...)

host(field) = Array(interior(field))

# A surface pressure wave, a warm and (with microphysics) moist tropics, and supersaturated layers
# that condense to liquid and ice
function set_moist_state!(model)
    λ, φ = coordinates(model.grid)
    set!(model; pˢ = reshape(@.(1e5 - 4000 * sind(φ)^2 + 800 * cosd(2λ) * cosd(φ)^2), size(λ)..., 1), θ = 300)
    p = host(model.dynamics.pressure)
    Π = host(model.dynamics.exner_function)
    T = @. max((300 - 40 * sind(φ)^2) * (p / 1e5)^0.19, 205 + 10 * (1 - min(p, 2e4) / 2e4))
    qˢ = @. 0.622 * 611.2 * exp(17.67 * (T - 273.15) / (T - 29.65)) / p
    humidity = @. 0.5 + 0.7 * exp(-((p - 7e4) / 1.2e4)^2) * (1 + cosd(3λ)) / 2 + 0.6 * exp(-((p - 3e4) / 6e3)^2) * cosd(φ)^4
    set!(model; θ = T ./ Π)
    isnothing(model.microphysics) || set!(model; qᵗ = @.(min(humidity * qˢ, 0.03) * (p > 1e4) + 3e-6))
    update_state!(model)
    return nothing
end

# The prognostic state of `source`, column for column
function copy_state!(model, source)
    shape = size(model.grid)
    set!(model; pˢ = reshape(host(source.dynamics.surface_pressure), shape[1], shape[2], 1), θ = 300)
    set!(model; θ = reshape(host(source.formulation.potential_temperature), shape))
    isnothing(model.microphysics) ||
        set!(model; qᵗ = reshape(host(source.moisture_density) ./ host(source.dynamics.density), shape))
    update_state!(model)
    return nothing
end

function column_results(model, radiation = model.radiation)
    N = size(model.grid, 1) * size(model.grid, 2)
    columns(field) = reshape(host(field), N, :)
    return (lw_up = columns(radiation.upwelling_longwave_flux),
            lw_dn = columns(radiation.downwelling_longwave_flux),
            sw_up = columns(radiation.upwelling_shortwave_flux),
            sw_dn = columns(radiation.downwelling_shortwave_flux),
            heating = columns(radiation.flux_divergence),
            temperature = columns(model.temperature),
            pressure = columns(model.dynamics.pressure),
            density = columns(model.dynamics.density),
            surface_pressure = columns(model.dynamics.surface_pressure))
end

# Another radiative transfer model of the state of `model`, solved once
function solve_radiation(model, vertical; kw...)
    radiation = ecckd_radiation(model.grid, model.thermodynamic_constants, vertical; kw...)
    _update_radiation!(radiation, model)
    return radiation
end

const flux_names = (:lw_up, :lw_dn, :sw_up, :sw_dn, :heating)
same_fluxes(a, b) = all(getfield(a, name) == getfield(b, name) for name in flux_names)
flux_difference(a, b) = maximum(maximum(abs, getfield(a, name) .- getfield(b, name)) for name in flux_names[1:4])

@testset "ecCKD radiation on the columns of the spectral core [$vertical]" for vertical in (:sigma, :pressure_level)
    grid = spectral_grid(vertical)
    N = size(grid, 1)
    model = spectral_model(grid, vertical)
    set_moist_state!(model)
    whole = column_results(model)
    radiation = model.radiation
    workspace = radiation.atmospheric_state
    constants = model.thermodynamic_constants
    g = constants.gravitational_acceleration
    Δσ = reshape(σ_faces[1:end-1] .- σ_faces[2:end], 1, Nz)
    Δp = Δσ .* (whole.surface_pressure .- top_pressure(vertical))

    @testset "The state the radiation sees" begin
        @test size(grid) == (N, 1, Nz)
        @test batch_columns(workspace) == N
        @test all(isfinite, whole.lw_up) && all(isfinite, whole.sw_up) && all(isfinite, whole.heating)

        # Cloud liquid and ice, day and night, and columns that differ
        if vertical == :pressure_level
            fields = model.microphysical_fields
            @test count(>(1e-6), host(fields.qˡ)) > N ÷ 10
            @test count(>(1e-6), host(fields.qⁱ)) > N ÷ 10
        end
        sunlit = count(<(-1), whole.sw_dn[:, end])
        @test N ÷ 4 < sunlit < 3N ÷ 4
        @test maximum(whole.surface_pressure) - minimum(whole.surface_pressure) > 3000

        # Layer amounts: the dry-air amount of every layer of the grid is its mass over the molar mass
        Nₑ = number_of_layers(workspace) - Nz
        @test (Nₑ > 0) == (vertical == :pressure_level)
        layer_mass = reverse(Array(workspace.dry_air)[:, Nₑ+1:end], dims = 2) .* constants.dry_air.molar_mass
        @test maximum(abs, layer_mass .* g ./ Δp .- 1) < 1e-12

        # Level pressures: A + B pˢ on the faces, with the layer pressures between them
        state = ColumnState(radiation, model, 0)
        level_pressure = [@allowscalar(grid_interface_pressure(i, 1, k, grid, state)) for i in 1:7:N, k in 1:Nz+1]
        hybrid_pressure = [top_pressure(vertical) + σ_faces[k] * (whole.surface_pressure[i] - top_pressure(vertical)) for i in 1:7:N, k in 1:Nz+1]
        @test maximum(abs, level_pressure .- hybrid_pressure) < 1e-13 * 1e5
        @test all(level_pressure[:, 1:end-1] .> whole.pressure[1:7:N, :] .> level_pressure[:, 2:end])
    end

    @testset "The column's heating is the flux that enters it" begin
        net = whole.lw_up .+ whole.lw_dn .+ whole.sw_up .+ whole.sw_dn
        Δz = Δp ./ (g .* whole.density)   # the depth of the layers in the grid's coordinate
        absorbed = sum(whole.heating .* Δz, dims = 2)
        @test maximum(abs, absorbed .- (net[:, 1:1] .- net[:, end:end])) < 1e-10 * maximum(abs, net)

        # The tendency of ρθ carries it: against the same state without radiation
        dark = spectral_model(grid, vertical; with_radiation = false)
        set_moist_state!(dark)
        Gρθ = reshape(host(model.timestepper.Gⁿ.ρθ) .- host(dark.timestepper.Gⁿ.ρθ), N, Nz)
        Π = reshape(host(model.dynamics.exner_function), N, Nz)
        expected = whole.heating ./ (constants.dry_air.heat_capacity .* Π)
        @test maximum(abs, Gρθ .- expected) < 0.05 * maximum(abs, expected)
        @test maximum(abs, expected) > 0
    end

    # The same state solved in batches: 7 columns, a third of the columns (the last batch overlaps
    # the one before it), and more than there are (one batch)
    unbatched = solve_radiation(model, vertical)
    reference = column_results(model, unbatched)

    @testset "Another solve of the same state" begin
        @test flux_difference(reference, whole) < 1e-9
    end

    @testset "Batches of $batch columns" for batch in (7, N ÷ 3 + 1, 2N)
        batched = solve_radiation(model, vertical; column_batch_size = batch)
        batched_workspace = batched.atmospheric_state
        Nb = min(batch, N)
        @test batch_columns(batched_workspace) == Nb
        offsets = collect(column_batches(batched_workspace, grid))
        @test length(offsets) == cld(N, Nb) && last(offsets) == N - Nb
        @test same_fluxes(column_results(model, batched), reference)

        # The host copy of a column (the reference path of the kernel) finds the column's batch
        for i in (1, 8, N - 3, N)
            a = column_atmosphere(batched, model, i, 1)
            b = column_atmosphere(unbatched, model, i, 1)
            @test a.interface_pressures == b.interface_pressures
            @test a.layer_temperatures == b.layer_temperatures
            @test a.interface_temperatures == b.interface_temperatures
            @test a.gases.H₂O == b.gases.H₂O
        end
    end

    @testset "The same columns as an (Nx, Ny) panel" begin
        Nx = first(n for n in (16, 12, 8, 6, 4, 3, 2) if N % n == 0)
        Ny = N ÷ Nx
        panel = panel_model(panel_grid(grid, vertical, Nx, Ny), vertical)
        copy_state!(panel, model)
        panel_reference = column_results(panel)

        # Rows of the panel and batches of columns that are not rows: bit for bit
        for kw in ((; column_batches = 3), (; column_batch_size = Nx + 1))
            @test same_fluxes(column_results(panel, solve_radiation(panel, vertical; kw...)), panel_reference)
        end

        # The finite-volume dynamics diagnoses the state of the spectral one
        @test whole.surface_pressure == panel_reference.surface_pressure
        @test maximum(abs, panel_reference.pressure ./ whole.pressure .- 1) < 1e-12
        @test maximum(abs, panel_reference.temperature ./ whole.temperature .- 1) < 1e-12
        @test flux_difference(panel_reference, whole) < 1e-9
        @test maximum(abs, panel_reference.heating .- whole.heating) < 1e-9 * maximum(abs, whole.heating)
    end
end
