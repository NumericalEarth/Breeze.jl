include(joinpath(@__DIR__, "setup.jl"))

#####
##### Radiation through the RRTMGP extension: gray, clear-sky and all-sky optics, surface
##### properties, and the scheduling of the radiation updates. The tests share their single-column
##### models, so they are in one file, where those compile once.
#####

using Breeze
using Breeze.Thermodynamics: dry_air_gas_constant
using Dates
using GPUArraysCore: @allowscalar
using Oceananigans
using Oceananigans.Units
using Test

# Trigger RRTMGP + netCDF lookup table loading
using ClimaComms
using NCDatasets
using RRTMGP

@testset "All-sky full-spectrum RadiativeTransferModel [$FT]" for FT in test_float_types()

    @testset "Constructor argument errors" begin
        Oceananigans.defaults.FloatType = FT
        topology = (Flat, Flat, Bounded)
        grid = RectilinearGrid(default_arch; size=4, x=0, y=45, z=(0, 10kilometers), topology)
        constants = ThermodynamicConstants()

        # Error: providing surface_albedo along with direct_surface_albedo
        @test_throws ArgumentError RadiativeTransferModel(grid, AllSkyOptics(), constants;
                                                          surface_temperature = 300,
                                                          surface_albedo = 0.1,
                                                          direct_surface_albedo = 0.1)

        # Error: providing surface_albedo along with diffuse_surface_albedo
        @test_throws ArgumentError RadiativeTransferModel(grid, AllSkyOptics(), constants;
                                                          surface_temperature = 300,
                                                          surface_albedo = 0.1,
                                                          diffuse_surface_albedo = 0.1)

        # Error: providing no albedo at all
        @test_throws ArgumentError RadiativeTransferModel(grid, AllSkyOptics(), constants;
                                                          surface_temperature = 300)
    end

    @testset "Optional surface temperature" begin
        Oceananigans.defaults.FloatType = FT
        topology = (Flat, Flat, Bounded)
        grid = RectilinearGrid(default_arch; size=4, x=0, y=45, z=(0, 10kilometers), topology)
        constants = ThermodynamicConstants()

        # Legal to construct without one (a coupled model binds it later)...
        radiation = RadiativeTransferModel(grid, AllSkyOptics(), constants; surface_albedo = 0.1)
        @test isnothing(radiation.surface_radiation.surface_temperature)

        # ...but solving before anything is bound fails loudly.
        @test_throws ArgumentError Breeze.AtmosphereModels._update_radiation!(radiation, nothing)
    end

    @testset "Single column grid with clouds [$(FT)]" begin
        Oceananigans.defaults.FloatType = FT
        topology = (Flat, Flat, Bounded)
        grid = RectilinearGrid(default_arch; size=16, x=0, y=45, z=(0, 10kilometers), topology)
        constants = ThermodynamicConstants()
        reference_state = ReferenceState(grid, constants;
                                         base_pressure = 101325,
                                         potential_temperature = 300)
        dynamics = AnelasticDynamics(reference_state)

        # Create clear-sky and all-sky radiation models
        clear_sky_radiation = RadiativeTransferModel(grid, ClearSkyOptics(), constants;
                                                     surface_temperature = 300,
                                                     surface_emissivity = 0.98,
                                                     surface_albedo = 0.1,
                                                     solar_constant = 1361)

        all_sky_radiation = RadiativeTransferModel(grid, AllSkyOptics(), constants;
                                                   surface_temperature = 300,
                                                   surface_emissivity = 0.98,
                                                   surface_albedo = 0.1,
                                                   solar_constant = 1361,
                                                   liquid_effective_radius = ConstantRadiusParticles(10e-6),
                                                   ice_effective_radius = ConstantRadiusParticles(30e-6))

        # Use noon on summer solstice at 45°N for good solar illumination
        clock = Clock(time=DateTime(2024, 6, 21, 12, 0, 0))

        # Use saturation adjustment microphysics to generate cloud condensate
        microphysics = SaturationAdjustment(equilibrium=WarmPhaseEquilibrium())

        clear_model = AtmosphereModel(grid; clock, dynamics, microphysics,
                                      formulation=:LiquidIcePotentialTemperature,
                                      radiation=clear_sky_radiation)

        all_sky_model = AtmosphereModel(grid; clock, dynamics, microphysics,
                                        formulation=:LiquidIcePotentialTemperature,
                                        radiation=all_sky_radiation)

        # Set up an initial condition that produces clouds in some layers
        # High moisture in the mid-troposphere will saturate and produce cloud condensate
        θ(z) = 300 + 0.005 * z / 1000  # Weak lapse rate
        qᵗ(z) = 0.020 * exp(-z / 3000)  # High moisture to ensure saturation

        set!(clear_model; θ=θ, qᵗ=qᵗ)
        set!(all_sky_model; θ=θ, qᵗ=qᵗ)

        # Get fluxes
        ℐ_lw_up_clear = clear_sky_radiation.upwelling_longwave_flux
        ℐ_lw_dn_clear = clear_sky_radiation.downwelling_longwave_flux
        ℐ_sw_up_clear = clear_sky_radiation.upwelling_shortwave_flux
        ℐ_sw_dn_clear = clear_sky_radiation.downwelling_shortwave_flux

        ℐ_lw_up_allsky = all_sky_radiation.upwelling_longwave_flux
        ℐ_lw_dn_allsky = all_sky_radiation.downwelling_longwave_flux
        ℐ_sw_up_allsky = all_sky_radiation.upwelling_shortwave_flux
        ℐ_sw_dn_allsky = all_sky_radiation.downwelling_shortwave_flux

        # Basic sanity: sign convention and finite values for all-sky
        @test all(isfinite, interior(ℐ_lw_up_allsky))
        @test all(isfinite, interior(ℐ_lw_dn_allsky))
        @test all(isfinite, interior(ℐ_sw_up_allsky))
        @test all(isfinite, interior(ℐ_sw_dn_allsky))

        # Allow small numerical tolerance (wider for Float32)
        ε = FT == Float32 ? FT(1e-2) : FT(1e-6)
        @test all(interior(ℐ_lw_up_allsky) .≥ -ε)
        @test all(interior(ℐ_lw_dn_allsky) .≤ ε)
        @test all(interior(ℐ_sw_up_allsky) .≥ -ε)
        @test all(interior(ℐ_sw_dn_allsky) .≤ ε)

        # The Oceananigans output field must retain RRTMGP's upward shortwave flux.
        # (`longwave_solver` holds the combined RRTMGP solver for full-spectrum optics.)
        rrtmgp_sw_up_allsky = Array(RRTMGP.sw_flux_up(all_sky_radiation.longwave_solver))
        @test vec(Array(interior(ℐ_sw_up_allsky))) == vec(rrtmgp_sw_up_allsky)

        # Atmospheric scattering and surface reflection must send shortwave back up.
        @allowscalar @test ℐ_sw_up_allsky[1, 1, size(grid, 3) + 1] > 0

        # Surface upwelling LW should be significant
        @allowscalar @test ℐ_lw_up_allsky[1, 1, 1] > 100

        # Check that cloud condensate was actually produced
        qˡ = all_sky_model.microphysical_fields.qˡ
        total_cloud_liquid = sum(interior(qˡ))
        @test total_cloud_liquid > 0  # Should have some cloud liquid

        # All-sky should differ from clear-sky when clouds are present
        # The difference should be noticeable in at least one flux component
        lw_up_diff = sum(abs, interior(ℐ_lw_up_allsky) .- interior(ℐ_lw_up_clear))
        sw_up_diff = sum(abs, interior(ℐ_sw_up_allsky) .- interior(ℐ_sw_up_clear))
        sw_dn_diff = sum(abs, interior(ℐ_sw_dn_allsky) .- interior(ℐ_sw_dn_clear))

        # At least one of LW or SW should show a difference due to clouds
        # (The magnitude depends on cloud amount, but should be non-zero)
        @test (lw_up_diff > 0) || (sw_up_diff > 0) || (sw_dn_diff > 0)
    end

    @testset "Custom effective radius models [$FT]" begin
        Oceananigans.defaults.FloatType = FT
        topology = (Flat, Flat, Bounded)
        grid = RectilinearGrid(default_arch; size=8, x=0, y=45, z=(0, 10kilometers), topology)
        constants = ThermodynamicConstants()
        reference_state = ReferenceState(grid, constants;
                                         base_pressure = 101325,
                                         potential_temperature = 300)
        dynamics = AnelasticDynamics(reference_state)

        # Test with custom effective radii
        small_droplets = ConstantRadiusParticles(5e-6)
        large_ice = ConstantRadiusParticles(50e-6)

        radiation = RadiativeTransferModel(grid, AllSkyOptics(), constants;
                                           surface_temperature = 300,
                                           surface_albedo = 0.1,
                                           liquid_effective_radius = small_droplets,
                                           ice_effective_radius = large_ice)

        # Verify the effective radius models are stored correctly
        @test radiation.liquid_effective_radius.radius == FT(5e-6)
        @test radiation.ice_effective_radius.radius == FT(50e-6)

        clock = Clock(time=DateTime(2024, 6, 21, 12, 0, 0))
        microphysics = SaturationAdjustment()
        model = AtmosphereModel(grid; clock, dynamics, microphysics, radiation)

        θ(z) = 300
        qᵗ(z) = 0.015 * exp(-z / 2500)
        set!(model; θ=θ, qᵗ=qᵗ)

        # Should run without error
        @test all(isfinite, interior(radiation.upwelling_longwave_flux))
    end

    # Breeze's cloud fraction is binary, so McICA's random draws cannot change the sampled cloud
    # mask (`rand() ≥ 1 - 1` always, `rand() ≥ 1 - 0` never). All-sky radiation with clouds is then
    # deterministic and column-local, and batching must reproduce the unbatched fluxes exactly.
    @testset "Column batching reproduces the unbatched cloudy solve [$(FT)]" begin
        Oceananigans.defaults.FloatType = FT

        Nx, Ny, Nz = 4, 7, 8
        grid = RectilinearGrid(default_arch; size=(Nx, Ny, Nz),
                               x=(0, 1kilometers), y=(0, 1kilometers), z=(0, 10kilometers),
                               topology=(Periodic, Periodic, Bounded))

        constants = ThermodynamicConstants()
        reference_state = ReferenceState(grid, constants;
                                         base_pressure = 101325,
                                         potential_temperature = 300)
        dynamics = AnelasticDynamics(reference_state)
        microphysics = SaturationAdjustment(equilibrium=WarmPhaseEquilibrium())
        solar_position = ApparentSolarPosition(coordinate = (0, 45), epoch = DateTime(2024, 6, 21, 12))

        # Moisture varies in y, so some columns are cloudy and others are not
        L = 1kilometers
        θ(x, y, z) = 300 + 0.005 * z / 1000 + 2 * sin(2π * x / L)
        qᵗ(x, y, z) = 0.020 * (y / L)^2 * exp(-z / 3000)

        function solve_all_sky(column_batches)
            radiation = RadiativeTransferModel(grid, AllSkyOptics(), constants;
                                               solar_position,
                                               surface_temperature = 300,
                                               surface_albedo = 0.1,
                                               column_batches)

            model = AtmosphereModel(grid; dynamics, microphysics, radiation,
                                    clock = Clock(time=DateTime(2024, 6, 21, 12)),
                                    formulation = :LiquidIcePotentialTemperature)
            set!(model; θ, qᵗ)

            return radiation, model
        end

        unbatched, model = solve_all_sky(nothing)

        # Clouds in some columns but not all
        column_liquid = sum(Array(interior(model.microphysical_fields.qˡ)), dims=3)
        @test any(column_liquid .> 0)
        @test any(column_liquid .== 0)

        # Two batches of four rows that overlap on row 4, then seven disjoint batches of one row
        for (column_batches, batch_rows) in ((2, 4), (7, 1))
            batched, _ = solve_all_sky(column_batches)
            @test batched.longwave_solver.grid_params.ncol == batch_rows * Nx

            for name in (:upwelling_longwave_flux, :downwelling_longwave_flux,
                         :upwelling_shortwave_flux, :downwelling_shortwave_flux,
                         :flux_divergence)

                ℐ = Array(interior(getproperty(unbatched, name)))
                ℐᵇ = Array(interior(getproperty(batched, name)))

                @test all(isfinite, ℐ)
                @test ℐᵇ == ℐ
            end
        end
    end
end

#####
##### Formerly `clear_sky_radiative_transfer.jl`
#####

using Breeze
using Dates
using GPUArraysCore: @allowscalar
using Oceananigans
using Oceananigans.Units
using Test

# Trigger RRTMGP + netCDF lookup table loading
using ClimaComms
using NCDatasets
using RRTMGP

@testset "Clear-sky full-spectrum RadiativeTransferModel" begin

    @testset "Constructor argument errors" begin
        FT = Float64
        Oceananigans.defaults.FloatType = FT

        Nz = 4
        grid = RectilinearGrid(default_arch; size=Nz, x=0.0, y=45.0, z=(0, 10kilometers),
                               topology=(Flat, Flat, Bounded))
        constants = ThermodynamicConstants()

        # Error: providing surface_albedo along with direct_surface_albedo
        @test_throws ArgumentError RadiativeTransferModel(grid, ClearSkyOptics(), constants;
                                                          surface_temperature = 300,
                                                          surface_albedo = 0.1,
                                                          direct_surface_albedo = 0.1)

        # Error: providing surface_albedo along with diffuse_surface_albedo
        @test_throws ArgumentError RadiativeTransferModel(grid, ClearSkyOptics(), constants;
                                                          surface_temperature = 300,
                                                          surface_albedo = 0.1,
                                                          diffuse_surface_albedo = 0.1)

        # Error: providing surface_albedo along with both direct and diffuse
        @test_throws ArgumentError RadiativeTransferModel(grid, ClearSkyOptics(), constants;
                                                          surface_temperature = 300,
                                                          surface_albedo = 0.1,
                                                          direct_surface_albedo = 0.1,
                                                          diffuse_surface_albedo = 0.1)

        # Error: providing only direct_surface_albedo without diffuse
        @test_throws ArgumentError RadiativeTransferModel(grid, ClearSkyOptics(), constants;
                                                          surface_temperature = 300,
                                                          direct_surface_albedo = 0.1)

        # Error: providing only diffuse_surface_albedo without direct
        @test_throws ArgumentError RadiativeTransferModel(grid, ClearSkyOptics(), constants;
                                                          surface_temperature = 300,
                                                          diffuse_surface_albedo = 0.1)

        # Error: providing no albedo at all
        @test_throws ArgumentError RadiativeTransferModel(grid, ClearSkyOptics(), constants;
                                                          surface_temperature = 300)
    end
    @testset "Single column grid [$(FT)]" for FT in test_float_types()
        Oceananigans.defaults.FloatType = FT

        Nz = 8
        grid = RectilinearGrid(default_arch; size=Nz, x=0.0, y=45.0, z=(0, 10kilometers),
                               topology=(Flat, Flat, Bounded))

        constants = ThermodynamicConstants()
        reference_state = ReferenceState(grid, constants;
                                         base_pressure = 101325,
                                         potential_temperature = 300)
        dynamics = AnelasticDynamics(reference_state)

        radiation = RadiativeTransferModel(grid, ClearSkyOptics(), constants;
                                           surface_temperature = 300,
                                           surface_emissivity = 0.98,
                                           surface_albedo = 0.1,
                                           solar_constant = 1361)

        # Use noon on summer solstice at 45°N for good solar illumination
        clock = Clock(time=DateTime(2024, 6, 21, 12, 0, 0))
        model = AtmosphereModel(grid; clock, dynamics, formulation=:LiquidIcePotentialTemperature, radiation)

        θ(z) = 300 + 0.01 * z / 1000
        qᵗ(z) = 0.015 * exp(-z / 2500)
        set!(model; θ=θ, qᵗ=qᵗ)

        ℐ_lw_up = radiation.upwelling_longwave_flux
        ℐ_lw_dn = radiation.downwelling_longwave_flux
        ℐ_sw_up = radiation.upwelling_shortwave_flux
        ℐ_sw_dn = radiation.downwelling_shortwave_flux

        # Basic sanity: sign convention and finite values
        @test all(isfinite, interior(ℐ_lw_up))
        @test all(isfinite, interior(ℐ_lw_dn))
        @test all(isfinite, interior(ℐ_sw_up))
        @test all(isfinite, interior(ℐ_sw_dn))

        # Allow small numerical tolerance (wider for Float32)
        ε = FT == Float32 ? FT(1e-2) : FT(1e-6)
        @test all(interior(ℐ_lw_up) .≥ -ε)
        @test all(interior(ℐ_lw_dn) .≤ ε)
        @test all(interior(ℐ_sw_up) .≥ -ε)
        @test all(interior(ℐ_sw_dn) .≤ ε)

        @allowscalar begin
            # Surface upwelling LW should be significant.
            @test ℐ_lw_up[1, 1, 1] > 100

            # The nonzero-albedo surface should reflect shortwave upward.
            @test ℐ_sw_up[1, 1, 1] > 0
        end

        # The Oceananigans output field must retain RRTMGP's upward shortwave flux.
        # (`longwave_solver` holds the combined RRTMGP solver for full-spectrum optics.)
        rrtmgp_sw_up = Array(RRTMGP.sw_flux_up(radiation.longwave_solver))
        @test vec(Array(interior(ℐ_sw_up))) == vec(rrtmgp_sw_up)

        # Integrating -∂ℐ_net/∂z over the column must recover the complete
        # boundary-flux difference, including reflected and scattered shortwave.
        # This fails if `flux_divergence` drops any of the four streams.
        ℐ_net = vec(Array(interior(ℐ_lw_up))) .+
                vec(Array(interior(ℐ_lw_dn))) .+
                vec(Array(interior(ℐ_sw_up))) .+
                vec(Array(interior(ℐ_sw_dn)))

        # The signed Breeze sum must equal RRTMGP's longwave-plus-shortwave net flux.
        rrtmgp_net = vec(Array(RRTMGP.lw_flux_net(radiation.longwave_solver))) .+
                     vec(Array(RRTMGP.sw_flux_net(radiation.longwave_solver)))
        @test ℐ_net ≈ rrtmgp_net rtol = sqrt(eps(FT))

        Δz = 10kilometers / Nz  # the grid is uniform in z
        column_heating = Δz * sum(Array(interior(radiation.flux_divergence)))
        @test column_heating ≈ ℐ_net[1] - ℐ_net[end] rtol = sqrt(eps(FT))
    end

    @testset "Geographic longitude and latitude on a LatitudeLongitudeGrid [$(FT)]" for FT in test_float_types()
        Nx, Ny = 3, 4
        grid = LatitudeLongitudeGrid(default_arch, FT; size=(Nx, Ny, 4),
                                     longitude=(100, 140), latitude=(10, 50), z=(0, 10kilometers))

        radiation = RadiativeTransferModel(grid, ClearSkyOptics(), ThermodynamicConstants(FT);
                                           surface_temperature = 300,
                                           surface_emissivity = 0.98,
                                           surface_albedo = 0.1)

        # RRTMGP orders the columns with i varying fastest.
        λ = repeat(Array(λnodes(grid, Center())), Ny)
        φ = repeat(Array(φnodes(grid, Center())), inner=Nx)
        @test Array(radiation.atmospheric_state.lon) ≈ λ
        @test Array(radiation.atmospheric_state.lat) ≈ φ
    end

    # A dry isothermal column in exact hydrostatic balance, p = p₀ exp(-z / H). The compressible
    # pressure carries no-flux halos at both ends, so the boundary levels must be extrapolated
    # rather than interpolated across the halo, which would put them onto the adjacent layer, halve
    # the boundary layers' pressure thickness and dry-air column, and leave a single-layer column
    # with none at all.
    @testset "Boundary level pressures and column dry air [$(FT), Nz = $Nz]" for FT in test_float_types(), Nz in (1, 4)
        Oceananigans.defaults.FloatType = FT
        constants = ThermodynamicConstants(FT)
        g = constants.gravitational_acceleration
        Rᵈ = dry_air_gas_constant(constants)
        p₀ = FT(101325)
        T₀ = FT(250)
        H = Rᵈ * T₀ / g
        Lz = 10kilometers

        grid = RectilinearGrid(default_arch; size=Nz, x=0.0, y=45.0, z=(0, Lz),
                               topology=(Flat, Flat, Bounded))

        dynamics = CompressibleDynamics(ExplicitTimeStepping(); base_pressure=p₀)
        radiation = RadiativeTransferModel(grid, ClearSkyOptics(), constants;
                                           surface_temperature = 300,
                                           surface_emissivity = 0.98,
                                           surface_albedo = 0.1,
                                           solar_constant = 1361)

        clock = Clock(time=DateTime(2024, 6, 21, 12, 0, 0))
        model = AtmosphereModel(grid; clock, dynamics, radiation, thermodynamic_constants=constants)
        ρ_exact(z) = p₀ * exp(-z / H) / (Rᵈ * T₀)
        set!(model; ρ=ρ_exact, T=T₀, qᵗ=0, enforce_mass_conservation=false)

        as = radiation.atmospheric_state
        p_lev = vec(Array(as.p_lev))
        p_lay = vec(Array(view(as.layerdata, 2, :, 1)))
        column_dry = vec(Array(view(as.layerdata, 1, :, 1)))

        @test p_lev[1] ≈ p₀ rtol=10sqrt(eps(FT))
        @test p_lev[Nz+1] ≈ p₀ * exp(-Lz / H) rtol=10sqrt(eps(FT))
        @test all(p_lev[1:Nz] .> p_lay .> p_lev[2:Nz+1])

        # The dry-air column (molecules / cm²) of the whole domain is the hydrostatic mass p / g
        # between its bottom and top faces.
        ℕᴬ = FT(6.02214076e23)
        mᵈ = constants.dry_air.molar_mass  # kg / mol
        total_column_dry = (p₀ - p₀ * exp(-Lz / H)) / g / mᵈ * ℕᴬ / FT(1e4)
        @test sum(column_dry) ≈ total_column_dry rtol=10sqrt(eps(FT))
    end

    @testset "Column batch rows" begin
        resolve_column_batch_rows = Breeze.AtmosphereModels.resolve_column_batch_rows

        @test resolve_column_batch_rows(nothing, 6) == 6  # unbatched
        @test resolve_column_batch_rows(1, 6) == 6        # one batch
        @test resolve_column_batch_rows(3, 6) == 2
        @test resolve_column_batch_rows(4, 6) == 2        # at most 4 batches: three of 2 rows
        @test resolve_column_batch_rows(6, 6) == 1
        @test resolve_column_batch_rows(2, 7) == 4        # rows need not divide Ny

        @test_throws ArgumentError resolve_column_batch_rows(0, 6)
        @test_throws ArgumentError resolve_column_batch_rows(7, 6)  # more batches than rows
    end

    # Clear-sky radiation is deterministic and column-local, so solving the domain in batches must
    # reproduce the unbatched fluxes exactly.
    @testset "Column batching reproduces the unbatched solve [$(FT)]" for FT in test_float_types()
        Oceananigans.defaults.FloatType = FT

        Nx, Ny, Nz = 4, 7, 8
        grid = RectilinearGrid(default_arch; size=(Nx, Ny, Nz),
                               x=(0, 1kilometers), y=(0, 1kilometers), z=(0, 10kilometers),
                               topology=(Periodic, Periodic, Bounded))

        constants = ThermodynamicConstants()
        reference_state = ReferenceState(grid, constants;
                                         base_pressure = 101325,
                                         potential_temperature = 300)
        dynamics = AnelasticDynamics(reference_state)
        solar_position = ApparentSolarPosition(coordinate = (0, 45), epoch = DateTime(2024, 6, 21, 12))

        # Horizontally varying state and albedo, so a column solved against the wrong slab of state
        # or boundary conditions changes the fluxes.
        L = 1kilometers
        θ(x, y, z) = 300 + 0.01 * z / 1000 + 2 * sin(2π * x / L) * cos(2π * y / L)
        qᵗ(x, y, z) = (0.010 + 0.005 * y / L) * exp(-z / 2500)
        α = Field{Center, Center, Nothing}(grid)
        set!(α, (x, y) -> 0.1 + 0.3 * x / L + 0.2 * y / L)

        function solve_clear_sky(column_batches)
            radiation = RadiativeTransferModel(grid, ClearSkyOptics(), constants;
                                               solar_position,
                                               surface_temperature = 300,
                                               surface_albedo = α,
                                               column_batches)

            model = AtmosphereModel(grid; dynamics, radiation,
                                    clock = Clock(time=DateTime(2024, 6, 21, 12)),
                                    formulation = :LiquidIcePotentialTemperature)
            set!(model; θ, qᵗ)

            return radiation
        end

        unbatched = solve_clear_sky(nothing)
        @test unbatched.longwave_solver.grid_params.ncol == Nx * Ny
        @test !occursin("column_batches", sprint(show, unbatched))

        # Two batches of four rows that overlap on row 4, then seven disjoint batches of one row
        for (column_batches, batch_rows) in ((2, 4), (7, 1))
            batched = solve_clear_sky(column_batches)
            @test batched.longwave_solver.grid_params.ncol == batch_rows * Nx
            @test occursin("column_batches: $column_batches × $(batch_rows * Nx) columns ($batch_rows of $Ny rows)",
                           sprint(show, batched))

            for name in (:upwelling_longwave_flux, :downwelling_longwave_flux,
                         :upwelling_shortwave_flux, :downwelling_shortwave_flux,
                         :flux_divergence)

                ℐ = Array(interior(getproperty(unbatched, name)))
                ℐᵇ = Array(interior(getproperty(batched, name)))

                @test all(isfinite, ℐ)
                @test ℐᵇ == ℐ
            end
        end

        # The fluxes vary across the domain, so the comparison is not between uniform fields.
        ℐ_sw_up = Array(interior(unbatched.upwelling_shortwave_flux))
        @test !all(ℐ_sw_up .== ℐ_sw_up[1, 1, 1])
    end
end

#####
##### Formerly `radiative_surface_properties.jl`
#####

using Breeze
using Dates
using Oceananigans
using Oceananigans.Fields: ConstantField
using Oceananigans.Units
using Test

# Trigger RRTMGP + netCDF lookup table loading
using ClimaComms
using NCDatasets
using RRTMGP

# The surface emissivity and albedos may be scalars or 2D fields. RRTMGP stores them band by band and
# column by column, in arrays only Breeze writes, so a field-valued property that never gets
# transferred leaves the solver reading its own uninitialized allocation: a silently wrong albedo at
# best, NaN fluxes at worst. These tests check the transfer for all three optics types, at
# construction and again after a solve (so a property that evolves is picked up).

# Compare against the column ordering the extension actually uses, rather than a copy of it.
using Breeze.AtmosphereModels: column_index

# All-sky and clear-sky keep both RTE solvers inside one `RRTMGPSolver`, which publishes accessors;
# gray keeps a `NoScatLWRTE` and a `NoScatSWRTE` side by side, which do not.
function rrtmgp_surface_arrays(radiation)
    solver = radiation.longwave_solver

    isnothing(radiation.shortwave_solver) &&
        return (Array(RRTMGP.surface_emissivity(solver)),
                Array(RRTMGP.direct_sw_surface_albedo(solver)),
                Array(RRTMGP.diffuse_sw_surface_albedo(solver)))

    return (Array(solver.bcs.sfc_emis),
            Array(radiation.shortwave_solver.bcs.sfc_alb_direct),
            Array(radiation.shortwave_solver.bcs.sfc_alb_diffuse))
end

# What RRTMGP's (nband, ncolumn) array should hold: every band of a column carrying that column's
# field value. Comparing whole arrays means a failure reports the mismatch, not just `false`.
function expected_surface_array(field, grid, Nband)
    Nx, Ny, _ = size(grid)
    values = Array(interior(field))
    expected = similar(values, Nband, Nx * Ny)

    for j in 1:Ny, i in 1:Nx
        expected[:, column_index(i, j, Nx)] .= values[i, j, 1]
    end

    return expected
end

@testset "Field-valued surface radiative properties [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT

    Nx = Ny = 4
    Nz = 8

    grid = RectilinearGrid(default_arch; size = (Nx, Ny, Nz),
                           x = (0, 1kilometers), y = (0, 1kilometers), z = (0, 10kilometers),
                           topology = (Periodic, Periodic, Bounded))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants; base_pressure = 101325,
                                     potential_temperature = 300)
    dynamics = AnelasticDynamics(reference_state)

    # Horizontally varying properties, so a per-column transfer is distinguishable from a
    # domain-uniform fill.
    α = Field{Center, Center, Nothing}(grid)
    ε = Field{Center, Center, Nothing}(grid)
    set!(α, [0.10 + 0.50 * (i - 1) / Nx for i in 1:Nx, j in 1:Ny, k in 1:1])
    set!(ε, [0.90 + 0.09 * (j - 1) / Ny for i in 1:Nx, j in 1:Ny, k in 1:1])

    solar_position = ApparentSolarPosition(coordinate = (0, 45), epoch = DateTime(2024, 6, 21, 12))

    # Gray optics solves the shortwave without scattering, so `NoScatSWRTE` never reflects at the
    # surface and the albedo arrays, though transferred, do not influence the gray fluxes. The gray
    # albedo assertions below therefore cover the transfer only; the emissivity assertions bear on
    # the gray longwave, which does use them.
    optics = (GrayOptics(), ClearSkyOptics(), AllSkyOptics())

    for optic in optics
        @testset "$(summary(optic))" begin
            radiation = RadiativeTransferModel(grid, optic, constants;
                                               solar_position,
                                               surface_temperature = 300,
                                               surface_emissivity = ε,
                                               surface_albedo = α)

            ε₀, αᵈ₀, αˢ₀ = rrtmgp_surface_arrays(radiation)
            @test ε₀ ≈ expected_surface_array(ε, grid, size(ε₀, 1))      # emissivity at construction
            @test αᵈ₀ ≈ expected_surface_array(α, grid, size(αᵈ₀, 1))    # direct albedo at construction
            @test αˢ₀ ≈ expected_surface_array(α, grid, size(αˢ₀, 1))    # diffuse albedo at construction

            model = AtmosphereModel(grid; dynamics, radiation,
                                    clock = Clock(time = DateTime(2024, 6, 21, 12)),
                                    microphysics = SaturationAdjustment(equilibrium = WarmPhaseEquilibrium()),
                                    formulation = :LiquidIcePotentialTemperature)

            set!(model; θ = (x, y, z) -> 300 + 0.005 * z / 1000,
                        qᵗ = (x, y, z) -> 0.010 * exp(-z / 3000))

            # A property that changes between solves must be re-read, not frozen at construction.
            set!(α, (x, y) -> 0.7 - 0.5 * x / 1kilometers)

            Breeze.AtmosphereModels._update_radiation!(radiation, model)

            ε₀, αᵈ₀, αˢ₀ = rrtmgp_surface_arrays(radiation)
            @test ε₀ ≈ expected_surface_array(ε, grid, size(ε₀, 1))      # emissivity after a solve
            @test αᵈ₀ ≈ expected_surface_array(α, grid, size(αᵈ₀, 1))    # updated direct albedo
            @test αˢ₀ ≈ expected_surface_array(α, grid, size(αˢ₀, 1))    # updated diffuse albedo

            @test all(isfinite, Array(interior(radiation.flux_divergence)))
            @test all(isfinite, Array(interior(radiation.upwelling_longwave_flux)))
            @test all(isfinite, Array(interior(radiation.downwelling_shortwave_flux)))
        end
    end

    # Scalars are the common case and must land in every band of every column too.
    @testset "Scalar properties" begin
        radiation = RadiativeTransferModel(grid, AllSkyOptics(), constants;
                                           solar_position,
                                           surface_temperature = 300,
                                           surface_emissivity = 0.97,
                                           surface_albedo = 0.23)

        ε₀, αᵈ₀, αˢ₀ = rrtmgp_surface_arrays(radiation)
        @test all(ε₀ .≈ FT(0.97))
        @test all(αᵈ₀ .≈ FT(0.23))
        @test all(αˢ₀ .≈ FT(0.23))
    end

    # The direct and diffuse albedos may be given separately and may differ. Each has to reach its
    # own RRTMGP array, rather than both picking up whichever field was materialized last.
    @testset "Distinct direct and diffuse albedos" begin
        αᵈ = Field{Center, Center, Nothing}(grid)
        αˢ = Field{Center, Center, Nothing}(grid)
        set!(αᵈ, (x, y) -> 0.15 + 0.40 * x / 1kilometers)
        set!(αˢ, (x, y) -> 0.60 - 0.40 * y / 1kilometers)

        radiation = RadiativeTransferModel(grid, AllSkyOptics(), constants;
                                           solar_position,
                                           surface_temperature = 300,
                                           surface_emissivity = 0.98,
                                           direct_surface_albedo = αᵈ,
                                           diffuse_surface_albedo = αˢ)

        ε₀, αᵈ₀, αˢ₀ = rrtmgp_surface_arrays(radiation)
        @test all(ε₀ .≈ FT(0.98))
        @test αᵈ₀ ≈ expected_surface_array(αᵈ, grid, size(αᵈ₀, 1))
        @test αˢ₀ ≈ expected_surface_array(αˢ, grid, size(αˢ₀, 1))
    end

    # Emissivity and albedo are fractions. A scalar outside [0, 1] is a user error — an albedo in
    # percent, say — and is rejected at construction rather than integrated forward.
    @testset "Out-of-range scalars" begin
        @test_throws ArgumentError RadiativeTransferModel(grid, GrayOptics(), constants;
                                                          solar_position,
                                                          surface_temperature = 300,
                                                          surface_albedo = 30)

        @test_throws ArgumentError RadiativeTransferModel(grid, GrayOptics(), constants;
                                                          solar_position,
                                                          surface_temperature = 300,
                                                          surface_emissivity = 1.2,
                                                          surface_albedo = 0.2)

        # A `ConstantField` is a scalar in a field's clothing, so it is held to the same range as
        # the number it wraps rather than slipping through as "some field".
        @test_throws ArgumentError RadiativeTransferModel(grid, GrayOptics(), constants;
                                                          solar_position,
                                                          surface_temperature = 300,
                                                          surface_albedo = ConstantField(30))

        # A `Field` still passes: its contents may be rewritten before the next solve, so a check
        # here would say nothing about what the solver eventually reads.
        αⁱⁿ = Field{Center, Center, Nothing}(grid)
        set!(αⁱⁿ, 0.3)
        @test RadiativeTransferModel(grid, GrayOptics(), constants;
                                     solar_position,
                                     surface_temperature = 300,
                                     surface_albedo = αⁱⁿ) isa RadiativeTransferModel
    end
end

#####
##### Formerly `radiation_scheduling.jl`
#####

using Breeze
using Dates: DateTime, Second
using GPUArraysCore: @allowscalar
using Oceananigans
using Oceananigans.Units
using Breeze.AtmosphereModels: update_radiation!, _update_radiation!, start_of_step, refresh_for_microphysics!
using Breeze.Microphysics: DCMIP2016KesslerMicrophysics
using Breeze.Thermodynamics: TetensFormula
using Test

# Load RRTMGP and NumericalRadiation to trigger the extensions
using ClimaComms
using RRTMGP
using NCDatasets
using NumericalRadiation: NumericalRadiation

# A radiation stub that logs the clock of each update, to count updates under real time stepping
struct LoggingRadiation{S, F}
    schedule :: S
    flux_divergence :: F
    updates :: Vector{Tuple{Int, Int}}
end

function Breeze.AtmosphereModels._update_radiation!(radiation::LoggingRadiation, model)
    push!(radiation.updates, (model.clock.iteration, model.clock.stage))
    return nothing
end

# The gray RRTMGP optics and the ecCKD optics of the NumericalRadiation extension share the
# scheduling machinery of `RadiativeTransferModel`
const OPTICS = (GrayOptics(), EcCKDOptics())

@testset "Radiation scheduling" begin
    @testset "IterationInterval schedule [$(FT), $(summary(optics))]" for FT in test_float_types(), optics in OPTICS
        Oceananigans.defaults.FloatType = FT
        Nz = 8
        grid = RectilinearGrid(default_arch; size=Nz, x=FT(0), y=FT(45), z=(0, 10kilometers),
                               topology=(Flat, Flat, Bounded))

        constants = ThermodynamicConstants()
        reference_state = ReferenceState(grid, constants;
                                         base_pressure = 101325,
                                         potential_temperature = 300)
        dynamics = AnelasticDynamics(reference_state)

        # Update radiation every 3 iterations
        radiation = RadiativeTransferModel(grid, optics, constants;
                                           surface_temperature = 300,
                                           surface_emissivity = 0.98,
                                           surface_albedo = 0.1,
                                           schedule = IterationInterval(3))

        clock = Clock(time=DateTime(2024, 6, 21, 16, 0, 0))
        model = AtmosphereModel(grid; clock, dynamics,
                                formulation = :LiquidIcePotentialTemperature, radiation, advection = nothing)

        # set! triggers update_state! at iteration 0 → radiation always fires
        θ(z) = 300 + FT(0.01) * z / 1000
        qᵗ(z) = FT(0.015) * exp(-z / 2500)
        set!(model; θ=θ, qᵗ=qᵗ)

        # Only a full solve rewrites this reference
        ℐ_lw_up = radiation.approximate_updates.solved_upwelling_longwave_flux
        flux_div = radiation.flux_divergence

        # Radiation should have been computed at iteration 0
        @allowscalar begin
            @test ℐ_lw_up[1, 1, 1] > 100
            @test any(interior(flux_div) .!= 0)
        end

        # Zero the saved flux to detect whether a full solve fires
        interior(ℐ_lw_up) .= 0
        interior(flux_div) .= 0

        # During time stepping radiation solves only in the update at the start of a step
        # (stage 1); emulate those calls

        # Advance to iteration 1 → should NOT update (next update at iteration 3)
        model.clock.iteration = 1
        model.clock.time = DateTime(2024, 6, 21, 16, 0, 1)
        update_radiation!(model.radiation, model)

        @allowscalar @test ℐ_lw_up[1, 1, 1] == 0  # Radiation was skipped

        # Advance to iteration 2 → should NOT update
        model.clock.iteration = 2
        model.clock.time = DateTime(2024, 6, 21, 16, 0, 2)
        update_radiation!(model.radiation, model)

        @allowscalar @test ℐ_lw_up[1, 1, 1] == 0  # Still skipped

        # Advance to iteration 3 → SHOULD update (multiple of 3)
        model.clock.iteration = 3
        model.clock.time = DateTime(2024, 6, 21, 16, 0, 3)
        update_radiation!(model.radiation, model)

        @allowscalar @test ℐ_lw_up[1, 1, 1] > 100  # Radiation fired

        # Verify the flux divergence was also recomputed
        @test any(Array(interior(flux_div)) .!= 0)

        # update_state! solves at the start of a step on a firing iteration, and never after an
        # intermediate stage
        for stage in (2, 3, 1)
            interior(ℐ_lw_up) .= 0
            model.clock.stage = stage
            Oceananigans.TimeSteppers.update_state!(model; compute_tendencies=false)
            @allowscalar @test (ℐ_lw_up[1, 1, 1] > 100) == (stage == 1)
        end

        # ... and not at the start of a step on an iteration where the schedule does not fire
        interior(ℐ_lw_up) .= 0
        model.clock.iteration = 4
        Oceananigans.TimeSteppers.update_state!(model; compute_tendencies=false)
        @allowscalar @test ℐ_lw_up[1, 1, 1] == 0
    end

    @testset "TimeInterval schedule [$(FT), $(summary(optics))]" for FT in test_float_types(), optics in OPTICS
        Oceananigans.defaults.FloatType = FT
        Nz = 8
        grid = RectilinearGrid(default_arch; size=Nz, x=FT(0), y=FT(45), z=(0, 10kilometers),
                               topology=(Flat, Flat, Bounded))

        constants = ThermodynamicConstants()
        reference_state = ReferenceState(grid, constants;
                                         base_pressure = 101325,
                                         potential_temperature = 300)
        dynamics = AnelasticDynamics(reference_state)

        # Update radiation every 10 seconds (use numeric clock for TimeInterval compatibility)
        radiation = RadiativeTransferModel(grid, optics, constants;
                                           surface_temperature = 300,
                                           surface_emissivity = 0.98,
                                           surface_albedo = 0.1,
                                           solar_position = ApparentSolarPosition(coordinate = (FT(0), FT(45)),
                                                                                  epoch      = DateTime(2024, 6, 21, 16, 0, 0)),
                                           schedule = TimeInterval(10))

        clock = Clock(time=FT(0))
        model = AtmosphereModel(grid; clock, dynamics,
                                formulation = :LiquidIcePotentialTemperature, radiation, advection = nothing)

        θ(z) = 300 + FT(0.01) * z / 1000
        qᵗ(z) = FT(0.015) * exp(-z / 2500)
        set!(model; θ=θ, qᵗ=qᵗ)

        ℐ_lw_up = radiation.approximate_updates.solved_upwelling_longwave_flux
        flux_div = radiation.flux_divergence

        # Radiation should have been computed at iteration 0
        @allowscalar @test ℐ_lw_up[1, 1, 1] > 100

        # Initialize the schedule so it tracks time from t=0
        Oceananigans.initialize!(radiation.schedule, model)

        # Zero the saved flux to detect full solves
        interior(ℐ_lw_up) .= 0
        interior(flux_div) .= 0

        # Emulate the update at the start of each step, where scheduled solves happen

        # Advance by 5 seconds → should NOT update (interval is 10s)
        model.clock.iteration = 1
        model.clock.time = FT(5)
        update_radiation!(model.radiation, model)

        @allowscalar @test ℐ_lw_up[1, 1, 1] == 0  # Radiation was skipped

        # Advance to 10 seconds → SHOULD update
        model.clock.iteration = 2
        model.clock.time = FT(10)
        update_radiation!(model.radiation, model)

        @allowscalar @test ℐ_lw_up[1, 1, 1] > 100  # Radiation fired

        # Verify flux divergence was also recomputed
        @test any(Array(interior(flux_div)) .!= 0)

        # Zero out again
        interior(ℐ_lw_up) .= 0
        interior(flux_div) .= 0

        # Advance to 15 seconds → should NOT update (next at 20s)
        model.clock.iteration = 3
        model.clock.time = FT(15)
        update_radiation!(model.radiation, model)

        @allowscalar @test ℐ_lw_up[1, 1, 1] == 0  # Skipped

        # Advance to 20 seconds → SHOULD update
        model.clock.iteration = 4
        model.clock.time = FT(20)
        update_radiation!(model.radiation, model)

        @allowscalar @test ℐ_lw_up[1, 1, 1] > 100  # Radiation fired
    end

    @testset "Multi-column grid [$(FT), $(summary(optics))]" for FT in test_float_types(), optics in OPTICS
        Oceananigans.defaults.FloatType = FT
        Nx, Ny, Nz = 4, 4, 8
        grid = RectilinearGrid(default_arch; size=(Nx, Ny, Nz),
                               x=(0, 100kilometers), y=(0, 100kilometers), z=(0, 10kilometers),
                               topology=(Periodic, Periodic, Bounded))

        constants = ThermodynamicConstants()
        reference_state = ReferenceState(grid, constants;
                                         base_pressure = 101325,
                                         potential_temperature = 300)
        dynamics = AnelasticDynamics(reference_state)

        radiation = RadiativeTransferModel(grid, optics, constants;
                                           surface_temperature = 300,
                                           surface_emissivity = 0.98,
                                           surface_albedo = 0.1,
                                           solar_position = ApparentSolarPosition(coordinate = (FT(0), FT(45))))

        clock = Clock(time=DateTime(2024, 6, 21, 16, 0, 0))
        model = AtmosphereModel(grid; clock, dynamics,
                                formulation = :LiquidIcePotentialTemperature, radiation, advection = nothing)

        θ(x, y, z) = 300 + FT(0.01) * z / 1000
        qᵗ(x, y, z) = FT(0.015) * exp(-z / 2500)
        set!(model; θ=θ, qᵗ=qᵗ)

        ℐ_lw_up = radiation.upwelling_longwave_flux
        ℐ_sw_dn = radiation.downwelling_shortwave_flux

        # Longwave should be computed for all columns
        @allowscalar @test ℐ_lw_up[1, 1, 1] > 100

        # Shortwave should be non-zero (sun above horizon at 45°N summer solstice)
        @allowscalar @test ℐ_sw_dn[1, 1, Nz + 1] < 0  # Downwelling is negative

        # All columns should have the same fluxes (uniform ICs, same coordinate)
        lw_array = Array(interior(ℐ_lw_up))
        @test all(lw_array[:, :, 1] .== lw_array[1, 1, 1])
    end

    # Under real time stepping, scheduled solves happen once per firing iteration, in the update
    # that ends the step reaching it (clock at stage 1), with both Breeze time steppers
    @testset "Updates per firing iteration, $dynamics dynamics" for dynamics in (:anelastic, :compressible)
        grid = RectilinearGrid(default_arch; size=8, z=(0, 1000), topology=(Flat, Flat, Bounded))
        constants = ThermodynamicConstants()
        radiation = LoggingRadiation(IterationInterval(3), CenterField(grid), Tuple{Int, Int}[])
        model_dynamics = dynamics == :anelastic ?
            AnelasticDynamics(ReferenceState(grid, constants; base_pressure=101325, potential_temperature=300)) :
            CompressibleDynamics()
        model = AtmosphereModel(grid; dynamics=model_dynamics, thermodynamic_constants=constants,
                                advection=nothing, radiation)
        set!(model; θ = z -> 300 + 0.01 * z)
        @test !isempty(radiation.updates)
        @test all(update -> update == (0, 1), radiation.updates) # initialization only

        for _ in 1:7
            time_step!(model, 0.1)
        end

        scheduled = filter(update -> first(update) > 0, radiation.updates)
        @test scheduled == [(3, 1), (6, 1)]
    end

    # The single-column multirate step has a time step of its own, and ends it as the steppers above do
    @testset "Updates per firing iteration, single-column multirate step, $(nameof(typeof(microphysics)))" for
            microphysics in (nothing, DCMIP2016KesslerMicrophysics())
        grid = RectilinearGrid(default_arch; size=8, z=(0, 1000), topology=(Flat, Flat, Bounded))
        constants = ThermodynamicConstants(saturation_vapor_pressure=TetensFormula())
        dynamics = AnelasticDynamics(ReferenceState(grid, constants; base_pressure=101325, potential_temperature=300))
        radiation = LoggingRadiation(IterationInterval(3), CenterField(grid), Tuple{Int, Int}[])
        model = AtmosphereModel(grid; dynamics, thermodynamic_constants=constants, microphysics, radiation,
                                advection=nothing, timestepper=:MultirateInfinitesimalStep)
        set!(model; θ = z -> 300 + 0.01 * z)
        time_step!(model, 1) # solves again at iteration 0, to prepare the first step
        empty!(radiation.updates)

        for _ in 2:7
            time_step!(model, 1)
        end

        @test radiation.updates == [(3, 1), (6, 1)]
    end

    # The clock's stage is the next stage to run: only stage 1, the start of a step, can solve. With a
    # single-stage time stepper (Oceananigans' `QuasiAdamsBashforth2`) the clock stays at stage 1,
    # so every update solves when the schedule fires. Iteration 0 always solves.
    @testset "Solve decision" begin
        for stage in 1:3
            @test start_of_step(Clock(time=0.0, stage=stage)) == (stage == 1)
        end

        for (interval, scheduled) in ((1, 0:7), (3, (0, 3, 6)))
            for iteration in 0:7, stage in 1:3
                radiation = LoggingRadiation(IterationInterval(interval), nothing, Tuple{Int, Int}[])
                clock = Clock(time=0.1iteration, iteration=iteration, stage=stage)
                update_radiation!(radiation, (; clock))
                @test !isempty(radiation.updates) == (stage == 1 && iteration in scheduled)
            end
        end
    end

    # A schedule that does not fire at iteration 0 still gets the initial fluxes, from the state the
    # last `set!` leaves, however many times `set!` runs
    @testset "Initial solve with a TimeInterval schedule after repeated set!" begin
        grid = RectilinearGrid(default_arch; size=8, x=0, y=45, z=(0, 10kilometers), topology=(Flat, Flat, Bounded))
        constants = ThermodynamicConstants()
        dynamics = AnelasticDynamics(ReferenceState(grid, constants; base_pressure=101325, potential_temperature=300))
        radiation = RadiativeTransferModel(grid, GrayOptics(), constants;
                                           surface_temperature = 300,
                                           surface_emissivity = 0.98,
                                           surface_albedo = 0.1,
                                           solar_position = FixedCosineZenith(0.6),
                                           schedule = TimeInterval(1hours))
        model = AtmosphereModel(grid; clock=Clock(time=0.0), dynamics, formulation=:LiquidIcePotentialTemperature,
                                radiation, advection=nothing)

        set!(model; θ = z -> 300 + 0.01 * z / 1000, qᵗ = z -> 0.015 * exp(-z / 2500))
        first_state = Array(interior(radiation.flux_divergence))

        set!(model; θ = z -> 290 + 0.005 * z / 1000, qᵗ = z -> 0.005 * exp(-z / 2500))
        second_state = Array(interior(radiation.flux_divergence))
        @test second_state != first_state

        # A fresh solve from the current state gives the same fluxes
        _update_radiation!(radiation, model)
        @test Array(interior(radiation.flux_divergence)) == second_state
    end

    # The fluxes change only on scheduled steps and then equal a fresh computation from the state
    # the next step starts from, after the operator-split Kessler update; the tendencies the next
    # step's first stage uses are built with them
    @testset "Scheduled fluxes with Kessler, $dynamics dynamics" for dynamics in (:anelastic, :compressible)
        grid = RectilinearGrid(default_arch; size=16, x=0, y=45, z=(0, 2400), topology=(Flat, Flat, Bounded))
        constants = ThermodynamicConstants(saturation_vapor_pressure=TetensFormula())
        radiation = RadiativeTransferModel(grid, GrayOptics(), constants;
                                           surface_temperature = 300,
                                           surface_emissivity = 0.98,
                                           surface_albedo = 0.1,
                                           # A fixed sun over a constant surface temperature: the
                                           # fluxes change only when they are solved
                                           solar_position = FixedCosineZenith(0.6),
                                           schedule = IterationInterval(3))
        model_dynamics = dynamics == :anelastic ?
            AnelasticDynamics(ReferenceState(grid, constants; base_pressure=101500, potential_temperature=299)) :
            CompressibleDynamics(SplitExplicitTimeDiscretization(); base_pressure = 101500,
                                 reference_potential_temperature = z -> 299)
        timestepper = dynamics == :anelastic ? :SSPRungeKutta3 : :AcousticRungeKutta3
        clock = Clock(time=0.0)
        model = AtmosphereModel(grid; clock, dynamics=model_dynamics, thermodynamic_constants=constants, timestepper,
                                microphysics=DCMIP2016KesslerMicrophysics(), advection=nothing, radiation)
        initial_state = (; θ = z -> 299 + 3e-3 * z, qᵛ = z -> 0.016 * exp(-z / 2000),
                           qᶜˡ = z -> 6e-4 * exp(-((z - 1200) / 200)^2), qʳ = z -> 2e-3 * exp(-((z - 900) / 300)^2))
        if dynamics == :anelastic
            set!(model; initial_state...)
        else
            set!(model; ρ = z -> 1.17 * exp(-z / 9000), initial_state..., enforce_mass_conservation = false)
        end

        flux_divergence = radiation.flux_divergence
        for n in 1:6
            before = Array(interior(flux_divergence))
            time_step!(model, 1)
            after = Array(interior(flux_divergence))
            if n % 3 == 0
                @test after != before
                tendencies = map(G -> Array(interior(G)), model.timestepper.Gⁿ)

                # A fresh computation from the post-Kessler state the next step starts from is identical.
                # Re-diagnose that state first, so that a solve from stale (pre-Kessler) diagnostics
                # does not match by reading the same stale temperature.
                refresh_for_microphysics!(model)
                _update_radiation!(radiation, model)
                @test Array(interior(flux_divergence)) == after

                # ... and the next step's first-stage tendencies already use these fluxes
                Oceananigans.TimeSteppers.update_state!(model)
                for (G, expected) in zip(model.timestepper.Gⁿ, tendencies)
                    @test Array(interior(G)) == expected
                end
            else
                @test after == before
            end
        end
    end
end

#####
##### Formerly `gray_radiative_transfer.jl`
#####

using Breeze
using Breeze.AtmosphereModels: update_cos_zenith!
using Dates
using GPUArraysCore: @allowscalar
using Oceananigans
using Oceananigans.Units
using Test

# Load RRTMGP to trigger the extension
using ClimaComms
using RRTMGP

#####
##### Unit tests
#####

@testset "Per-column solar constant and fixed zenith [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    # A column ensemble whose columns are different places: each gets its own sun
    grid = RectilinearGrid(default_arch; size=(3, 2, 8), x=(0, 3), y=(0, 2), z=(0, 10kilometers), topology=(Periodic, Periodic, Bounded))
    cos_zenith = FT[0.2 0.3; 0.4 0.5; 0.6 0.7]
    solar_constant = FT[1000 1100; 1200 1300; 1400 1500]
    radiation = RadiativeTransferModel(grid, GrayOptics(), ThermodynamicConstants();
                                       surface_temperature = 300, surface_albedo = 0.1,
                                       solar_position = FixedCosineZenith(cos_zenith),
                                       solar_constant)
    # RRTMGP column c = i + (j - 1) Nx, i.e. column-major over (i, j)
    @test Array(radiation.shortwave_solver.bcs.cos_zenith) == vec(cos_zenith)
    @test Array(radiation.shortwave_solver.bcs.toa_flux) == vec(solar_constant)
    @test radiation.solar_constant === solar_constant
    @test_throws ArgumentError RadiativeTransferModel(grid, GrayOptics(), ThermodynamicConstants();
                                                      surface_temperature = 300, surface_albedo = 0.1,
                                                      solar_position = FixedCosineZenith(FT[0.1, 0.2]))
end

@testset "RRTMGP radiation on ReactantState is an ArgumentError" begin
    BreezeRRTMGPExt = Base.get_extension(Breeze, :BreezeRRTMGPExt)
    @test_throws ArgumentError BreezeRRTMGPExt.rrtmgp_context(Oceananigans.Architectures.ReactantState())
end

@testset "GrayRadiativeTransferModel construction" begin
    @testset "Single column grid [$(FT)]" for FT in test_float_types()
        Oceananigans.defaults.FloatType = FT
        Nz = 16
        grid = RectilinearGrid(default_arch; size=Nz, x=0.0, y=45.0, z=(0, 10kilometers),
                               topology=(Flat, Flat, Bounded))

        constants = ThermodynamicConstants()

        @test_throws ArgumentError RadiativeTransferModel(grid, nothing)
        @test_throws ArgumentError RadiativeTransferModel(grid, nothing, constants)

        @testset "Number-based surface properties" begin
            radiation = RadiativeTransferModel(grid, GrayOptics(), constants;
                                               surface_temperature = 300,
                                               surface_emissivity = 0.98,
                                               surface_albedo = 0.1,
                                               solar_constant = 1361)

            @test radiation !== nothing
            @test radiation.surface_radiation.surface_temperature.constant == FT(300)
            @test radiation.surface_radiation.surface_emissivity.constant == FT(0.98)
            @test radiation.surface_radiation.direct_surface_albedo.constant == FT(0.1)
            @test radiation.surface_radiation.diffuse_surface_albedo.constant == FT(0.1)
            @test radiation.solar_constant == FT(1361)

            # Check flux fields are created
            @test radiation.upwelling_longwave_flux !== nothing
            @test radiation.downwelling_longwave_flux !== nothing
            @test radiation.upwelling_shortwave_flux !== nothing
            @test radiation.downwelling_shortwave_flux !== nothing

            # Check flux divergence field
            @test radiation.flux_divergence !== nothing
            @test size(radiation.flux_divergence) == (1, 1, Nz)

            # Check schedule
            @test radiation.schedule !== nothing

            # Check flux fields have correct size (Nz+1 levels)
            @test size(radiation.upwelling_longwave_flux) == (1, 1, Nz + 1)
            @test size(radiation.downwelling_longwave_flux) == (1, 1, Nz + 1)
            @test size(radiation.upwelling_shortwave_flux) == (1, 1, Nz + 1)
            @test size(radiation.downwelling_shortwave_flux) == (1, 1, Nz + 1)

            radiation = RadiativeTransferModel(grid, GrayOptics(), constants;
                                               surface_temperature = 300,
                                               direct_surface_albedo = 0.15,
                                               diffuse_surface_albedo = 0.2)

            @test radiation.surface_radiation.direct_surface_albedo.constant == FT(0.15)
            @test radiation.surface_radiation.diffuse_surface_albedo.constant == FT(0.2)
        end

        @testset "Field-based surface properties" begin
            T₀ = set!(CenterField(grid), 300)
            α₀ = set!(CenterField(grid), 0.1)
            ε₀ = set!(CenterField(grid), 0.98)

            radiation = RadiativeTransferModel(grid, GrayOptics(), constants;
                                               surface_temperature = T₀,
                                               surface_emissivity = ε₀,
                                               surface_albedo = α₀)

            @test radiation !== nothing

            @allowscalar begin
                @test first(radiation.surface_radiation.surface_temperature) == FT(300)
                @test first(radiation.surface_radiation.surface_emissivity) == FT(0.98)
                @test first(radiation.surface_radiation.direct_surface_albedo) == FT(0.1)
                @test first(radiation.surface_radiation.diffuse_surface_albedo) == FT(0.1)
                @test radiation.solar_constant == FT(1361)
            end
        end

        @testset "Invalid surface properties" begin
            @test_throws ArgumentError RadiativeTransferModel(grid, GrayOptics(), constants;
                                                            surface_temperature = 300,
                                                            surface_albedo = 0.15,
                                                            direct_surface_albedo = 0.15,
                                                            diffuse_surface_albedo = 0.2)

            @test_throws ArgumentError RadiativeTransferModel(grid, GrayOptics(), constants;
                                                            surface_temperature = 300,
                                                            surface_albedo = 0.15,
                                                            diffuse_surface_albedo = 0.2)
        end

    end
end

@testset "GrayRadiativeTransferModel with AtmosphereModel" begin
    @testset "Model construction [$(FT)]" for FT in test_float_types()
        Oceananigans.defaults.FloatType = FT
        Nz = 16
        grid = RectilinearGrid(default_arch; size=Nz, x=0.0, y=45.0, z=(0, 10kilometers),
                               topology=(Flat, Flat, Bounded))

        constants = ThermodynamicConstants()
        reference_state = ReferenceState(grid, constants;
                                         base_pressure = 101325,
                                         potential_temperature = 300)
        dynamics = AnelasticDynamics(reference_state)

        radiation = RadiativeTransferModel(grid, GrayOptics(), constants;
                                           surface_temperature = 300,
                                           surface_emissivity = 0.98,
                                           surface_albedo = 0.1,
                                           solar_constant = 1361)

        clock = Clock(time=DateTime(2024, 6, 21, 12, 0, 0))
        model = AtmosphereModel(grid; clock, dynamics, formulation=:LiquidIcePotentialTemperature, radiation)

        @test model.radiation !== nothing
        @test model.radiation === radiation
    end

    @testset "Radiatiative transfer basic tests [$(FT)]" for FT in test_float_types()
        Oceananigans.defaults.FloatType = FT
        Nz = 16
        grid = RectilinearGrid(default_arch; size=Nz, x=0.0, y=45.0, z=(0, 10kilometers),
                               topology=(Flat, Flat, Bounded))

        constants = ThermodynamicConstants()
        reference_state = ReferenceState(grid, constants;
                                         base_pressure = 101325,
                                         potential_temperature = 300)
        dynamics = AnelasticDynamics(reference_state)

        radiation = RadiativeTransferModel(grid, GrayOptics(), constants;
                                           surface_temperature = 300,
                                           surface_emissivity = 0.98,
                                           surface_albedo = 0.1,
                                           solar_constant = 1361)

        # Use noon on summer solstice at 45°N for good solar illumination
        clock = Clock(time=DateTime(2024, 6, 21, 16, 0, 0))
        model = AtmosphereModel(grid; clock, dynamics, formulation=:LiquidIcePotentialTemperature, radiation)

        # Set initial condition - this should trigger radiation update
        θ(z) = 300 + 0.01 * z / 1000
        qᵗ(z) = 0.015 * exp(-z / 2500)
        set!(model; θ=θ, qᵗ=qᵗ)

        # Check that longwave fluxes are computed (should be non-zero)
        # Sign convention: positive = upward, negative = downward
        ℐ_lw_up = radiation.upwelling_longwave_flux
        ℐ_lw_dn = radiation.downwelling_longwave_flux
        ℐ_sw_up = radiation.upwelling_shortwave_flux
        ℐ_sw_dn = radiation.downwelling_shortwave_flux

        @allowscalar begin
            # Surface upwelling LW should be approximately σT⁴ ≈ 459 W/m² (positive)
            ℐ_lw_up_sfc = ℐ_lw_up[1, 1, 1]
            @test ℐ_lw_up_sfc > 100  # Should be significant
            @test ℐ_lw_up_sfc < 600  # But not unreasonably large

            # TOA downwelling LW should be small (space is cold), negative sign
            ℐ_lw_dn_toa = ℐ_lw_dn[1, 1, Nz + 1]
            @test abs(ℐ_lw_dn_toa) < 10

            # Shortwave direct beam at TOA should be solar_constant * cos(zenith)
            # Sign convention: downwelling is negative
            ℐ_sw_toa = ℐ_sw_dn[1, 1, Nz + 1]
            @test ℐ_sw_toa < 0  # Downwelling is negative
            @test abs(ℐ_sw_toa) ≤ 1361  # Magnitude cannot exceed solar constant
        end

        @test all(interior(ℐ_lw_up) .≥ 0)  # Upwelling should be positive
        @test all(interior(ℐ_lw_dn) .≤ 0)  # Downwelling should be negative
        @test all(interior(ℐ_sw_dn) .≤ 0)  # Downwelling should be negative

        # 10% of the direct beam is reflected and reaches the top attenuated by
        # exp(-D τ) = (ℐ_sw_dn[1] / ℐ_sw_dn[end])^(D μ₀)
        ℐ_sw_up_column = vec(Array(interior(ℐ_sw_up)))
        ℐ_sw_dn_column = vec(Array(interior(ℐ_sw_dn)))
        μ₀ = @allowscalar radiation.shortwave_solver.bcs.cos_zenith[1]
        D = Base.get_extension(Breeze, :BreezeRRTMGPExt).reflected_beam_diffusivity
        @test ℐ_sw_up_column[1] ≈ -0.1 * ℐ_sw_dn_column[1]
        @test ℐ_sw_up_column[end] / ℐ_sw_up_column[1] ≈ (ℐ_sw_dn_column[1] / ℐ_sw_dn_column[end])^(D * μ₀) rtol = sqrt(eps(FT))

        # Integrating -∂ℐ_net/∂z over the column must recover the boundary-flux
        # difference, where ℐ_net sums all four streams (positive upward).
        ℐ_net = vec(Array(interior(ℐ_lw_up))) .+
                vec(Array(interior(ℐ_lw_dn))) .+
                vec(Array(interior(ℐ_sw_up))) .+
                vec(Array(interior(ℐ_sw_dn)))

        Δz = 10kilometers / Nz  # the grid is uniform in z
        column_heating = Δz * sum(Array(interior(radiation.flux_divergence)))
        @test column_heating ≈ ℐ_net[1] - ℐ_net[end] rtol = sqrt(eps(FT))
    end
end

@testset "Gray RRTMGP boundary level pressures [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    constants = ThermodynamicConstants()
    g = constants.gravitational_acceleration
    Rᵈ = dry_air_gas_constant(constants)
    p₀ = FT(101325)
    T₀ = FT(250)
    H = Rᵈ * T₀ / g
    Lz = 10kilometers

    # A dry isothermal column in exact hydrostatic balance: p = p₀ exp(-z / H). The compressible
    # pressure carries no-flux halos at both ends, so the boundary levels must be extrapolated
    # rather than interpolated across the halo, which would put them onto the adjacent layer
    # (and leave a single-layer column with no pressure thickness at all).
    for Nz in (1, 4)
        grid = RectilinearGrid(default_arch; size=Nz, x=0.0, y=45.0, z=(0, Lz),
                               topology=(Flat, Flat, Bounded))

        dynamics = CompressibleDynamics(ExplicitTimeStepping(); base_pressure=p₀)
        radiation = RadiativeTransferModel(grid, GrayOptics(), constants;
                                           surface_temperature = 300,
                                           surface_emissivity = 0.98,
                                           surface_albedo = 0.1,
                                           solar_constant = 1361)

        clock = Clock(time=DateTime(2024, 6, 21, 16, 0, 0))
        model = AtmosphereModel(grid; clock, dynamics, radiation, thermodynamic_constants=constants)
        ρ_exact(z) = p₀ * exp(-z / H) / (Rᵈ * T₀)
        set!(model; ρ=ρ_exact, T=T₀, qᵗ=0, enforce_mass_conservation=false)

        p_lev = vec(Array(radiation.atmospheric_state.p_lev))
        p_lay = vec(Array(radiation.atmospheric_state.p_lay))

        @test length(p_lev) == Nz + 1
        @test p_lev[1] ≈ p₀ rtol=10sqrt(eps(FT))
        @test p_lev[Nz+1] ≈ p₀ * exp(-Lz / H) rtol=10sqrt(eps(FT))
        @test all(p_lev[1:Nz] .> p_lay .> p_lev[2:Nz+1])
    end
end

@testset "GrayRadiativeTransferModel solar_position" begin
    @testset "Type construction" begin
        @test ApparentSolarPosition() isa AbstractSolarPosition
        @test ApparentSolarPosition() isa ApparentSolarPosition
        @test FixedCosineZenith(0.5) isa AbstractSolarPosition
        @test FixedCosineZenith(0.5) isa FixedCosineZenith

        sp = ApparentSolarPosition(coordinate = (-70.9, 42.5), epoch = DateTime(2024, 1, 1))
        @test sp.coordinate == (-70.9, 42.5)
        @test sp.epoch == DateTime(2024, 1, 1)

        @test FixedCosineZenith(0.5).cos_zenith == 0.5
    end

    @testset "FixedCosineZenith: numeric clock, no epoch [$(FT)]" for FT in test_float_types()
        Oceananigans.defaults.FloatType = FT
        Nz = 16
        grid = RectilinearGrid(default_arch; size=Nz, x=0.0, y=45.0, z=(0, 10kilometers),
                               topology=(Flat, Flat, Bounded))

        constants = ThermodynamicConstants()
        reference_state = ReferenceState(grid, constants;
                                         base_pressure = 101325,
                                         potential_temperature = 300)
        dynamics = AnelasticDynamics(reference_state)

        # The motivating case: a numeric clock with a fixed cos(θ_z).
        # Used to crash because `update_cos_zenith!` had no path for
        # numeric clock + epoch=nothing. Now this works via FixedCosineZenith.
        cos_θz = convert(FT, 0.5)
        radiation = RadiativeTransferModel(grid, GrayOptics(), constants;
                                           surface_temperature = 300,
                                           surface_albedo = 0.1,
                                           solar_constant = 1361,
                                           solar_position = FixedCosineZenith(cos_θz))

        @test radiation.solar_position isa FixedCosineZenith
        @test radiation.solar_position.cos_zenith == cos_θz

        # cos_zenith BC array is filled at construction.
        @allowscalar @test radiation.shortwave_solver.bcs.cos_zenith[1] == cos_θz

        # Numeric clock — no epoch required.
        clock = Clock(time = zero(FT))
        model = AtmosphereModel(grid; clock, dynamics,
                                formulation = :LiquidIcePotentialTemperature, radiation)
        set!(model; θ = 300, qᵗ = 0)

        # cos_zenith stays at the fixed value across the radiation update.
        @allowscalar @test radiation.shortwave_solver.bcs.cos_zenith[1] == cos_θz

        # TOA downwelling SW magnitude is solar_constant * cos_zenith.
        # Sign convention: downwelling is negative.
        @allowscalar begin
            ℐ_sw_toa = radiation.downwelling_shortwave_flux[1, 1, Nz + 1]
            @test ℐ_sw_toa < 0
            @test abs(ℐ_sw_toa) ≈ 1361 * cos_θz rtol = 1e-3
        end
    end

    @testset "ApparentSolarPosition with epoch + numeric clock" begin
        Nz = 16
        grid = RectilinearGrid(default_arch; size=Nz, x=0.0, y=45.0, z=(0, 10kilometers),
                               topology=(Flat, Flat, Bounded))

        constants = ThermodynamicConstants()
        reference_state = ReferenceState(grid, constants;
                                         base_pressure = 101325,
                                         potential_temperature = 300)
        dynamics = AnelasticDynamics(reference_state)

        # A numeric clock works with apparent sun when an epoch is supplied.
        epoch = DateTime(2024, 6, 21, 12, 0, 0)  # solstice noon
        solar_position = ApparentSolarPosition(epoch = epoch)
        radiation = RadiativeTransferModel(grid, GrayOptics(), constants;
                                           surface_temperature = 300,
                                           surface_albedo = 0.1,
                                           solar_position = solar_position)

        clock = Clock(time = 0.0)
        model = AtmosphereModel(grid; clock, dynamics,
                                formulation = :LiquidIcePotentialTemperature, radiation)
        set!(model; θ = 300, qᵗ = 0)

        # cos_zenith should be populated and positive (sun above horizon at solstice noon, 45N).
        @allowscalar @test radiation.shortwave_solver.bcs.cos_zenith[1] > 0
    end

    @testset "AbstractSolarPosition show" begin
        # Default ApparentSolarPosition — exercises _show_coordinate(::Nothing) and _show_epoch(::Nothing)
        @test repr(ApparentSolarPosition()) ==
            "ApparentSolarPosition(coordinate=<from grid>, epoch=<from clock>)"

        # Explicit coordinate — exercises _show_coordinate(::Tuple) and prettysummary on its elements
        @test repr(ApparentSolarPosition(coordinate = (-70.9, 42.5))) ==
            "ApparentSolarPosition(coordinate=(-70.9, 42.5), epoch=<from clock>)"

        # Explicit epoch — exercises _show_epoch(epoch::DateTime)
        @test repr(ApparentSolarPosition(epoch = DateTime(2024, 1, 1))) ==
            "ApparentSolarPosition(coordinate=<from grid>, epoch=2024-01-01T00:00:00)"

        @test repr(FixedCosineZenith(0.5)) == "FixedCosineZenith(cos_zenith = 0.5)"

        @test repr(DiurnalSolarPosition(latitude = 30)) ==
            "DiurnalSolarPosition(latitude = 30.0°, declination = 0.0°, day_length = 86400.0 s, noon_offset = 0.0 s)"
    end

    @testset "DiurnalSolarPosition: construction and defaults [$(FT)]" for FT in test_float_types()
        Oceananigans.defaults.FloatType = FT
        # Default FT comes from Oceananigans.defaults.FloatType
        sp = DiurnalSolarPosition(latitude = 30)
        @test sp isa AbstractSolarPosition
        @test sp isa DiurnalSolarPosition
        @test sp.latitude    == FT(30)
        @test sp.declination == FT(0)
        @test sp.day_length  == FT(86400)
        @test sp.noon_offset == FT(0)
        @test typeof(sp.latitude)    === FT
        @test typeof(sp.day_length)  === FT

        # Positional FT override forces the precision regardless of input types
        sp_f32 = DiurnalSolarPosition(Float32, latitude = 30, declination = 23.5)
        @test typeof(sp_f32.latitude)    === Float32
        @test typeof(sp_f32.declination) === Float32
        @test sp_f32.latitude    ≈ 30
        @test sp_f32.declination ≈ Float32(23.5)
    end

    @testset "DiurnalSolarPosition: diurnal cycle physics" begin
        Nz = 16
        grid = RectilinearGrid(default_arch; size=Nz, x=0.0, y=45.0, z=(0, 10kilometers),
                               topology=(Flat, Flat, Bounded))

        constants = ThermodynamicConstants()
        reference_state = ReferenceState(grid, constants;
                                         base_pressure = 101325,
                                         potential_temperature = 300)
        dynamics = AnelasticDynamics(reference_state)

        # Perpetual equinox at 30°N, noon at t = 0
        latitude = 30
        sp = DiurnalSolarPosition(latitude = latitude)
        radiation = RadiativeTransferModel(grid, GrayOptics(), constants;
                                           surface_temperature = 300,
                                           surface_albedo = 0.1,
                                           solar_position = sp)

        clock = Clock(time = 0.0)
        model = AtmosphereModel(grid; clock, dynamics,
                                formulation = :LiquidIcePotentialTemperature, radiation)
        set!(model; θ = 300, qᵗ = 0)

        # At t = 0 (noon), cos(θ_z) = cos(latitude) for δ = 0
        @allowscalar @test radiation.shortwave_solver.bcs.cos_zenith[1] ≈ cos(deg2rad(latitude))

        # Step clock to midnight (t = day/2) and re-update — cos(θ_z) clamped to 0
        model.clock.time = 43200.0  # 12 h
        model.clock.iteration = 1
        cos_zenith = radiation.shortwave_solver.bcs.cos_zenith
        update_cos_zenith!(cos_zenith, sp, grid, model.clock)
        @allowscalar @test cos_zenith[1] == 0

        # Step to t = day (back to noon) — should match the initial value
        model.clock.time = 86400.0
        update_cos_zenith!(cos_zenith, sp, grid, model.clock)
        @allowscalar @test radiation.shortwave_solver.bcs.cos_zenith[1] ≈ cos(deg2rad(latitude))
    end

    @testset "DiurnalSolarPosition: perpetual solstice declination" begin
        Nz = 16
        grid = RectilinearGrid(default_arch; size=Nz, x=0.0, y=45.0, z=(0, 10kilometers),
                               topology=(Flat, Flat, Bounded))

        constants = ThermodynamicConstants()
        reference_state = ReferenceState(grid, constants;
                                         base_pressure = 101325,
                                         potential_temperature = 300)
        dynamics = AnelasticDynamics(reference_state)

        # Perpetual June-solstice analog: 23.5° declination
        latitude = 45.0
        declination = 23.5
        sp = DiurnalSolarPosition(latitude = latitude, declination = declination)
        radiation = RadiativeTransferModel(grid, GrayOptics(), constants;
                                           surface_temperature = 300,
                                           surface_albedo = 0.1,
                                           solar_position = sp)

        clock = Clock(time = 0.0)
        model = AtmosphereModel(grid; clock, dynamics,
                                formulation = :LiquidIcePotentialTemperature, radiation)
        set!(model; θ = 300, qᵗ = 0)

        # At noon with non-zero declination:
        #   cos(θ_z) = sin(φ) sin(δ) + cos(φ) cos(δ)
        expected_noon = sin(deg2rad(latitude)) * sin(deg2rad(declination)) +
                        cos(deg2rad(latitude)) * cos(deg2rad(declination))
        @allowscalar @test radiation.shortwave_solver.bcs.cos_zenith[1] ≈ expected_noon
    end

    @testset "DiurnalSolarPosition + DateTime clock → ArgumentError" begin
        Nz = 16
        grid = RectilinearGrid(default_arch; size=Nz, x=0.0, y=45.0, z=(0, 10kilometers),
                               topology=(Flat, Flat, Bounded))

        constants = ThermodynamicConstants()
        reference_state = ReferenceState(grid, constants;
                                         base_pressure = 101325,
                                         potential_temperature = 300)
        dynamics = AnelasticDynamics(reference_state)

        radiation = RadiativeTransferModel(grid, GrayOptics(), constants;
                                           surface_temperature = 300,
                                           surface_albedo = 0.1,
                                           solar_position = DiurnalSolarPosition(latitude = 30))

        # DateTime clock is incompatible with the idealized diurnal cycle, which the model
        # checks once, at construction
        clock = Clock(time = DateTime(2024, 6, 21, 12, 0, 0))
        @test_throws ArgumentError AtmosphereModel(grid; clock, dynamics,
                                                   formulation = :LiquidIcePotentialTemperature, radiation)
    end

    @testset "ApparentSolarPosition + numeric clock without epoch → ArgumentError" begin
        Nz = 16
        grid = RectilinearGrid(default_arch; size=Nz, x=0.0, y=45.0, z=(0, 10kilometers),
                               topology=(Flat, Flat, Bounded))

        constants = ThermodynamicConstants()
        reference_state = ReferenceState(grid, constants;
                                         base_pressure = 101325,
                                         potential_temperature = 300)
        dynamics = AnelasticDynamics(reference_state)

        # The combination that previously crashed silently: ApparentSolarPosition
        # (default epoch=nothing) combined with a floating-point clock. The model
        # raises an actionable ArgumentError at construction.
        radiation = RadiativeTransferModel(grid, GrayOptics(), constants;
                                           surface_temperature = 300,
                                           surface_albedo = 0.1,
                                           solar_position = ApparentSolarPosition())

        clock = Clock(time = 0.0)  # numeric, no epoch

        @test_throws ArgumentError AtmosphereModel(grid; clock, dynamics,
                                                   formulation = :LiquidIcePotentialTemperature, radiation)
    end
end
