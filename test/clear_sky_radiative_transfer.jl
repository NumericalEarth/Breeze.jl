include(joinpath(@__DIR__, "setup.jl"))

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
