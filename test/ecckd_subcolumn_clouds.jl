include(joinpath(@__DIR__, "setup.jl"))

#####
##### Subgrid clouds sampled by McICA in the ecCKD radiation
#####
##### The subcolumn generator is tested on its own for its statistics (the subcolumns are cloudy
##### as often as the cloud fraction, and overlap as the overlap rule says), its condensate
##### (unbiased in the mean) and its reproducibility. In the radiation, homogeneous cloud fractions
##### must reproduce the radiation without subgrid clouds bit for bit, partial clouds must shade
##### less than homogeneous ones, and the fluxes must be reproducible and independent of the
##### batching of the columns.
#####

using Breeze
using Breeze.AtmosphereModels: _update_radiation!, sample_subcolumn!, subcolumn_key, subgrid_cloud,
                               materialize_subcolumn_clouds, overlap_parameter,
                               SubgridDistributionCloudFraction, resolve_cloud_fraction_source, subgrid_condensate_spread
using Breeze.Thermodynamics: MoistureMassFractions, WarmPhaseEquilibrium, PlanarIceSurface, saturation_specific_humidity
using Breeze.AtmosphereModels: IceSupersaturationCloudFraction
using CloudMicrophysics
using Dates: DateTime
using NCDatasets
using NumericalRadiation: NumericalRadiation
using Oceananigans
using Oceananigans.Grids: topology
using Oceananigans.Units
using Statistics: mean, std
using Test

const CloudMicrophysicsExt = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)
using .CloudMicrophysicsExt: OneMomentCloudMicrophysics

const NumericalRadiationExt = Base.get_extension(Breeze, :BreezeNumericalRadiationExt)

#####
##### The generator on its own
#####

# The condensate scalings of `M` subcolumns, as an `(M, N)` matrix, of columns whose top-down
# layers have cloud fractions `fractions`
function subcolumn_scalings(clouds, fractions; M = 20000, iteration = 0, spectrum = 1, region = 0, Δz = 500.0, spreads = nothing)
    FT = Float64
    clouds = materialize_subcolumn_clouds(FT, clouds)
    N = length(fractions)
    scaling = zeros(FT, 1, 1, N)
    fraction = reshape(collect(FT, fractions), 1, N)
    α = overlap_parameter(clouds.overlap, Δz)
    overlap = isnothing(α) ? nothing : fill(α, 1, N)
    key = subcolumn_key(clouds, iteration, spectrum, region)
    # The subcolumns of g point 1 of `M` columns, which are independent draws
    scalings = zeros(FT, M, N)
    for m in 1:M
        sample_subcolumn!(scaling, fraction, overlap, clouds, 1, 1, 3, m, N, key,
                          isnothing(spreads) ? nothing : reshape(collect(FT, spreads), 1, N))
        scalings[m, :] .= scaling[1, 1, :]
    end
    return scalings
end

cloudy(scalings) = scalings .> 0
cover(scalings) = mean(any(cloudy(scalings), dims = 2))

# Four standard deviations of the mean of `M` Bernoulli draws of probability `p`
sampling_tolerance(p, M = 20000) = 4 * sqrt(p * (1 - p) / M) + 1e-12

@testset "McICA subcolumn generator" begin
    @testset "Cloudy as often as the cloud fraction" begin
        fractions = [0, 0.3, 0.3, 0, 0.6, 1]
        for overlap in (MaximumRandomOverlap(), ExponentialOverlap(decorrelation_length = 1000))
            s = subcolumn_scalings(SubcolumnClouds(; overlap), fractions)
            frequency = vec(mean(cloudy(s), dims = 1))
            for (f, p) in zip(fractions, frequency)
                @test abs(p - f) ≤ sampling_tolerance(f)
            end
            # A clear layer is never cloudy and a full one always is, with its grid-mean condensate
            @test all(iszero, s[:, 1])
            @test all(==(1), s[:, 6])
            # The in-cloud condensate is the grid mean over the cloud fraction, so the mean over
            # the subcolumns is the grid mean
            @test all(x -> x == 0 || x ≈ 1 / 0.3, s[:, 2])
            @test abs(mean(s[:, 5]) - 1) ≤ sampling_tolerance(0.6) / 0.6
        end
    end

    @testset "Maximum-random overlap" begin
        # Adjacent layers of the same cloud fraction overlap maximally: every subcolumn is cloudy
        # in all of them or in none, so the total cover is the cloud fraction
        s = subcolumn_scalings(SubcolumnClouds(), [0.4, 0.4, 0.4])
        @test all(row -> all(row) || !any(row), eachrow(cloudy(s)))
        @test abs(cover(s) - 0.4) ≤ sampling_tolerance(0.4)

        # A smaller cloud below a larger one lies within it
        s = subcolumn_scalings(SubcolumnClouds(), [0.6, 0.3])
        @test all(cloudy(s)[:, 1] .| .!cloudy(s)[:, 2])
        @test abs(cover(s) - 0.6) ≤ sampling_tolerance(0.6)

        # Clouds separated by a clear layer overlap randomly
        s = subcolumn_scalings(SubcolumnClouds(), [0.4, 0, 0.4])
        @test abs(cover(s) - (1 - 0.6^2)) ≤ sampling_tolerance(0.64)
    end

    @testset "Exponential overlap" begin
        # An infinite decorrelation length is maximum overlap, even across a clear layer
        s = subcolumn_scalings(SubcolumnClouds(overlap = ExponentialOverlap(decorrelation_length = Inf)), [0.4, 0, 0.4])
        @test all(cloudy(s)[:, 1] .== cloudy(s)[:, 3])
        @test abs(cover(s) - 0.4) ≤ sampling_tolerance(0.4)

        # A vanishing one is random overlap
        s = subcolumn_scalings(SubcolumnClouds(overlap = ExponentialOverlap(decorrelation_length = 0)), [0.4, 0.4])
        @test abs(cover(s) - (1 - 0.6^2)) ≤ sampling_tolerance(0.64)

        # In between, the cover of two adjacent layers is between the two (α = e⁻¹ at Δz = L)
        s = subcolumn_scalings(SubcolumnClouds(overlap = ExponentialOverlap(decorrelation_length = 500)), [0.4, 0.4])
        α = exp(-1)
        expected = α * 0.4 + (1 - α) * (1 - 0.6^2)
        @test abs(cover(s) - expected) ≤ sampling_tolerance(expected)
    end

    @testset "Inhomogeneous in-cloud condensate" begin
        σ = 0.7
        s = subcolumn_scalings(SubcolumnClouds(condensate_inhomogeneity = σ), [1, 0.5])
        @test all(>(0), s[:, 1])
        @test abs(mean(s[:, 1]) - 1) ≤ 0.03
        @test abs(std(s[:, 1]) - σ) ≤ 0.1 * σ
        # Partly cloudy: the mean over all subcolumns is still the grid mean
        @test abs(mean(s[:, 2]) - 1) ≤ 0.05
    end

    @testset "Per-layer spread of the in-cloud condensate" begin
        # Spreads of their own in layers 1-3; a negative spread is the subcolumns' own (0.3 here)
        σ = [0.0, 0.5, 1.0, -1.0]
        s = subcolumn_scalings(SubcolumnClouds(condensate_inhomogeneity = 0.3), [1, 1, 1, 1]; spreads = σ)
        @test all(==(1), s[:, 1])
        for (k, σₖ) in ((2, 0.5), (3, 1.0), (4, 0.3))
            @test abs(mean(s[:, k]) - 1) ≤ 0.04
            @test abs(std(s[:, k]) - σₖ) ≤ 0.1 * σₖ
        end
        # Without an inhomogeneity of the subcolumns, a negative spread is homogeneous condensate
        h = subcolumn_scalings(SubcolumnClouds(), [1, 1]; spreads = [-1.0, 0.5])
        @test all(==(1), h[:, 1])
        @test abs(std(h[:, 2]) - 0.5) ≤ 0.05
    end

    @testset "Reproducible, and fresh every iteration and spectrum" begin
        clouds = SubcolumnClouds(condensate_inhomogeneity = 0.5)
        fractions = [0.2, 0.5, 0.5, 0.1]
        reference = subcolumn_scalings(clouds, fractions; M = 256)
        @test subcolumn_scalings(clouds, fractions; M = 256) == reference
        @test subcolumn_scalings(clouds, fractions; M = 256, iteration = 1) != reference
        @test subcolumn_scalings(clouds, fractions; M = 256, spectrum = 2) != reference
        # The columns of another part of the domain, at the same grid indices, draw their own subcolumns
        @test subcolumn_scalings(clouds, fractions; M = 256, region = 1) != reference
        @test subcolumn_scalings(SubcolumnClouds(condensate_inhomogeneity = 0.5, seed = 7), fractions; M = 256) != reference
    end

    @testset "Cloud fraction sources" begin
        constants = ThermodynamicConstants()
        T, ρ = 290.0, 1.1
        qᵛ⁺ = saturation_specific_humidity(T, ρ, constants, WarmPhaseEquilibrium())
        source = RelativeHumidityCloudFraction(critical_relative_humidity = 0.8, minimum_cloud_fraction = 0.01)
        cell(qᵛ, qˡ) = subgrid_cloud(source, 1, 1, 1, nothing, ρ, T, MoistureMassFractions(qᵛ, qˡ), constants, nothing)

        @test cell(qᵛ⁺, 1e-4).fraction == 1                         # saturated
        @test cell(0.5qᵛ⁺, 1e-4).fraction == 0.01                   # dry, but there is condensate
        @test cell(0.9qᵛ⁺, 0.0).fraction == 0                       # no condensate, no cloud
        @test cell(0.9qᵛ⁺, 1e-4).fraction ≈ 1 - sqrt(0.1 / 0.2)     # Sundqvist
        @test cell(0.9qᵛ⁺, 1e-4).liquid == 1e-4                     # the microphysics' condensate

        homogeneous = subgrid_cloud(HomogeneousCloudFraction(), 1, 1, 1, nothing, ρ, T, MoistureMassFractions(0.5qᵛ⁺, 1e-6), constants, nothing)
        @test homogeneous.fraction == 1

        # The Gaussian distribution of a vanishing width is the saturation excess, all cloud or none
        narrow = GaussianCloudFraction(relative_width = 1e-6)
        excess = 1e-3
        gaussian = subgrid_cloud(narrow, 1, 1, 1, nothing, ρ, T, MoistureMassFractions(qᵛ⁺ + excess), constants, nothing)
        @test gaussian.fraction ≈ 1
        @test gaussian.liquid ≈ excess rtol = 1e-3
        @test gaussian.ice == 0
        dry = subgrid_cloud(narrow, 1, 1, 1, nothing, ρ, T, MoistureMassFractions(qᵛ⁺ - excess), constants, nothing)
        @test dry.fraction ≈ 0 atol = 1e-12
        @test dry.liquid ≈ 0 atol = 1e-12
        # A wider one is partly cloudy at saturation, with half the cell cloudy
        saturated = subgrid_cloud(GaussianCloudFraction(relative_width = 0.05), 1, 1, 1, nothing, ρ, T,
                                  MoistureMassFractions(qᵛ⁺), constants, nothing)
        @test saturated.fraction ≈ 0.5
        @test saturated.liquid ≈ 0.05 * qᵛ⁺ / sqrt(2π)
    end

    @testset "Separate liquid and ice cloud fractions of a subgrid distribution" begin
        constants = ThermodynamicConstants()
        T, ρ = 250.0, 0.8
        qᵛ⁺ⁱ = saturation_specific_humidity(T, ρ, constants, PlanarIceSurface())
        ice = IceSupersaturationCloudFraction(critical_relative_humidity = 0.8, minimum_cloud_fraction = 0.01)
        source(aᶜ) = Breeze.AtmosphereModels.DistributedCloud(fill(aᶜ, 1, 1, 1), fill(1e-5, 1, 1, 1), fill(0.0, 1, 1, 1),
                                                              HomogeneousCloudFraction(), ice)
        cell(aᶜ, qᵛ, qˡ, qⁱ) = subgrid_cloud(source(aᶜ), 1, 1, 1, nothing, ρ, T, MoistureMassFractions(qᵛ, qˡ, qⁱ), constants, nothing)

        # Liquid alone: the distribution's fraction over the microphysics' own condensate
        liquid = cell(0.3, 0.5qᵛ⁺ⁱ, 2e-5, 0.0)
        @test liquid.fraction == 0.3
        @test liquid.liquid == 2e-5
        @test liquid.ice == 0
        # Liquid where the distribution has no cloud: the fallback's (homogeneous)
        @test cell(0.0, 0.5qᵛ⁺ⁱ, 2e-5, 0.0).fraction == 1
        # Ice alone: the ice source's fraction (Sundqvist over ice), at least the minimum
        @test cell(0.3, 0.9qᵛ⁺ⁱ, 0.0, 1e-5).fraction ≈ 1 - sqrt(0.1 / 0.2)
        @test cell(0.3, 0.5qᵛ⁺ⁱ, 0.0, 1e-5).fraction == 0.01
        # Both: the larger of the two, the condensate unchanged
        both = cell(0.3, 0.9qᵛ⁺ⁱ, 2e-5, 1e-5)
        @test both.fraction ≈ max(0.3, 1 - sqrt(0.1 / 0.2))
        @test (both.liquid, both.ice) == (2e-5, 1e-5)
        # No condensate, no cloud
        @test cell(0.3, qᵛ⁺ⁱ, 0.0, 0.0).fraction == 0
    end
end

#####
##### McICA in the ecCKD radiation
#####

const Nz = 20
const TOP = 10kilometers
const CLOUD_BOTTOM = 1kilometer
const CLOUD_TOP = 1.5kilometers
const CLOUD_CELL = 3
const CLOUD_LIQUID = 0.5e-3   # kg kg⁻¹

function all_sky_radiation(grid; kw...)
    return RadiativeTransferModel(grid, EcCKDOptics(clouds = CloudScatteringTables()), ThermodynamicConstants();
                                  surface_temperature = 300, surface_emissivity = 0.98, surface_albedo = 0.1,
                                  solar_constant = 1361, solar_position = FixedCosineZenith(0.5), kw...)
end

held_liquid_microphysics(FT) =
    OneMomentCloudMicrophysics(FT; cloud_formation = NonEquilibriumCloudFormation(ConstantRateCondensateFormation(zero(FT))))

# A column with a cloud of 0.5 g kg⁻¹ at 1–1.5 km in nearly saturated air, so that its relative
# humidity cloud fraction is partial (or clear, with `cloud_liquid = 0`)
function cloudy_model(grid, radiation; cloud_liquid = CLOUD_LIQUID)
    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants; base_pressure = 101325, potential_temperature = 300)
    dynamics = AnelasticDynamics(reference_state)
    clock = Clock(time = DateTime(2024, 6, 21, 12, 0, 0))
    microphysics = held_liquid_microphysics(eltype(grid))
    model = AtmosphereModel(grid; clock, dynamics, microphysics, formulation = :LiquidIcePotentialTemperature, radiation)
    in_cloud(z) = CLOUD_BOTTOM < z < CLOUD_TOP
    θ(x, y, z) = 300 + 5e-3 * z
    qᵗ(x, y, z) = ifelse(in_cloud(z), 0.0165, 0.010 * exp(-z / 2500)) + 1e-4 * x / 1000
    qᶜˡ(x, y, z) = ifelse(in_cloud(z), cloud_liquid, 0)
    # A single column takes functions of height only
    on_grid(f) = topology(grid, 1) === Flat ? (z -> f(0, 0, z)) : f
    set!(model; θ = on_grid(θ), qᵗ = on_grid(qᵗ), qᶜˡ = on_grid(qᶜˡ))
    return model
end

fluxes(radiation) = map(f -> Array(interior(f)), (radiation.upwelling_longwave_flux, radiation.downwelling_longwave_flux,
                                                  radiation.upwelling_shortwave_flux, radiation.downwelling_shortwave_flux))

column_grid(FT) = radiation_column_grid(FT, Nz, TOP)

# Several columns, in several rows, for the batching
columns_grid(FT) = RectilinearGrid(default_arch, FT; size = (3, 4, Nz), x = (0, 3kilometers), y = (0, 4kilometers),
                                   z = (0, TOP), topology = (Periodic, Periodic, Bounded))

previous_float_type = Oceananigans.defaults.FloatType

@testset "McICA in the ecCKD radiation [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = column_grid(FT)

    @testset "Homogeneous cloud fractions are the radiation without subgrid clouds, bit for bit" begin
        homogeneous = all_sky_radiation(grid)
        sampled = all_sky_radiation(grid; subgrid_clouds = SubcolumnClouds(cloud_fraction = HomogeneousCloudFraction()))
        @test isnothing(homogeneous.atmospheric_state.subcolumn_scaling)
        @test occursin("with McICA subcolumns", sprint(show, sampled))
        cloudy_model(grid, homogeneous)
        cloudy_model(grid, sampled)
        @test fluxes(sampled) == fluxes(homogeneous)
        @test Array(interior(sampled.flux_divergence)) == Array(interior(homogeneous.flux_divergence))
    end

    @testset "Partial clouds shade less than homogeneous ones" begin
        # The clear reference is the clear sky of the same state, which is what a subcolumn that
        # draws no cloud sees (bit for bit, as numerical_radiation_all_sky checks). Removing the
        # condensate instead (`cloud_liquid = 0`) would leave its water as vapor, which absorbs
        # sunlight: that reference is about 0.4 W m⁻² darker at the surface than a clear subcolumn.
        clear = RadiativeTransferModel(grid, EcCKDOptics(), ThermodynamicConstants();
                                       surface_temperature = 300, surface_emissivity = 0.98, surface_albedo = 0.1,
                                       solar_constant = 1361, solar_position = FixedCosineZenith(0.5))
        homogeneous = all_sky_radiation(grid)
        partial = all_sky_radiation(grid; subgrid_clouds = SubcolumnClouds())
        cloudy_model(grid, clear)
        cloudy_model(grid, homogeneous)
        model = cloudy_model(grid, partial)

        N = NumericalRadiationExt.number_of_layers(partial.atmospheric_state)
        aᶜ = Array(partial.atmospheric_state.cloud_fraction)[1, N + 1 - CLOUD_CELL]
        @test 0 < aᶜ < 1
        @test count(>(0), Array(partial.atmospheric_state.cloud_fraction)) == 1

        surface_sunlight(radiation) = -Array(interior(radiation.downwelling_shortwave_flux))[1, 1, 1]

        # The surface sunlight of the subcolumns of `iterations` successive iterations. One
        # iteration draws one subcolumn per g point (32 in the shortwave), and with a cloud
        # fraction near 0.06 all of them are clear about one time in six, so a single iteration
        # need not shade at all. Over 16 iterations (512 draws) the chance that none is cloudy is
        # below 10⁻¹²; the draws are deterministic, so this is a fixed, meaningful sample.
        function sampled_surface_sunlight(radiation, model; iterations = 16)
            sunlight = map(0:iterations-1) do iteration
                model.clock.iteration = iteration
                _update_radiation!(radiation, model)
                surface_sunlight(radiation)
            end
            model.clock.iteration = 0
            _update_radiation!(radiation, model)
            return sunlight
        end

        # No subcolumn is brighter than the clear sky, and on average partial clouds shade, but
        # less than homogeneous ones
        sunlight = sampled_surface_sunlight(partial, model)
        @test all(≤(surface_sunlight(clear)), sunlight)
        @test surface_sunlight(homogeneous) < mean(sunlight) < surface_sunlight(clear)
        @test all(f -> all(isfinite, f), fluxes(partial))

        # The same iteration draws the same subcolumns; the next draws new ones
        reference = fluxes(partial)
        _update_radiation!(partial, model)
        @test fluxes(partial) == reference
        model.clock.iteration += 1
        _update_radiation!(partial, model)
        @test fluxes(partial) != reference

        # Exponential overlap with inhomogeneous condensate runs, and differs from maximum-random
        exponential = all_sky_radiation(grid; subgrid_clouds = SubcolumnClouds(overlap = ExponentialOverlap(), condensate_inhomogeneity = 0.7))
        exponential_model = cloudy_model(grid, exponential)
        @test all(f -> all(isfinite, f), fluxes(exponential))
        @test !isnothing(exponential.atmospheric_state.overlap_parameter)
        sunlight = sampled_surface_sunlight(exponential, exponential_model)
        @test all(≤(surface_sunlight(clear)), sunlight)
        @test surface_sunlight(homogeneous) < mean(sunlight) < surface_sunlight(clear)
    end

    @testset "Independent of the batching of the columns" begin
        grid = columns_grid(FT)
        clouds = SubcolumnClouds(overlap = ExponentialOverlap(), condensate_inhomogeneity = 0.5)
        unbatched = all_sky_radiation(grid; subgrid_clouds = clouds)
        batched = all_sky_radiation(grid; subgrid_clouds = clouds, column_batches = 3)
        cloudy_model(grid, unbatched)
        cloudy_model(grid, batched)
        @test fluxes(batched) == fluxes(unbatched)
    end

    @testset "Cloud fraction, condensate and variance of a subgrid distribution" begin
        reference = all_sky_radiation(grid)
        model = cloudy_model(grid, reference)
        qᶜˡ = Array(interior(model.microphysical_fields.qᶜˡ))

        # The fields of a closure's distribution: here homogeneous (aᶜ = 1 with the model's
        # condensate and no variance), which is the radiation without subgrid clouds, bit for bit
        fields = (aᶜ = CenterField(grid), qˡ = CenterField(grid), qˡ′² = CenterField(grid))
        set!(fields.aᶜ, (qᶜˡ .> 0) .* 1.0)
        set!(fields.qˡ, qᶜˡ)
        source = SubgridDistributionCloudFraction(; fields)
        @test resolve_cloud_fraction_source(source, model) isa Breeze.AtmosphereModels.DistributedCloud
        homogeneous = all_sky_radiation(grid; subgrid_clouds = SubcolumnClouds(cloud_fraction = source))
        @test !isnothing(homogeneous.atmospheric_state.condensate_spread)
        cloudy_model(grid, homogeneous)
        @test fluxes(homogeneous) == fluxes(reference)

        # Without fields and without a closure in the model, the fallback (homogeneous clouds) applies
        fallback = all_sky_radiation(grid; subgrid_clouds = SubcolumnClouds(cloud_fraction = SubgridDistributionCloudFraction()))
        cloudy_model(grid, fallback)
        @test fluxes(fallback) == fluxes(reference)

        # A partial cloud of the same grid-mean condensate with a variance: the spread of the
        # cloudy layer is the relative standard deviation of the in-cloud condensate
        aᶜ = 0.4
        set!(fields.aᶜ, (qᶜˡ .> 0) .* aᶜ)
        set!(fields.qˡ′², (qᶜˡ .> 0) .* 2 .* qᶜˡ .^ 2)
        partial = all_sky_radiation(grid; subgrid_clouds = SubcolumnClouds(cloud_fraction = SubgridDistributionCloudFraction(; fields)))
        cloudy_model(grid, partial)
        resolved = resolve_cloud_fraction_source(SubgridDistributionCloudFraction(; fields), model)
        σ = subgrid_condensate_spread(resolved, 1, 1, CLOUD_CELL)
        @test σ ≈ sqrt(aᶜ * (2 + 1) - 1) rtol = 1e-4
        N = NumericalRadiationExt.number_of_layers(partial.atmospheric_state)
        @test Array(partial.atmospheric_state.cloud_fraction)[1, N + 1 - CLOUD_CELL] ≈ aᶜ
        @test all(f -> all(isfinite, f), fluxes(partial))
        @test fluxes(partial) != fluxes(reference)
    end

    @testset "Subgrid clouds need cloud optics" begin
        @test_throws ArgumentError RadiativeTransferModel(grid, EcCKDOptics(), ThermodynamicConstants();
                                                          surface_temperature = 300, surface_albedo = 0.1,
                                                          subgrid_clouds = SubcolumnClouds())
    end
end

Oceananigans.defaults.FloatType = previous_float_type
