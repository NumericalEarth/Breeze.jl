include(joinpath(@__DIR__, "setup.jl"))

using Breeze
using Breeze.HydrostaticEquations: spectral_column_grid
using Breeze.PressureLevelDiscretization: PressureLevelVerticalDiscretization
using Oceananigans
using SpeedyWeather: SpeedyWeather
using CloudMicrophysics: CloudMicrophysics
using Test

const EXT = Base.get_extension(Breeze, :BreezeSpeedyWeatherExt)

# The L49 hybrid levels of the AMIP (D506b): A (Pa) and B at the 50 faces, bottom to top
const A_L49 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
               67.7051, 430.9731, 827.0171, 1256.9271, 1721.3901, 2220.5129, 2753.6381, 3318.7300, 3913.0319, 4532.0753,
               5170.2655, 5820.4855, 6474.0917, 7121.5463, 7752.1324, 8354.4102, 8905.1793, 9392.7946, 9815.2924,
               8787.1814, 6712.5242, 5034.8804, 3716.4552, 2704.5804, 1943.3407, 1381.1664, 972.9309, 681.8099,
               478.8079, 337.9171, 240.2073]
const B_L49 = [1.0, 0.99668473, 0.99295391, 0.98876438, 0.98406244, 0.97878421, 0.97285624, 0.96621918, 0.95878203,
               0.95046929, 0.94118733, 0.93082599, 0.91928287, 0.90645347, 0.89220086, 0.87641344, 0.85895390, 0.83970629,
               0.81850828, 0.79458359, 0.76552216, 0.73383864, 0.69944583, 0.66228880, 0.62235897, 0.57970895, 0.53450160,
               0.48695745, 0.43743398, 0.38637876, 0.33436116, 0.28207267, 0.23027630, 0.17982940, 0.13164718, 0.08758566,
               0.04857643, 0.01477661, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

@testset "SISL: NESC in the top levels" begin
    FT = Float64
    grid = spectral_column_grid(CPU(), FT; truncation = 21, z = PressureLevelVerticalDiscretization(A_L49, B_L49))
    @test size(grid, 3) == 49
    # the default threshold (115 hPa) gives the 12 levels validated on the hybrid AMIP (D83/D88)
    @test EXT.default_nesc_top_levels(grid, 1e5) == 12
    @test EXT.default_nesc_top_levels(grid, 1e5; pressure = 0) == 0
    @test EXT.default_nesc_top_levels(grid, 1e5; pressure = 2e5) == 49

    # the stepper takes it at construction: default from the grid, or given
    dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5)
    model = AtmosphereModel(grid; dynamics, coriolis = nothing, advection = EXT.SemiLagrangian())
    @test model.timestepper.nesc_top_levels == 12
    ts = EXT.SemiLagrangianSemiImplicitStep(grid, Oceananigans.prognostic_fields(model); dynamics = model.dynamics, nesc_top_levels = 5)
    @test ts.nesc_top_levels == 5

    # σ levels: the same rule (8 uniform layers: only the top layer, centred at 62.5 hPa, is above 115 hPa)
    σgrid = spectral_column_grid(CPU(), FT; truncation = 21, σ_faces = range(1, 0, length = 9))
    @test EXT.default_nesc_top_levels(σgrid, 1e5) == 1
end
