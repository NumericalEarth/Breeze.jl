using Breeze.Microphysics.PredictedParticleProperties: PredictedParticlePropertiesMicrophysics
using Oceananigans.Advection: AdaptiveVerticallyImplicitDiscretization
using Oceananigans: IterationInterval
import NCDatasets
import NumericalRadiation

# A periodic cloud field with warm rain below the freezing level and ice above.
# Start with active hydrometeors so that even the first timed step exercises sedimentation.
function moist_convection(arch, FT, size, dynamics, microphysics)
    Nx, Ny, Nz = size
    compressible = dynamics isa CompressibleDynamics
    p3 = microphysics isa PredictedParticlePropertiesMicrophysics
    Lx, Ly, H = FT(2000Nx), FT(2000Ny), FT(12000)
    z = compressible ? TerrainFollowingVerticalDiscretization(collect(range(zero(FT), H, length=Nz+1)); formulation=LinearDecay()) :
                       (zero(FT), H)
    grid = RectilinearGrid(arch, FT; size, halo=(5, 5, 5), x=(0, Lx), y=(0, Ly), z,
                           topology=(Periodic, Periodic, Bounded))
    waves(x, y) = sinpi(4x / Lx) * sinpi(4y / Ly)
    compressible && materialize_terrain!(grid, (x, y) -> 300 * (1 + waves(x, y)))
    constants = ThermodynamicConstants()
    radiation = if compressible && p3
        RadiativeTransferModel(grid, EcCKDOptics(), constants; surface_temperature=300,
                               surface_albedo=0.1, solar_position=FixedCosineZenith(0.5),
                               schedule=IterationInterval(4))
    end

    if compressible
        adaptive() = AdaptiveVerticallyImplicitDiscretization(FT; cfl=0.5)
        momentum_advection = WENO(FT; order=5, time_discretization=adaptive())
        scalar_advection = WENO(FT; order=5, bounds=(0, 1), time_discretization=adaptive())
        options = (; momentum_advection, scalar_advection, timestepper=:MultirateInfinitesimalStep,
                   timestepper_kwargs=(; coefficients=:ConvexLinearMIS6, post_loop_scalar_tendencies=true))
    else
        reference = ReferenceState(grid, constants; base_pressure=1e5, potential_temperature=300)
        dynamics = AnelasticDynamics(reference; pressure_solver_float_type=FT)
        options = (; advection=WENO(FT; order=5))
    end

    model = AtmosphereModel(grid; dynamics, microphysics, radiation, thermodynamic_constants=constants, options...)
    cloud(x, y, z) = max(zero(FT), waves(x, y)) * sinpi(z / H)^2
    liquid(x, y, z) = cloud(x, y, z) * exp(-((z - 2500) / 1800)^2)
    ice(x, y, z) = cloud(x, y, z) * exp(-((z - 6500) / 1800)^2)
    qᶜˡ(x, y, z) = FT(5e-4) * liquid(x, y, z)
    qʳ(x, y, z) = FT(1e-4) * liquid(x, y, z)
    qⁱ(x, y, z) = FT(2e-4) * ice(x, y, z)
    frozen = p3 ? (; qⁱ, nⁱ=(x, y, z) -> 1f5 * ice(x, y, z), nʳ=(x, y, z) -> 1f4 * liquid(x, y, z)) :
                  (; qᶜⁱ=qⁱ, qˢⁿ=qⁱ)
    density = compressible ? (; ρ=HydrostaticallyBalancedDensity()) : (;)
    set!(model; θ=(x, y, z) -> 300 + FT(0.003) * z + cloud(x, y, z),
         qᵛ=(x, y, z) -> FT(0.014) * exp(-z / 2200), u=FT(8), w=cloud,
         density...)
    # The hydrostatic initializer solves for vapor only. Seed condensate afterwards.
    set!(model; qᶜˡ, qʳ, frozen..., enforce_mass_conservation=false)
    return model
end
