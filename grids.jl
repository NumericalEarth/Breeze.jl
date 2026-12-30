# Exercise both terrain maps and the horizontal topologies of the two native
# Breeze terrain grid families. Use dry acoustic perturbations, no gravity.
using Oceananigans, Breeze, Test, Printf
using Oceananigans.Operators: Vᶜᶜᶜ
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.OrthogonalSphericalShellGrids: RotatedLatitudeLongitudeGrid
using Breeze.AtmosphereModels: x_pressure_gradient, y_pressure_gradient
using Breeze.CompressibleEquations: AdjointPressureFlux, adjoint_mass_flux
using Breeze.Thermodynamics: dry_air_gas_constant
using Breeze.TerrainFollowingDiscretization: TerrainFollowingVerticalDiscretization, LinearDecay, TwoLevelDecay, materialize_terrain!

function make_test_grid(case, map)
    r = [0., 315., 690., 1125., 1620., 2175., 2790., 3465., 4200.]
    z = TerrainFollowingVerticalDiscretization(r; formulation=map)
    if case == :xz
        g = RectilinearGrid(CPU(); size=(16,8), halo=(5,5), topology=(Periodic,Flat,Bounded), x=(0.,8000.), z)
        h = x -> 210 + 130cospi(x/1000)
    elseif case == :yz
        g = RectilinearGrid(CPU(); size=(16,8), halo=(5,5), topology=(Flat,Bounded,Bounded), y=(0.,8000.), z)
        h = y -> 210 + 130cospi(y/1000)
    elseif case == :box
        x = [500i + 100sinpi(i/6) for i=0:12]
        y = [500j + 80sinpi(j/5) for j=0:10]
        g = RectilinearGrid(CPU(); size=(12,10,8), halo=(5,5,5), topology=(Bounded,Bounded,Bounded), x, y, z)
        h = (x,y) -> 200 + 135cospi(x/1500)*cospi(y/1250)
    elseif case == :periodic
        g = RectilinearGrid(CPU(); size=(12,10,8), halo=(5,5,5), x=(0.,6000.), y=(0.,5000.), z)
        h = (x,y) -> 180 + 120sinpi(x/1500 + y/1250)
    elseif case == :region
        g = LatitudeLongitudeGrid(CPU(); size=(12,10,8), halo=(5,5,5), longitude=(-0.03,0.03), latitude=(39.975,40.025), z)
        h = (x,y) -> 180 + 120cospi(x/0.015)*cospi((y-40)/0.0125)
    elseif case == :rotated
        g = RotatedLatitudeLongitudeGrid(CPU(); size=(12,10,8), halo=(5,5,5), north_pole=(45.,60.),
                                          longitude=(-0.03,0.03), latitude=(-0.025,0.025), z)
        h = (x,y) -> 150 + 80cospi(x/0.015)*cospi(y/0.0125)
    elseif case == :sphere
        g = LatitudeLongitudeGrid(CPU(); radius=1200., size=(16,12,8), halo=(5,5,5),
                                   longitude=(0.,360.), latitude=(-60.,60.), z)
        h = (x,y) -> 110 + 55cosd(4x)*cosd(3y)
    else
        error("unknown grid")
    end
    materialize_terrain!(g, h)
    return g
end

function check_grid(case, map; stepper=:MultirateInfinitesimalStep)
    g = make_test_grid(case, map)
    nx, ny, nz = size(g)
    constants = ThermodynamicConstants(Float64; gravitational_acceleration=0)
    ρ₀ = 1e5 / (dry_air_gas_constant(constants) * 300)
    td = stepper == :SSPRungeKutta3 ? ExplicitTimeStepping() : SplitExplicitTimeDiscretization(; substeps=4)
    dynamics = CompressibleDynamics(td; terrain_discretization=AdjointPressureFlux(), base_pressure=1e5, reference_state=nothing)
    m = AtmosphereModel(g; dynamics, timestepper=stepper, thermodynamic_constants=constants, advection=Centered(order=2))
    d = m.dynamics
    V = [Vᶜᶜᶜ(i, j, k, g) for i=1:nx,j=1:ny,k=1:nz]
    pos = CartesianIndices((nx,ny,nz))
    set!(d.pressure, (coords...) -> last(coords))
    fill_halo_regions!(d.pressure)
    gx = maximum(I -> abs(x_pressure_gradient(Tuple(I)..., g, d)), pos)
    gy = maximum(I -> abs(y_pressure_gradient(Tuple(I)..., g, d)), pos)
    @test max(gx,gy) < 2e-12
    set!(m; ρ=ρ₀, θ=300., enforce_mass_conservation=false)
    time_step!(m, 0.1)
    rest = maximum(f -> maximum(abs, interior(f)), m.velocities)
    @test rest < 2e-11
    perturb = [1e-5 * cospi(2*(i-0.5)/nx) * cospi(2*(j-0.5)/ny) * sinpi((k-0.5)/nz) for i=1:nx,j=1:ny,k=1:nz]
    initial = ρ₀ .* (1 .+ perturb)
    set!(m; ρ=initial, θ=300., u=0., v=0., w=0., enforce_mass_conservation=false)
    M₀ = sum(V .* interior(d.dry_density))
    for _ in 1:20
        time_step!(m, 0.1)
    end
    mass = abs(sum(V .* interior(d.dry_density))/M₀-1)
    wall = maximum(abs, interior(d.contravariant_vertical_momentum)[:, :, 1])
    speed = maximum(f -> maximum(abs, interior(f)), m.velocities)
    transform = maximum(I -> begin
        i,j,k = Tuple(I)
        abs(m.momentum.ρw[i,j,k] - adjoint_mass_flux(i,j,k,g,m.momentum.ρu,m.momentum.ρv) -
            d.contravariant_vertical_momentum[i,j,k])
    end, pos)
    @test mass < 2e-12
    @test wall < 1e-13
    @test transform < 1e-13
    @test 1e-5 < speed < 0.02
    @printf("%-8s %-14s %-28s Gz %.3e rest %.3e mass %.3e wall %.3e transform %.3e speed %.4g\n",
            case, typeof(map).name.name, stepper, max(gx,gy), rest, mass, wall, transform, speed)
    flush(stdout)
end

if abspath(PROGRAM_FILE) == @__FILE__
    cases = isempty(ARGS) ? (:xz,:yz,:periodic,:box,:region,:sphere,:rotated) : Symbol.(ARGS)
    @testset "AdjointPressureFlux MIS on terrain grids" begin
        for case in cases, map in (LinearDecay(), TwoLevelDecay(large_scale_height=2800.,small_scale_height=1200.))
            @testset "$case $(nameof(typeof(map)))" begin
                check_grid(case, map)
            end
        end
    end
end
