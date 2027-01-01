include(joinpath(@__DIR__, "setup.jl"))

using Breeze
using Breeze.AtmosphereModels: add_scalar_tendency!, advecting_momentum, compute_momentum_tendencies!, compute_scalar_tendencies!,
                               compute_x_momentum_tendency!, compute_y_momentum_tendency!, compute_z_momentum_tendency!,
                               continuity_density, horizontal_momentum_tendency_kernel_parameters, slow_dynamics,
                               specific_prognostic_moisture, total_density, transport_velocities,
                               tracer_density_to_specific!, tracer_specific_to_density!
using Breeze.Advection: _compute_limiter_where_needed!, _compute_scalar_mass_fluxes!, face_parameters, scalar_mass_flux_x
using Breeze.TimeSteppers: FaceFluxScalarTendencies, post_loop_scalar_tendency_kernel
using Breeze.Utils: interior_ranges, launch_advection_kernel!
using Oceananigans
using Oceananigans.Advection: AdaptiveVerticallyImplicitDiscretization, explicit_velocity_scaleᶜᶜᶠ, materialize_advection
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Grids: horizontally_extended_interior_kernel_parameters
using Oceananigans.Operators: Vᶜᶜᶜ
using Oceananigans.TimeSteppers: time_discretization
using Oceananigans.Utils: launch!
using Test

function face_flux_test_grid(FT, kind; x=(0, 8000), z=(0, 6000))
    kind === :slice && return RectilinearGrid(default_arch, FT; size=(8, 12), halo=(5, 5), x, z, topology=(Periodic, Flat, Bounded))
    kind === :flat && return RectilinearGrid(default_arch, FT; size=(8, 8, 12), halo=(5, 5, 5), x, y=x, z, topology=(Periodic, Periodic, Bounded))
    z = TerrainFollowingVerticalDiscretization(collect(range(z..., length=13)); formulation=LinearDecay())
    grid = RectilinearGrid(default_arch, FT; size=(8, 8, 12), halo=(5, 5, 5), x, y=x, z, topology=(Bounded, Bounded, Bounded))
    materialize_terrain!(grid, (x, y) -> 300 * (1 + sinpi(x / 4000) * sinpi(y / 4000)))
    return grid
end

# One scalar with sharp edges at both of its bounds, where the limiter acts, and one without bounds
function face_flux_test_model(FT, kind)
    vertical_discretization = AdaptiveVerticallyImplicitDiscretization(FT; cfl=0.02)
    scalar_advection = (ρθ = WENO(FT; order=5), ρa = WENO(FT; order=5, bounds=(0, 1), time_discretization=vertical_discretization), ρb = WENO(FT; order=5))
    model = AtmosphereModel(face_flux_test_grid(FT, kind); dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization()),
                            tracers = (:ρa, :ρb), momentum_advection = WENO(FT; order=5), scalar_advection,
                            timestepper = :MultirateInfinitesimalStep)
    ρᵢ(args...) = adiabatic_hydrostatic_density(last(args), 1e5, 300, 1e5, model.thermodynamic_constants)
    set!(model; ρ=ρᵢ, θ=300, u = (args...) -> 5 * sinpi(first(args) / 4000), w = (args...) -> 6 * cospi(first(args) / 4000) * sinpi(last(args) / 6000))
    kind === :slice || set!(model; v = (x, y, z) -> 3 * cospi(x / 4000))
    set!(model.tracers.ρa, (args...) -> 2000 < last(args) < 4000 && first(args) < 4000 ? 1 : 0)
    set!(model.tracers.ρb, (args...) -> (1 + sinpi(first(args) / 2000)) / 2)
    foreach(c -> parent(c) .*= parent(total_density(model.dynamics)), model.tracers)
    return model
end

function built_tendencies(model, kernel)
    names = (:ρa, :ρb)
    foreach(name -> fill!(parent(model.timestepper.Gⁿ[name]), 0), names)
    compute_scalar_tendencies!(model, Oceananigans.fields(model), transport_velocities(model), kernel)
    return map(name -> Array(interior(model.timestepper.Gⁿ[name])), names)
end

@testset "Scalar tendencies from face fluxes [$FT, $kind]" for FT in test_float_types(), kind in (:flat, :terrain, :slice)
    Oceananigans.defaults.FloatType = FT
    model = face_flux_test_model(FT, kind)
    V = KernelFunctionOperation{Center, Center, Center}(Vᶜᶜᶜ, model.grid)
    mass(c) = sum(Float64.(Array(interior(Field(V * c)))))
    initial_mass = map(mass, model.tracers)

    # The vertical Courant number passes the explicit limit, so that the split is active
    foreach(_ -> time_step!(model, 20), 1:3)
    @test minimum(KernelFunctionOperation{Center, Center, Face}(explicit_velocity_scaleᶜᶜᶠ, model.grid, model.advection.ρa,
                                                               time_discretization(model.advection.ρa), model.velocities.w)) < 1

    for name in (:ρa, :ρb)
        @test mass(model.tracers[name]) ≈ initial_mass[name] rtol = 100 * eps(FT)
    end
    @test minimum(model.tracers.ρa) ≥ -10 * eps(FT)
    @test minimum(model.advection.ρa.bounds.reconstruction_limiter) < 1/2

    tracer_density_to_specific!(model)
    Oceananigans.Advection.update_advection!(model.advection, model)
    build = post_loop_scalar_tendency_kernel(model.timestepper, model)
    @test build isa FaceFluxScalarTendencies
    Ga, Gb = built_tendencies(model, build)
    Gaʳ, Gbʳ = built_tendencies(model, add_scalar_tendency!)

    # The limiter of Oceananigans gives the same tendency. θ itself is sensitive to rounding next to a bound, where
    # the limited values are not.
    Oceananigans.Advection.update_bounds_preserving_limiter!(model.advection.ρa, model.grid, model.tracers.ρa, nothing, nothing)
    Gaᵒ, _ = built_tendencies(model, build)
    tracer_specific_to_density!(model)

    # The two contract their multiply-adds differently
    @test maximum(abs, Gaʳ) > 0
    @test maximum(abs, Ga .- Gaʳ) ≤ 200 * eps(FT) * maximum(abs, Gaʳ)
    @test maximum(abs, Ga .- Gaᵒ) ≤ 200 * eps(FT) * maximum(abs, Gaʳ)
    @test Gb == Gbʳ # without bounds, the same kernel
end

# The scalars' fluxes borrow the fields of the momentum tendencies, and wind through open sides leaves fluxes on the
# last faces, where no momentum tendency is computed but the terrain's vertical momentum tendency reads.
# A passive tracer cannot change the flow, whichever scheme advects it.
@testset "Face fluxes leave no trace in the momentum with open sides over terrain [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    function flow_through_open_sides(tracer_advection)
        z = TerrainFollowingVerticalDiscretization(collect(range(0, 6000, length=13)); formulation=LinearDecay())
        grid = RectilinearGrid(default_arch, FT; size=(8, 8, 12), halo=(5, 5, 5), x=(0, 16000), y=(0, 16000), z,
                               topology=(Bounded, Bounded, Bounded))
        materialize_terrain!(grid, (x, y) -> (x + y) / 80)
        inflow = NormalFlowBoundaryCondition(10)
        boundary_conditions = (ρu = FieldBoundaryConditions(west=inflow, east=inflow), ρv = FieldBoundaryConditions(south=inflow, north=inflow))
        dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature=300)
        model = AtmosphereModel(grid; dynamics, boundary_conditions, tracers = :ρa, momentum_advection = WENO(FT; order=5),
                                scalar_advection = (ρθ = WENO(FT; order=5), ρa = tracer_advection), timestepper = :MultirateInfinitesimalStep)
        set!(model; θ=300, ρ=model.dynamics.reference_state.density, ρu=10, ρv=10)
        set!(model.tracers.ρa, 1/2)
        foreach(_ -> time_step!(model, 2), 1:3)
        return map(c -> Array(interior(c)), model.momentum)
    end

    bounded = flow_through_open_sides(WENO(FT; order=5, bounds=(0, 1)))
    unbounded = flow_through_open_sides(WENO(FT; order=5))
    @test maximum(abs, unbounded.ρw) > 0
    @test bounded == unbounded
end

# The kernels that reconstruct run over the cells whose stencils reach no wall without the code for walls, and over
# the shell of other cells as before. With the range of a scheme whose buffer is one cell smaller the shell is one
# cell too thin, and stencils at the walls are taken as they are.
@testset "Interior and shell launches of the limiter and the face fluxes [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    model = face_flux_test_model(FT, :terrain)
    time_step!(model, 20)
    grid, c, scheme = model.grid, model.tracers.ρa, model.advection.ρa
    arch = Oceananigans.Architectures.architecture(grid)
    noise = [FT(abs(sin(13i + 78j + 38k))) for i in axes(parent(c), 1), j in axes(parent(c), 2), k in axes(parent(c), 3)]
    copyto!(parent(c), noise) # between the bounds and at the grid scale: the limiter acts nearly everywhere
    build = post_loop_scalar_tendency_kernel(model.timestepper, model)
    θ = scheme.bounds.reconstruction_limiter
    thin = WENO(FT; order=3) # an interior one cell wider on every side

    function limiter(advection)
        fill!(parent(θ), 0)
        launch_advection_kernel!(arch, grid, horizontally_extended_interior_kernel_parameters(grid), (Center(), Center(), Center()),
                                 advection, _compute_limiter_where_needed!, θ, scheme, c, (false, false, false), (1, 1, 1);
                                 workgroup=nothing)
        return Array(parent(θ)) # with the halo layer that the fluxes read
    end

    function fluxes(advection)
        foreach(F -> fill!(parent(F), 0), build.fluxes)
        launch_advection_kernel!(arch, grid, face_parameters(grid), (Face(), Face(), Face()), advection,
                                 _compute_scalar_mass_fluxes!, build.fluxes, scheme, build.air_mass_fluxes,
                                 total_density(model.dynamics), transport_velocities(model).w, c)
        return map(F -> Array(interior(F)), build.fluxes) # the faces that a tendency reads
    end

    # Kernels compiled apart may round differently; a shell one cell too thin leaves wall stencils to the interior
    distance(a, b) = maximum(abs, a .- b) / (eps(FT) * maximum(abs, b))
    @test !isnothing(interior_ranges(grid, :xyz, (Center(), Center(), Center()), scheme))
    θˢ = limiter(nothing) # a single launch
    @test minimum(θˢ) < 1/2
    @test distance(limiter(scheme), θˢ) < 4
    @test distance(limiter(Centered(FT; order=2)), θˢ) > 1000 # the limiter reconstructs within the cell: two cells wider
    Fˢ = fluxes(nothing)
    @test all(map((F, S) -> distance(F, S) < 4, fluxes(scheme), Fˢ))
    @test any(map((F, S) -> distance(F, S) > 1000, fluxes(thin), Fˢ))
end

# The launches of the momentum tendencies pass the locations of their fields, on which the interior depends
@testset "Interior and shell launches of the momentum tendencies [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    model = face_flux_test_model(FT, :terrain)
    grid = model.grid
    arch = Oceananigans.Architectures.architecture(grid)
    # Winds of both signs at the grid scale, so that stencils from either side reach every wall
    for (n, U) in enumerate((model.velocities..., model.momentum...))
        noise = [FT(sin(13i + 78j + 38k + n)) for i in axes(parent(U), 1), j in axes(parent(U), 2), k in axes(parent(U), 3)]
        copyto!(parent(U), noise)
    end

    model_fields = Oceananigans.fields(model)
    G = model.timestepper.Gⁿ
    tendencies() = map(G -> Array(interior(G)), (G.ρu, G.ρv, G.ρw))
    compute_momentum_tendencies!(model, model_fields)
    split = tendencies()

    advection = model.advection.momentum
    args = (continuity_density(model.dynamics), advection, model.velocities, model.closure, model.closure_fields,
            advecting_momentum(model), model.coriolis, model.clock, model_fields)
    dynamics = slow_dynamics(model.timestepper, model.dynamics)
    u_parameters, v_parameters = horizontal_momentum_tendency_kernel_parameters(model)
    w_args = (args..., model.forcing.ρw, dynamics, model.formulation, model.temperature, specific_prognostic_moisture(model),
              model.microphysics, model.microphysical_fields, model.thermodynamic_constants)

    function launched(scheme)
        foreach(G -> fill!(parent(G), 0), (G.ρu, G.ρv, G.ρw))
        launch_advection_kernel!(arch, grid, u_parameters, (Face(), Center(), Center()), scheme,
                                 compute_x_momentum_tendency!, G.ρu, (args..., model.forcing.ρu, dynamics))
        launch_advection_kernel!(arch, grid, v_parameters, (Center(), Face(), Center()), scheme,
                                 compute_y_momentum_tendency!, G.ρv, (args..., model.forcing.ρv, dynamics))
        launch_advection_kernel!(arch, grid, :xyz, (Center(), Center(), Face()), scheme, compute_z_momentum_tendency!, G.ρw, w_args)
        return tendencies()
    end

    distance(a, b) = maximum(abs, a .- b) / (eps(FT) * maximum(abs, b))
    single = launched(nothing)
    @test all(map((a, b) -> distance(a, b) < 20, split, single))
    @test all(map((a, b) -> distance(a, b) > 1000, launched(WENO(FT; order=3)), single)) # a shell one cell too thin
end

# Rounding leaves cells just beyond a bound. Oceananigans' limiter measures the distance |bound - c| to it, so such
# a cell still has room to move and drifts away from the bound. Here the distance is max(c - minimum, 0) and it stays.
@testset "A cell just below its bound does not drift away from it [$FT]" for FT in test_float_types()
    N = 32
    grid = RectilinearGrid(CPU(), FT; size=N, halo=5, x=(0, N), topology=(Periodic, Flat, Flat))
    scheme = materialize_advection(WENO(FT; order=5, bounds=(0, 1)), grid)
    parameters = horizontally_extended_interior_kernel_parameters(grid)
    drifting_limiter!(c) = Oceananigans.Advection.update_bounds_preserving_limiter!(scheme, grid, c, nothing, nothing)
    limiter!(c) = launch!(CPU(), grid, parameters, _compute_limiter_where_needed!, scheme.bounds.reconstruction_limiter, grid,
                          scheme, c, (true, true, true), (1, 0, 0))

    # The lowest value after 100 Euler steps in a converging flow
    function lowest_value(update_limiter!)
        c, M = CenterField(grid), XFaceField(grid)
        set!(c, x -> 8 < x < 16 ? 1 : -1e-20)
        set!(M, x -> x < N / 2 ? 1 : -1)
        fill_halo_regions!(M)
        for _ in 1:100
            fill_halo_regions!(c)
            update_limiter!(c)
            flux = [scalar_mass_flux_x(i, 1, 1, grid, scheme, M, c) for i in 1:N+1]
            interior(c) .-= diff(flux) ./ 4
        end
        return minimum(c)
    end

    @test lowest_value(drifting_limiter!) < -1e-15
    @test lowest_value(limiter!) ≥ -1e-20
end
