include(joinpath(@__DIR__, "setup.jl"))

using Breeze
using Breeze.Advection: compute_tracer_mass_fluxes!, tracer_mass_flux_fields, div_ρUc
using Breeze.AtmosphereModels: FaceFluxScalarTendencies, SplitScalarTendencies, add_scalar_tendency!,
                               compute_scalar_tendencies!, tracer_density_to_specific!, tracer_specific_to_density!,
                               transport_velocities
using Breeze.CompressibleEquations: CompressibleDynamics, SplitExplicitTimeDiscretization
using Breeze.TimeSteppers: MassConsistentScalarTendencies
using Oceananigans
using Oceananigans.Advection: AdaptiveVerticallyImplicitDiscretization, materialize_advection,
                              update_bounds_preserving_limiter!
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Operators: Vᶜᶜᶜ
using Test

divergence!(G, args...) = set!(G, KernelFunctionOperation{Center, Center, Center}(div_ρUc, G.grid, args...))

# Grid-scale noise in offset ± amplitude / 2, reproducible without a random number generator: a hash of
# the node and of the number of the field
const noisy_fields = Ref(0)

function noisy_field!(field, offset, amplitude=1)
    n = noisy_fields[] += 1
    set!(field, (nodes...) -> offset + amplitude * (hash((n, nodes...)) / typemax(UInt) - 1/2))
    fill_halo_regions!(field)
    return field
end

# Within rounding of the largest value: the two paths contract their multiply-adds differently
agree(a, b, FT) = maximum(abs, a .- b) ≤ 200 * eps(FT) * max(maximum(abs, b), floatmin(FT))

@testset "Tracer mass fluxes computed once per face [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(8, 8, 8), halo=(6, 6, 6), x=(0, 1), y=(0, 2), z=(0, 3),
                           topology=(Periodic, Bounded, Bounded))

    ρ = noisy_field!(CenterField(grid), 1)
    U = (u = noisy_field!(XFaceField(grid), 0), v = noisy_field!(YFaceField(grid), 0), w = noisy_field!(ZFaceField(grid), 0))
    fluxes = tracer_mass_flux_fields(grid)
    from_both_faces, from_fluxes = CenterField(grid), CenterField(grid)

    @testset "$(summary(scheme))" for scheme in (Centered(order=2), UpwindBiased(order=5), WENO(order=5), WENO(order=9))
        c = noisy_field!(CenterField(grid), 0)
        advection = materialize_advection(scheme, grid)
        divergence!(from_both_faces, advection, ρ, U, c)
        compute_tracer_mass_fluxes!(fluxes, grid, advection, ρ, U, c)
        divergence!(from_fluxes, fluxes)
        @test Array(interior(from_fluxes)) ≈ Array(interior(from_both_faces)) rtol = 100 * eps(FT)
    end

    # Bounds-preserving WENO: one upwind reconstruction per face against both sides of both faces.
    # The tracer sits at the bounds in part of the domain and outside them elsewhere, so the limiter acts.
    @testset "WENO(order=5, bounds=(0, 1)) [$label]" for (label, c₀, amplitude) in (("within", 0.5, 0.9), ("at the bounds", 0.5, 3))
        c = noisy_field!(CenterField(grid), c₀, amplitude)
        label == "at the bounds" && (parent(c) .= clamp.(parent(c), 0, 1))
        advection = materialize_advection(WENO(order=5, bounds=(0, 1)), grid)
        update_bounds_preserving_limiter!(advection, grid, c, nothing, nothing)
        θ = advection.bounds.reconstruction_limiter
        label == "at the bounds" && @test minimum(interior(θ)) < 1/2
        divergence!(from_both_faces, advection, ρ, U, c)
        compute_tracer_mass_fluxes!(fluxes, grid, advection, ρ, U, c)
        divergence!(from_fluxes, fluxes)
        @test agree(Array(interior(from_fluxes)), Array(interior(from_both_faces)), FT)
    end
end

#####
##### The post-loop build of a compressible model
#####

function face_flux_test_grid(FT, kind)
    Nx, Ny, Nz = 8, 8, 12
    Lx, Ly, Lz = 8000, 8000, 6000
    if kind === :flat
        return RectilinearGrid(default_arch, FT; size=(Nx, Ny, Nz), halo=(5, 5, 5), x=(0, Lx), y=(0, Ly), z=(0, Lz),
                               topology=(Periodic, Periodic, Bounded))
    elseif kind === :slice
        return RectilinearGrid(default_arch, FT; size=(Nx, Nz), halo=(5, 5), x=(0, Lx), z=(0, Lz),
                               topology=(Periodic, Flat, Bounded))
    else # terrain-following, with walls
        z = TerrainFollowingVerticalDiscretization(collect(range(0, Lz, length=Nz+1)); formulation=LinearDecay())
        grid = RectilinearGrid(default_arch, FT; size=(Nx, Ny, Nz), halo=(5, 5, 5), x=(0, Lx), y=(0, Ly), z,
                               topology=(Bounded, Bounded, Bounded))
        materialize_terrain!(grid, (x, y) -> 300 * (1 + sinpi(2x / Lx) * sinpi(2y / Ly)))
        return grid
    end
end

function face_flux_test_model(FT, kind, scheme; kw...)
    grid = face_flux_test_grid(FT, kind)
    Lx, Lz = 8000, 6000
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization())
    model = AtmosphereModel(grid; dynamics, tracers=(:ρa, :ρb), momentum_advection=WENO(FT; order=5),
                            scalar_advection=scheme, timestepper=:MultirateInfinitesimalStep, timestepper_kwargs=(; kw...))
    constants = model.thermodynamic_constants
    ρᵢ(args...) = adiabatic_hydrostatic_density(last(args), 1e5, 300, 1e5, constants)
    uᵢ(args...) = 5 * sinpi(2 * first(args) / Lx) * sinpi(last(args) / Lz)
    wᵢ(args...) = 6 * cospi(2 * first(args) / Lx) * sinpi(last(args) / Lz)
    set!(model; ρ=ρᵢ, θ=300, u=uᵢ, w=wᵢ)
    kind === :slice || set!(model; v = (x, y, z) -> 3 * cospi(2x / Lx) * sinpi(z / Lz))
    ρ = Breeze.AtmosphereModels.total_density(model.dynamics)
    # Mass fractions with sharp edges at both bounds, and a smooth one in between
    set!(model.tracers.ρa, (args...) -> 2000 < last(args) < 4000 && first(args) < Lx / 2 ? 1 : 0)
    set!(model.tracers.ρb, (args...) -> (1 + sinpi(4 * first(args) / Lx) * sinpi(last(args) / Lz)) / 2)
    parent(model.tracers.ρa) .*= parent(ρ)
    parent(model.tracers.ρb) .*= parent(ρ)
    return model
end

# The scalar tendencies `kernel` builds from the state of `model`, onto zeroed tendencies, and
# whatever advective parts it writes to `C`
function built_scalar_tendencies(model, kernel, C=(;))
    G = model.timestepper.Gⁿ
    names = (:ρqᵛ, :ρa, :ρb)
    foreach(name -> fill!(parent(G[name]), 0), names)
    foreach(c -> fill!(parent(c), 0), C)
    tracer_density_to_specific!(model)
    compute_scalar_tendencies!(model, Oceananigans.fields(model), transport_velocities(model), kernel)
    tracer_specific_to_density!(model)
    return map(name -> Array(interior(G[name])), names), map(c -> Array(interior(c)), values(C))
end

face_flux_test_schemes(FT) = (
    ("bounded WENO5, adaptive implicit", WENO(FT; order=5, bounds=(0, 1), time_discretization=AdaptiveVerticallyImplicitDiscretization(FT; cfl=0.5))),
    ("bounded WENO5", WENO(FT; order=5, bounds=(0, 1))),
    ("WENO5, adaptive implicit", WENO(FT; order=5, time_discretization=AdaptiveVerticallyImplicitDiscretization(FT; cfl=0.5))),
    ("Centered", Centered(FT; order=2)))

@testset "Scalar tendencies from face fluxes [$(FT), $kind]" for FT in test_float_types(), kind in (:flat, :terrain, :slice)
    Oceananigans.defaults.FloatType = FT

    @testset "$label" for (label, scheme) in test_sweep(face_flux_test_schemes(FT); representatives = kind === :flat ? 4 : 1)
        model = face_flux_test_model(FT, kind, scheme)
        grid = model.grid
        time_step!(model, 20) # the vertical Courant number passes the explicit limit, so the split is active
        fluxes = tracer_mass_flux_fields(grid)
        transport = (x = XFaceField(grid), y = YFaceField(grid))

        # The whole tendency in one kernel, as the default coefficient set builds it,
        # then with the horizontal mass fluxes of the air shared by the scalars
        G₁, _ = built_scalar_tendencies(model, add_scalar_tendency!)
        G₂, _ = built_scalar_tendencies(model, FaceFluxScalarTendencies(add_scalar_tendency!, fluxes))
        G₇, _ = built_scalar_tendencies(model, FaceFluxScalarTendencies(add_scalar_tendency!, fluxes, transport))
        @test all(maximum(abs, g) > 0 for g in G₁[2:3])
        @test all(agree(g₂, g₁, FT) for (g₁, g₂) in zip(G₁, G₂))
        @test all(agree(g₇, g₁, FT) for (g₁, g₇) in zip(G₁, G₇))
        kind === :slice || @test maximum(abs, interior(transport.y)) > 0

        # The advective part on its own, and with the mass flux of a stage's correction
        C = (ρqᵛ = CenterField(grid), ρa = CenterField(grid), ρb = CenterField(grid))
        split = SplitScalarTendencies(C)
        _, C₁ = built_scalar_tendencies(model, split, C)
        _, C₂ = built_scalar_tendencies(model, FaceFluxScalarTendencies(split, fluxes), C)
        @test all(agree(c₂, c₁, FT) for (c₁, c₂) in zip(C₁, C₂))

        R = (u = noisy_field!(XFaceField(grid), 0, 100), v = noisy_field!(YFaceField(grid), 0, 100), w = noisy_field!(ZFaceField(grid), 0, 100))
        consistent = MassConsistentScalarTendencies(split, R)
        _, C₃ = built_scalar_tendencies(model, consistent, C)
        _, C₄ = built_scalar_tendencies(model, FaceFluxScalarTendencies(consistent, fluxes), C)
        _, C₈ = built_scalar_tendencies(model, FaceFluxScalarTendencies(consistent, fluxes, transport), C)
        @test !all(agree(c₃, c₁, FT) for (c₁, c₃) in zip(C₁, C₃))
        @test all(agree(c₄, c₃, FT) for (c₃, c₄) in zip(C₃, C₄))
        @test all(agree(c₈, c₃, FT) for (c₃, c₈) in zip(C₃, C₈))

        # A scalar the split keeps no advective tendency for is left to whoever builds it later
        partial = SplitScalarTendencies((; ρa = C.ρa))
        G₅, _ = built_scalar_tendencies(model, partial, C)
        G₆, _ = built_scalar_tendencies(model, FaceFluxScalarTendencies(partial, fluxes), C)
        @test all(g₅ == g₆ for (g₅, g₆) in zip(G₅, G₆))

        # Without the shared mass fluxes of the air, only bounds-preserving schemes gain from face fluxes: any
        # other scalar keeps the kernel it has, to the bit, and leaves the flux storage alone
        foreach(f -> fill!(parent(f), 0), fluxes)
        G₉, _ = built_scalar_tendencies(model, FaceFluxScalarTendencies(add_scalar_tendency!, fluxes, nothing, false))
        @test all(agree(g₉, g₁, FT) for (g₁, g₉) in zip(G₁, G₉))
        if startswith(label, "bounded")
            @test maximum(abs, interior(fluxes.x)) > 0
        else
            @test all(g₉ == g₁ for (g₁, g₉) in zip(G₁, G₉))
            @test all(iszero, interior(fluxes.x))
        end
    end
end

@testset "Time stepping with face-flux scalar advection [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    label, scheme = first(face_flux_test_schemes(FT))
    reference = face_flux_test_model(FT, :flat, scheme; face_flux_scalar_advection=false)
    model = face_flux_test_model(FT, :flat, scheme; face_flux_scalar_advection=true)
    @test isnothing(reference.timestepper.scalar_mass_fluxes)
    @test model.timestepper.scalar_mass_fluxes isa NamedTuple{(:scalar, :transport)}

    grid = model.grid
    V = KernelFunctionOperation{Center, Center, Center}(Vᶜᶜᶜ, grid)
    mass(c) = sum(Float64.(Array(interior(Field(V * c)))))
    initial_mass = map(mass, model.tracers)

    for _ in 1:4
        time_step!(reference, 20)
        time_step!(model, 20)
    end

    for name in (:ρa, :ρb)
        c, cʳ = Array(interior(model.tracers[name])), Array(interior(reference.tracers[name]))
        @test c ≈ cʳ rtol = sqrt(eps(FT))
        @test minimum(c) ≥ -10 * eps(FT)       # the bounds hold as they do without the option
        @test abs(mass(model.tracers[name]) - initial_mass[name]) ≤ 100 * eps(FT) * initial_mass[name]
    end

    @test_throws ArgumentError face_flux_test_model(FT, :flat, scheme; face_flux_scalar_advection=true, post_loop_scalar_tendencies=false)

    # The faster paths are the defaults, but for tendencies built before the loop, which have no face fluxes
    default = face_flux_test_model(FT, :flat, scheme).timestepper
    @test default.scalar_mass_fluxes isa NamedTuple{(:scalar, :transport)}
    @test (default.limiter_update isa Breeze.AtmosphereModels.SharedStencilLimiterUpdate) == (default_arch isa GPU)
    @test isnothing(face_flux_test_model(FT, :flat, scheme; post_loop_scalar_tendencies=false).timestepper.scalar_mass_fluxes)

    # No scalar gains from them without a bounds-preserving scheme, so nothing is allocated
    unbounded = WENO(FT; order=5)
    @test isnothing(face_flux_test_model(FT, :flat, unbounded).timestepper.scalar_mass_fluxes)
    @test isnothing(face_flux_test_model(FT, :terrain, unbounded).timestepper.scalar_mass_fluxes)
end

@testset "Limiter updates [$(FT), $kind]" for FT in test_float_types(), kind in (:flat, :terrain, :slice)
    Oceananigans.defaults.FloatType = FT
    label, scheme = first(face_flux_test_schemes(FT))
    reference = face_flux_test_model(FT, kind, scheme; shared_limiter_stencils=false)
    shared = face_flux_test_model(FT, kind, scheme; shared_limiter_stencils=true)
    @test isnothing(reference.timestepper.limiter_update)
    @test shared.timestepper.limiter_update isa Breeze.AtmosphereModels.SharedStencilLimiterUpdate

    # The same state gives the same limiter to rounding, one evaluation of the smoothness indicators
    # for both edges of a cell against one for each; and it is active
    for name in (:ρa, :ρb)
        θʳ = Array(interior(reference.advection[name].bounds.reconstruction_limiter))
        θ = Array(interior(shared.advection[name].bounds.reconstruction_limiter))
        @test maximum(abs, θ .- θʳ) ≤ 100 * eps(FT)
    end
    @test minimum(interior(shared.advection.ρa.bounds.reconstruction_limiter)) < 1/2

    time_step!(reference, 20)
    time_step!(shared, 20)
    for name in (:ρa, :ρb)
        c, cʳ = Array(interior(shared.tracers[name])), Array(interior(reference.tracers[name]))
        @test c ≈ cʳ rtol = sqrt(eps(FT))
        @test minimum(c) ≥ -10 * eps(FT)
    end
end

# The scalars' fluxes share storage with workspaces of the acoustic loop, so neither may rely on what the other
# left there: overwriting that storage with NaN between steps changes nothing.
@testset "Storage of the face fluxes [$(FT), $kind]" for FT in test_float_types(), kind in (:flat, :terrain, :slice)
    Oceananigans.defaults.FloatType = FT
    label, scheme = first(face_flux_test_schemes(FT))
    reference = face_flux_test_model(FT, kind, scheme; face_flux_scalar_advection=false, shared_limiter_stencils=false)
    model = face_flux_test_model(FT, kind, scheme; face_flux_scalar_advection=true)
    poisoned = face_flux_test_model(FT, kind, scheme; face_flux_scalar_advection=true)

    (; scalar, transport) = poisoned.timestepper.scalar_mass_fluxes
    substepper = poisoned.timestepper.substepper
    @test scalar.z === substepper.vertical_solver_source_term

    if kind === :terrain
        gradients = substepper.perturbation_pressure_gradient
        @test (scalar.x, scalar.y) === (gradients.old.x, gradients.old.y)
        @test (transport.x, transport.y) === (gradients.predictor.x, gradients.predictor.y)
    else
        @test isnothing(transport)
    end

    storage = isnothing(transport) ? values(scalar) : (values(scalar)..., values(transport)...)

    for _ in 1:3
        foreach(f -> fill!(parent(f), NaN), storage)
        time_step!(poisoned, 20)
        time_step!(model, 20)
        time_step!(reference, 20)
    end

    for (c, cᵖ, cʳ) in zip(Oceananigans.prognostic_fields(model), Oceananigans.prognostic_fields(poisoned), Oceananigans.prognostic_fields(reference))
        @test Array(interior(cᵖ)) == Array(interior(c))
        @test Array(interior(c)) ≈ Array(interior(cʳ)) rtol = sqrt(eps(FT))
    end
end
