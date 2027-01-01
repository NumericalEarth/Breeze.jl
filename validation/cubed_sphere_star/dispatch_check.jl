# Fails unless each new operator is active in the model as built: switch it off and compare the tendencies.
# Usage: julia dispatch_check.jl N
using Test
include(joinpath(@__DIR__, "dry_prototype.jl"))

using Breeze: AtmosphereModels, Advection
const StarFluxes = AtmosphereModels.StarMassFluxes
const Frames = Oceananigans.MultiRegion.CubedSphereVertexFrames.VertexFramesVectorInvariant

N = parse(Int, ARGS[1])

# A sheared jet with a wave, so that no term vanishes by symmetry
wavy = (; rotating = true, axis = (0.0, 0.0, 1.0), Φ = case_definition("jet").Φ,
          wind = r -> case_definition("jet").wind(r) .+ 5 .* cross³((1.0, 0.0, 0.0), r) .* (1 + r[2]))

interior(f) = [(g′ = getregion(f.grid, p); q = getregion(f, p); [q[i, j, k] for i in 1:size(g′, 1), j in 1:size(g′, 2), k in 1:Nz]) for p in 1:6]

# Tendencies of the prognostics after one stage's build, on the same state
function tendencies(model)
    initialize!(model, wavy, "line")
    set!(model; ρw = (λ, φ, z) -> 0.1 * sin(π * z / H) * cosd(φ)^2 * sind(3λ))
    Base.invokelatest(update_state!, model, compute_tendencies = true)
    Gⁿ = model.timestepper.Gⁿ
    return map(interior, (ρu = Gⁿ.ρu, ρv = Gⁿ.ρv, ρw = Gⁿ.ρw, ρ = Gⁿ.ρᵈ))
end

difference(a, b) = maximum(maximum(abs, p .- q) for (p, q) in zip(a, b))
magnitude(a) = maximum(maximum(abs, p) for p in a)
relative(a, b) = difference(a, b) / magnitude(a)

report(name, G, H) = (foreach(k -> @printf("DISPATCH %-28s %s relative change %.3e\n", name, k, relative(G[k], H[k])), keys(G)); H)

model = build_model("new", wavy, N)
G = tendencies(model)

@testset "New operators are active" begin
    @testset "Types" begin
        @test Breeze.AtmosphereModels.mass_fluxes(model) isa StarFluxes
        @test model.advection.momentum.velocity_form.horizontal isa Frames
        @test model.advection.momentum.velocity_form.horizontal.upwinding isa KineticEnergyUpwinding
        @test isnothing(model.coriolis)
    end

    @testset "Star mass flux in continuity and momentum" begin
        @eval AtmosphereModels.flux_momentum(::StarFluxes, momentum) = momentum
        H = report("star flux off", G, tendencies(model))
        @test relative(G.ρ, H.ρ) > 1e-4
        @test relative(G.ρu, H.ρu) > 1e-8
        @test relative(G.ρw, H.ρw) > 1e-8
        @eval AtmosphereModels.flux_momentum(f::StarFluxes, momentum) = (ρu = f.momentum.u, ρv = f.momentum.v, ρw = momentum.ρw)
    end

    update = AtmosphereModels.update_momentum_auxiliaries!

    @testset "Frame vorticity flux" begin
        @eval function AtmosphereModels.update_momentum_auxiliaries!(s::Advection.MCVVI, model)
            Advection.update_frames!(s.velocity_form.horizontal, model)
            q = s.velocity_form.horizontal.reconstruction_geometry.vorticity_flux
            for p in 1:6, field in (q.u, q.v)
                parent(getregion(field, p)) .= 0
            end
        end
        H = report("vorticity flux off", G, tendencies(model))
        @test relative(G.ρu, H.ρu) > 1e-2
        @test relative(G.ρv, H.ρv) > 1e-2
    end

    @testset "Frame kinetic energy" begin
        @eval function AtmosphereModels.update_momentum_auxiliaries!(s::Advection.MCVVI, model)
            Advection.update_frames!(s.velocity_form.horizontal, model)
            K = s.velocity_form.horizontal.reconstruction_geometry.kinetic_energy
            for p in 1:6
                parent(getregion(K, p)) .= 0
            end
        end
        H = report("kinetic energy off", G, tendencies(model))
        @test relative(G.ρu, H.ρu) > 1e-3
        @eval AtmosphereModels.update_momentum_auxiliaries!(s::Advection.MCVVI, model) =
            Advection.update_frames!(s.velocity_form.horizontal, model)
    end

    @testset "f in the frames, exactly once" begin
        resting = merge(wavy, (; rotating = false))
        inertial = build_model("new", resting, N)
        H = report("planetary vorticity off", G, tendencies(inertial))
        @test relative(G.ρu, H.ρu) > 1e-1
        @test_throws ArgumentError AtmosphereModels.momentum_coriolis(model.advection.momentum, HydrostaticSphericalCoriolis())
    end

    @testset "Restored" begin
        H = tendencies(model)
        @test all(G[k] == H[k] for k in keys(G))
    end
end

# A grid with a volume_flux_operator must refuse everything that would step without it
@testset "star grid refuses unaware configurations" begin
    grid = ConformalCubedSphereGrid(CPU(); panel_size=(12, 12, 4), z=(0, 10e3), horizontal_direction_halo=6, z_halo=5,
                                    volume_flux_operator=StarVolumeFlux())
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature=300)
    @test_throws ArgumentError AtmosphereModel(grid; dynamics, momentum_advection=Centered(order=2))
    @test_throws ArgumentError AtmosphereModel(grid; dynamics, momentum_advection=WENO(order=5))
    @test_throws ArgumentError AtmosphereModel(grid; dynamics, momentum_advection=nothing)
    @test_throws ArgumentError AtmosphereModel(grid; dynamics)
end
