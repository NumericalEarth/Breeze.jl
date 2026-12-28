include(joinpath(dirname(@__DIR__), "setup.jl"))

#####
##### The advecting state frozen for the implicit solve: w and the density that weights it, which has one
##### fewer z level than w. Each element of the two caches must be written once, or reverse mode adds its
##### adjoint once per write (the topmost level of the density came out doubled).
#####

using Breeze
using Oceananigans
using Oceananigans.Advection: AdaptiveVerticallyImplicitDiscretization
using Oceananigans.Architectures: ReactantState
using CUDA
using Enzyme
using Reactant
using Test

if default_arch isa GPU
    Reactant.set_default_backend("gpu")
else
    Reactant.set_default_backend("cpu")
end

function cache_advecting_state(model)
    Breeze.TimeSteppers.cache_advecting_state!(model)
    return nothing
end

function pull_back_advecting_state_cache!(model, shadow)
    Enzyme.autodiff(Enzyme.set_strong_zero(Enzyme.Reverse), cache_advecting_state, Enzyme.Const,
                    Enzyme.Duplicated(model, shadow))
    return nothing
end

advecting_state_arrays(model) = map(parent, (model.velocities.w,
                                             model.dynamics.dry_density,
                                             model.timestepper.substepper.vertical_velocity_cache,
                                             model.timestepper.substepper.density_cache))

@testset "Advecting state cache [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(ReactantState(); size=(8, 8, 8), halo=(5, 5, 5), extent=(1e3, 1e3, 1e3),
                           topology=(Periodic, Periodic, Bounded))
    advection = WENO(FT; time_discretization=AdaptiveVerticallyImplicitDiscretization(FT; cfl=0.5))
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature=300)
    model = AtmosphereModel(grid; dynamics, advection)

    w, ρ, w_cache, ρ_cache = advecting_state_arrays(model)

    # A different value at every point, halos included
    for array in (w, ρ)
        values = reshape(FT.(1:length(array)), size(array))
        copyto!(array, Reactant.to_rarray(values))
    end

    Reactant.@jit raise=true raise_first=true sync=true cache_advecting_state(model)
    @test Array(w_cache) == Array(w)
    @test Array(ρ_cache) == Array(ρ)

    # The derivative of sum(w_cache) + sum(ρ_cache) is one at every element of w and ρ
    shadow = Enzyme.make_zero(model)
    δw, δρ, δw_cache, δρ_cache = advecting_state_arrays(shadow)
    fill!(δw_cache, 1)
    fill!(δρ_cache, 1)

    Reactant.@jit raise=true raise_first=true sync=true pull_back_advecting_state_cache!(model, shadow)

    top = size(ρ, 3)
    @test all(==(1), Array(δρ)[:, :, top])
    @test all(==(1), Array(δρ))
    @test all(==(1), Array(δw))
    @test all(iszero, Array(δw_cache))
    @test all(iszero, Array(δρ_cache))
end
