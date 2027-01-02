# Momentum-coupled velocity-form vector-invariant momentum advection. Run with `--check-bounds=yes`: the reduced-dimensional
# cases are regressions for reads past a `Flat` direction.
using Test
using Random
using Breeze
using Oceananigans
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.TimeSteppers: update_state!
using Oceananigans.MultiRegion: getregion
using Oceananigans.Grids: xnode, znode

schemes(FT) = (MomentumCoupledVelocityVectorInvariant(FT),
               MomentumCoupledVelocityVectorInvariant(FT; vorticity_scheme = Oceananigans.Advection.EnergyConserving(FT)),
               MomentumCoupledVelocityWENOVectorInvariant(FT; order = 5))

function reduced_grid(FT, plane)
    plane === :xy && return RectilinearGrid(CPU(), FT; size = (8, 8), x = (0, 1), y = (0, 1), halo = (6, 6), topology = (Periodic, Periodic, Flat))
    plane === :xz && return RectilinearGrid(CPU(), FT; size = (8, 8), x = (0, 1), z = (0, 1), halo = (6, 6), topology = (Periodic, Flat, Bounded))
    plane === :yz && return RectilinearGrid(CPU(), FT; size = (8, 8), y = (0, 1), z = (0, 1), halo = (6, 6), topology = (Flat, Periodic, Bounded))
    return RectilinearGrid(CPU(), FT; size = (8, 8, 8), extent = (1, 1, 1), halo = (6, 6, 6))
end

@testset "tendencies, $FT, $plane, $(summary(scheme))" for FT in (Float64, Float32), plane in (:xyz, :xy, :xz, :yz),
                                                          scheme in schemes(FT)
    grid = reduced_grid(FT, plane)
    model = AtmosphereModel(grid; dynamics = CompressibleDynamics(ExplicitTimeStepping()), momentum_advection = scheme)
    set!(model; ρ = 1, θ = 300)
    Random.seed!(2)
    # both signs of every advecting velocity, and zero
    for f in (model.momentum.ρu, model.momentum.ρv, model.momentum.ρw)
        a = interior(f)
        a .= rand(FT.(-1:1), size(a))
    end
    update_state!(model, [])
    Gⁿ = model.timestepper.Gⁿ
    @test all(isfinite, interior(Gⁿ.ρu)) && all(isfinite, interior(Gⁿ.ρv)) && all(isfinite, interior(Gⁿ.ρw))
end

# Tangential energy of a horizontally uniform column on stretched levels, vertical terms and continuity only
function column_work(FT, scheme)
    grid = RectilinearGrid(CPU(), FT; size = (4, 4, 16), x = (0, 1), y = (0, 1),
                           z = cumsum([0; 0.2 .+ rand(16)]), halo = (4, 4, 4))
    model = AtmosphereModel(grid; dynamics = CompressibleDynamics(ExplicitTimeStepping()), momentum_advection = scheme)
    ρ = Breeze.AtmosphereModels.continuity_density(model.dynamics)
    ρw = model.momentum.ρw
    u = XFaceField(grid)
    ρₖ = FT.(0.5 .+ rand(16)); uₖ = randn(FT, 16); Fₖ = FT.([0; randn(15); 0])
    for k in 1:16
        interior(ρ)[:, :, k] .= ρₖ[k]
        interior(u)[:, :, k] .= uₖ[k]
    end
    for k in 1:17
        interior(ρw)[:, :, k] .= Fₖ[k]
    end
    foreach(fill_halo_regions!, (ρ, ρw, u))
    Δz = [Oceananigans.Operators.Δzᶜᶜᶜ(1, 1, k, grid) for k in 1:16]
    advection = [Breeze.Advection.x_vertical(1, 1, k, grid, model.advection.momentum.velocity_form, ρ, ρw, u) for k in 1:16]
    D = [(Fₖ[k+1] - Fₖ[k]) / Δz[k] for k in 1:16]
    work = [Δz[k] * (-ρₖ[k] * uₖ[k] * advection[k] - D[k] * uₖ[k]^2 / 2) for k in 1:16]
    return sum(work) / sum(abs, work)
end

@testset "column energy, $FT" for FT in (Float64, Float32)
    Random.seed!(1)
    centred, weno = MomentumCoupledVelocityVectorInvariant(FT), MomentumCoupledVelocityWENOVectorInvariant(FT; order = 5)
    @test all(abs(column_work(FT, centred)) < 100eps(FT) for _ in 1:20)
    @test all(column_work(FT, weno) < 100eps(FT) for _ in 1:20)     # upwinding only removes energy
end

#####
##### Flux form in the vertical, and adaptive implicit vertical advection
#####

using Oceananigans.Operators: divᶜᶜᶜ, ℑxᶠᵃᵃ, ℑyᵃᶠᵃ, ℑzᵃᵃᶠ, Δzᶜᶜᶜ
using Oceananigans.TimeSteppers: implicit_step!
using Oceananigans.Utils: AdaptiveVerticallyImplicitDiscretization

const AM = Breeze.AtmosphereModels

adaptive(FT) = AdaptiveVerticallyImplicitDiscretization(FT; cfl = 0.5)

function random_state!(model; seed = 3)
    Random.seed!(seed)
    for f in (model.momentum.ρu, model.momentum.ρv, model.momentum.ρw)
        interior(f) .= randn(eltype(f), size(interior(f)))
    end
    ρ = AM.continuity_density(model.dynamics)
    interior(ρ) .= 1 .+ rand(eltype(ρ), size(interior(ρ))) ./ 2
    fill_halo_regions!(ρ)
    update_state!(model, [])
    return nothing
end

# Largest difference between the tendency and the velocity-form tendency plus `-u ∇·(ρ𝐮)`, relative to its size
function conversion_residual(model)
    grid, scheme, U, momentum = model.grid, model.advection.momentum, model.velocities, model.momentum
    ρu, ρv, ρw = momentum
    difference, magnitude = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    for (n, G, u, ℑ) in ((1, AM.x_momentum_flux_divergence, U.u, ℑxᶠᵃᵃ),
                         (2, AM.y_momentum_flux_divergence, U.v, ℑyᵃᶠᵃ),
                         (3, AM.z_momentum_flux_divergence, U.w, ℑzᵃᵃᶠ))
        kfirst = n == 3 ? 2 : 1
        for k in kfirst:grid.Nz, j in 1:grid.Ny, i in 1:grid.Nx
            coupled = G(i, j, k, grid, scheme, momentum, U, model.dynamics)
            composite = G(i, j, k, grid, scheme.velocity_form, momentum, U, model.dynamics) +
                        u[i, j, k] * ℑ(i, j, k, grid, divᶜᶜᶜ, ρu, ρv, ρw)
            difference[n] = max(difference[n], abs(coupled - composite))
            magnitude[n] = max(magnitude[n], abs(composite))
        end
    end
    return difference ./ max.(magnitude, eps())
end

compressible(grid, scheme; kw...) =
    AtmosphereModel(grid; dynamics = CompressibleDynamics(ExplicitTimeStepping()), momentum_advection = scheme, kw...)

@testset "the conversion cancels u ∂z(ρw), $name" for (name, grid) in
    ("stretched" => RectilinearGrid(CPU(); size = (6, 6, 8), x = (0, 6), y = (0, 6),
                                    z = [0, 1, 2.5, 3, 5, 6, 8, 9, 12], halo = (6, 6, 4)),
     "latitude-longitude" => LatitudeLongitudeGrid(CPU(); size = (8, 8, 6), longitude = (0, 40), latitude = (20, 60),
                                                   z = (0, 1e4), halo = (6, 6, 4)))
    for scheme in (MomentumCoupledVelocityVectorInvariant(), MomentumCoupledVelocityWENOVectorInvariant())
        model = compressible(grid, scheme)
        random_state!(model)
        residual = conversion_residual(model)
        # the WENO u and v take the self-upwinded mass divergence, which is not the composite expression
        compared = scheme.velocity_form.scheme === nothing ? (1:3) : (3:3)
        @test all(residual[compared] .< 1e-12)
    end
end

# Over terrain `Δz` differs between columns, so the flux form is not the composite expression
@testset "terrain" begin
    grid = RectilinearGrid(CPU(); size = (16, 8), halo = (6, 6), x = (-8e3, 8e3),
                           z = Breeze.TerrainFollowingVerticalDiscretization(collect(range(0, 8e3, 9))),
                           topology = (Periodic, Flat, Bounded))
    Breeze.materialize_terrain!(grid, x -> 500 * exp(-x^2 / 2000^2))
    scheme = MomentumCoupledVelocityWENOVectorInvariant()
    model = AtmosphereModel(grid; dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization();
                                                                  reference_potential_temperature = 300),
                            timestepper = :AcousticRungeKutta3, momentum_advection = scheme)
    ρᵣ(x, z) = 1.2 * exp(-z / 8e3)
    set!(model; ρ = ρᵣ, θ = 300, u = 10)
    println("terrain: relative difference of the flux form and the composite (u, v, w): ", conversion_residual(model))
end

box(; Nx = 8, Nz = 32, Lx = 8e3, H = 3200.0) =
    RectilinearGrid(CPU(); size = (Nx, Nx, Nz), x = (0, Lx), y = (0, Lx), z = (0, H), halo = (6, 6, 5),
                    topology = (Periodic, Periodic, Bounded))

acoustic(grid, momentum_advection) =
    AtmosphereModel(grid; dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization();
                                                          reference_potential_temperature = 300),
                    timestepper = :AcousticRungeKutta3, momentum_advection,
                    scalar_advection = (; ρθ = WENO(order = 5, time_discretization = adaptive(Float64))))

function updraft!(model, W; U = 0, H = 3200, x₀ = nothing)
    ρᵣ(x, y, z) = 1.2 * exp(-z / 8e3)
    w(x, y, z) = W * sinpi(z / H) * (isnothing(x₀) ? 1 : exp(-(x - x₀)^2 / (2 * 1000^2)))
    set!(model; ρ = ρᵣ, θ = 300, u = U)
    set!(model; w)
    return nothing
end

smallest_explicit_fraction(model) =
    minimum(Breeze.Advection.sᶜᶜᶠ(i, j, k, model.grid, model.advection.momentum.time_discretization,
                                  model.velocities.w)
            for i in 1:model.grid.Nx, j in 1:model.grid.Ny, k in 1:model.grid.Nz)

@testset "identical to explicit below the CFL threshold, $(summary(constructor()))" for constructor in
    (MomentumCoupledVelocityVectorInvariant, MomentumCoupledVelocityWENOVectorInvariant)
    @test Oceananigans.TimeSteppers.time_discretization(constructor()) isa Oceananigans.TimeSteppers.ExplicitTimeDiscretization
    explicit = acoustic(box(), constructor())
    implicit = acoustic(box(), constructor(time_discretization = adaptive(Float64)))
    for model in (explicit, implicit)
        updraft!(model, 1.0; U = 10, x₀ = 4e3)
        for _ in 1:4
            time_step!(model, 2)
        end
    end
    @test smallest_explicit_fraction(implicit) == 1
    for name in (:ρu, :ρv, :ρw)
        @test interior(implicit.momentum[name]) ≈ interior(explicit.momentum[name]) rtol = 1e-12
    end
end

# The explicit tendency and the column solve on a state whose density and `w` vary in all directions
function split_step(scheme; uniform_u)
    grid = box(Nx = 8, Nz = 32)
    model = compressible(grid, scheme)
    Δt = 10.0
    model.advection.momentum.time_discretization.Δt[] = Δt
    ρ = AM.continuity_density(model.dynamics)
    Δz = 100
    set!(ρ, (x, y, z) -> 1 + 0.1 * sin(2π * x / 8e3) * cos(2π * y / 8e3) + 0.05 * cos(π * z / 3200))
    fill_halo_regions!(ρ)
    u, v, w = model.velocities
    set!(u, uniform_u ? 10 : (x, y, z) -> 10 + 5 * sin(3π * z / 3200))
    set!(w, (x, y, z) -> 30 * sinpi(z / 3200) * (1 + 0.5 * sin(2π * x / 8e3)))
    fill_halo_regions!((u, v, w))
    ρu, ρv, ρw = model.momentum
    for k in 1:grid.Nz, j in 1:grid.Ny, i in 1:grid.Nx
        ρu[i, j, k] = ℑxᶠᵃᵃ(i, j, k, grid, ρ) * u[i, j, k]
        ρw[i, j, k] = ℑzᵃᵃᶠ(i, j, k, grid, ρ) * w[i, j, k]
    end
    interior(ρv) .= 0
    fill_halo_regions!((ρu, ρv, ρw))
    ρ⁺ = CenterField(grid)
    for k in 1:grid.Nz, j in 1:grid.Ny, i in 1:grid.Nx
        ρ⁺[i, j, k] = ρ[i, j, k] - Δt * divᶜᶜᶜ(i, j, k, grid, ρu, ρv, ρw)
    end
    fill_halo_regions!(ρ⁺)
    @test minimum(interior(ρ⁺)) > 0
    m = XFaceField(grid)
    for k in 1:grid.Nz, j in 1:grid.Ny, i in 1:grid.Nx
        m[i, j, k] = ρu[i, j, k] - Δt * AM.x_momentum_flux_divergence(i, j, k, grid, model.advection.momentum,
                                                                      model.momentum, model.velocities, model.dynamics)
    end
    column(a) = [sum(a[i, j, k] * Δz for k in 1:grid.Nz) for i in 1:grid.Nx, j in 1:grid.Ny]
    before = column(m)
    implicit_step!(m, model.timestepper.implicit_solver, nothing, nothing, nothing, model.clock, (;), Δt,
                   AM.implicit_step_scheme(model.advection.momentum, ρ⁺), (; w), ρ)
    u⁺ = [m[i, j, k] / ℑxᶠᵃᵃ(i, j, k, grid, ρ⁺) for i in 1:grid.Nx, j in 1:grid.Ny, k in 1:grid.Nz]
    return u⁺, before, column(m)
end

@testset "split flux divergence: uniform flow and column momentum" begin
    for constructor in (MomentumCoupledVelocityVectorInvariant, MomentumCoupledVelocityWENOVectorInvariant)
        u⁺, _, _ = split_step(constructor(time_discretization = adaptive(Float64)); uniform_u = true)
        # WENO interpolates the vertical flux and the cross divergence at higher order than continuity does, so
        # it preserves a uniform velocity to truncation error only (tested for its convergence below)
        if constructor === MomentumCoupledVelocityVectorInvariant
            @test maximum(abs, u⁺ .- 10) < 1e-11
        else
            println("uniform flow, one split step on a coarse grid: max |u - 10| = ", maximum(abs, u⁺ .- 10))
        end
        # the column solve moves momentum in the vertical only
        u⁺, before, after = split_step(constructor(time_discretization = adaptive(Float64)); uniform_u = false)
        @test all(isfinite, u⁺)
        @test after ≈ before rtol = 1e-12
    end
end

function survives(scheme; Δt = 20, steps = 30)
    grid = RectilinearGrid(CPU(); size = (32, 64), x = (0, 16e3), z = (0, 3200), halo = (6, 5),
                           topology = (Periodic, Flat, Bounded))
    model = acoustic(grid, scheme)
    set!(model; ρ = (x, z) -> 1.2 * exp(-z / 8e3), θ = 300)
    set!(model; w = (x, z) -> 20 * sinpi(z / 3200) * exp(-(x - 8e3)^2 / (2 * 2000^2)))
    largest = 0.0
    for n in 1:steps
        try
            time_step!(model, Δt)
        catch e
            occursin("DomainError", sprint(showerror, e)) || rethrow()
            return false, n, largest
        end
        w = maximum(abs, interior(model.velocities.w))
        (isfinite(w) && w < 200) || return false, n, w
        largest = max(largest, w)
    end
    return true, steps, largest
end

@testset "high vertical Courant number" begin
    explicit = survives(MomentumCoupledVelocityWENOVectorInvariant())
    implicit = survives(MomentumCoupledVelocityWENOVectorInvariant(time_discretization = adaptive(Float64)))
    println("high vertical CFL (survived, step, largest |w|): explicit ", explicit, " adaptive implicit ", implicit)
    @test !explicit[1]
    @test implicit[1]
end

# With ρ = 1 the u and v tendencies are those of Oceananigans' `WENOVectorInvariant`. Halos are not filled:
# both sides read the same values, whatever they are.
function against_vector_invariant(grid)
    # Oceananigans PR 6923 uses self-upwinding at cube vertices.
    split = Breeze.Advection.VelocityDifference(Breeze.Advection.SelfUpwindedCornerDivergence())
    model = compressible(grid, MomentumCoupledVelocityWENOVectorInvariant(divergence_split = split))
    stock = Oceananigans.Advection.materialize_advection(WENOVectorInvariant(), grid)
    ρ = AM.continuity_density(model.dynamics)
    Random.seed!(7)
    u, v, w = model.velocities
    ρu, ρv, ρw = model.momentum
    foreach(f -> parent(f) .= 1, (ρ,))
    for (a, m) in ((u, ρu), (v, ρv), (w, ρw))
        parent(a) .= randn(eltype(a), size(parent(a)))
        parent(m) .= parent(a)
    end
    scheme = model.advection.momentum
    difference, magnitude = 0.0, 0.0
    for k in 1:grid.Nz, j in 1:grid.Ny, i in 1:grid.Nx
        for (mine, theirs, metric) in ((AM.x_momentum_flux_divergence, Oceananigans.Advection.U_dot_∇u,
                                        Oceananigans.Advection.U_dot_∇u_metric),
                                       (AM.y_momentum_flux_divergence, Oceananigans.Advection.U_dot_∇v,
                                        Oceananigans.Advection.U_dot_∇v_metric))
            a = mine(i, j, k, grid, scheme, model.momentum, model.velocities, model.dynamics)
            b = theirs(i, j, k, grid, stock, model.velocities) +
                metric(i, j, k, grid, stock, model.velocities, model.velocities)
            difference = max(difference, abs(a - b))
            magnitude = max(magnitude, abs(b))
        end
    end
    return difference / magnitude
end

@testset "ρ = 1 matches Oceananigans' WENOVectorInvariant" begin
    plane = RectilinearGrid(CPU(); size = (8, 8, 8), extent = (1, 1, 1), halo = (6, 6, 5))
    @test against_vector_invariant(plane) < 1e-12
    sphere = LatitudeLongitudeGrid(CPU(); size = (8, 8, 8), longitude = (0, 40), latitude = (20, 60), z = (0, 1e4),
                                   halo = (6, 6, 5))
    @test against_vector_invariant(sphere) < 1e-12
    panel = getregion(ConformalCubedSphereGrid(CPU(); panel_size = (12, 12, 8), z = (0, 1),
                                               horizontal_direction_halo = 6, z_halo = 5), 1)
    @test against_vector_invariant(panel) < 1e-12
end

# The halo squares beyond a panel's corners hold no panel's data. The upwinded vorticity flux of Oceananigans'
# `WENOVectorInvariant` reads them from the columns next to a vertex; this scheme must read them in no other column.
@testset "panel corner halos, order $(something(order, "stock"))" for order in (nothing, 5)
    N = 12
    cube = ConformalCubedSphereGrid(CPU(); panel_size = (N, N, 8), z = (0, 1), horizontal_direction_halo = 6,
                                    z_halo = 5)
    grid = getregion(cube, 1)
    model = compressible(grid, MomentumCoupledVelocityWENOVectorInvariant(; order))
    stock = Oceananigans.Advection.materialize_advection(WENOVectorInvariant(; order), grid)
    ρ = AM.continuity_density(model.dynamics)
    fields = (ρ, model.velocities..., model.momentum...)
    Random.seed!(5)
    foreach(f -> parent(f) .= 1 .+ rand(eltype(f), size(parent(f))) ./ 10, fields)
    mine() = [G(i, j, k, grid, model.advection.momentum, model.momentum, model.velocities, model.dynamics)
              for G in (AM.x_momentum_flux_divergence, AM.y_momentum_flux_divergence), i in 1:N, j in 1:N, k in 1:8]
    theirs() = [G(i, j, k, grid, stock, model.velocities) + M(i, j, k, grid, stock, model.velocities, model.velocities)
                for (G, M) in ((Oceananigans.Advection.U_dot_∇u, Oceananigans.Advection.U_dot_∇u_metric),
                               (Oceananigans.Advection.U_dot_∇v, Oceananigans.Advection.U_dot_∇v_metric)),
                    i in 1:N, j in 1:N, k in 1:8]
    before = (mine(), theirs())
    for f in fields, i in (-5:0..., N+2:N+6...), j in (-5:0..., N+2:N+6...), k in axes(parent(f), 3)
        parent(f)[i + 6, j + 6, k] = NaN
    end
    changed(a, b) = Set(Tuple(I)[1:3] for I in CartesianIndices(a) if !isequal(a[I], b[I]))
    @test changed(mine(), before[1]) == changed(theirs(), before[2])
end

# The paired potential-vorticity flux does no work on the velocity `ρu / ρ̄`, whatever is reconstructed.
@testset "paired vorticity does no work" begin
    grid = RectilinearGrid(CPU(); size = (16, 16, 2), x = (0, 1), y = (0, 1), z = (0, 1), halo = (9, 9, 3),
                           topology = (Periodic, Periodic, Bounded))
    model = compressible(grid, MomentumCoupledVelocityWENOVectorInvariant(vorticity_flux = Breeze.Advection.PairedVorticity()))
    ρ = AM.continuity_density(model.dynamics)
    u, v, w = model.velocities
    ρu, ρv, ρw = model.momentum
    Random.seed!(11)
    for f in (ρ, u, v)
        interior(f) .= 1 .+ rand(eltype(f), size(interior(f)))
    end
    fill_halo_regions!((ρ, u, v))
    for k in 1:2, j in 1:16, i in 1:16
        ρu[i, j, k] = ℑxᶠᵃᵃ(i, j, k, grid, ρ) * u[i, j, k]
        ρv[i, j, k] = ℑyᵃᶠᵃ(i, j, k, grid, ρ) * v[i, j, k]
    end
    fill_halo_regions!((ρu, ρv))
    scheme = model.advection.momentum
    vi = scheme.velocity_form.horizontal
    work, size_of_work = 0.0, 0.0
    for k in 1:2, j in 1:16, i in 1:16
        Wu = u[i, j, k] * Breeze.Advection.paired_vorticity_U(i, j, k, grid, vi, u, v, ρu, ρv, ρ)
        Wv = v[i, j, k] * Breeze.Advection.paired_vorticity_V(i, j, k, grid, vi, u, v, ρu, ρv, ρ)
        work += Wu + Wv
        size_of_work += abs(Wu) + abs(Wv)
    end
    @test size_of_work > 0
    @test abs(work) < 1e-12 * size_of_work
end

# The vertical transport over terrain is the contravariant one
@testset "vertical transport over terrain" begin
    grid = RectilinearGrid(CPU(); size = (32, 8), halo = (6, 6), x = (-8e3, 8e3),
                           z = Breeze.TerrainFollowingVerticalDiscretization(collect(range(0, 8e3, 9))),
                           topology = (Periodic, Flat, Bounded))
    Breeze.materialize_terrain!(grid, x -> 500 * exp(-x^2 / 2000^2))
    model = AtmosphereModel(grid; dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization();
                                                                  reference_potential_temperature = 300),
                            timestepper = :AcousticRungeKutta3,
                            momentum_advection = MomentumCoupledVelocityWENOVectorInvariant())
    set!(model; ρ = (x, z) -> 1.2 * exp(-z / 8e3), θ = 300, u = 10)
    ρw̃ = AM.advecting_momentum(model).ρw
    ρw = model.momentum.ρw
    # u = 10 with no Cartesian w above the ground crosses the levels: the transport is contravariant, not ρw
    @test maximum(abs, view(interior(ρw), :, 1, 2:8)) == 0
    @test maximum(abs, view(interior(ρw̃), :, 1, 2:8)) > 0.1
end

# ∂t u of a uniform velocity, from the advective tendency and the two-point continuity equation
function uniform_velocity_error(N, scheme = MomentumCoupledVelocityWENOVectorInvariant())
    grid = RectilinearGrid(CPU(); size = (N, N, N), x = (0, 2π), y = (0, 2π), z = (0, 2π), halo = (6, 6, 5),
                           topology = (Periodic, Periodic, Bounded))
    model = compressible(grid, scheme)
    ρ = AM.continuity_density(model.dynamics)
    set!(ρ, (x, y, z) -> 1 + 0.2 * sin(x + 0.3) * cos(y) + 0.1 * cos(z))
    u, v, w = model.velocities
    set!(u, 1)
    set!(v, 0.7)
    set!(w, (x, y, z) -> 0.5 * sin(z / 2)^2)
    fill_halo_regions!((ρ, u, v, w))
    ρu, ρv, ρw = model.momentum
    for k in 1:N, j in 1:N, i in 1:N
        ρu[i, j, k] = ℑxᶠᵃᵃ(i, j, k, grid, ρ) * u[i, j, k]
        ρv[i, j, k] = ℑyᵃᶠᵃ(i, j, k, grid, ρ) * v[i, j, k]
        ρw[i, j, k] = ℑzᵃᵃᶠ(i, j, k, grid, ρ) * w[i, j, k]
    end
    fill_halo_regions!((ρu, ρv, ρw))
    squares = 0.0
    for k in 1:N, j in 1:N, i in 1:N
        G = AM.x_momentum_flux_divergence(i, j, k, grid, model.advection.momentum, model.momentum, model.velocities,
                                          model.dynamics)
        continuity = ℑxᶠᵃᵃ(i, j, k, grid, divᶜᶜᶜ, ρu, ρv, ρw)
        squares += ((G - u[i, j, k] * continuity) / ℑxᶠᵃᵃ(i, j, k, grid, ρ))^2
    end
    return sqrt(squares / N^3)
end

# The upwinded difference is of the momentum, so this holds to truncation error only
@testset "uniform velocity with varying density converges at second order" begin
    errors = map(uniform_velocity_error, (16, 32))
    println("uniform velocity, rms ∂t u: ", errors)
    @test log2(errors[1] / errors[2]) > 1.8
end

# With the two-point `cross_scheme` the cross part and W̃ are those of the continuity equation
@testset "uniform velocity with a two-point cross scheme" begin
    scheme = MomentumCoupledVelocityWENOVectorInvariant(cross_scheme = Centered(order = 2))
    @test uniform_velocity_error(16, scheme) < 1e-13
end

@testset "cubed sphere" begin
    function cube(scheme)
        grid = ConformalCubedSphereGrid(CPU(); panel_size = (12, 12, 8), z = (0, 3200), horizontal_direction_halo = 6,
                                        z_halo = 5)
        return acoustic(grid, scheme)
    end
    run!(model, w, Δt, steps) = begin
        set!(model; ρ = (λ, φ, z) -> 1.2 * exp(-z / 8e3), θ = 300)
        set!(model; w = (λ, φ, z) -> w * sinpi(z / 3200) * exp(-(λ^2 + φ^2) / (2 * 30^2)))
        for _ in 1:steps
            time_step!(model, Δt)
        end
        return model
    end
    regions = 1:6
    ρw(model, r) = Array(interior(getregion(model.momentum.ρw, r)))
    explicit = run!(cube(MomentumCoupledVelocityWENOVectorInvariant()), 1, 2, 3)
    implicit = run!(cube(MomentumCoupledVelocityWENOVectorInvariant(time_discretization = adaptive(Float64))), 1, 2, 3)
    @test all(isapprox(ρw(implicit, r), ρw(explicit, r); rtol = 1e-10) for r in regions)
    # above the threshold: the split is active and the run stays finite
    low = AdaptiveVerticallyImplicitDiscretization(cfl = 0.05)
    steep = run!(cube(MomentumCoupledVelocityWENOVectorInvariant(time_discretization = low)), 100, 10, 5)
    w_max = maximum(maximum(abs, Array(interior(getregion(steep.velocities.w, r)))) for r in regions)
    println("cube, adaptive implicit, largest |w| after 5 steps: ", w_max)
    @test isfinite(w_max)
    @test 10 * w_max / 400 > 0.05
end

#####
##### The w equation over terrain: u·∇w = u ∂x w|ᵣ + w̃ ∂z w, with w̃ the velocity across the coordinate surfaces
#####

# A steep hill, and smooth u and w prescribed at the physical positions of their points
const terrain_L, terrain_H = 16e3, 8e3
terrain_u(x, z) = 20 * (1 + 0.3cos(2π * x / terrain_L)) * (1 + 0.3cos(π * z / terrain_H))
terrain_w(x, z) = 3 * sin(2π * x / terrain_L) * sin(π * z / terrain_H) + 1
terrain_∂x_w(x, z) = 3 * 2π / terrain_L * cos(2π * x / terrain_L) * sin(π * z / terrain_H)
terrain_∂z_w(x, z) = 3 * π / terrain_H * sin(2π * x / terrain_L) * cos(π * z / terrain_H)

function terrain_model(N, h₀)
    grid = RectilinearGrid(CPU(); size = (N, N), halo = (6, 6), x = (-terrain_L / 2, terrain_L / 2),
                           z = Breeze.TerrainFollowingVerticalDiscretization(collect(range(0, terrain_H, N + 1))),
                           topology = (Periodic, Flat, Bounded))
    Breeze.materialize_terrain!(grid, x -> h₀ * exp(-x^2 / 2000^2))
    model = compressible(grid, Centered())
    set!(model; ρ = 1, θ = 300)
    u, w, ρu, ρw = model.velocities.u, model.velocities.w, model.momentum.ρu, model.momentum.ρw
    for i in 1:N, k in 1:N
        u[i, 1, k] = ρu[i, 1, k] = terrain_u(xnode(i, 1, k, grid, Face(), Center(), Center()),
                                             znode(i, 1, k, grid, Face(), Center(), Center()))
    end
    for i in 1:N, k in 1:N+1
        w[i, 1, k] = ρw[i, 1, k] = terrain_w(xnode(i, 1, k, grid, Center(), Center(), Face()),
                                             znode(i, 1, k, grid, Center(), Center(), Face()))
    end
    fill_halo_regions!((u, w, ρu, ρw), Oceananigans.Models.boundary_condition_args(model)...)
    # At unit density the diagnostic w must include the bottom value imposed on ρw.
    parent(w) .= parent(ρw)
    Breeze.CompressibleEquations.compute_contravariant_velocity!(model)
    return model
end

# The w advection of `scheme` at (c, c, f); the flux form less the w ∇·(ρ𝐔) it carries
function advection_of_w(model, scheme, i, k)
    grid, momentum = model.grid, AM.advecting_momentum(model)
    advection = Oceananigans.Advection.materialize_advection(scheme, grid)
    G = AM.z_momentum_flux_divergence(i, 1, k, grid, advection, momentum, model.velocities, model.dynamics)
    scheme isa Centered || return G
    return G - model.velocities.w[i, 1, k] * ℑzᵃᵃᶠ(i, 1, k, grid, divᶜᶜᶜ, momentum.ρu, momentum.ρv, momentum.ρw)
end

# Largest error against u ∂x w + w ∂z w, away from the bottom and top boundaries
function w_advection_error(N, scheme)
    model = terrain_model(N, 800)
    error = 0.0
    for i in 1:N, k in N÷4:3N÷4
        x = xnode(i, 1, k, model.grid, Center(), Center(), Face())
        z = znode(i, 1, k, model.grid, Center(), Center(), Face())
        exact = terrain_u(x, z) * terrain_∂x_w(x, z) + terrain_w(x, z) * terrain_∂z_w(x, z)
        error = max(error, abs(advection_of_w(model, scheme, i, k) - exact))
    end
    return error
end

velocity_forms = (Breeze.VelocityVectorInvariant(), Breeze.VelocityWENOVectorInvariant())

@testset "advection of w over steep terrain, $(summary(scheme))" for scheme in (Centered(), velocity_forms...)
    errors = [w_advection_error(N, scheme) for N in (16, 32, 64)]
    println("w advection over terrain, $(summary(scheme)): errors at N = 16, 32, 64: ", errors)
    @test errors[2] < errors[1] / 2.5
    @test errors[3] < errors[2] / 2.5
end

# A grid without terrain in either discretization has the same tendencies to roundoff; a flow at rest stays at rest,
# and a uniform horizontal flow has no advection of w
@testset "w advection, flat terrain and uniform states, $(summary(scheme))" for scheme in velocity_forms
    N = 16
    model = terrain_model(N, 0)
    flat = compressible(RectilinearGrid(CPU(); size = (N, N), halo = (6, 6), x = (-terrain_L / 2, terrain_L / 2),
                                        z = (0, terrain_H), topology = (Periodic, Flat, Bounded)), Centered())
    set!(flat; ρ = 1, θ = 300)
    for (f, g) in zip((flat.velocities..., flat.momentum...), (model.velocities..., model.momentum...))
        parent(f) .= parent(g)
    end
    cells = [(i, k) for i in 1:N, k in 2:N]
    difference = maximum(abs(advection_of_w(model, scheme, i, k) - advection_of_w(flat, scheme, i, k)) for (i, k) in cells)
    @test difference < 1e-10 * maximum(abs(advection_of_w(flat, scheme, i, k)) for (i, k) in cells)

    hill = terrain_model(N, 800)
    for U in (0, 10)
        foreach(f -> fill!(parent(f), 0), (hill.velocities..., hill.momentum...))
        fill!(parent(hill.velocities.u), U); fill!(parent(hill.momentum.ρu), U)
        Breeze.CompressibleEquations.compute_contravariant_velocity!(hill)
        @test all(advection_of_w(hill, scheme, i, k) == 0 for (i, k) in cells)
    end
end

# The momentum tendencies of the split-explicit stepper see the wrapped dynamics, which must hand out the same w̃
@testset "the slow dynamics advects by the contravariant velocity over terrain" begin
    model = terrain_model(16, 800)
    w̃ = model.dynamics.contravariant_vertical_velocity
    @test AM.advecting_vertical_velocity(AM.SlowDynamics(model.dynamics), model.velocities) === w̃
end

#####
##### Adaptive implicit vertical advection over terrain
#####

hill_grid(; N = 16, h₀ = 800) = begin
    grid = RectilinearGrid(CPU(); size = (N, N), halo = (6, 6), x = (-terrain_L / 2, terrain_L / 2),
                           z = Breeze.TerrainFollowingVerticalDiscretization(collect(range(0, terrain_H, N + 1))),
                           topology = (Periodic, Flat, Bounded))
    Breeze.materialize_terrain!(grid, x -> h₀ * exp(-x^2 / 2000^2))
    grid
end

# One forward-Euler step of continuity and of ρu, with the column solve, for a uniform u over a hill
function uniform_flow_over_hill(scheme; N = 16, Δt = 500.0)
    grid = hill_grid(; N)
    model = compressible(grid, scheme)
    td = model.advection.momentum.time_discretization
    td isa AdaptiveVerticallyImplicitDiscretization && (td.Δt[] = Δt)
    ρ = AM.continuity_density(model.dynamics)
    set!(ρ, (x, z) -> 1.2 * exp(-z / 8e3))
    fill_halo_regions!(ρ)
    u, ρu, ρv, ρw = model.velocities.u, model.momentum...
    fill!(parent(u), 10)
    for k in 1:grid.Nz, i in 1:grid.Nx
        ρu[i, 1, k] = 10 * ℑxᶠᵃᵃ(i, 1, k, grid, ρ)
    end
    fill!(parent(ρv), 0); fill!(parent(ρw), 0)
    # Extend the kinematic bottom momentum smoothly to zero at the lid.
    args = Oceananigans.Models.boundary_condition_args(model)
    fill_halo_regions!(model.momentum, args...)
    for k in 2:N, i in 1:N
        ρw[i, 1, k] = ρw[i, 1, 1] * cospi((k - 1) / (2N))^8
    end
    fill_halo_regions!(model.momentum, args...)
    Breeze.CompressibleEquations.compute_contravariant_velocity!(model)
    momentum = AM.advecting_momentum(model)
    w̃ = model.dynamics.contravariant_vertical_velocity
    ρ⁺ = CenterField(grid)
    for k in 1:grid.Nz, i in 1:grid.Nx
        ρ⁺[i, 1, k] = ρ[i, 1, k] - Δt * divᶜᶜᶜ(i, 1, k, grid, momentum.ρu, momentum.ρv, momentum.ρw)
    end
    fill_halo_regions!(ρ⁺)
    m = XFaceField(grid)
    for k in 1:grid.Nz, i in 1:grid.Nx
        m[i, 1, k] = ρu[i, 1, k] - Δt * AM.x_momentum_flux_divergence(i, 1, k, grid, model.advection.momentum,
                                                                      momentum, model.velocities, model.dynamics)
    end
    td isa AdaptiveVerticallyImplicitDiscretization &&
        implicit_step!(m, model.timestepper.implicit_solver, nothing, nothing, nothing, model.clock, (;), Δt,
                       AM.implicit_step_scheme(model.advection.momentum, ρ⁺), (; w = w̃), ρ)
    @test all(iszero, @view interior(w̃)[:, :, 1])
    @test minimum(interior(ρ⁺)) > 0
    cross = Breeze.Advection.transport_scheme(model.advection.momentum)
    split = [1 - Breeze.Advection.sᶠᶜᶠ(i, 1, k, grid, td, cross, w̃) for i in 1:N, k in 2:N]
    velocity = [m[i, 1, k] / ℑxᶠᵃᵃ(i, 1, k, grid, ρ⁺) for i in 1:N, k in 1:N]
    courant = maximum(abs, interior(w̃)) * Δt / (terrain_H / N)
    return (; velocity, courant, split, error = maximum(abs, velocity .- 10))
end

@testset "uniform flow over terrain with the split active" begin
    for constructor in (MomentumCoupledVelocityVectorInvariant, MomentumCoupledVelocityWENOVectorInvariant)
        explicit = uniform_flow_over_hill(constructor())
        split = uniform_flow_over_hill(constructor(time_discretization = adaptive(Float64)))
        @test split.courant > 1
        @test maximum(split.split) > 0
        @test split.error < 2explicit.error + 1e-11
    end
end

@testset "terrain momentum split at horizontal Courant number $cfl" for cfl in (1, 2)
    N = 32
    Δt = cfl * terrain_L / (10N)
    scheme = MomentumCoupledVelocityWENOVectorInvariant
    explicit = uniform_flow_over_hill(scheme(cross_scheme = Centered(order = 2)); N, Δt)
    implicit = uniform_flow_over_hill(scheme(cross_scheme = Centered(order = 2),
                                             time_discretization = adaptive(Float64)); N, Δt)
    if cfl == 1
        @test all(iszero, implicit.split)
        @test implicit.velocity == explicit.velocity
    else
        @test 0 < maximum(implicit.split) < 1
        @test 0 < maximum(abs, implicit.velocity - explicit.velocity) < 1e-5
    end
end

@testset "identical to explicit over terrain below the Courant threshold" begin
    schemes = (MomentumCoupledVelocityWENOVectorInvariant(),
               MomentumCoupledVelocityWENOVectorInvariant(time_discretization = adaptive(Float64)))
    tendencies = map(schemes) do scheme
        model = compressible(hill_grid(), scheme)
        td = model.advection.momentum.time_discretization
        model.clock.last_Δt = 1.0
        set!(model; ρ = (x, z) -> 1.2 * exp(-z / 8e3), θ = 300, u = (x, z) -> 10 + z / 1000,
             w = (x, z) -> sin(2π * x / terrain_L) * sin(π * z / terrain_H))
        update_state!(model, [])
        if td isa AdaptiveVerticallyImplicitDiscretization
            @test td.Δt[] == 1.0
        end
        (copy(interior(model.timestepper.Gⁿ.ρu)), copy(interior(model.timestepper.Gⁿ.ρw)))
    end
    @test tendencies[1][1] == tendencies[2][1]
    @test tendencies[1][2] == tendencies[2][2]
end

@testset "high vertical Courant number over terrain" begin
    function survives_over_hill(scheme; Δt = 20, steps = 30)
        grid = RectilinearGrid(CPU(); size = (32, 64), halo = (6, 5), x = (0, 16e3),
                               z = Breeze.TerrainFollowingVerticalDiscretization(collect(range(0, 3200, 65))),
                               topology = (Periodic, Flat, Bounded))
        Breeze.materialize_terrain!(grid, x -> 300 * exp(-(x - 8e3)^2 / 2000^2))
        model = acoustic(grid, scheme)
        set!(model; ρ = (x, z) -> 1.2 * exp(-z / 8e3), θ = 300)
        set!(model; w = (x, z) -> 20 * sinpi(clamp(z / 3200, 0, 1)) * exp(-(x - 8e3)^2 / (2 * 2000^2)))
        for n in 1:steps
            try
                time_step!(model, Δt)
            catch e
                occursin("DomainError", sprint(showerror, e)) || rethrow()
                return false
            end
            w = maximum(abs, interior(model.velocities.w))
            (isfinite(w) && w < 200) || return false
        end
        return true
    end
    explicit = survives_over_hill(MomentumCoupledVelocityWENOVectorInvariant())
    implicit = survives_over_hill(MomentumCoupledVelocityWENOVectorInvariant(time_discretization = adaptive(Float64)))
    println("high vertical CFL over terrain survived: explicit ", explicit, ", adaptive implicit ", implicit)
    @test implicit
end

@testset "cubed sphere with terrain takes a step" begin
    cube = ConformalCubedSphereGrid(CPU(); panel_size = (8, 8, 8), horizontal_direction_halo = 6, z_halo = 5,
                                    z = Breeze.TerrainFollowingVerticalDiscretization(collect(range(0, 8e3, 9))),
                                    radius = 6.371e6)
    Breeze.materialize_terrain!(cube, (λ, φ) -> 500 * exp(-(λ^2 + φ^2) / 30^2))
    model = acoustic(cube, MomentumCoupledVelocityWENOVectorInvariant(time_discretization = adaptive(Float64)))
    set!(model; ρ = (λ, φ, z) -> 1.2 * exp(-z / 8e3), θ = 300, u = (λ, φ, z) -> 10cosd(φ))
    time_step!(model, 5)
    @test all(isfinite, parent(getregion(model.velocities.u, 1)))
end
