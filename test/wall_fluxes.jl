include(joinpath(@__DIR__, "setup.jl"))

using Breeze
using Adapt: Adapt
using Breeze.BoundaryConditions: BulkDrag, BulkSensibleHeatFlux, EnergyFluxBoundaryCondition, BulkVaporFlux, FilteredSurfaceVelocities, PolynomialCoefficient,
                                 BulkDragFunction, BulkSensibleHeatFluxFunction, BulkVaporFluxFunction,
                                 near_wall_indices, outward_flux_sign, wall_distance, wall_height,
                                 tangential_speed², bulk_coefficient, neutral_coefficient_10m,
                                 surface_layer_state, wall_air_pressure
using Breeze.Thermodynamics: surface_density, saturation_specific_humidity, PlanarLiquidSurface,
                             potential_temperature_from_temperature, MoistureMassFractions,
                             absolute_zero_latent_heat, vapor_equivalent_heat_capacity, vapor_equivalent_gas_constant
using CloudMicrophysics
using GPUArraysCore: @allowscalar
using Oceananigans
using Oceananigans: prognostic_fields
using Oceananigans.BoundaryConditions: fill_halo_regions!, getbc, West, East, South, North, Bottom, Top
using Oceananigans.Grids: xnode, ynode, znode, XDirection, YDirection, ZDirection
using Oceananigans.Models: boundary_condition_args
using Test

const CloudMicrophysicsExtension = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)

#####
##### Bulk fluxes on the six walls of a closed box
#####
##### Every wall carries drag on its two tangential momentum components, a sensible heat
##### flux, and a vapor flux. The wall temperatures and humidities differ from wall to
##### wall so that the sign and the near-wall state of each flux are unambiguous.
#####

const sides = (:west, :east, :south, :north, :bottom, :top)

wall_side(side) = (west=West(), east=East(), south=South(), north=North(), bottom=Bottom(), top=Top())[side]

momentum_direction(name) = (ρu=XDirection(), ρv=YDirection(), ρw=ZDirection())[name]

# The two momentum components tangential to a wall, each paired with its uniform velocity.
tangential_momentum(side, u, v, w) = side ∈ (:bottom, :top) ? ((:ρu, u), (:ρv, v)) :
                                     side ∈ (:west, :east)  ? ((:ρv, v), (:ρw, w)) : ((:ρu, u), (:ρw, w))

# Fluxes point along the positive coordinate direction: a flux out of the domain is
# negative on a left wall and positive on a right wall.
outward_sign(side) = side ∈ (:west, :south, :bottom) ? -1 : 1

# Oceananigans evaluates a boundary condition with the two indices tangential to it.
# Return those indices and the near-wall cell for a probe at (i, j, k).
tangential_indices(side, i, j, k) = side ∈ (:bottom, :top) ? (i, j) : side ∈ (:west, :east) ? (j, k) : (i, k)
near_wall_cell(side, i, j, k, Nx, Ny, Nz) = (side === :west   ? (1, j, k) :
                                             side === :east   ? (Nx, j, k) :
                                             side === :south  ? (i, 1, k) :
                                             side === :north  ? (i, Ny, k) :
                                             side === :bottom ? (i, j, 1) : (i, j, Nz))

wall_temperatures(FT) = (west=FT(295), east=FT(285), south=FT(287), north=FT(288), bottom=FT(299), top=FT(280))
wall_humidities(FT)   = (west=FT(0.78), east=FT(0.78), south=FT(0.78), north=FT(0.78), bottom=FT(1), top=FT(1))

closed_box_grid(FT; Nx=4, Ny=4, Nz=4) =
    RectilinearGrid(default_arch, FT; size=(Nx, Ny, Nz), x=(0, 1), y=(0, 1), z=(0, 1),
                    topology=(Bounded, Bounded, Bounded))

function closed_box_model(FT; formulation=:LiquidIcePotentialTemperature, coefficient=FT(2e-3), Nx=4, Ny=4, Nz=4,
                          model_kwargs...)
    grid = closed_box_grid(FT; Nx, Ny, Nz)

    Tˢ = wall_temperatures(FT)
    ℋˢ = wall_humidities(FT)
    drag(side) = BulkDrag(; coefficient, surface_temperature=Tˢ[side])
    heat(side) = BulkSensibleHeatFlux(; coefficient, surface_temperature=Tˢ[side])
    vapor(side) = BulkVaporFlux(; coefficient, surface_temperature=Tˢ[side], surface_relative_humidity=ℋˢ[side])

    # Drag acts on the two momentum components tangential to each wall
    ρu_bcs = FieldBoundaryConditions(south=drag(:south), north=drag(:north), bottom=drag(:bottom), top=drag(:top))
    ρv_bcs = FieldBoundaryConditions(west=drag(:west), east=drag(:east), bottom=drag(:bottom), top=drag(:top))
    ρw_bcs = FieldBoundaryConditions(west=drag(:west), east=drag(:east), south=drag(:south), north=drag(:north))
    heat_bcs = FieldBoundaryConditions(; (side => heat(side) for side in sides)...)
    ρqᵛ_bcs = FieldBoundaryConditions(; (side => vapor(side) for side in sides)...)

    thermodynamic_name = formulation === :StaticEnergy ? :ρs : :ρθ
    names = (:ρu, :ρv, :ρw, thermodynamic_name, :ρqᵛ)
    boundary_conditions = NamedTuple{names}((ρu_bcs, ρv_bcs, ρw_bcs, heat_bcs, ρqᵛ_bcs))

    return AtmosphereModel(grid; formulation, boundary_conditions, advection=WENO(order=3), model_kwargs...)
end

momentum_field(model, side, name) = getproperty(model.momentum, name)
wall_bc(field, side) = getproperty(field.boundary_conditions, side)

# Evaluate a materialized boundary condition the way Oceananigans does, at the probe (i, j, k)
function evaluate_bc(model, field, side, i, j, k)
    bc = wall_bc(field, side)
    a, b = tangential_indices(side, i, j, k)
    clock, model_fields, dynamics_fields = boundary_condition_args(model)
    return @allowscalar getbc(bc, a, b, model.grid, clock, model_fields, dynamics_fields)
end

# The wall pressure is diagnosed from the live state rather than stored on the condition
wall_pressure(model, side, i, j, k, direction=nothing) =
    @allowscalar wall_air_pressure(i, j, k, model.grid, wall_side(side), direction,
                                   surface_layer_state(model), model.thermodynamic_constants)

@testset "Bulk fluxes on the six walls [$(FT)]" for FT in test_float_types()
    old_FT = Oceananigans.defaults.FloatType
    Oceananigans.defaults.FloatType = FT

    Tˢ = wall_temperatures(FT)
    ℋˢ = wall_humidities(FT)
    C = FT(2e-3)
    θᵢ, ℋᵢ = FT(290), FT(0.5)
    u, v, w = FT(1), FT(2), FT(3)

    # Tangential wind speed of a uniform flow on each wall
    tangential_speed = (west=√(v^2 + w^2), east=√(v^2 + w^2), south=√(u^2 + w^2), north=√(u^2 + w^2),
                        bottom=√(u^2 + v^2), top=√(u^2 + v^2))

    @testset "Drag, heat, and vapor fluxes match the bulk formulas on every wall" begin
        model = closed_box_model(FT; coefficient=C)
        grid = model.grid
        Nx, Ny, Nz = size(grid)
        constants = model.thermodynamic_constants
        set!(model; θ=θᵢ, ℋ=ℋᵢ, u, v, w, enforce_mass_conservation=false)

        probe = (2, 3, 2)
        clock, fields, dynamics_fields = boundary_condition_args(model)

        for side in sides
            i, j, k = near_wall_cell(side, probe..., Nx, Ny, Nz)
            Ũ = tangential_speed[side]
            sign = outward_sign(side)

            # Momentum: drag on the two tangential components, with the sign that removes momentum
            for (name, uₜ) in tangential_momentum(side, u, v, w)
                field = getproperty(model.momentum, name)
                pᵘˢ = wall_pressure(model, side, i, j, k, momentum_direction(name))
                ρˢ = surface_density(pᵘˢ, Tˢ[side], constants)
                expected = sign * ρˢ * C * Ũ * uₜ
                @test evaluate_bc(model, field, side, probe...) ≈ expected rtol=10 * eps(FT)
            end

            # Sensible heat: into the domain when the wall is warmer than the air
            bc = wall_bc(prognostic_fields(model).ρθ, side)
            pˢ = wall_pressure(model, side, i, j, k)
            pˢᵗ = bc.condition.standard_pressure
            ρˢ = surface_density(pˢ, Tˢ[side], constants)
            # Hold the atmospheric composition fixed when forming the wall value.
            qᵛ = @allowscalar fields.qᵛ[i, j, k]
            θ₀ = potential_temperature_from_temperature(Tˢ[side], pˢ, pˢᵗ, constants, qᵛ)
            θ = @allowscalar fields.θ[i, j, k]
            expected = sign * ρˢ * C * Ũ * (θ - θ₀)
            @test evaluate_bc(model, prognostic_fields(model).ρθ, side, probe...) ≈ expected rtol=100 * eps(FT)

            # Vapor: into the domain when the wall is moister than the air
            bc = wall_bc(prognostic_fields(model).ρqᵛ, side)
            ρˢ = surface_density(pˢ, Tˢ[side], constants)
            qᵛˢ = ℋˢ[side] * saturation_specific_humidity(Tˢ[side], ρˢ, constants, PlanarLiquidSurface())
            qᵛ = @allowscalar fields.qᵛ[i, j, k]
            expected = sign * ρˢ * C * Ũ * (qᵛ - qᵛˢ)
            @test evaluate_bc(model, prognostic_fields(model).ρqᵛ, side, probe...) ≈ expected rtol=100 * eps(FT)
        end
    end

    @testset "Drag on dry-air momentum carries the near-wall qᵈ" begin
        # The stress acts on the mixture but lands on ρu = ρᵈ u, so on the compressible core every
        # wall's drag carries ρᵈ/ρ of its near-wall cell. The anelastic box above checks qᵈ = 1.
        qᵗ = FT(0.02)
        model = closed_box_model(FT; coefficient=C, dynamics=CompressibleDynamics(ExplicitTimeStepping()))
        Nx, Ny, Nz = size(model.grid)
        constants = model.thermodynamic_constants
        set!(model; θ=θᵢ, ρ=FT(1.1), qᵗ, u, v, w)

        probe = (2, 3, 2)
        for side in sides, (name, uₜ) in tangential_momentum(side, u, v, w)
            i, j, k = near_wall_cell(side, probe..., Nx, Ny, Nz)
            qᵈ = @allowscalar model.dynamics.dry_density[i, j, k] / model.dynamics.total_density[i, j, k]
            pᵘˢ = wall_pressure(model, side, i, j, k, momentum_direction(name))
            ρˢ = surface_density(pᵘˢ, Tˢ[side], constants)
            expected = outward_sign(side) * qᵈ * ρˢ * C * tangential_speed[side] * uₜ
            field = getproperty(model.momentum, name)
            @test qᵈ ≈ 1 - qᵗ
            @test evaluate_bc(model, field, side, probe...) ≈ expected rtol=10 * eps(FT)
        end

        # The sensible heat flux is a θ flux per unit mixture mass landing on ρθ = ρᵈ θ, so it
        # carries the same near-wall qᵈ.
        clock, fields, dynamics_fields = boundary_condition_args(model)
        for side in sides
            i, j, k = near_wall_cell(side, probe..., Nx, Ny, Nz)
            qᵈ = @allowscalar model.dynamics.dry_density[i, j, k] / model.dynamics.total_density[i, j, k]
            bc = wall_bc(prognostic_fields(model).ρθ, side)
            pˢ = wall_pressure(model, side, i, j, k)
            ρˢ = surface_density(pˢ, Tˢ[side], constants)
            qᵛ = @allowscalar fields.qᵛ[i, j, k]
            θ₀ = potential_temperature_from_temperature(Tˢ[side], pˢ, bc.condition.standard_pressure, constants, qᵛ)
            θ = @allowscalar fields.θ[i, j, k]
            expected = outward_sign(side) * qᵈ * ρˢ * C * tangential_speed[side] * (θ - θ₀)
            @test evaluate_bc(model, prognostic_fields(model).ρθ, side, probe...) ≈ expected rtol=100 * eps(FT)
        end
    end

    @testset "Static energy flux includes the potential energy of the wall" begin
        model = closed_box_model(FT; formulation=:StaticEnergy, coefficient=C)
        grid = model.grid
        Nx, Ny, Nz = size(grid)
        constants = model.thermodynamic_constants
        set!(model; θ=θᵢ, ℋ=ℋᵢ, u, v, w, enforce_mass_conservation=false)
        clock, fields, dynamics_fields = boundary_condition_args(model)
        g = constants.gravitational_acceleration
        cᵖᵈ = constants.dry_air.heat_capacity
        cᵖᵛ = constants.vapor.heat_capacity

        probe = (2, 3, 2)
        wall_height = (west=nothing, east=nothing, south=nothing, north=nothing, bottom=FT(0), top=FT(1))
        for side in sides
            i, j, k = near_wall_cell(side, probe..., Nx, Ny, Nz)
            zˢ = isnothing(wall_height[side]) ? (@allowscalar znode(i, j, k, grid, Center(), Center(), Center())) : wall_height[side]
            ρˢ = surface_density(wall_pressure(model, side, i, j, k), Tˢ[side], constants)
            qᵛ = @allowscalar fields.qᵛ[i, j, k]
            cᵖᵐ = (1 - qᵛ) * cᵖᵈ + qᵛ * cᵖᵛ
            sˢ = cᵖᵐ * Tˢ[side] + g * zˢ
            s = @allowscalar fields.s[i, j, k]
            expected = outward_sign(side) * ρˢ * C * tangential_speed[side] * (s - sˢ)
            @test evaluate_bc(model, prognostic_fields(model).ρs, side, probe...) ≈ expected rtol=100 * eps(FT)
        end
    end

    @testset "Wall fluxes heat and moisten the near-wall cells with the right sign" begin
        grid = closed_box_grid(FT)
        Nx, Ny, Nz = size(grid)
        # At rest the drag vanishes, so give the walls a gust to move heat and vapor. The gust
        # and the time step are large enough that the change in a near-wall cell is well above
        # the roundoff of the cell's ρθ in single precision.
        gusty(side) = BulkSensibleHeatFlux(; coefficient=C, gustiness=FT(1), surface_temperature=Tˢ[side])
        gusty_vapor(side) = BulkVaporFlux(; coefficient=C, gustiness=FT(1), surface_temperature=Tˢ[side],
                                          surface_relative_humidity=ℋˢ[side])
        boundary_conditions = (; ρθ = FieldBoundaryConditions(; (side => gusty(side) for side in sides)...),
                                 ρqᵛ = FieldBoundaryConditions(; (side => gusty_vapor(side) for side in sides)...))
        model = AtmosphereModel(grid; boundary_conditions, advection=WENO(order=3))
        set!(model; θ=θᵢ, ℋ=FT(0.3))
        ρθ⁰ = Array(interior(prognostic_fields(model).ρθ))
        ρqᵛ⁰ = Array(interior(prognostic_fields(model).ρqᵛ))
        time_step!(model, FT(0.05))
        Δρθ = Array(interior(prognostic_fields(model).ρθ)) .- ρθ⁰
        Δρqᵛ = Array(interior(prognostic_fields(model).ρqᵛ)) .- ρqᵛ⁰

        # The air is at 290 K; walls warmer than that heat the near-wall cell, colder ones cool it
        warmer(side) = Tˢ[side] > θᵢ
        near(A, side) = (side === :west  ? A[1, 2:Ny-1, 2:Nz-1] : side === :east  ? A[Nx, 2:Ny-1, 2:Nz-1] :
                         side === :south ? A[2:Nx-1, 1, 2:Nz-1] : side === :north ? A[2:Nx-1, Ny, 2:Nz-1] :
                         side === :bottom ? A[2:Nx-1, 2:Ny-1, 1] : A[2:Nx-1, 2:Ny-1, Nz])
        for side in sides
            @test all(warmer(side) ? near(Δρθ, side) .> 0 : near(Δρθ, side) .< 0)
        end
        # Cells away from every wall change far less than the near-wall cells: only the pressure
        # projection of the near-wall buoyancy reaches them within one step
        interior_change = maximum(abs, Δρθ[2:Nx-1, 2:Ny-1, 2:Nz-1])
        wall_change = minimum(abs, Δρθ[2:Nx-1, 2:Ny-1, 1])
        @test interior_change < 1e-3 * wall_change

        # Air at 30 % relative humidity and 290 K holds less vapor than the air in contact with any of
        # the walls (saturated at 280 and 299 K, 78 % at 285–295 K), so every wall moistens it
        for side in sides
            @test all(near(Δρqᵛ, side) .> 0)
        end
    end

    @testset "Wall state given as a function of the wall coordinates and time" begin
        grid = RectilinearGrid(default_arch, FT; size=(4, 4, 4), x=(0, 1), y=(0, 1), z=(0, 1),
                               topology=(Bounded, Bounded, Bounded))
        T_west(y, z, t) = 290 + 4y + 2z + t / 10
        T_bottom(x, y, t) = 290 + 3x + y - t / 10
        T_north(x, z, t) = 291 + x - 2z + t / 20
        ρθ_bcs = FieldBoundaryConditions(west=BulkSensibleHeatFlux(; coefficient=C, gustiness=FT(1), surface_temperature=T_west),
                                         bottom=BulkSensibleHeatFlux(; coefficient=C, gustiness=FT(1), surface_temperature=T_bottom),
                                         north=BulkSensibleHeatFlux(; coefficient=C, gustiness=FT(1), surface_temperature=T_north))
        model = AtmosphereModel(grid; boundary_conditions=(; ρθ=ρθ_bcs), advection=WENO(order=3))
        set!(model; θ=θᵢ, ℋ=ℋᵢ)
        constants = model.thermodynamic_constants

        for t in (FT(0), FT(30))
            model.clock.time = t
            clock, fields, dynamics_fields = boundary_condition_args(model)
            for (side, T_wall, i, j, k) in ((:west, T_west, 1, 3, 2), (:bottom, T_bottom, 2, 3, 1), (:north, T_north, 2, 4, 3))
                bc = wall_bc(prognostic_fields(model).ρθ, side)
                x, y, z = @allowscalar (xnode(i, j, k, grid, Center(), Center(), Center()),
                                        ynode(i, j, k, grid, Center(), Center(), Center()),
                                        znode(i, j, k, grid, Center(), Center(), Center()))
                Tˢⁱʲᵏ = side === :west ? T_wall(y, z, clock.time) : side === :bottom ? T_wall(x, y, clock.time) : T_wall(x, z, clock.time)
                pˢ = wall_pressure(model, side, i, j, k)
                ρˢ = surface_density(pˢ, Tˢⁱʲᵏ, constants)
                qᵛ = @allowscalar fields.qᵛ[i, j, k]
                θ₀ = potential_temperature_from_temperature(Tˢⁱʲᵏ, pˢ, bc.condition.standard_pressure, constants, qᵛ)
                θ = @allowscalar fields.θ[i, j, k]
                expected = outward_sign(side) * ρˢ * C * FT(1) * (θ - θ₀)   # at rest: Ũ = gustiness
                @test evaluate_bc(model, prognostic_fields(model).ρθ, side, i, j, k) ≈ expected rtol=100 * eps(FT)
            end
        end
    end

    @testset "Wall state function on a grid with a Flat direction" begin
        grid = RectilinearGrid(default_arch, FT; size=(4, 4), x=(0, 1), z=(0, 1), topology=(Periodic, Flat, Bounded))
        T_bottom(x, t) = 295 + 3x - t / 20     # the Flat y coordinate is dropped
        T_top(x, t) = 280 + x + t / 10
        ρθ_bcs = FieldBoundaryConditions(bottom=BulkSensibleHeatFlux(; coefficient=C, gustiness=FT(1), surface_temperature=T_bottom),
                                         top=BulkSensibleHeatFlux(; coefficient=C, gustiness=FT(1), surface_temperature=T_top))
        model = AtmosphereModel(grid; boundary_conditions=(; ρθ=ρθ_bcs), advection=WENO(order=3))
        set!(model; θ=θᵢ, ℋ=ℋᵢ)
        model.clock.time = FT(20)
        clock, fields, dynamics_fields = boundary_condition_args(model)
        constants = model.thermodynamic_constants
        for (side, T_wall, i, k) in ((:bottom, x -> T_bottom(x, FT(20)), 2, 1), (:top, x -> T_top(x, FT(20)), 3, 4))
            bc = wall_bc(prognostic_fields(model).ρθ, side)
            x = @allowscalar xnode(i, 1, k, grid, Center(), Center(), Center())
            Tˢⁱᵏ = T_wall(x)
            pˢ = wall_pressure(model, side, i, 1, k)
            ρˢ = surface_density(pˢ, Tˢⁱᵏ, constants)
            qᵛ = @allowscalar fields.qᵛ[i, 1, k]
            θ₀ = potential_temperature_from_temperature(Tˢⁱᵏ, pˢ, bc.condition.standard_pressure, constants, qᵛ)
            θ = @allowscalar fields.θ[i, 1, k]
            expected = outward_sign(side) * ρˢ * C * FT(1) * (θ - θ₀)
            @test evaluate_bc(model, prognostic_fields(model).ρθ, side, i, 1, k) ≈ expected rtol=100 * eps(FT)
        end
    end

    @testset "Wall state given as a field on the wall" begin
        grid = RectilinearGrid(default_arch, FT; size=(4, 4, 4), x=(0, 1), y=(0, 1), z=(0, 1),
                               topology=(Bounded, Bounded, Bounded))
        T_fields = (west = Field{Nothing, Center, Center}(grid),
                    south = Field{Center, Nothing, Center}(grid),
                    top = Field{Center, Center, Nothing}(grid))
        set!(T_fields.west, (y, z) -> 290 + 2y + z)
        set!(T_fields.south, (x, z) -> 291 + x - z)
        set!(T_fields.top, (x, y) -> 280 + x + y)
        ρθ_bcs = FieldBoundaryConditions(; (side => BulkSensibleHeatFlux(; coefficient=C, gustiness=FT(1), surface_temperature=T_fields[side])
                                             for side in keys(T_fields))...)
        model = AtmosphereModel(grid; boundary_conditions=(; ρθ=ρθ_bcs), advection=WENO(order=3))
        set!(model; θ=θᵢ, ℋ=ℋᵢ)
        clock, fields, dynamics_fields = boundary_condition_args(model)
        constants = model.thermodynamic_constants

        for (side, i, j, k) in ((:west, 1, 2, 3), (:south, 3, 1, 2), (:top, 2, 3, 4))
            bc = wall_bc(prognostic_fields(model).ρθ, side)
            Tˢⁱʲᵏ = @allowscalar (side === :west ? T_fields.west[1, j, k] :
                                  side === :south ? T_fields.south[i, 1, k] : T_fields.top[i, j, 1])
            pˢ = wall_pressure(model, side, i, j, k)
            ρˢ = surface_density(pˢ, Tˢⁱʲᵏ, constants)
            qᵛ = @allowscalar fields.qᵛ[i, j, k]
            θ₀ = potential_temperature_from_temperature(Tˢⁱʲᵏ, pˢ, bc.condition.standard_pressure, constants, qᵛ)
            θ = @allowscalar fields.θ[i, j, k]
            expected = outward_sign(side) * ρˢ * C * FT(1) * (θ - θ₀)
            @test evaluate_bc(model, prognostic_fields(model).ρθ, side, i, j, k) ≈ expected rtol=100 * eps(FT)
        end
    end

    @testset "Stability-dependent coefficient on every wall" begin
        # Monin–Obukhov enhancement where the wall layer is unstable (a floor warmer than the air,
        # a ceiling colder than the air), and the neutral value on the vertical walls
        coefficient = PolynomialCoefficient(FT; roughness_length=FT(1e-3))
        model = closed_box_model(FT; coefficient)
        set!(model; θ=θᵢ, ℋ=ℋᵢ)
        grid = model.grid
        clock, fields, dynamics_fields = boundary_condition_args(model)
        Tˢ = wall_temperatures(FT)
        walls = (west=West(), east=East(), south=South(), north=North(), bottom=Bottom(), top=Top())
        Nx, Ny, Nz = size(grid)
        for side in sides
            bc = wall_bc(prognostic_fields(model).ρθ, side)
            coef = bc.condition.coefficient
            i, j, k = near_wall_cell(side, 2, 2, 2, Nx, Ny, Nz)
            wall = walls[side]
            surface_fields = surface_layer_state(model)
            pˢ = wall_pressure(model, side, i, j, k)
            Cᵂ = @allowscalar bulk_coefficient(i, j, k, grid, wall, coef, surface_fields, Tˢ[side], nothing, pˢ, 0)
            # the neutral log-law value at the wall distance of the near-wall cell
            U = @allowscalar sqrt(tangential_speed²(i, j, k, grid, wall, nothing, fields))
            h = @allowscalar wall_distance(i, j, k, grid, wall)
            ℓ = coef.roughness_length
            Cⁿ = neutral_coefficient_10m(coef.polynomial, U, coef.minimum_wind_speed) * (log(10 / ℓ) / log(h / ℓ))^2
            @test isfinite(Cᵂ) && Cᵂ > 0
            if side ∈ (:bottom, :top)
                @test Cᵂ > Cⁿ          # unstable on both plates
            else
                @test Cᵂ ≈ Cⁿ          # neutral on the vertical walls
            end
        end
    end

    @testset "Face helpers" begin
        grid = RectilinearGrid(default_arch, FT; size=(4, 5, 6), x=(0, 1), y=(0, 1), z=(0, 1),
                               topology=(Bounded, Bounded, Bounded))
        @test near_wall_indices(2, 3, grid, West())   == (1, 2, 3)
        @test near_wall_indices(2, 3, grid, East())   == (4, 2, 3)
        @test near_wall_indices(2, 3, grid, South())  == (2, 1, 3)
        @test near_wall_indices(2, 3, grid, North())  == (2, 5, 3)
        @test near_wall_indices(2, 3, grid, Bottom()) == (2, 3, 1)
        @test near_wall_indices(2, 3, grid, Top())    == (2, 3, 6)
        @test outward_flux_sign(West()) == outward_flux_sign(South()) == outward_flux_sign(Bottom()) == -1
        @test outward_flux_sign(East()) == outward_flux_sign(North()) == outward_flux_sign(Top()) == 1
        Δx, Δy, Δz = FT(1/4), FT(1/5), FT(1/6)
        @test wall_distance(1, 1, 1, grid, Bottom()) ≈ Δz / 2
        @test wall_distance(1, 1, 6, grid, Top())    ≈ Δz / 2
        @test wall_distance(1, 1, 1, grid, West())   ≈ Δx / 2
        @test wall_distance(4, 1, 1, grid, East())   ≈ Δx / 2
        @test wall_distance(1, 1, 1, grid, South())  ≈ Δy / 2
        @test wall_distance(1, 5, 1, grid, North())  ≈ Δy / 2
        @test wall_height(1, 1, 1, grid, Bottom()) ≈ 0
        @test wall_height(1, 1, 6, grid, Top())    ≈ 1
        @test wall_height(1, 1, 3, grid, West())   ≈ FT(2.5) * Δz
    end

    @testset "Summaries and adaptation" begin
        model = closed_box_model(FT)
        for (field, name, T) in ((prognostic_fields(model).ρθ, "BulkSensibleHeatFluxFunction", BulkSensibleHeatFluxFunction),
                                 (prognostic_fields(model).ρqᵛ, "BulkVaporFluxFunction", BulkVaporFluxFunction),
                                 (model.momentum.ρu, "BulkDragFunction", BulkDragFunction))
            bc = wall_bc(field, :bottom)
            @test occursin(name, summary(bc.condition))
            @test Adapt.adapt(Array, bc.condition) isa T
        end
    end

    @testset "Static energy with a filtered surface state" begin
        grid = RectilinearGrid(default_arch, FT; size=(4, 4, 4), x=(0, 1), y=(0, 1), z=(0, 1),
                               topology=(Bounded, Bounded, Bounded))
        fv = FilteredSurfaceVelocities(grid; filter_timescale=FT(10))
        coefficient = PolynomialCoefficient(FT; roughness_length=FT(1e-3))
        ρs_bcs = FieldBoundaryConditions(bottom=BulkSensibleHeatFlux(; coefficient, gustiness=FT(1), surface_temperature=FT(299),
                                                                       filtered_velocities=fv))
        model = AtmosphereModel(grid; formulation=:StaticEnergy, boundary_conditions=(; ρs=ρs_bcs), advection=WENO(order=3))
        set!(model; θ=θᵢ, ℋ=ℋᵢ)
        @test isfinite(evaluate_bc(model, prognostic_fields(model).ρs, :bottom, 2, 2, 1))
        time_step!(model, FT(0.1))    # updates the filtered surface state
        @test isfinite(evaluate_bc(model, prognostic_fields(model).ρs, :bottom, 2, 2, 1))
    end

    @testset "Invalid wall configurations are rejected" begin
        grid = RectilinearGrid(default_arch, FT; size=(4, 4, 4), x=(0, 1), y=(0, 1), z=(0, 1),
                               topology=(Bounded, Bounded, Bounded))
        # Drag on the momentum component normal to the wall
        ρu_bcs = FieldBoundaryConditions(west=BulkDrag(; coefficient=C))
        @test_throws ArgumentError AtmosphereModel(grid; boundary_conditions=(; ρu=ρu_bcs))
        ρw_bcs = FieldBoundaryConditions(top=BulkDrag(; coefficient=C))
        @test_throws ArgumentError AtmosphereModel(grid; boundary_conditions=(; ρw=ρw_bcs))
        # Temporal filtering of the surface state is a bottom-wall feature
        fv = FilteredSurfaceVelocities(grid; filter_timescale=FT(10))
        ρv_bcs = FieldBoundaryConditions(top=BulkDrag(; coefficient=C, filtered_velocities=fv))
        @test_throws ArgumentError AtmosphereModel(grid; boundary_conditions=(; ρv=ρv_bcs))
    end

    Oceananigans.defaults.FloatType = old_FT
end

@testset "Sensible heat holds moisture composition fixed [$FT]" for FT in test_float_types()
    grid = RectilinearGrid(default_arch, FT; size=4, z=(0, 100), topology=(Flat, Flat, Bounded))
    # Each one builds a one-moment model. The three representatives cover every pair of values
    # of formulation, dynamics and filtering that occurs (static energy runs only anelastic),
    # except unfiltered sampling under static energy and under compressible dynamics.
    configurations = test_sweep(((:LiquidIcePotentialTemperature, true, true),
                                 (:LiquidIcePotentialTemperature, false, false),
                                 (:StaticEnergy, false, true),
                                 (:LiquidIcePotentialTemperature, true, false),
                                 (:LiquidIcePotentialTemperature, false, true),
                                 (:StaticEnergy, false, false)); representatives = 3)
    @testset "$formulation, compressible=$compressible, filtered=$filtered" for
        (formulation, compressible, filtered) in configurations
        dynamics = compressible ? CompressibleDynamics() : nothing
        fv = filtered ? FilteredSurfaceVelocities(grid; height=FT(75), filter_timescale=FT(10)) : nothing
        C, T₀ = FT(0.002), FT(290)
        heat = BulkSensibleHeatFlux(coefficient=C, gustiness=one(FT), surface_temperature=T₀, filtered_velocities=fv)
        microphysics = CloudMicrophysicsExtension.OneMomentCloudMicrophysics(FT)
        model = AtmosphereModel(grid; dynamics, formulation, microphysics,
                                boundary_conditions=(ρE=FieldBoundaryConditions(bottom=heat),))
        density_input = isnothing(dynamics) ? (;) : (ρ=one(FT),)
        energy_name = formulation === :StaticEnergy ? :s : :θ
        density_name = formulation === :StaticEnergy ? :ρs : :ρθ
        energy_field = prognostic_fields(model)[density_name]
        bf = energy_field.boundary_conditions.bottom.condition
        constants = model.thermodynamic_constants
        # Anelastic pressure is fixed; compressible pressure responds to the state we set.
        p₀ = isnothing(dynamics) ? wall_pressure(model, :bottom, 1, 1, 1) : FT(1e5)
        pˢᵗ = bf.standard_pressure
        ρ₀ = surface_density(p₀, T₀, constants)
        qᶜˡ, qʳ = FT(0.001), FT(0.002)
        qᵛ(z) = FT(0.005) + FT(1e-4) * z

        function neutral_energy(z, vapor_offset, pressure=p₀)
            q = MoistureMassFractions(qᵛ(z) + vapor_offset, qᶜˡ + qʳ)
            cᵖᵐ = mixture_heat_capacity(q, constants)
            # Both reference latent heat to absolute zero: s = H + g z (g z cancels in the
            # difference) and θˡⁱ = H / (ĉᵖ Π̂), Π̂ = (p / pˢᵗ)^(R̂ / ĉᵖ).
            H = cᵖᵐ * T₀ - absolute_zero_latent_heat(constants, constants.liquid) * q.liquid
            if formulation === :StaticEnergy
                return H
            else
                ĉᵖ = vapor_equivalent_heat_capacity(q, constants)
                Π̂ = (pressure / pˢᵗ)^(vapor_equivalent_gas_constant(q, constants) / ĉᵖ)
                return H / (ĉᵖ * Π̂)
            end
        end

        # Evaluate the analytical wall difference at the sampling points, including
        # interpolation to the filter height. The wall pressure always comes from
        # the bottom cell, even when the atmospheric composition is sampled higher up.
        function sampled_difference(vapor_offset, deficit, pressure)
            difference(z) = neutral_energy(z, vapor_offset) - deficit - neutral_energy(z, vapor_offset, pressure)
            return filtered ? (difference(FT(62.5)) + difference(FT(87.5))) / 2 : difference(FT(12.5))
        end

        tolerance = 50eps(FT) * ρ₀ * C * abs(neutral_energy(FT(75), zero(FT)))
        energy = NamedTuple{(energy_name,)}((z -> neutral_energy(z, zero(FT)),))
        set!(model; density_input..., energy..., qᵛ, qᶜˡ, qʳ)
        Oceananigans.initialize!(model)
        pˢ = wall_pressure(model, :bottom, 1, 1, 1)
        Δϕ = sampled_difference(zero(FT), zero(FT), pˢ)
        # On the compressible core the flux lands on ρᵈ ϕ and carries the near-wall qᵈ = ρᵈ / ρ
        near_wall_qᵈ() = isnothing(dynamics) ? one(FT) :
            @allowscalar model.dynamics.dry_density[1, 1, 1] / model.dynamics.total_density[1, 1, 1]
        expected = -near_wall_qᵈ() * surface_density(pˢ, T₀, constants) * C * Δϕ
        @test evaluate_bc(model, energy_field, :bottom, 1, 1, 1) ≈ expected atol=tolerance

        # At fixed pressure the first humidity change leaves the heat flux zero and
        # the energy deficit then heats the air. Compressible cases also exercise
        # the live pressure in the moist Exner function and in the filtered difference.
        energy_deficit = formulation === :StaticEnergy ? constants.dry_air.heat_capacity : one(FT)
        for deficit in (zero(FT), energy_deficit)
            energy = NamedTuple{(energy_name,)}((z -> neutral_energy(z, FT(0.005)) - deficit,))
            model.clock.last_Δt = FT(2)
            model.clock.iteration += 1
            set!(model; density_input..., energy..., qᵛ=z -> qᵛ(z) + FT(0.005), qᶜˡ, qʳ)
            pressure = wall_pressure(model, :bottom, 1, 1, 1)
            current_difference = sampled_difference(FT(0.005), deficit, pressure)
            fraction = filtered ? FT(2) / FT(12) : one(FT)
            Δϕ = (1 - fraction) * Δϕ + fraction * current_difference
            expected = -near_wall_qᵈ() * surface_density(pressure, T₀, constants) * C * Δϕ
            @test evaluate_bc(model, energy_field, :bottom, 1, 1, 1) ≈ expected atol=tolerance
        end
    end
end

@testset "Unfiltered surface sampling responds to wall temperature [$FT]" for FT in test_float_types()
    grid = RectilinearGrid(default_arch, FT; size=4, z=(0, 100), topology=(Flat, Flat, Bounded))
    @testset "$formulation" for formulation in (:LiquidIcePotentialTemperature, :StaticEnergy)
        C = FT(0.002)
        # Capture values, not the type `FT`: a captured `Type` is not isbits on Julia 1.11,
        # so the closure could not be passed to GPU kernels.
        T₀, ΔT, period = FT(290), FT(10), FT(20)
        T_wall(t) = T₀ + ΔT * sinpi(t / period)
        heat = BulkSensibleHeatFlux(coefficient=C, surface_temperature=T_wall)
        model = AtmosphereModel(grid; formulation, microphysics=nothing,
                                boundary_conditions=(ρE=FieldBoundaryConditions(bottom=heat),))
        energy_name = formulation === :StaticEnergy ? :s : :θ
        density_name = formulation === :StaticEnergy ? :ρs : :ρθ
        energy_field = prognostic_fields(model)[density_name]
        bf = energy_field.boundary_conditions.bottom.condition
        constants = model.thermodynamic_constants
        qᵛ = FT(0.01)
        q = MoistureMassFractions(qᵛ)
        cᵖᵐ = mixture_heat_capacity(q, constants)
        Π₀ = (wall_pressure(model, :bottom, 1, 1, 1) / bf.standard_pressure)^(mixture_gas_constant(q, constants) / cᵖᵐ)
        conversion = formulation === :StaticEnergy ? cᵖᵐ : inv(Π₀)
        energy₀ = conversion * T_wall(zero(FT))
        energy = NamedTuple{(energy_name,)}((energy₀,))
        set!(model; energy..., qᵗ=qᵛ, u=one(FT))
        Oceananigans.initialize!(model)
        ρ₀ = surface_density(wall_pressure(model, :bottom, 1, 1, 1), T_wall(zero(FT)), constants)
        @test abs(evaluate_bc(model, energy_field, :bottom, 1, 1, 1)) ≤ 50eps(FT) * ρ₀ * C * abs(energy₀)

        # A warmer wall heats the air; a colder wall reverses the flux. Changes in
        # wind must also reach the bulk flux.
        for (time, speed) in ((FT(10), FT(2)), (FT(30), FT(4)))
            model.clock.last_Δt = time - model.clock.time
            model.clock.time = time
            model.clock.iteration += 1
            set!(model; u=speed)
            ρ₀ = surface_density(wall_pressure(model, :bottom, 1, 1, 1), T_wall(time), constants)
            expected = ρ₀ * C * speed * conversion * (T_wall(time) - T_wall(zero(FT)))
            @test evaluate_bc(model, energy_field, :bottom, 1, 1, 1) ≈ expected rtol=50eps(FT)
        end
    end
end

@testset "Wall composition uses the model's total density [$FT]" for FT in test_float_types()
    grid = RectilinearGrid(default_arch, FT; size=4, z=(0, 100), topology=(Flat, Flat, Bounded))
    heat = BulkSensibleHeatFlux(coefficient=FT(0.002), surface_temperature=FT(290))
    microphysics = CloudMicrophysicsExtension.OneMomentCloudMicrophysics(FT)

    # Subsaturated air carrying rain: the wall composition recovers the rain mass fraction only
    # if the density-weighted rain is divided by the model's total density.
    qᵗ = FT(0.005)
    qʳ = FT(1e-3)
    for (dynamics, density_input) in ((nothing, (;)), (CompressibleDynamics(), (; ρ=one(FT))))
        model = AtmosphereModel(grid; dynamics, microphysics,
                                boundary_conditions=(ρE=FieldBoundaryConditions(bottom=heat),))
        set!(model; density_input..., θ=FT(300), qᵗ, qʳ)
        bf = prognostic_fields(model).ρθ.boundary_conditions.bottom.condition
        q = @allowscalar Breeze.BoundaryConditions.wall_moisture_fractions(1, 1, 1, grid, bf.microphysics,
                                                                           surface_layer_state(model))
        @test q.liquid ≈ qʳ rtol=10eps(FT)
        @test q.vapor + q.liquid + q.ice ≈ qᵗ rtol=10eps(FT)
    end
end

@testset "Vapor flux filters the complete wall difference [$FT]" for FT in test_float_types()
    grid = RectilinearGrid(default_arch, FT; size=4, z=(0, 100), topology=(Flat, Flat, Bounded))
    τ = FT(10)
    fv = FilteredSurfaceVelocities(grid; filter_timescale=τ)
    C = FT(0.002)
    T₀, ΔT, period = FT(290), FT(10), FT(20)
    T_wall(t) = T₀ + ΔT * sinpi(t / period)
    vapor = BulkVaporFlux(coefficient=C, gustiness=one(FT), surface_temperature=T_wall, filtered_velocities=fv)
    model = AtmosphereModel(grid; microphysics=nothing,
                            boundary_conditions=(ρqᵗ=FieldBoundaryConditions(bottom=vapor),))
    moisture_field = prognostic_fields(model).ρqᵛ
    bf = moisture_field.boundary_conditions.bottom.condition
    constants = model.thermodynamic_constants
    p₀ = wall_pressure(model, :bottom, 1, 1, 1)
    wall_humidity(t) = saturation_specific_humidity(T_wall(t), surface_density(p₀, T_wall(t), constants),
                                                    constants, PlanarLiquidSurface())

    # Air in equilibrium with the initial wall: no vapor flux.
    qᵛ = wall_humidity(zero(FT))
    set!(model; θ=FT(300), qᵗ=qᵛ)
    Oceananigans.initialize!(model)
    ρ₀ = surface_density(p₀, T_wall(zero(FT)), constants)
    @test abs(evaluate_bc(model, moisture_field, :bottom, 1, 1, 1)) ≤ 50eps(FT) * ρ₀ * C * qᵛ

    # The wall warms while the air is unchanged. The whole difference qᵛ - q₀ is filtered, so
    # the flux approaches the new wall humidity by the filter fraction Δt / (Δt + τ) rather
    # than jumping to it, exactly as the sensible heat flux does.
    Δt, time = FT(2), FT(10)
    model.clock.last_Δt = Δt
    model.clock.time = time
    model.clock.iteration += 1
    set!(model; qᵗ=qᵛ)
    ρ₀ = surface_density(p₀, T_wall(time), constants)
    fraction = Δt / (Δt + τ)
    expected = ρ₀ * C * (wall_humidity(time) - qᵛ) * fraction
    @test evaluate_bc(model, moisture_field, :bottom, 1, 1, 1) ≈ expected rtol=100eps(FT)
end

# A bulk sensible heat flux and an `EnergyFluxBoundaryCondition` given the same enthalpy flux must
# put the same flux on ρθ = ρᵈ θ. On moist compressible air both carry qᵈ = ρᵈ / ρ = 1 - qᵗ.
@testset "Bulk sensible heat matches the equivalent energy flux on moist compressible air [$FT]" for FT in test_float_types()
    grid = RectilinearGrid(default_arch, FT; size=4, z=(0, 100), topology=(Flat, Flat, Bounded))
    C, T₀, u, qᵗ = FT(2e-3), FT(295), FT(5), FT(0.02)
    dynamics = CompressibleDynamics(ExplicitTimeStepping())

    heat = BulkSensibleHeatFlux(coefficient=C, surface_temperature=T₀)
    bulk_model = AtmosphereModel(grid; dynamics, boundary_conditions=(ρθ=FieldBoundaryConditions(bottom=heat),))
    set!(bulk_model; θ=FT(290), ρ=FT(1.1), qᵗ, u)

    constants = bulk_model.thermodynamic_constants
    ρθ = prognostic_fields(bulk_model).ρθ
    bf = ρθ.boundary_conditions.bottom.condition
    pˢᵗ = bf.standard_pressure
    clock, fields, dynamics_fields = boundary_condition_args(bulk_model)
    pˢ = wall_pressure(bulk_model, :bottom, 1, 1, 1)
    ρˢ = surface_density(pˢ, T₀, constants)
    qᵛ = @allowscalar fields.qᵛ[1, 1, 1]
    θ = @allowscalar fields.θ[1, 1, 1]
    θ₀ = potential_temperature_from_temperature(T₀, pˢ, pˢᵗ, constants, qᵛ)

    # θ flux per unit mixture mass from the bulk formula, and the enthalpy flux it carries
    Jᵐ = -ρˢ * C * u * (θ - θ₀)
    q = MoistureMassFractions(qᵛ)
    ĉᵖ = vapor_equivalent_heat_capacity(q, constants)
    p = @allowscalar bulk_model.dynamics.pressure[1, 1, 1]
    Π = (p / pˢᵗ)^(vapor_equivalent_gas_constant(q, constants) / ĉᵖ)
    𝒬ᵀ = Jᵐ * ĉᵖ * Π

    energy_model = AtmosphereModel(grid; dynamics,
                                   boundary_conditions=(ρθ=FieldBoundaryConditions(bottom=EnergyFluxBoundaryCondition(𝒬ᵀ)),))
    set!(energy_model; θ=FT(290), ρ=FT(1.1), qᵗ, u)

    qᵈ = @allowscalar bulk_model.dynamics.dry_density[1, 1, 1] / bulk_model.dynamics.total_density[1, 1, 1]
    J_bulk = evaluate_bc(bulk_model, ρθ, :bottom, 1, 1, 1)
    J_energy = evaluate_bc(energy_model, prognostic_fields(energy_model).ρθ, :bottom, 1, 1, 1)

    @test qᵈ ≈ 1 - qᵗ
    @test J_bulk ≈ qᵈ * Jᵐ rtol=100 * eps(FT)
    @test J_bulk ≈ J_energy rtol=100 * eps(FT)
end

# A near-wall cell in a corner of the box averages the wind over its neighboring faces, the
# no-penetration face on the second wall included, as without an immersed boundary.
@testset "Tangential wind in a corner cell of a closed box" begin
    grid = closed_box_grid(Float64)
    u = XFaceField(grid)
    v = YFaceField(grid)
    w = ZFaceField(grid)
    set!(u, (x, y, z) -> 1 + x + 2y + 3z)
    set!(v, (x, y, z) -> 2 - x + y + z)
    set!(w, (x, y, z) -> 1 + x * y + z)
    fill_halo_regions!((u, v, w))
    fields = (; u, v, w)
    U = Array(interior(u))
    V = Array(interior(v))
    W = Array(interior(w))

    # Bottom wall at (1, 1, 1): the u face at x = 0 and the v face at y = 0 lie on walls
    expected_bottom = (U[1, 1, 1]^2 + U[2, 1, 1]^2) / 2 + (V[1, 1, 1]^2 + V[1, 2, 1]^2) / 2
    @test @allowscalar(tangential_speed²(1, 1, 1, grid, Bottom(), nothing, fields)) ≈ expected_bottom

    # West wall at (1, 2, 1): the w face at z = 0 is the bottom wall
    expected_west = (V[1, 2, 1]^2 + V[1, 3, 1]^2) / 2 + (W[1, 2, 1]^2 + W[1, 2, 2]^2) / 2
    @test @allowscalar(tangential_speed²(1, 2, 1, grid, West(), nothing, fields)) ≈ expected_west
end
