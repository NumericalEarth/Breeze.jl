include(joinpath(@__DIR__, "setup.jl"))
include(joinpath(@__DIR__, "per_column_setup.jl"))

#####
##### Closures whose coefficients vary from column to column: one model integrating an ensemble of
##### closures must reproduce, column by column, separate single-column models of each closure.
#####

# The imports and helpers (`integrate_columns`, `test_per_column_equals_single_columns`, `tke_closure`) are in
# `per_column_setup.jl`; SHOC's DoubleGaussian with P3 is in `per_column_p3_coefficients.jl`.

@testset "Per-column closure coefficients [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT

    @testset "construction, selection and the in-place update" begin
        grid = column_grid(FT, 3)
        closures = reshape([tke_closure(FT, ℂⁱ, 2) for ℂⁱ in (1.2, 1.6, 2.0)], 3, 1)
        closure = per_column_closure(grid, closures)
        @test closure.mixing_length.ℂⁱ isa PerColumnCoefficient
        @test Array(closure.mixing_length.ℂⁱ.values) == FT[1.2; 1.6; 2.0;;]
        @test closure.mixing_length.ℂˢ isa PerColumnCoefficient # shared scalars are per column too
        @test @allowscalar all(column_closure(i, 1, closure) === closures[i, 1] for i in 1:3)

        # A closure without per-column coefficients is its own column closure
        @test column_closure(2, 1, closures[1]) === closures[1]

        updated = reshape([tke_closure(FT, ℂⁱ, 3) for ℂⁱ in (2.2, 1.1, 0.9)], 3, 1)
        set_per_column_coefficients!(closure, updated)
        @test @allowscalar all(column_closure(i, 1, closure) === updated[i, 1] for i in 1:3)

        # Check every column before mutating any array, even if the scalar counts match.
        dry = tke_closure(FT, 1, 2; static_stability = DryStaticStability())
        incompatible = reshape([closures[1], closures[2], dry], 3, 1)
        @test_throws ArgumentError set_per_column_coefficients!(closure, incompatible)
        @test @allowscalar all(column_closure(i, 1, closure) === updated[i, 1] for i in 1:3)

        horizontal_grid = RectilinearGrid(default_arch, FT; size=(3, 1, Nz), extent=(3, 1, 2000))
        @test_throws ArgumentError per_column_closure(horizontal_grid, closures)
        @test_throws ArgumentError AtmosphereModel(column_grid(FT, 2); closure)
        @test_throws ArgumentError per_column_closure(grid, closures[1:2, :])
        @test_throws ArgumentError per_column_closure(grid, reshape([closures[1], closures[2], SimplifiedHigherOrderClosure(FT)], 3, 1))
    end

    @testset "TKEBasedTurbulenceClosure: per column equals single columns" begin
        test_per_column_equals_single_columns(FT, [tke_closure(FT, ℂⁱ, ℂᴰ⁰) for (ℂⁱ, ℂᴰ⁰) in ((1.2, 2.0), (1.6, 2.5), (2.0, 3.0))])
    end

    @testset "SimplifiedHigherOrderClosure: per column equals single columns" begin
        closures = [with_parameters(SimplifiedHigherOrderClosure(FT); ℂᶜ=ℂᶜ, ℂʷ₂=ℂʷ₂, ℂˡ₁=ℂˡ₁)
                    for (ℂᶜ, ℂʷ₂, ℂˡ₁) in ((0.1, 7.0, 0.5), (0.2, 5.0, 0.4))]
        @test all(closure -> closure isa SimplifiedHigherOrderClosure, closures)
        ensemble = per_column_closure(column_grid(FT, 2), reshape(closures, 2, 1))
        @test ensemble isa SimplifiedHigherOrderClosure
        @test occursin("𝕊ᴰ: per column", sprint(show, ensemble))
        @test ensemble.stability_functions.ℂᶜ isa PerColumnCoefficient
        test_per_column_equals_single_columns(FT, closures)
    end
    @testset "SimplifiedHigherOrderClosure with SmoothClipping: per column equals single columns" begin
        # Rebuilding the closure of a column (`getclosure`, also in GPU kernels) must not check the width
        @test adapt(nothing, SmoothClipping{FT}(-one(FT))).width == -one(FT)
        distribution = Breeze.TurbulenceClosures.shoc_distribution(FT; assumed_pdf = DoubleGaussianPDF(FT; clipping = SmoothClipping(FT)))
        closures = [with_parameters(SimplifiedHigherOrderClosure(FT; subgrid_distribution = distribution); ℂᶜ=ℂᶜ)
                    for ℂᶜ in (0.1, 0.2)]
        test_per_column_equals_single_columns(FT, closures)
    end

    @testset "A profile shared by the columns forces every column alike" begin
        function forced_increment(N₁)
            grid = column_grid(FT, N₁)
            reference_state = ReferenceState(grid, ThermodynamicConstants(FT); base_pressure=101325, potential_temperature=290)
            cooling = Field{Nothing, Nothing, Center}(grid)
            set!(cooling, z -> -1e-5 * (1 + z / 1000))
            drying = Field{Nothing, Nothing, Center}(grid)
            interior(drying, 1, 1, :) .= on_architecture(default_arch, FT[-1e-8 * k for k in 1:Nz])
            model = AtmosphereModel(grid; dynamics = AnelasticDynamics(reference_state),
                                    microphysics = SaturationAdjustment(equilibrium=WarmPhaseEquilibrium()),
                                    forcing = (; θ = Forcing(cooling), qᵉ = Forcing(drying),
                                                 u = SubsidenceForcing(z -> -1e-3 * z / 2000)))
            set!(model; θ = z -> 290 + 3e-3 * z, qᵗ = 0.01, u = z -> 5 + z / 1000)
            fields = Oceananigans.prognostic_fields(model)
            before = map(name -> Array(interior(fields[name])), (:ρθ, :ρqᵉ, :ρu))
            time_step!(model, 10)
            return map((name, b) -> Array(interior(fields[name])) .- b, (:ρθ, :ρqᵉ, :ρu), before)
        end
        # Oceananigans' `set!` of a reduced field from an array copies it linearly into the interior,
        # which on an ensemble has a row per column (see the TODO in `src/single_column_mode.jl`)
        grid = column_grid(FT, 2)
        profile = Field{Nothing, Nothing, Center}(grid)
        set!(profile, collect(FT, 1:Nz))
        @test_broken @allowscalar [profile[1, 1, k] for k in 1:Nz] == 1:Nz

        single = forced_increment(1)
        ensemble = forced_increment(3)
        for (e, s) in zip(ensemble, single)
            @test any(!iszero, s)
            @test all(e[i, 1, :] == s[1, 1, :] for i in 1:3)
        end
    end
end
