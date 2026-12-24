using Test
using Enzyme: Enzyme
using Oceananigans: CPU
using Breeze.Utils: safe_divide
using Breeze.AtmosphereModels: StageStart, patankar_fraction, sequential_sink_fractions, stage_remainder
using Breeze.Microphysics.PredictedParticleProperties: bounded_number_relaxation, floored_sink_fraction,
    freezing_number_excess, growth_share, growth_weights, make_lookup_table, maximum_ice_number, partition_melting,
    psd_melting_rain_fraction, rain_evaporation_number_rate, stage_remainder_with

# Use scalar pullbacks without strong zero so that a discarded singular branch
# cannot hide behind a zero output seed.
function partials(f, args...)
    return only(Enzyme.autodiff(Enzyme.Reverse, f, Enzyme.Active, map(Enzyme.Active, args)...))
end

function sequential_weight(c, first_loss, other_loss, Δt)
    fields = (; c = fill(c, 1, 1, 1))
    stage = StageStart(nothing, fields, false, Δt)
    G = fill(zero(c), 1, 1, 1)
    return sum(sequential_sink_fractions(1, 1, 1, G, stage, Val(:c), first_loss, other_loss))
end

floor_weight(n, loss, Δt) = floored_sink_fraction(one(n), n, zero(n), Δt, loss, isfinite(Δt) & (Δt > 0))
evaporation_number(n, rate, q) = rain_evaporation_number_rate(n, rate, q, q > oftype(q, 1e-14))

function relaxation(c, τ, Δt)
    stage = StageStart(nothing, nothing, false, Δt)
    return bounded_number_relaxation(c, zero(c), zero(c), one(c), τ, stage)
end

melt_to_rain(small, large) = partition_melting(oftype(small, 1e-5), small, large).complete_melting

@testset "Empty reservoirs with exact arithmetic" begin
    @test safe_divide(0//1, 0//1, -1//1) == -1
    @test safe_divide(1//1, 0//1, -1//1) == -1
    @test patankar_fraction(0//1, 10//1, 0//1) == 1
    @test sequential_weight(0//1, 0//1, 0//1, 10//1) == 2
    @test floor_weight(0//1, 0//1, 0//1) == 1
    @test freezing_number_excess(3//1, 2//1, 0//1) == 0
    @test freezing_number_excess(3//1, 0//1, 0//1) == 3
    @test_nowarn make_lookup_table([1//1], ((0//1, 0//1),), CPU())
end

@testset "P3 gradient guards [$FT]" for FT in (Float32, Float64)
    z, u = zero(FT), one(FT)
    @test partials(safe_divide, u, z, u) == (z, z, u)
    @test partials(safe_divide, FT(6), FT(2), z) == (FT(0.5), FT(-1.5), z)
    @test safe_divide(floatmin(FT), floatmin(FT), z) == u
    @test partials(patankar_fraction, z, FT(10), z) == (z, z, z)
    @test partials(sequential_weight, z, z, z, FT(10)) == (z, z, z, z)
    @test partials(sequential_weight, u, z, z, FT(10)) == (z, z, z, z)
    @test sequential_weight(u, FT(2), z, u) == FT(1.5)
    @test partials(sequential_weight, u, FT(2), z, u) == (FT(0.5), FT(-0.25), z, FT(-0.5))

    for Δt in (z, FT(Inf))
        stage = StageStart(nothing, (; c = fill(u, 1, 1, 1)), false, Δt)
        G = zeros(FT, 1, 1, 1)
        @test stage_remainder(1, 1, 1, G, stage, Val(:c)) == u
        @test stage_remainder_with(1, 1, 1, G, stage, Val(:c), z) == u
        @test bounded_number_relaxation(u, z, z, u, z, stage) == z
        @test partials(relaxation, u, z, Δt) == (z, z, z)
        @test partials(floor_weight, FT(200), FT(10), Δt) == (z, z, z)
        @test partials(sequential_weight, z, z, z, Δt) == (z, z, z, z)
    end

    @test floor_weight(u, FT(2), u) ≈ FT(0.4)
    @test partials(freezing_number_excess, u, z, z) == (u, z, z)
    @test partials(freezing_number_excess, u, u, z) == (z, z, z)
    @test freezing_number_excess(FT(8), FT(6), FT(2)) == FT(5)
    @test partials(freezing_number_excess, FT(8), FT(6), FT(2)) == (u, FT(-0.5), FT(1.5))
    @test partials(maximum_ice_number, FT(Inf), z) == (z, z)
    @test maximum_ice_number(FT(Inf), z) == FT(Inf)
    @test partials(maximum_ice_number, FT(3), FT(2)) == (FT(2), FT(3))

    for small in (z, u)
        @test psd_melting_rain_fraction(small, -small) == FT(0.5)
        @test partials(psd_melting_rain_fraction, small, -small) == (z, z)
        @test partials(melt_to_rain, small, -small) == (z, z)
    end
    # Nondegenerate quotient derivatives can differ by an ulp across LLVM backends.
    @test all(partials(psd_melting_rain_fraction, u, FT(3)) .≈ (FT(3/16), FT(-1/16)))
    @test evaporation_number(z, u, nextfloat(z)) == z
    @test partials(evaporation_number, z, u, nextfloat(z)) == (z, z, z)
    @test partials(evaporation_number, FT(3), FT(2), FT(4)) == (FT(0.5), FT(0.75), FT(-3/8))
end

# A non-unit duration distinguishes the integrated driver from the initial excess.
function test_growth(rate)
    u = one(rate)
    weights = growth_weights(rate, 2u)
    return growth_share(3u, 4u, u, u/2, weights)
end

# Differentiate the exact exponential solution independently of the polynomial.
function reference_growth(rate)
    setprecision(256) do
        a = 2 * BigFloat(rate)
        f = iszero(a) ? one(a) : -expm1(-a) / a
        g = iszero(a) ? one(a)/2 : (1 - f) / a
        df = iszero(a) ? -one(a)/2 : (exp(-a) - f) / a
        dg = iszero(a) ? -one(a)/6 : -(df + g) / a
        return 3 * (f/2 + 2g) / 4, 3 * (df/2 + 2dg) / 2
    end
end

@testset "Weak relaxation and crossover [$FT]" for FT in (Float32, Float64)
    crossover = FT(0.125)
    for rate in (zero(FT), FT(1e-14), FT(1e-6), prevfloat(crossover), crossover,
                 nextfloat(crossover), FT(1), FT(20))
        value, derivative = reference_growth(rate)
        @test test_growth(rate) ≈ FT(value) rtol=8eps(FT)
        @test only(partials(test_growth, rate)) ≈ FT(derivative) rtol=128eps(FT)
    end
end
