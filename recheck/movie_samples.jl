# The movie samples the same integration as reflection.jl every quarter second.
include("../compare.jl")
function movie_samples(name, r)
    m, ρ₀, γ = sound_model(schemes[name], 64r, 4000, 1e-6)
    dt = r == 1 ? 0.0625 : 0.25/r
    V = volumes(m.grid)
    E₀, M₀, _ = diagnostics(m,V,ρ₀,γ)
    samples = Array{Float64}(undef,64,32,121)
    for n in 0:120
        n > 0 && advance!(m,dt,round(Int,0.25/dt))
        pos = (1+r÷2):r
        samples[:,:,1+n] .= interior(m.dynamics.pressure)[first(pos):r:end,1,first(pos):r:end] .- 1e5
        E, M, w = diagnostics(m,V,ρ₀,γ)
        @assert abs(M/M₀-1) < 1e-10 && iszero(w) && isfinite(E)
    end
    file = joinpath(@__DIR__, "explicit_$(name)_$(r)_$(dt).bin")
    if isfile(file)
        @test samples[:,:,1:20:end] ≈ read!(file, Array{Float64}(undef,64,32,7)) atol=1e-9
    end
    write(joinpath(@__DIR__, "movie_$(name)_$(r).bin"), samples)
    println(name," ",r,"× completed")
    flush(stdout)
end
@testset "Animation matches pressure snapshots" begin
    for name in keys(schemes)
        movie_samples(name,1)
    end
    movie_samples(:outside,5)
end
