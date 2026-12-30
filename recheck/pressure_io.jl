# Run with julia analyze.jl after reflection.jl. No package dependencies.
using Printf, Test
function pressure(mode, name, r, dt)
    file = joinpath(@__DIR__, "$(mode)_$(name)_$(r)_$(dt).bin")
    read!(file, Array{Float64}(undef, 64, 32, 7))
end

# The linear terrain map changes the cell volumes along x only.
const V = reshape([16000 - (500 + 250cospi(2x/4000)) for x in -15750:500:15750],64,1,1)
function relative_rms(p, ref, indices=3:7)
    err = p[:,:,indices] .- ref[:,:,indices]
    sqrt(sum(V .* abs2.(err)) / sum(V .* abs2.(ref[:,:,indices])))
end
