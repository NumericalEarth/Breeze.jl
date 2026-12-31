include("grid.jl")
using JLD2, Test, CubedSphere, SHA
N = 450
grid = cube(N,Float32; terrain=false)
g = getregion(grid,1)
@show g.radius g.conformal_mapping.orthogonalization pathof(CubedSphere)
X = read!(joinpath(dirname(pathof(CubedSphere)),"X.bin"),zeros(451,451))
@show bytes2hex(sha256(reinterpret(UInt8,vec(X))))
@show maximum(abs,X-CubedSphere.elliptic_quadrant(N,CubedSphere.EllipticSpacing()))
@testset "C450 horizontal grid" begin
    for path in ARGS
        for (name,key) in ((:λᶜᶜᵃ,"lon"),(:φᶜᶜᵃ,"lat"),(:Azᶜᶜᵃ,"area"))
            saved = load(path,key)
            err = maximum(maximum(abs,getproperty(getregion(grid,r),name)[1:N,1:N] .- saved[:,:,r]) for r=1:6)
            @show path key err
            @test iszero(err)
        end
    end
end
