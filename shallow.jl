include("work.jl")

function shallow(FT, n)
    r = range(zero(FT), one(FT), length=n+1)
    z = TerrainFollowingVerticalDiscretization(FT.(4200 .* (0.7 .* r .+ 0.3 .* r.^2)))
    g = RectilinearGrid(CPU(), FT; size=(16,n), halo=(3,min(n,3)), topology=(Periodic,Flat,Bounded), x=(0,8000), z)
    materialize_terrain!(g, x -> 210 + 130cospi(x/1000))
    work("$(FT)-$n", LinearDecay(), g; tolerance=100eps(FT))
    p=CenterField(g)
    set!(p,(x,z)-> n>=3 ? z*(1-z/4200) : z)
    fill_halo_regions!(p)
    raw = maximum(abs(CE.adjoint_pressure_gradient(i,1,k,g,Val(:x),nothing,scalar,p)) for i=1:16, k=1:n)
    println("  maximum gradient = ",raw)
    @test raw < 100eps(FT)
end

@testset "Shallow columns and overlapping end stencils" begin
    for FT in (Float64,Float32), n=2:6
        shallow(FT,n)
    end
end
