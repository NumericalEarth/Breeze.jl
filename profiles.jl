# Usage: julia --project=/path/to/Breeze.jl profiles.jl [output.csv]
# Compare the raw operator in both horizontal directions, including end levels.
using Oceananigans, Breeze, Statistics, Test
# The archived prototype predates the current type and helper names.
if isdefined(Breeze.CompressibleEquations, :AdjointPressureFlux)
    using Breeze.CompressibleEquations: AdjointPressureFlux, adjoint_model_pressure_gradient
else
    using Breeze.CompressibleEquations: MatchedTerrain as AdjointPressureFlux, matched_model_gradient as adjoint_model_pressure_gradient
end
const schemes = (outside=SlopeOutsideInterpolation(), inside=SlopeInsideInterpolation(), matched=AdjointPressureFlux())
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Breeze.CompressibleEquations: terrain_x_gradient, terrain_y_gradient
using Breeze.TerrainFollowingDiscretization: TwoLevelDecay
gradient(s, i, j, k, g, p, ::Val{:x}) = terrain_x_gradient(i,j,k,g,s,p)
gradient(s, i, j, k, g, p, ::Val{:y}) = terrain_y_gradient(i,j,k,g,s,p)
gradient(::AdjointPressureFlux, i, j, k, g, p, a::Val{:x}) = adjoint_model_pressure_gradient(i,j,k,g,(; pressure=p,reference_state=nothing),a)
gradient(::AdjointPressureFlux, i, j, k, g, p, a::Val{:y}) = adjoint_model_pressure_gradient(i,j,k,g,(; pressure=p,reference_state=nothing),a)

function profile_case(io, form, nx, stretch)
    # Same terrain at each refinement. Normalize profiles to comparable vertical slopes.
    nz = nx ÷ 2
    r = range(0.,1.,length=nz+1)
    faces = 16000 .* ((1-stretch) .* r .+ stretch .* r.^2)
    z = TerrainFollowingVerticalDiscretization(faces; formulation=form)
    g = RectilinearGrid(CPU(); size=(nx,nx÷4,nz), x=(0.,32000.), y=(0.,8000.), z, halo=(4,4,4))
    materialize_terrain!(g, (x,y) -> 500 + 100sinpi(x/2000+y/4000))
    p = CenterField(g)
    for (profile,f) in ((:quadratic, z->z*(1-z/16000)), (:exp4,z->4000exp(-z/4000)),
                        (:exp8,z->8000exp(-z/8000)), (:exp16,z->16000exp(-z/16000)),
                        (:sine,z->4000sin(z/4000)), (:tanh,z->1800tanh((z-3500)/1800)))
        set!(p,(x,y,z)->f(z))
        fill_halo_regions!(p)
        for (s,st) in pairs(schemes)
            gx = [gradient(st,i,j,k,g,p,Val(:x)) for i=1:nx, j=1:nx÷4, k=1:nz]
            gy = [gradient(st,i,j,k,g,p,Val(:y)) for i=1:nx, j=1:nx÷4, k=1:nz]
            rms = sqrt(mean(abs2,gx)+mean(abs2,gy))
            mx = max(maximum(abs,gx),maximum(abs,gy))
            println(io,join((nameof(typeof(form)),nx,stretch,profile,s,rms,mx),","))
            @test isfinite(rms)
            if get(ENV,"CHECK_QUADRATIC","true")=="true" && profile==:quadratic && s==:matched
                @test mx < 5e-13
            end
        end
    end
    flush(io)
end
@testset "Nonlinear profiles on diagonal terrain" begin
    open(isempty(ARGS) ? joinpath(@__DIR__,"profiles.csv") : ARGS[1],"w") do io
        println(io,"map,n,stretch,profile,stencil,vector_rms,maximum")
        for f in (LinearDecay(), TwoLevelDecay(large_scale_height=6000.,small_scale_height=2500.)),
            stretch in (0.,0.5), n in (32,64,128)
            profile_case(io,f,n,stretch)
        end
    end
end
