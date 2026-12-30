# A direct bilinear-form check. Use the updated Breeze operators with
# independent random pressure and momentum, including the ground velocity.
include("grids.jl")
using Random
using Oceananigans.Operators: Vᶠᶜᶜ, Vᶜᶠᶜ, Vᶜᶜᶠ, Azᶜᶜᶠ, ∂zᶜᶜᶠ, divᶜᶜᶜ
using Breeze.TerrainFollowingDiscretization: build_terrain_metrics
const CE = Breeze.CompressibleEquations
scalar(i,j,k,g,p) = p[i,j,k]
function work(case, map, g=make_test_grid(case, map); tolerance=1e-13, project! = CE.project_ground!)
    rng = Xoshiro(1027)
    nx, ny, nz = size(g)
    cells = CartesianIndices((nx,ny,nz))
    metrics = build_terrain_metrics(g, AdjointPressureFlux())
    dynamics = CompressibleDynamics(ExplicitTimeStepping(); terrain_discretization=AdjointPressureFlux())
    d = (; terrain_metrics=CE.prepare_terrain_metrics(metrics,dynamics,g,0.))
    p = CenterField(g)
    u,v,w = XFaceField(g),YFaceField(g),ZFaceField(g)
    Gu,Gv,Gw = XFaceField(g),YFaceField(g),ZFaceField(g)
    relative = ZFaceField(g)
    for i in cells
        a,b,k = Tuple(i)
        p[i] = randn(rng)
        u[i] = CE.skip_edge(a,b,g,Val(:x)) ? 0. : randn(rng)
        v[i] = CE.skip_edge(a,b,g,Val(:y)) ? 0. : randn(rng)
        w[i] = k==1 ? 0. : randn(rng)
    end
    fill_halo_regions!((p,u,v,w))
    for i in cells
        a,b,k = Tuple(i)
        Gu[i] = -CE.adjoint_pressure_gradient(a,b,k,g,Val(:x),nothing,scalar,p)
        Gv[i] = -CE.adjoint_pressure_gradient(a,b,k,g,Val(:y),nothing,scalar,p)
        Gw[i] = k==1 ? 0. : -∂zᶜᶜᶠ(a,b,k,g,p)
        slope = CE.adjoint_mass_flux(a,b,k,g,u,v)
        k==1 && (w[i]=slope)
        relative[i] = w[i]-slope
    end
    project!(g,d,Gu,Gv,CE.wall_tendency,Gw)
    W = P = scale = 0.
    for i in cells
        a,b,k = Tuple(i)
        uwork = Vᶠᶜᶜ(a,b,k,g)*u[i]*Gu[i]
        vwork = Vᶜᶠᶜ(a,b,k,g)*v[i]*Gv[i]
        wwork = if k==1
            Azᶜᶜᶠ(a,b,k,g)*CE.wall_depth(a,b,g)*w[i]*CE.adjoint_mass_flux(a,b,1,g,Gu,Gv)
        else
            Vᶜᶜᶠ(a,b,k,g)*w[i]*Gw[i]
        end
        pwork = -Vᶜᶜᶜ(a,b,k,g)*p[i]*divᶜᶜᶜ(a,b,k,g,u,v,relative)
        W += uwork+vwork+wwork
        P += pwork
        scale += abs(uwork)+abs(vwork)+abs(wwork)+abs(pwork)
    end
    ratio = abs(W+P)/scale
    @printf("%-10s %-14s normalised defect %.4e, surface terms %d\n",case,nameof(typeof(map)),ratio,
            CE.terrain_workspace(d).surface.terms)
    flush(stdout)
    @test ratio < tolerance
end
if abspath(PROGRAM_FILE) == @__FILE__
@testset "Projected pressure work across grids" begin
    for c in (:xz,:yz,:periodic,:box,:region,:sphere,:rotated), form in (LinearDecay(),TwoLevelDecay(large_scale_height=2800.,small_scale_height=1200.))
        work(c,form)
    end
end
end
