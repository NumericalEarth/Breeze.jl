# Apply the actual raw horizontal pressure operator before the ground constraint.
# p(z) has no true horizontal pressure gradient. No reference subtraction.
include(joinpath(@__DIR__,"..","compare.jl"))
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Breeze.CompressibleEquations: terrain_x_gradient, adjoint_model_pressure_gradient
using Breeze.TerrainFollowingDiscretization: TwoLevelDecay
gx(st,i,k,g,p) = terrain_x_gradient(i,1,k,g,st,p)
gx(::AdjointPressureFlux,i,k,g,p) = adjoint_model_pressure_gradient(i,1,k,g,(; pressure=p,reference_state=nothing),Val(:x))
function evaluate(io, formulation, L, n, amp=100.)
    # Sine samples at x cell centers retain the full two-cell oscillation.
    dx=32000/n
    z=TerrainFollowingVerticalDiscretization(collect(range(0.,16000.,length=n÷2+1)); formulation)
    g=RectilinearGrid(CPU();size=(n,n÷2),halo=(4,4),x=(0.,32000.),z,topology=(Periodic,Flat,Bounded))
    materialize_terrain!(g,x->500 + amp*sinpi(2x/L))
    p=CenterField(g)
    for (profile,f) in ((:linear,(x,z)->z),(:exponential,(x,z)->8000exp(-z/8000)))
        set!(p,f)
        fill_halo_regions!(p)
        for (name,st) in pairs(schemes)
            G = [gx(st,i,k,g,p) for i=1:n, k=1:n÷2]
            mx = maximum(abs,G)
            mid = maximum(abs,G[:,2:end-1])
            rms = sqrt(mean(abs2,G))
            println(io,join((nameof(typeof(formulation)),profile,L,n,L/dx,name,mx,mid,rms),","))
            @test isfinite(mx)
            if profile == :linear && name == :matched
                @test mx < 2e-12
            end
            @printf("%15s %-12s λ/dx=%2d n=%3d %-8s max %.4e   interior %.4e   rms %.4e\n",
                nameof(typeof(formulation)),profile,L/dx,n,name,mx,mid,rms)
        end
    end
    flush(io);flush(stdout)
end
@testset "Horizontally uniform pressure profiles" begin
    open(joinpath(@__DIR__,"gradient.csv"),"w") do io
        println(io,"map,profile,wavelength,n,points_per_wavelength,stencil,max,interior_max,rms")
        for f in (LinearDecay(), TwoLevelDecay(large_scale_height=6000.,small_scale_height=2500.))
            for L in (1000,2000,4000,8000,16000)
                evaluate(io,f,L,64)
            end
            for n in (128,256)
                evaluate(io,f,4000,n)
            end
        end
    end
end
