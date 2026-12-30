# Check an analytic factorization of the four interior coefficients on the
# benchmark's uniform reference mesh and LinearDecay map. No runtime claim.
include("cost_study.jl")
@testset "Separable LinearDecay interior weights" begin
    for n in (64,128)
        g=terrain_grid(n, x->250exp(-(x/4000)^2)*cospi(x/4000)^2)
        c=cache_geometry(g)
        nz=g.Nz
        dx=32000/n
        h=[CE.terrain_face(i,1,1,g) for i=1:n]
        J=1 .- h./16000
        horizontal(i,e)=begin
            l=mod1(e-1,n)
            (h[e]-h[l])/(2dx) * ((J[e]+J[l])/2)/J[i]
        end
        left=[horizontal(i,i) for i=1:n]
        right=[horizontal(i,mod1(i+1,n)) for i=1:n]
        vertical=[(1-(k-0.5)/nz)/2 for k=1:nz]
        reconstructed=zeros(size(c))
        for i=1:n, k=4:nz-2
            reconstructed[:,i,k].=(left[i]*vertical[k-1],right[i]*vertical[k-1],
                                   left[i]*vertical[k],right[i]*vertical[k])
        end
        err=maximum(abs,c-reconstructed)
        @printf("n=%d full %d entries, factored %d entries, max absolute difference %.4g, max coefficient %.5g\n",n,length(c),2n+nz,err,maximum(abs,c))
        @test err < 1e-13
    end
end
