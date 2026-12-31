include("grid.jl")
using Oceananigans.Operators: ℑxᶠᵃᵃ, ℑyᵃᶠᵃ, div_xyᶜᶜᶜ
include("fields.jl")
const terms = (:ke,:vorticity,:divergence,:advection,:coriolis,:pressure,:total,:continuity,:split,:velocity_advection,:velocity_total)
include("centers.jl")
function discrete(i,j,g,x,s,U,M,d,f)
    k = 5
    u,v,w = U
    vi = s.velocity_form.horizontal
    args = (i,j,k,g)
    flux = x ? AM.x_momentum_flux_divergence : AM.y_momentum_flux_divergence
    bernoulli = x ? BA.bernoulli_head_U : BA.bernoulli_head_V
    metric = x ? BA.U_dot_∇u_metric : BA.U_dot_∇v_metric
    vort = x ? BA.vorticity_U : BA.vorticity_V
    divterm = x ? BA.x_divergence_and_vertical : BA.y_divergence_and_vertical
    cor = x ? x_f_cross_U : y_f_cross_U
    grad = x ? AM.x_pressure_gradient : AM.y_pressure_gradient
    advection = flux(args...,s,M,U,d)
    ke = bernoulli(args...,vi,u,v)+metric(args...,vi,U,U)
    ζ = vort(args...,s.vorticity_flux,vi,u,v,u,v,d.dry_density)
    divergence = divterm(args...,vi,s.velocity_form.scheme,s.time_discretization,s.divergence_split,
                         u,v,w,d.dry_density,u,v,w)
    @assert advection == ke+ζ+divergence
    coriolis = cor(args...,f,M)
    pressure = grad(args...,d)
    interp = x ? ℑxᶠᵃᵃ : ℑyᵃᶠᵃ
    conversion = (x ? u : v)[i,j,k]*interp(args...,div_xyᶜᶜᶜ,u,v)
    return SVector(ke,ζ,divergence,advection,coriolis,pressure,advection+coriolis+pressure,
                   conversion,divergence-conversion,advection-conversion,advection-conversion+coriolis+pressure)
end

mutable struct Stats
    weight::Float64
    squared::Float64
    peak::Float64
    where_peak::NTuple{4,Int}
    n::Int
end
Stats() = Stats(0,0,-1,(0,0,0,0),0)
function record!(s,δ,w,location)
    s.weight += w
    s.squared += w*δ^2
    s.n += 1
    if abs(δ)>s.peak
        s.peak = abs(δ)
        s.where_peak = location
    end
end

function panel!(stats,residuals,g,panel,case,scheme,state,f)
    n = g.Nx
    radius = Float64(g.radius)
    Ω = Float64(f.rotation_rate)
    s = materialize_advection(scheme,g)
    for x in (true,false), j in 1:n, i in 1:n
        r,e = face(g,i,j,x)
        base = exact(case,r,e,radius,Ω)
        ref = SVector(base...,0.0,0.0,base[4],base[7])
        values = discrete(i,j,g,x,s,state...,f)
        @assert all(isfinite,values)
        residuals[i,j,x ? 1 : 2,panel] = values-ref
        dx = i-1+(!x)*0.5
        dy = j-1+x*0.5
        dx = min(dx,n-(i-1+(!x)*0.5))
        dy = min(dy,n-(j-1+x*0.5))
        region = max(dx,dy)<4 ? 2 : min(dx,dy)<4 ? 3 : 4
        area = x ? g.Azᶠᶜᵃ[i,j] : g.Azᶜᶠᵃ[i,j]
        for t in eachindex(terms), zone in (1,region)
            record!(stats[t,zone],values[t]-ref[t],area,(panel,i,j,x ? 1 : 2))
        end
    end
end

function run(N,FT,io)
    println("Building ",N," ",FT); flush(stdout)
    g = cube(N,FT)
    f = SphericalCoriolis(FT)
    for case in (:tilt,:rh4)
        println("Initializing ",case); flush(stdout)
        fields = initialize(g,Val(case),Float64(f.rotation_rate))
        for (name,s) in pairs(schemes(FT))
            println("C",N," ",FT," ",case," ",name," ",summary(s.divergence_split)," ",summary(s.velocity_form.horizontal.upwinding.cross_scheme))
            flush(stdout)
            stats = [Stats() for t in terms, zone in 1:8]
            residuals = Array{SVector{11,Float64}}(undef,N,N,2,6)
            for panel in 1:6
                panel!(stats,residuals,getregion(g,panel),panel,Val(case),s,state(fields,panel,FT),f)
            end
            centered!(stats,residuals,g)
            @test stats[1,1].n == 12N^2
            @test all(q->q.weight>0 && isfinite(q.squared),stats)
            for (t,term) in enumerate(terms), (z,zone) in enumerate((:global,:corner,:edge,:interior,:center_global,:center_corner,:center_edge,:center_interior))
                q = stats[t,z]
                println(io,join((N,FT,case,name,zone,term,q.n,sqrt(q.squared/q.weight),q.peak,q.where_peak...),","))
            end
            flush(io)
        end
    end
end
@testset "Breeze horizontal momentum" begin
    open(ARGS[1],"w") do io
        println(io,"N,precision,case,scheme,region,term,faces,rms,peak,panel,i,j,component")
        for N in parse.(Int,ARGS[2:end]), FT in (N==450 ? (Float32,) : (Float32,Float64))
            run(N,FT,io)
        end
    end
end
