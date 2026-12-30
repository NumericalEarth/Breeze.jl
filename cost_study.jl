# Diagnostic experiment only. Run in a fresh Julia process. Specializes the two
# indicated Breeze methods for this serial CPU x-z benchmark, one grid at a time.
# The cached coefficients and factored wall operator are rebuilt for each mesh.
ENV["TERRAIN_MIS"]="true"
include("compare.jl")
using LinearAlgebra: Tridiagonal, lu, ldiv!
const CE = Breeze.CompressibleEquations
const mode = Ref(:original)
const wall_ns = Ref(UInt64(0))
const projections = Ref(0)
const coefficients = Ref{Array{Float64,3}}()
struct UnitRow
    row::Int
end
Base.getindex(a::UnitRow,i,j,k) = Float64(a.row==k)
function cache_geometry(g)
    n,_,nz = size(g)
    c = zeros(4,n,nz)
    for k=4:nz-2, i=1:n
        ip=mod1(i+1,n)
        vol=CE.Azᶜᶜᶠ(i,1,k,g)*(CE.terrain_center(i,1,k,g)-CE.terrain_center(i,1,k-1,g))
        for (t,r) in enumerate((k-1,k))
            c[2t-1,i,k]=CE.edge_flux(i,1,k,g,UnitRow(r),Val(:x),false)/vol
            c[2t,  i,k]=CE.edge_flux(ip,1,k,g,UnitRow(r),Val(:x),true)/vol
        end
    end
    return c
end
@inline function CE.adjoint_mass_flux(i,j,k,g::RectilinearGrid,u,v)
    if (mode[]===:cached || mode[]===:both) && 4<=k<=g.Nz-2 && 1<=i<=g.Nx
        c=coefficients[]
        ip=ifelse(i==g.Nx,1,i+1)
        @inbounds return c[1,i,k]*u[i,j,k-1] + c[2,i,k]*u[ip,j,k-1] +
                         c[3,i,k]*u[i,j,k] + c[4,i,k]*u[ip,j,k]
    end
    return invoke(CE.adjoint_mass_flux,Tuple{Any,Any,Any,Any,Any,Any},i,j,k,g,u,v)
end

# Border the cyclic tridiagonal system by a single row and column.
# Each row touches only its two neighbors, so three probes per row suffice.
function wall_factor(g)
    n=g.Nx
    z=zeros(n,1,1)
    diagonal=ones(n)
    lower=zeros(n)
    upper=zeros(n)
    for i=1:n
        for (j,a) in ((mod1(i-1,n),lower),(i,diagonal),(mod1(i+1,n),upper))
            z[j]=1
            a[i]+=CE.wall_map(i,1,g,z)
            z[j]=0
        end
    end
    T=lu(Tridiagonal(lower[2:n-1],diagonal[1:n-1],upper[1:n-2]))
    b=zeros(n-1)
    b[1],b[end]=lower[1],upper[n-1]
    ldiv!(T,b)
    complement=diagonal[n]-upper[n]*b[1]-lower[n]*b[end]
    return (; T, b, complement, left=upper[n], right=lower[n], x=zeros(n-1), z)
end
const factorization=Ref{Any}()
function solve_wall!(fac,g,d,u,v,f,args...)
    n=g.Nx
    (;T,b,complement,left,right,x,z)=fac
    rhs=CE.terrain_workspace(d).surface.rhs
    CE.launch!(CE.architecture(g),g,:xy,CE._wall_rhs!,rhs,g,u,v,f,args)
    @inbounds for i=1:n-1
        x[i]=rhs[i,1,1]
    end
    ldiv!(T,x)
    last=(rhs[n,1,1]-left*x[1]-right*x[end])/complement
    @inbounds for i=1:n-1
        z[i]=x[i]-b[i]*last
    end
    z[n]=last
    CE.launch!(CE.architecture(g),g,:xy,CE._apply_wall_projection!,u,v,g,z)
    return nothing
end
function CE.project_ground!(g,d::CE.AdjointPressureFluxDynamics,u,v,f,args...)
    t=time_ns()
    if mode[]===:direct || mode[]===:both
        solve_wall!(factorization[],g,d,u,v,f,args...)
    else
        invoke(CE.project_ground!,Tuple{Any,Any,Any,Any,Any,Vararg{Any}},g,d,u,v,f,args...)
    end
    wall_ns[]+=time_ns()-t
    projections[]+=1
    return nothing
end
function block!(m,s,dt,steps)
    mode[]=s
    wall_ns[]=0
    projections[]=0
    elapsed=@elapsed advance!(m,dt,steps)
    return 1000elapsed/steps,1e-6wall_ns[]/steps,projections[]/steps
end
function run_study(io,n;trials=10,steps=12)
    mode[]=:original
    names=(:default,:original,:direct,:cached,:both)
    models=Dict(s=>mountain_model(s===:default ? schemes.outside : schemes.matched,n) for s in names)
    g=models[:original].grid
    coefficients[]=cache_geometry(g)
    factorization[]=wall_factor(g)
    dt=0.2*64/n
    for s in names
        block!(models[s],s,dt,6)
    end
    GC.gc()
    println("Warmed ",n," × ",n÷2,". Surface terms ",CE.terrain_workspace(models[:original].dynamics).surface.terms)
    flush(stdout)
    times=Dict(s=>Float64[] for s in names)
    walls=Dict(s=>Float64[] for s in names)
    for trial=1:trials, s in circshift(collect(names),trial)
        total,wall,calls=block!(models[s],s,dt,steps)
        push!(times[s],total)
        push!(walls[s],wall)
        println(io,join((n,s,trial,total,wall,calls),","))
        flush(io)
    end
    for s in names
        m=models[s]
        orig=models[:original]
        fields(m)=(m.momentum.ρu,m.momentum.ρw,m.dynamics.pressure,m.dynamics.dry_density)
        errors=map((a,b)->maximum(abs,interior(a).-interior(b))/maximum(abs,interior(b)),fields(m),fields(orig))
        @printf("%3d %-9s %7.3f ms wall %.4f ms vs default %+5.1f%%   max norm relative differences %.3g %.3g %.3g %.3g\n",
            n,s,median(times[s]),median(walls[s]),100(median(times[s])/median(times[:default])-1),errors...)
        flush(stdout)
        @test all(isfinite,errors)
        s===:default || @test maximum(errors)<1e-9
    end
    mode[]=:original
end
if abspath(PROGRAM_FILE)==@__FILE__
@testset "Fixed geometry and direct wall solve on the periodic x-z ridge" begin
    open(isempty(ARGS) ? joinpath(@__DIR__,"cost_study.csv") : ARGS[1],"w") do io
        println(io,"nx,case,trial,ms,projection_ms,projection_calls")
        for n in (64,128)
            run_study(io,n)
        end
    end
end
end
