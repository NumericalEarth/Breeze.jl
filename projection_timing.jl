# Fresh Julia process only. CPU x-z diagnostic, four nominal undamped MIS substeps.
# The skip case is a timing ablation and does not implement the physical boundary condition.
ENV["TERRAIN_MIS"]="true"
include("compare.jl")
const CE = Breeze.CompressibleEquations
const skip_projection = Ref(false)
const wall_time = Ref(UInt64(0))
const wall_count = Ref(0)
function CE.project_ground!(g, d::CE.AdjointPressureFluxDynamics, u, v, f, args...)
    skip_projection[] && return nothing
    t = time_ns()
    invoke(CE.project_ground!, Tuple{Any,Any,Any,Any,Any,Vararg{Any}}, g, d, u, v, f, args...)
    wall_time[] += time_ns() - t
    wall_count[] += 1
    return nothing
end

function time_block(m, skip, dt, steps)
    skip_projection[]=skip
    wall_time[]=0
    wall_count[]=0
    elapsed=@elapsed advance!(m,dt,steps)
    @assert all(isfinite,interior(m.velocities.w))
    return 1000elapsed/steps,1e-6wall_time[]/steps,wall_count[]/steps
end
function projection_timing(io,n; trials=9,steps=18)
    base=mountain_model(schemes.outside,n)
    adj=mountain_model(schemes.matched,n)
    no_wall=mountain_model(schemes.matched,n)
    k=CE.terrain_workspace(adj.dynamics).surface.terms
    dt=0.2*64/n
    models=(; default=base, adjoint=adj, bypass=no_wall)
    for key in keys(models)
        time_block(models[key],key==:bypass,dt,6)
    end
    GC.gc()
    println("Warmed up ",n," × ",n÷2,". Surface terms ",k)
    flush(stdout)
    results=Dict(s=>Float64[] for s in keys(models))
    cost=Float64[]
    for i=1:trials, key in circshift(collect(keys(models)),i)
        total,projection,calls=time_block(models[key],key==:bypass,dt,steps)
        @assert key == :adjoint ? calls>0 : calls==0
        push!(results[key],total)
        key==:adjoint && push!(cost,projection)
        println(io,join((n,key,i,total,projection,calls,k),","))
        flush(io)
    end
    a,b,c=map(key->median(results[key]),keys(models))
    @printf("N=%d default %.4f ms   full %.4f ms   bypass %.4f ms   direct projection %.4f ms   overhead %.2f%%   bypass vs default %.2f%%\n",
            n,a,b,c,median(cost),100(b/a-1),100(c/a-1))
    flush(stdout)
    skip_projection[]=false
end
open(isempty(ARGS) ? joinpath(@__DIR__,"projection_timing.csv") : ARGS[1],"w") do io
    println(io,"nx,case,trial,ms,projection_ms,projection_calls,terms")
    for n in (64,128)
        projection_timing(io,n)
    end
end
