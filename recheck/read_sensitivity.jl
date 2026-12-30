function assemble()
    data=Dict{Tuple{String,Int,Float64,Int}, Vector{Float64}}()
    for ((name,dt),val) in pulses(true)
        data[(name,250,dt,4)] = val
    end
    for l in readlines(joinpath(@__DIR__,"sensitivity.csv"))[2:end]
        s,h,dt,n,t,e=split(l,',')
        key=(s,parse(Int,h),parse(Float64,dt),parse(Int,n))
        push!(get!(data,key,Float64[]),100parse(Float64,e))
    end
    @assert all(length(v)==(dt==2 ? 61 : 121) for ((_,_,dt,_),v) in data)
    data
end
data=assemble()
