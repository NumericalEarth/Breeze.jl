using Statistics, Printf, Test
data = Dict{Tuple{Int,String,Int},Tuple{Float64,Float64}}()
for line in readlines(joinpath(@__DIR__, "cost_study.csv"))[2:end]
    nx, method, trial, cost, wall, calls = split(line, ',')
    data[(parse(Int,nx),method,parse(Int,trial))] = (parse(Float64,cost),parse(Float64,wall))
end
@assert length(data)==100
for n in (64,128)
    times(method) = [data[n,method,i][1] for i in 1:10]
    baseline = times("default")
    original = times("original")
    wall = [data[n,"original",i][2] for i in 1:10]
    @printf("%d × %d   ground share %.2f%%\n",n,n÷2,100median(wall ./ original))
    for method in ("original","direct","cached","both")
        change = 100 .* (times(method)./baseline .- 1)
        relative = 100 .* (times(method)./original .- 1)
        @printf("%-9s paired median vs default %+.2f%%, vs original %+.2f%%, vs default trials 1–4 %+.2f%% and 6–10 %+.2f%%\n",
            method,median(change),median(relative),median(change[1:4]),median(change[6:10]))
    end
end
