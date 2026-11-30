function make_grid(
    rng::AbstractRNG,
    grid_type::Symbol, 
    lb::AbstractVector{N}, 
    ub::AbstractVector{N}, 
    is_disc::AbstractVector{Bool},
    types::AbstractVector{<:Type}, 
    maxiters::Integer;
    maxrerolls::Integer=100
    ) where N <: Number


    if grid_type == :UniformRandom
        # check that number of samples is less than exhuastive search
        samps = Vector{<:Vector{N}}(undef, maxiters)
        for i in 1:maxiters
            nrolls = 1
            success = false
            samp = Vector{N}(undef, length(lb))

            while ~success && nrolls <= maxrerolls
                for j in eachindex(samp)
                    if is_disc[j]
                        samp[j] = sample(rng, lb[j]:ub[j])
                    else 
                        samp[j] = (ub[j] - lb[j]) * rand(rng) + lb[j]
                    end
                end
                if samp in samps[1:i-1]
                    nrolls += 1
                else
                    success = true
                end
            end
            if ~success
                @warn "Skipped sample $i/$maxiters as it wasn't unique after $maxrerolls attempts"
            else
                samps[i] = samp
            end
        end
        
        return samps

    elseif grid_type == :LatinHypercube
        dims = Vector{LHS.LHCDimension}(undef, length(lb))
        for i in eachindex(lb)
            if is_disc[i]
                dims[i] = LHS.Categorical(round(Int, ub[i] - lb[i] + 1))
            else
                dims[i] = LHS.Continuous()
            end
        end
        LHC = LHS.randomLHC(rng, maxiters, dims)

        LHCs = LHS.scaleLHC(LHC, map(tuple, lb, ub))

        return collect(eachrow(LHCs))

    elseif grid_type == :Exhaustive
        if all(is_disc)
            return reduce(vcat, Iterators.product(map(range, lb, ub)...))
        else
            throw(ArgumentError("All hyperparameters must be discrete if using the :Exhaustive search method"))
        end

    else
        throw(ArgumentError("Unknown sampling type, expected :LatinHypercube, :UniformRandom, or :Exhaustive")
)
    end
end

"""Map the points of an explicit MPSRandomSearch grid (in the units of `params`) to tune's internal search coordinates, the inverse of safe_paramlist."""
function grid_to_search_space(grid::AbstractVector{<:NamedTuple}, fields::AbstractVector{Symbol}, value_map::AbstractVector, logspace_eta::Bool, T::Type{<:Number})
    return map(grid) do point
        if Set(keys(point)) != Set(fields)
            throw(ArgumentError("Grid point $point must set exactly the tuned hyperparameters $(Tuple(fields))"))
        end
        x = Vector{T}(undef, length(fields))
        for (i, field) in enumerate(fields)
            v = point[field]
            if !isempty(value_map[i])
                idx = findfirst(==(v), value_map[i])
                isnothing(idx) && throw(ArgumentError("Grid point sets $field=$v, which is not one of the values given for $field in params"))
                x[i] = idx
            elseif logspace_eta && field == :eta
                x[i] = log10(v)
            else
                x[i] = v
            end
        end
        x
    end
end

function make_shorter_benchmark(fields::AbstractVector{Symbol})
    # An approximate measure of which benchmark will take longest based on chi_max * d
    chi_or_d = findall(name -> name == :chi_max || name == :d, fields)

    if isempty(chi_or_d)

        return (_,__) -> false

    else
        function shorter_benchmark(b1::AbstractVector, b2::AbstractVector)
            return prod(b1[chi_or_d]) < prod(b2[chi_or_d])
        end

        return shorter_benchmark
    end
end

function grid_search(
    rng::AbstractRNG,
    objective::Function, 
    method::MPSRandomSearch, 
    lb::AbstractVector{<:Number}, 
    ub::AbstractVector{<:Number}, 
    is_disc::AbstractVector{Bool},
    types::AbstractVector{Type}, 
    fields::AbstractVector{Symbol},
    maxiters::Integer,
    distribute_iters::Bool=true;
    maxrerolls::Integer=100,
    trials::Union{Nothing, AbstractVector}=nothing,
    )

    trials = isnothing(trials) ? make_grid(rng, method.sampling, lb, ub, is_disc, types, maxiters; maxrerolls=maxrerolls) : copy(trials)

    # sort grid so that slow evaluations run first - efficiency increase for distribute_iters
    less_than =  make_shorter_benchmark(fields)
    sort!(trials, lt=less_than, rev=true)


    losses = Vector{Float64}(undef, length(trials))
    min_ind = -1
    min_loss = Inf64
    
    if distribute_iters
        losses .= pmap(objective, trials)
        min_ind = argmin(losses)
    else
        for i in eachindex(trials)
            losses[i] = objective(trials[i])
            if losses[i] < min_loss
                min_loss = losses[i]
                min_ind = i
            end
        end
    end

    return trials[min_ind]
end