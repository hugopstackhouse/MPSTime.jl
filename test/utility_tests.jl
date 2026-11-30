# Checks of the plumbing around training: optimiser options surviving the Options <-> MPSOptions round trip,
# the forecast metrics, and the printed summary tables.
using MPSTime, Random, Statistics, Test

const MT = MPSTime

@testset "bbopt round trip" begin
    for b in (:GD, :TSGO, :Optim, :OptimKit)
        @test MT.symbolic_bbopt(MT.model_bbopt(b)) == b
    end
    @test_throws ArgumentError MT.model_bbopt(:CGD)

    # the legacy trainer's external optimisers must survive the conversion back to MPSOptions in the TrainedMPS
    rng = Xoshiro(4)
    X = vcat(randn(rng, 10, 6) .- 1, randn(rng, 10, 6) .+ 1)
    y = vcat(zeros(Int, 10), ones(Int, 10))
    for b in (:Optim, :OptimKit)
        opts = MPSOptions(; d=3, chi_max=4, nsweeps=1, update_iters=2, bbopt=b, use_legacy_ITensor=true, verbosity=-10, log_level=0)
        # the line search on a problem this small warns about running out of evaluations
        tm, _, _ = Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
            fitMPS(X, y, opts)
        end
        @test tm.opts.bbopt == b
        @test length(classify(tm, X)) == length(y)
    end

    # the legacy KLD gradient when each class is trained as a separate problem
    opts = MPSOptions(; d=3, chi_max=4, nsweeps=1, train_classes_separately=true, use_legacy_ITensor=true, verbosity=-10, log_level=0)
    tm, _, _ = Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do # warns that classes aren't also encoded separately
        fitMPS(X, y, opts)
    end
    @test length(classify(tm, X)) == length(y)
end

@testset "Forecast metrics" begin
    forecast = [1.0, 2.0, 4.0, 3.0]
    actual = [1.5, 2.0, 3.0, 5.0]
    m = MT.compute_all_forecast_metrics(forecast, actual, false)
    @test m[:MSE] ≈ mean(abs2, forecast .- actual)
    @test m[:RMSE] ≈ sqrt(m[:MSE])
    @test m[:MAE] ≈ mean(abs, forecast .- actual)
    @test redirect_stdout(devnull) do
        MT.compute_all_forecast_metrics(forecast, actual, true) # the printed table
    end == m
end

@testset "Summary tables" begin
    rng = Xoshiro(6)
    X_train = vcat(randn(rng, 12, 8) .- 1, randn(rng, 12, 8) .+ 1)
    y_train = vcat(zeros(Int, 12), ones(Int, 12))
    X_test = vcat(randn(rng, 6, 8) .- 1, randn(rng, 6, 8) .+ 1)
    y_test = vcat(zeros(Int, 6), ones(Int, 6))
    nsweeps = 2

    opts = MPSOptions(; d=3, chi_max=4, nsweeps=nsweeps, verbosity=-10, log_level=1)
    tm, info, test_states = fitMPS(X_train, y_train, X_test, y_test, opts)

    io = IOBuffer()
    stats = get_training_summary(io, tm, test_states; print_stats=true)
    s = String(take!(io))
    @test occursin("Overlap Matrix", s) && occursin("Confusion Matrix", s)
    @test 0 <= stats[:test_acc] <= 1
    @test redirect_stdout(devnull) do
        get_training_summary(tm, test_states) # the io === nothing method
    end isa Dict

    sweep_summary(io, info)
    s = String(take!(io))
    @test occursin("After Sweep $nsweeps", s) && occursin("Train Accuracy", s)
    @test redirect_stdout(devnull) do
        sweep_summary(info) # the io === nothing method, which used to pass `nothing` through to pretty_table
    end === nothing

    # with nothing logged there is nothing to tabulate
    _, info_unlogged, _ = fitMPS(X_train, y_train, X_test, y_test, MPSOptions(; d=3, chi_max=4, nsweeps=1, verbosity=-10, log_level=0))
    @test_throws "No sweeps were logged" sweep_summary(io, info_unlogged)
end
