using JLD2
using Random

# ecg200 dataset
@load "Data/ecg200/datasets/ecg200.jld2" X_train y_train X_test y_test

# opts = MPSOptions(verbosity=3, log_level=0, dtype=BigFloat, nsweeps=3)
# setprecision(60)
# mps, info, test_states = fitMPS(X_train, y_train, X_test, y_test, opts)
# saved with ITensors v0.6, where MPS lived at ITensors.ITensorMPS.MPS
mps, info, test_states = jldopen("Data/ecg200/mps_saves/60_prec_ecg.jld2", "r"; typemap=Dict("ITensors.ITensorMPS.MPS" => MPSTime.ITensorMPS.MPS)) do f
    f["mps"], f["info"], f["test_states"]
end


imp = init_imputation_problem(mps, X_test, y_test; verbosity=-10);
imp_rtol = 0.0001;

# median test
class = 1
pm = 0.8 # 80% missing data
instance_idx = 20 # time series instance in test set
_, impute_sites_pm80 = mar(X_test[instance_idx, :], pm; rng=Xoshiro(123)) # simulate MAR mechanism
method = :median

_,_,_, stats_pm80, plots_pm80 = MPS_impute(
    imp,
    class, 
    instance_idx, 
    impute_sites_pm80, 
    method; 
    NN_baseline=true, # whether to also do a baseline imputation using 1-NN
    plot_fits=true, # whether to plot the fits
)

# we don't want to be _that_ precise here becase the fperror can really add up depending on what architecture this is running on
@test isapprox(stats_pm80[1][:MAPE], 0.3803551671899099; rtol=imp_rtol)
@test isapprox(stats_pm80[1][:NN_MAPE], 0.5319691385738694; rtol=imp_rtol)

imp_methods = [:median, :mean, :mode, :ITS, :kNearestNeighbour]

# For each method and class: 10 test instances, and the 20% missing block imputed in each. These were drawn on Julia 1.11
# from Xoshiro(1), as randperm(rng, n_class)[1:10] then mar(X_test[idx, :], 0.2; rng=rng) per instance. This is hardcoded because 
# julia's shuffle!/randperm! code is not stable between releases
const IMPUTATION_CASES = Dict(
    (:median, 0) => [27 => 9:27, 3 => 5:23, 5 => 76:94, 14 => 22:40, 32 => 49:67, 25 => 54:72, 23 => 7:25, 9 => 44:62, 16 => 11:29, 35 => 43:61],
    (:median, 1) => [45 => 31:49, 51 => 63:81, 11 => 8:26, 23 => 73:91, 15 => 57:75, 7 => 63:81, 64 => 9:27, 25 => 34:52, 9 => 29:47, 42 => 15:33],
    (:mean, 0) => [11 => 54:72, 4 => 77:95, 28 => 56:74, 5 => 54:72, 34 => 72:90, 3 => 25:43, 14 => 63:81, 31 => 47:65, 20 => 69:87, 27 => 74:92],
    (:mean, 1) => [31 => 64:82, 63 => 34:52, 3 => 49:67, 19 => 31:49, 46 => 54:72, 22 => 58:76, 62 => 13:31, 36 => 25:43, 12 => 67:85, 37 => 47:65],
    (:mode, 0) => [23 => 12:30, 32 => 60:78, 26 => 71:89, 29 => 10:28, 1 => 14:32, 28 => 19:37, 16 => 33:51, 33 => 38:56, 7 => 22:40, 12 => 60:78],
    (:mode, 1) => [4 => 40:58, 11 => 52:70, 46 => 65:83, 48 => 15:33, 62 => 13:31, 2 => 2:20, 16 => 13:31, 17 => 62:80, 22 => 43:61, 20 => 9:27],
    (:ITS, 0) => [34 => 57:75, 26 => 77:95, 22 => 47:65, 32 => 23:41, 7 => 39:57, 28 => 7:25, 36 => 46:64, 17 => 27:45, 25 => 58:76, 9 => 50:68],
    (:ITS, 1) => [7 => 14:32, 9 => 69:87, 60 => 47:65, 34 => 70:88, 48 => 11:29, 17 => 59:77, 22 => 77:95, 33 => 18:36, 30 => 21:39, 39 => 57:75],
    (:kNearestNeighbour, 0) => [21 => 43:61, 36 => 14:32, 16 => 11:29, 25 => 33:51, 2 => 66:84, 30 => 39:57, 20 => 57:75, 32 => 69:87, 35 => 65:83, 28 => 71:89],
    (:kNearestNeighbour, 1) => [13 => 62:80, 38 => 54:72, 37 => 7:25, 53 => 67:85, 41 => 40:58, 4 => 60:78, 23 => 40:58, 28 => 28:46, 29 => 1:19, 25 => 12:30],
)

# Regenerated (2026-10) after fixing the conditional pdf, which had used phi' rho^2 phi instead of phi' rho phi.
# These are regression values only: the conditional pdf itself is checked against a brute-force calculation in maths_tests.jl
expected_maes = [
    0.36484061559391767 0.21883743245417991;
    0.18139786370715366 0.18636482780540356;
    0.38781967691078967 0.3684756404848243;
    0.7920556985373146 0.8910711448288063;
    0.3877101919863158 0.21200273303315784;
]
# maes BigFloat-256
# 5×2 Matrix{Float64}:
#  0.347927  0.21203
#  0.17893   0.196088
#  0.35399   0.351822
#  0.738057  0.857018
#  0.38771   0.212003

# cluster version
# maes BigFloat-256
# 5×2 Matrix{Float64}:
#  0.347927  0.21203
#  0.17893   0.196088
#  0.35399   0.351822
#  0.738057  0.857018
#  0.38771   0.212003

maes = Matrix{Float64}(undef, size(expected_maes)...)
for (i, method) in enumerate(imp_methods)
    # println("method = $(string(method))")
   
    for (ci, class) in enumerate([0,1])
        # println("class = $class")
        if method == :mean && class == 1
            # println("Expecting exactly one warning:")
        end
        cases = IMPUTATION_CASES[(method, class)]
        mae = 0.
        for (instance_idx, impute_sites_pm20) in cases
            # println("idx=$(instance_idx)")
            _, _, _, stats_pm20, plots_pm20 = MPS_impute(
                imp,
                class, 
                instance_idx, 
                collect(impute_sites_pm20), 
                method; 
                NN_baseline=false, # whether to also do a baseline imputation using 1-NNI
                plot_fits=false, # whether to plot the fits
            )
            mae += stats_pm20[1][:MAE]
        end
        #@show mae/length(idxs)
        maes[i,ci] = mae / length(cases)
        @test isapprox(expected_maes[i, ci], maes[i,ci]; rtol=imp_rtol)
    end
end
