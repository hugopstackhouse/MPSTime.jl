using JLD2
using Distributed
using Statistics


@load "Data/italypower/datasets/ItalyPowerDemandOrig.jld2" X_train y_train X_test y_test

params = (
    eta=(1e-5,1), 
    d=(2,8), 
    chi_max=(15,30),
    nsweeps=(1,10)
,) 
nfolds = 5


e = copy(ENV)
e["OMP_NUM_THREADS"] = "1"
e["JULIA_NUM_THREADS"] = "1"

if nprocs() == 1
    addprocs(nfolds; env=e, exeflags="--heap-size-hint=2G", enable_threaded_blas=false)
end

@everywhere using MPSTime, Distributed


# The row permutation that make_stratified_cvfolds drew from tune's rng (Xoshiro(1), after the imputation windows) on
# Julia 1.11, and the Latin hypercube search grid drawn after it. This is hardcoded because julia's shuffle!/randperm! code is 
# not stable between releases
const TUNE_FOLD_PERM = [56, 2, 41, 49, 36, 38, 66, 3, 50, 33, 42, 44, 61, 64, 8, 34, 14, 40, 52, 63, 57, 39, 7, 22, 37, 62, 55, 48, 65, 53, 58, 1, 6, 35, 24, 29, 26, 30, 31, 17, 4, 18, 54, 43, 47, 16, 23, 11, 10, 12, 60, 67, 45, 27, 15, 51, 20, 19, 46, 25, 59, 28, 32, 13, 5, 21, 9]
const TUNE_GRID = [
    (chi_max = 15, d = 5, eta = 1.0e-5, nsweeps = 1),
    (chi_max = 22, d = 2, eta = 1.0, nsweeps = 5),
    (chi_max = 30, d = 8, eta = 0.0031622776601683794, nsweeps = 10),
]
tune_folds(Xs, ys, nfolds; rng) = MPSTime.MLJBase.train_test_pairs(MPSTime.MLJ.StratifiedCV(; nfolds=nfolds, shuffle=false), TUNE_FOLD_PERM, ys)

res, cache = tune(
    X_train, 
    y_train, 
    nfolds,
    params,
    MPSRandomSearch(TUNE_GRID),
    foldmethod=tune_folds,
    objective=ImputationLoss(), 
    opts0=MPSOptions(; verbosity=-5, log_level=-1, nsweeps=5, sigmoid_transform=false), 
    pms=[0.05, 0.9],
    abstol=1e-3, 
    maxiters=3,
    verbosity=-1,
    logspace_eta=true,
    distribute_folds=true
)

@test res.chi_max == 30 && res.d == 8 && isapprox(res.eta, 0.0031622776601683794) && res.nsweeps == 10
# @test isapprox(cache[values(res)], 0.13815086627287926) #TODO integer/precision arithmetic operations?