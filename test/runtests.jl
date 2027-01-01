using Test
using BiGSTARS
using SparseArrays
using LinearAlgebra
using FFTW

@testset "BiGSTARS.jl" begin
    include("test_ultraspherical.jl")
    include("test_fourier_coeff.jl")
    include("test_eig_solver.jl")
    include("test_mpi_prep.jl")
    include("test_transforms.jl")
    include("test_domain.jl")
    include("test_expr.jl")
    include("test_evp.jl")
    include("test_macros.jl")
    include("test_substitutions.jl")
    include("test_lowering.jl")
    include("test_k_separation.jl")
    include("test_boundary.jl")
    include("test_boundary_systems.jl")
    include("test_discretize.jl")
    include("test_integration.jl")
    include("test_rrbc.jl")
    include("test_coverage_gaps.jl")
    include("test_reconstruction_review.jl")
    include("test_dsl_review.jl")
    include("test_boundary_review.jl")
    include("test_pencil_correctness.jl")
    include("test_allocations.jl")
end
