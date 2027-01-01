using Test
include(joinpath(@__DIR__, "..", "examples", "rRBC_check.jl"))

@testset "Rotating convection reference check" begin
    k = 1e-6
    mode = (; converged=true, eigenvalues=ComplexF64[191, 189.7 + 1e-10im, 12 + im, -2])
    result = check_rRBC(mode, k)
    @test result.Ra_numerical == result.Ra_theory == 189.7
    @test iszero(result.relative_error)
    @test result.physical == [189.7 + 1e-10im, 191]
    @test first(mode.eigenvalues) == 191
    @test check_rRBC((; mode..., eigenvalues=[100.99]), k, 100.0).relative_error ≈ 0.0099
    @test_throws "Critical Rayleigh number disagrees" check_rRBC((; mode..., eigenvalues=[101.0]), k, 100.0)
    @test_throws "Critical Rayleigh number disagrees" check_rRBC(mode, k, 100.0)
    @test_throws "No converged" check_rRBC((; mode..., converged=false), k)
    rejected = (; converged=true, eigenvalues=ComplexF64[NaN, Inf, 0, -1, 189.7 + im])
    @test_throws "No positive real" check_rRBC(rejected, k)
end
