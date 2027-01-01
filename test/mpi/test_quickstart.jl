# Run the actual documentation example. A converged eigenpair can still be
# on a different branch when the shift is too close to a neutral mode.
using Test, LinearAlgebra
include("check_shutdown.jl")

page = joinpath(@__DIR__, "..", "..", "docs", "src", "index.md")
section = split(read(page, String), "## Quick Start"; limit=2)[2]
example = match(r"```julia\n(.*?)```"s, section)
isnothing(example) && error("Missing Quick Start example in $page")
include_string(Main, example[1], page)

# A solve can succeed even if PETSc has removed Julia's GC signal handler.
# On Linux, bit 10 of SigCgt indicates a handler for SIGSEGV (signal 11).
if Sys.islinux() && isfile("/proc/self/status")
    caught = only(filter(startswith("SigCgt:"), readlines("/proc/self/status")))
    @test !iszero(parse(UInt64, last(split(caught)); base=16) & (UInt64(1) << 10))
end

if MPI.Comm_rank(MPI.COMM_WORLD) == 0
    @testset "Quick Start follows the y-independent Eady branch" begin
        @test length(results) == length(k_values) == 2
        for (k, result) in zip(k_values, results)
            @test result.converged
            result.converged || continue
            μ = k / 2
            growth = sqrt((coth(μ) - μ) * (μ - tanh(μ)))
            @test first(result.eigenvalues) ≈ growth atol=1e-5
            x = view(result.eigenvectors, :, 1)
            # The first Fourier block contains the y-independent coefficients.
            @test norm(view(x, 1:domain.coords[:z].N)) ≈ norm(x) rtol=1e-6
        end
    end
end
