using BiGSTARS
using MPI
import PetscWrap, SlepcWrap
using LinearAlgebra, Test

# Run once per selector because SLEPc reads the static options at initialization.
which = Symbol(only(ARGS))
prob = EVP(Domain(y=Fourier(24, [0, 2π])), variables=[:u], eigenvalue=:sigma)
prob[:c] = 1 + im
@equation prob sigma*u == c*dy(u)
cache = discretize(prob)
result = only(solve(cache; which=which, sigma_0=0.0, nev=3))
if MPI.Comm_rank(MPI.COMM_WORLD) == 0
    A, B = assemble(cache, 0.0)
    component = which in (:LR, :SR) ? real : imag
    largest = which in (:LR, :LI)
    ordered = sort(component.(eigvals(Matrix(A), Matrix(B))); rev=largest)
    @testset "extremal selector $which" begin
        @test result.converged
        @test length(result.history.attempts) == 1
        @test component.(result.eigenvalues[1:3]) ≈ ordered[1:3] rtol=1e-7
    end
end
