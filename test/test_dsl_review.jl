using BiGSTARS
using LinearAlgebra
using Test

@testset "Linear equation assembly" begin
    domain = Domain(x=FourierTransformed(), z=Chebyshev(6, [-1, 1]))
    N = 6
    prob = EVP(domain; variables=[:u, :v], eigenvalue=:s)
    @equation prob u == dx(v)
    @equation prob s * (u + dx(v)) == v
    cache = discretize(prob)
    A, B = assemble(cache, 2.0)
    identity = Matrix{ComplexF64}(I, N, N)
    @test A[1:N, 1:N] ≈ -identity
    @test A[1:N, N+1:end] ≈ 2im * identity
    @test iszero(B[1:N, :])
    @test B[N+1:end, 1:N] ≈ identity
    @test B[N+1:end, N+1:end] ≈ 2im * identity

    local_cache = discretize(prob; row_range=(N, 2N))
    local_A, local_B = BiGSTARS.assemble_rows(local_cache, 2.0, N, 2N)
    @test local_A ≈ A[N+1:end, :]
    @test local_B ≈ B[N+1:end, :]

    p = EVP(domain; variables=[:u], eigenvalue=:s)
    @equation p s*u == 2 * (-(dx(u) + u))
    @test assemble(discretize(p), 2.0)[1] ≈ (-2-4im) * identity

    p = EVP(domain; variables=[:u], eigenvalue=:s)
    @substitution p square(A) = A * A
    @equation p s*u == square(dz(u))
    @test_throws ArgumentError discretize(p)

    p = EVP(domain; variables=[:u], eigenvalue=:s)
    @derive p v dz(dz(v)) = u
    @test_throws ArgumentError @derive_bc p v left(dx(v)) == 0
    @derive_bc p v right(dz(v)) == 0
    @test length(p.derived_vars[:v].bcs) == 1
end

@testset "Products of spatial coefficients" begin
    domain = Domain(z=Chebyshev(6, [-1, 1]))
    p = EVP(domain; variables=[:u], eigenvalue=:s)
    p[:F] = p[:G] = ones(6)
    @equation p s*u == F*G*u + dz(u)
    @bc p left(u) == 0
    q = EVP(domain; variables=[:u], eigenvalue=:s)
    @equation q s*u == u + dz(u)
    @bc q left(u) == 0
    @test assemble(discretize(p), 0.0)[1] ≈ assemble(discretize(q), 0.0)[1]

    p = EVP(domain; variables=[:u], eigenvalue=:s)
    p[:F] = gridpoints(domain, :z)
    p[:G] = ones(6)
    @equation p s*u == dz(u)*(F*G)
    @bc p left(u) == 0
    q = EVP(domain; variables=[:u], eigenvalue=:s)
    q[:F] = p[:F]
    @equation q s*u == F*dz(u)
    @bc q left(u) == 0
    @test assemble(discretize(p), 0.0)[1] ≈ assemble(discretize(q), 0.0)[1]
end
