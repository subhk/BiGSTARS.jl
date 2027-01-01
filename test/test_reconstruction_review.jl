@testset "Postprocessing agrees on inputs and field arithmetic" begin
    d = Domain(x=FourierTransformed(), y=Fourier(4, [0,2π]))
    p = EVP(d, variables=[:u], eigenvalue=:s)
    @equation p s*u == +u
    c = discretize(p)
    x = ones(4)
    @compute_setup c x 0
    @compute field = +u
    @test field == x == first(assemble(c, 0))*x
    extract = fields -> fields[:u]
    @test evaluate_field(c, p, x, 0, extract) == x
    @test evaluate_field(extract, c, p, x, 0.0) == x
    @test evaluate_field(c, p, x, 0.0) do fields
        fields[:u] == x
    end
    for bad in (ones(3), ones(7))
        @test_throws DimensionMismatch @compute_setup c bad 0
        @test_throws DimensionMismatch reconstruct_all(c, p, bad, 0)
        @test_throws DimensionMismatch evaluate_field(c, p, bad, 0, extract)
    end
    @compute_setup c x 1e200
    @test_throws ArgumentError @compute overflow = dx(dx(u))
    @test_throws ArgumentError reconstruct_all(c, p, [1.,2.,3.,Inf], 0)
end

@testset "Shared reconstruction memo stays bounded" begin
    n = 64
    d = Domain(x=FourierTransformed(), y=Fourier(n, [0,2π]))
    p = EVP(d, variables=[:u], eigenvalue=:s)
    @derive p v v - dx(dx(v)) = u
    @equation p s*u == v
    # No owned row uses v. This exercises lazy RHS construction too.
    c = discretize(p; augment_derived=false, row_range=(0,0))
    x = ones(n)
    @test isempty(c.reconstruct_memo.rhs)
    jobs = map(repeat(1:16, 2)) do k
        Threads.@spawn reconstruct(c, p, x, k, :v) ≈ x ./ (1 + k^2)
    end
    @test all(fetch.(jobs))
    @test length(c.reconstruct_memo.rhs) == 1
    @test length(c.reconstruct_memo.Hk) <= 8
    @test_throws DimensionMismatch reconstruct(c, p, ones(n+1), 0, :v)
end

@testset "Derived elimination and field reconstruction" begin
    domain = Domain(z=Chebyshev(8, [-1.0, 1.0]))
    p = EVP(domain; variables=[:u], eigenvalue=:s)
    @derive p v dz(dz(v)) = u
    @derive_bc p v left(v) == 0
    @derive_bc p v right(v) == 0
    @equation p s*u == dz(u) + v
    @bc p right(u) == 0
    cache = discretize(p; augment_derived=false)

    # Constant forcing gives v = (z² - 1)/2, even if the discarded tau
    # coefficients of the forcing are nonzero.
    forcing = zeros(ComplexF64, 8)
    forcing[[1, 7, 8]] .= 1
    expected = zeros(ComplexF64, 8)
    expected[[1, 3]] = [-0.25, 0.25]
    @test reconstruct(cache, p, forcing, 0.0, :v) ≈ expected
    A, B = assemble(cache, 0.0)
    @test A[end, :] ≈ ones(8)
    @test iszero(B[end, :])
    for restricted in (cache, discretize(p; augment_derived=false, row_range=(6,8)))
        Ar, Br = BiGSTARS.assemble_rows(restricted, 0.0, 6, 8)
        @test Ar ≈ A[7:8, :]
        @test Br ≈ B[7:8, :]
    end

    # Small determinant of a well-conditioned Fourier block.
    mixed = Domain(y=Fourier(4, [0.0, 2π]), z=Chebyshev(8, [-1.0,1.0]))
    q = EVP(mixed; variables=[:u], eigenvalue=:s)
    @derive q v 0.01*v = u
    @equation q s*u == v
    q[:U] = gridpoints(mixed, :z)
    cq = discretize(q; augment_derived=false)
    coeffs = zeros(ComplexF64, 32)
    coeffs[1:8:end] .= 1
    @test reconstruct(cq, q, coeffs, 0.0, :v) ≈ 100 .* coeffs

    # A later EVP with different variables must not change the interpretation
    # of an eigenvector, including when the cache has been row-restricted.
    EVP(mixed; variables=[:another_field], eigenvalue=:sigma)
    for c in (cq, BiGSTARS.restrict_cache_rows(cq, 0, 16))
        @compute_setup c coeffs 0.0
        @compute field = U*u
        expected_field = zeros(ComplexF64, 32)
        expected_field[2:8:end] .= 1
        @test field ≈ expected_field
    end
end

@testset "Fourier physical-space transforms" begin
    @test to_physical([0.,1.,0.,0.], :fourier) ≈ [1, im, -1, -im]
    @test to_physical([0.,0.5,0.,0.5], :fourier) isa Vector{Float64}
    d = Domain(y=Fourier(4, [0.,2π]))
    nyquist = ComplexF64[1,-1,1,-1]
    @test differentiate(nyquist, d, :y) ≈ -2im .* nyquist
end
