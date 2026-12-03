using BiGSTARS, LinearAlgebra, Test

@testset "Boundary residuals and Fourier layout" begin
    z_basis = Chebyshev(8, [-1.0, 1.0])
    y_basis = Fourier(4, [0.0, 2π])

    @testset "Dynamic boundary eigenvalue" begin
        d = Domain(z=z_basis)
        p = EVP(d, variables=[:u], eigenvalue=:s)
        @equation p s*u == 2*u
        @bc p right(s*u + u) == 0
        A, B = assemble(discretize(p), 0.0)
        @test sort(real.(eigvals(Matrix(A), Matrix(B)))) ≈ [-1; fill(2, 7)]
    end

    @testset "Boundary derivative of a variable-coefficient flux" begin
        d = Domain(z=z_basis)
        p = EVP(d, variables=[:u], eigenvalue=:s)
        z = gridpoints(d, :z)
        p[:f] = 2 .+ z.^2
        @equation p s*u == dz(dz(u))
        @bc p left(dz(f*u)) == 0
        @bc p right(dz(dz(u*f))) == 0
        A, _ = assemble(discretize(p), 0.0)
        # Exact product rules apply to every Chebyshev column, including T7.
        trace(side, n) = BiGSTARS.chebyshev_boundary_row(side, n, 8)
        @test Vector(A[end,:]) ≈ -2*trace(:left, 0) + 3*trace(:left, 1)
        @test Vector(A[end-1,:]) ≈ 2*trace(:right, 0) + 4*trace(:right, 1) + 3*trace(:right, 2)
    end

    @testset "Fourier-varying boundary coefficients" begin
        function boundary_pencil(d)
            p = EVP(d, variables=[:u], eigenvalue=:s)
            Y, Z = meshgrid(d, :y, :z)
            p[:f] = vec((1 .+ Z) .* cos.(Y))
            @equation p s*u == dz(dz(u)) + dy(dy(u))
            @bc p right(dz(f*u)) == 0
            @bc p left(u) == 0
            assemble(discretize(p), 0.0)
        end
        A, B = boundary_pencil(Domain(y=y_basis, z=z_basis))
        A_rev, B_rev = boundary_pencil(Domain(z=z_basis, y=y_basis))
        @test A_rev ≈ A && B_rev ≈ B
        # On u = T1(z) exp(iy), the flux derivative is 3 cos(y) exp(iy) at z=1.
        column = 8 + 2
        @test Vector(A[8:8:end, column]) ≈ [1.5, 0, 1.5, 0]
    end

    @testset "Fully periodic EVP" begin
        d = Domain(y=y_basis)
        p = EVP(d, variables=[:u], eigenvalue=:s)
        y = gridpoints(d, :y)
        p[:f] = cos.(y)
        @equation p s*u == f*dy(u)
        A, B = assemble(discretize(p), 0.0)
        @test Vector(A[:,2]) ≈ [0.5im, 0, 0.5im, 0]
        @test Matrix(B) == I(4)

        # A product with a periodic coefficient shifts modes on both axes independently.
        d2 = Domain(y=y_basis, x=Fourier(5, [0.0, 2π]))
        p = EVP(d2, variables=[:u], eigenvalue=:s)
        Y, X = meshgrid(d2, :y, :x)
        p[:f] = vec(cos.(Y) .* cos.(X))
        @equation p s*u == f*u
        A, _ = assemble(discretize(p), 0.0)
        expected = zeros(ComplexF64, 5, 4)
        expected[[2,5], [2,4]] .= 0.25
        @test reshape(Vector(A[:,1]), 5, 4) ≈ expected
    end
end
