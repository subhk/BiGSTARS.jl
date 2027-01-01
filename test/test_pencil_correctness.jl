using Test, BiGSTARS, LinearAlgebra, SparseArrays

@testset "Coupled boundary row assignment" begin
    # u = C exp(sz), v = D exp(-sz) and these two BCs give exp(4s) = -1.
    # a = u + v, b = u - v is an equivalent system with uncoupled traces.
    for n in (8, 16, 32)
        d = Domain(z=Chebyshev(n, [-1,1]))
        p = EVP(d, variables=[:u,:v], eigenvalue=:s)
        @equation p s*u == dz(u)
        @equation p s*v == -dz(v)
        @bc p left(u+v) == 0
        @bc p right(u-v) == 0
        q = EVP(d, variables=[:a,:b], eigenvalue=:s)
        @equation q s*a == dz(b)
        @equation q s*b == dz(a)
        @bc q left(a) == 0
        @bc q right(b) == 0
        for problem in (p,q)
            A, B = assemble(discretize(problem), 0.0)
            λ = filter(isfinite, eigvals(Matrix(A), Matrix(B)))
            @test minimum(abs.(λ .- im*π/4)) < 1e-6
            @test minimum(abs, λ) > 0.78
            @test iszero(B[[n,2n], :])
        end
    end

    n = 6
    d = Domain(z=Chebyshev(n, [-1,1]))
    # Greedy assignment fails for the last condition. The first one can move to c.
    p = EVP(d, variables=[:a,:b,:c], eigenvalue=:s)
    @equation p s*a == dz(a)
    @equation p s*b == dz(b)
    @equation p s*c == dz(c)
    @substitution p Sum(x,y) = x+y
    @bc p left(Sum(a,c)) == 0
    @bc p right(a+b) == 0
    @bc p left(a-b) == 0
    A,B = assemble(discretize(p),0.0)
    @test iszero(B[n:n:end,:])
    @test A[3n, [1,n+1,2n+1]] == [1,0,1]

    # Explicit targets reserve a slot even if the condition is registered last.
    q = EVP(d, variables=[:a,:b], eigenvalue=:s)
    @equation q s*a == dz(a)
    @equation q s*b == dz(b)
    @bc q left(a+b) == 0
    @bc q right(a-b,z,a) == 0
    A,_ = assemble(discretize(q),0.0)
    @test A[n, [1,n+1]] == [1,-1]
    @test A[2n, [1,n+1]] == [1,1]
    @bc q right(a+b) == 0
    @test_throws ArgumentError discretize(q)

    # A coupled condition should preserve the algebraic equation.
    p = EVP(d, variables=[:a,:b], eigenvalue=:s)
    @equation p s*a == a
    @equation p s*b == dz(b)
    @bc p right(a+b) == 0
    c = @test_logs discretize(p)
    A,B = assemble(c,0.0)
    @test B[n,n] == 1
    @test iszero(B[2n,:])
    @test A[2n,[1,n+1]] == [1,1]

    # A differentiated forcing does not require extra boundary data on v.
    p = EVP(d, variables=[:u], eigenvalue=:s)
    @derive p v v = dz(u)
    @equation p s*u == v
    @bc p left(u) == 0
    @test_logs discretize(p)
end

@testset "Finite samples, operators, and wavenumber powers" begin
    d = Domain(x=FourierTransformed(), z=Chebyshev(16,[0,1]))
    p = EVP(d, variables=[:u], eigenvalue=:s)
    p[:F] = ones(16)
    @equation p s*u == -dx(dx(u)) - dz(dz(u)) + F*u
    @bc p left(u) == 0
    @bc p right(u) == 0
    c = discretize(p)
    A,B = assemble(c,0.0)
    λ = filter(isfinite,eigvals(Matrix(A),Matrix(B)))
    @test minimum(real,λ) ≈ π^2+1 atol=1e-9
    for bad in (NaN, Inf, -Inf)
        p[:F][3] = bad
        @test_throws ArgumentError discretize(p)
        @test_throws ArgumentError discretize(p;row_range=(0,0))
        @test_throws ArgumentError @compute_setup c ones(16) bad
    end
    for bad in (NaN, Inf, -Inf, 1e200)
        @test_throws ArgumentError assemble(c,bad)
        @test_throws ArgumentError assemble(c;k_x=bad)
        @test_throws ArgumentError BiGSTARS.assemble_rows(c,bad,0,0)
        @test_throws ArgumentError BiGSTARS._sweep_wavenumbers(c,[1.,bad])
    end
    @test assemble(c,0) == (A,B)  # frozen snapshots still work
    # A uniform finite profile is exactly a scalar, even at floatmax.
    p[:F] = fill(floatmax(Float64),16)
    @test all(isfinite, first(assemble(discretize(p),0.0)))
    for field in (NaN, Inf, fill(Inf,16), fill(missing,16),
                  sparse([1],[1],[Inf],16,16), Diagonal(fill(NaN,16)),
                  fill("invalid",16), Any[ones(15);2im])
        p[:F] = field
        @test_throws ArgumentError discretize(p)
    end
    @test_throws ArgumentError (p[:F] = fill(complex(1.,Inf),16))
    for dom in (Domain(y=Fourier(6,[0,2π])), Domain(z=Chebyshev(8,[0,1])),
                Domain(y=Fourier(6,[0,2π]), z=Chebyshev(8,[0,1])))
        q = EVP(dom,variables=[:u],eigenvalue=:s)
        q[:F] = ones(BiGSTARS.total_grid_size(dom))
        @equation q s*u == F*u + 3*u
        A,B = assemble(discretize(q),0.)
        @test A ≈ 4B
        for bad in (NaN,Inf)
            q[:F][3] = bad
            @test_throws ArgumentError discretize(q)
        end
    end
    for a in ([1.,NaN], [1.,Inf])
        @test_throws ArgumentError BiGSTARS.fourier_multiply_operator(a,2;tol=0.)
        @test_throws ArgumentError BiGSTARS.multiplication_operator(a,2)
        @test_throws ArgumentError BiGSTARS.ultraspherical_multiplication_operator(a,2,1;tol=0.)
    end
end

@testset "Grid-shaped samples must have the documented axes" begin
    for dom in (Domain(y=Fourier(5,[0,2π]),z=Chebyshev(7,[0,1])),
                Domain(z=Chebyshev(7,[0,1]),y=Fourier(5,[0,2π])),
                Domain(y=Fourier(5,[0,2π]),z=Fourier(7,[0,1])))
        Y,Z = meshgrid(dom,:y,:z)
        F = @. 1 + Z + 0.5cos(Y)
        p = EVP(dom,variables=[:u],eigenvalue=:s)
        p[:F] = F
        @equation p s*u == F*u
        A,B = assemble(discretize(p),0.0)
        p[:F] = vec(F)
        @test assemble(discretize(p),0.0) == (A,B)
        for bad in (permutedims(F), reshape(F,1,:), reshape(F,7,5,1))
            p[:F] = bad
            @test_throws DimensionMismatch discretize(p)
        end
    end
end

@testset "Equation matching on grids without a normal coordinate" begin
    for d in (Domain(y=Fourier(8,[0,2π])), Domain(x=FourierTransformed()),
              Domain(y=Fourier(3,[0,1]),z=Fourier(5,[0,1])))
        p = EVP(d, variables=[:u,:v], eigenvalue=:s)
        @equation p s*u == 3*u
        @equation p s*u == 2*u
        @test_throws ArgumentError discretize(p)
        @test_throws ArgumentError discretize(p;row_range=(0,0))
        q = EVP(d, variables=[:u], eigenvalue=:s)
        @derive q v v = 2*u
        @equation q s*u == v
        A,B = assemble(discretize(q;augment_derived=false),0.0)
        @test A ≈ 2B
    end
end

@testset "Sparse boundary construction on owned Fourier rows" begin
    d = Domain(x=FourierTransformed(), y=Fourier(7,[0,2π]), z=Chebyshev(6,[-1,1]))
    p = EVP(d, variables=[:u,:v], eigenvalue=:s)
    Y,Z = meshgrid(d,:y,:z)
    p[:F] = vec((Z .+ 2) .* cos.(Y))
    @equation p s*u == dz(u)
    @equation p s*v == -dz(v)
    @bc p left(u+v) == 0
    @bc p right(F*u + s*dx(v) + u) == 0
    c = discretize(p)
    A,B = assemble(c,1.25)
    for (lo,hi) in ((0,0),(0,1),(4,15),(35,47),(47,83),(83,84))
        r = discretize(p; row_range=(lo,hi))
        @test keys(r.A_components) == keys(c.A_components)
        @test keys(r.B_components) == keys(c.B_components)
        Ar,Br = BiGSTARS.assemble_rows(r,1.25,lo,hi)
        @test Ar ≈ A[lo+1:hi,:]
        @test Br ≈ B[lo+1:hi,:]
    end
    rows,_ = BiGSTARS.build_bc_rows(p,42,84; row_range=(0,1))
    @test isempty(rows)
    rows,_ = BiGSTARS.build_bc_rows(p,42,84; row_range=(0,6))
    @test length(rows) == 1
    @test issparse(only(rows)[3]) && nnz(only(rows)[3]) == 12

    invalid = EVP(d, variables=[:u], eigenvalue=:s)
    @equation invalid s*u == dz(u)
    @bc invalid left(dy(u)) == 0
    @test_throws ArgumentError discretize(invalid; row_range=(0,1))

    # A y-dependent field can have a uniform trace. In particular, avoid
    # roundoff from the seven-point FFT filling the off-diagonal blocks.
    q = EVP(d, variables=[:u], eigenvalue=:s)
    q[:F] = vec(1.7 .+ (Z .- 1) .* sin.(Y))
    @equation q s*u == dz(u)
    @bc q right(F*u) == 0
    A,_ = assemble(discretize(q),0.0)
    @test nnz(A[6,:]) == 6
    @test A[6,1:6] == fill(1.7,6)
end

@testset "Move integer arithmetic to working precision before multiplying" begin
    n = 8
    d = Domain(y=Fourier(n, [0,2π]))
    x = [1.; zeros(n-1)]
    p = EVP(d, variables=[:u], eigenvalue=:s)
    @equation p s*u == 4294967296 * 4294967296 * u
    c = discretize(p)
    A, B = assemble(c, 0)
    @test A*x == 2.0^64 * (B*x)
    @compute_setup c x 0
    @compute out = 4294967296 * 4294967296 * u
    @test out == 2.0^64 * x

    for T in (Int8, UInt8)
        q = EVP(d, variables=[:u], eigenvalue=:s)
        q[:F] = T[0,4,8,12,16,12,8,4]
        @equation q s*u == dy(F*F)*u
        c = discretize(q)
        expected = to_coefficients(differentiate(Float64.(q[:F]).^2, d, :y), :fourier)
        @test first(assemble(c, 0))*x ≈ expected
        @compute_setup c x 0
        @compute y = dy(F*F)*u
        @test y ≈ expected
    end
end

@testset "Derivatives of prescribed fields" begin
    n = 8
    d = Domain(y=Fourier(n,[0,2π]))
    p = EVP(d, variables=[:u], eigenvalue=:s)
    p[:U] = ones(n)
    @equation p s*u == dy(U)*u
    A,B = assemble(discretize(p),0.0)
    @test B == I(n)
    @test iszero(A)

    # Even a non-power-of-two transform must preserve an exactly zero gradient.
    d_mixed = Domain(y=Fourier(7,[0,2π]), z=Chebyshev(8,[-1,1]))
    r = EVP(d_mixed, variables=[:u], eigenvalue=:s)
    Y,Z = meshgrid(d_mixed,:y,:z)
    r[:U] = fill(1.7,8)
    r[:V] = vec(1.7 .+ Z)
    r[:W] = vec(1.7 .+ Y)
    @equation r s*u == dz(U)*u + dy(V)*u + dz(W)*u
    @test iszero(assemble(discretize(r),0.0)[1])

    # The derivative of a coefficient is distinct from a conservative flux.
    q = EVP(d, variables=[:u], eigenvalue=:s)
    q[:U] = ones(n)
    @equation q s*u == dy(U*u)
    @test assemble(discretize(q),0.0)[1][2,2] ≈ im

    d = Domain(x=FourierTransformed(), z=Chebyshev(n,[-1,1]), y=Fourier(7,[0,2π]))
    Y,Z = meshgrid(d,:y,:z)
    p = EVP(d, variables=[:u], eigenvalue=:s)
    p[:F] = vec(sin.(Y) .* Z.^2)
    p[:G] = gridpoints(d,:z)
    p[:expected] = vec(2 .* cos.(Y) .* Z .+ 2 .* Z)
    @substitution p Grad(A) = dy(dz(A))
    @equation p s*u == (Grad(F) + dz(G*G) + dx(F) + dy(G))*u
    c = discretize(p)
    A,_ = assemble(c,2.0)
    e = zeros(c.N_total)
    e[1] = 1
    @compute_setup c e 2.0
    @compute exact = expected*u
    @compute result = (Grad(F) + dz(G*G) + dx(F) + dy(G))*u
    @test A*e ≈ exact
    @test result ≈ exact
    @test length(p.parameters) == length(c.source_problem.parameters) == 3

    # An eigenvalue or complex scalar inside the derivative stays a multiplier.
    p = EVP(d, variables=[:u], eigenvalue=:s)
    p[:F] = vec(sin.(Y) .* Z.^2)
    p[:a] = 2im
    @equation p dy((s+a)*F)*u == u
    A,B = assemble(discretize(p),0.0)
    q = EVP(d, variables=[:u], eigenvalue=:s)
    q[:G] = vec(cos.(Y) .* Z.^2)
    @equation q s*u == G*u
    M,_ = assemble(discretize(q),0.0)
    @test B ≈ M
    @test A ≈ I - 2im*M
end

@testset "Homogeneous linear pencil validation" begin
    d = Domain(z=Chebyshev(8,[-1,1]))
    newprob() = EVP(d, variables=[:u], eigenvalue=:s)
    p = newprob()
    @equation p s*u == 2*u+3
    @test_throws ArgumentError discretize(p)
    @test_throws ArgumentError discretize(p; row_range=(0,0))
    p = newprob()
    @equation p s*u == 2*u
    @bc p right(u-1) == 0
    @test_throws ArgumentError discretize(p)
    p = newprob()
    @substitution p Twice(A) = s*A
    @equation p s*u == 2*u
    @bc p right(s*Twice(u)+u) == 0
    @test_throws ArgumentError discretize(p; row_range=(0,1))
    p = newprob()
    @equation p s*s*u == u
    @test_throws ArgumentError discretize(p)
    p = newprob()
    p[:F] = ones(8)
    @derive p v v = u + F
    @equation p s*u == v
    for augment in (true,false)
        @test_throws ArgumentError discretize(p; augment_derived=augment)
    end
    p = newprob()
    @derive p v s*s*v = u
    @equation p s*u == v
    for augment in (true,false)
        @test_throws ArgumentError discretize(p; augment_derived=augment)
    end
    p = newprob()
    @derive p v s*v = u
    @equation p s*u == v
    @test_throws ArgumentError discretize(p; augment_derived=false)
    A,B = assemble(discretize(p),0.0)
    @test A[9:16,1:8] == B[9:16,9:16] == -I(8)
    p = newprob()
    @equation p s*u+u == 3*u+0
    A,B = assemble(discretize(p),0.0)
    @test A == 2*B
    @test B == I(8)
    p = newprob()
    @equation p s*u == 0
    c = discretize(p)
    @test iszero(assemble(c,0.0)[1])
    @test occursin("Total nnz: 8", sprint(show,c))
end

@testset "Legacy derived operator and cache consistency" begin
    n = 8
    d = Domain(z=Chebyshev(n,[-1,1]))
    e = [1.0; zeros(n-1)]
    p = EVP(d, variables=[:u], eigenvalue=:s)
    p[:U] = gridpoints(d,:z)
    @derive p v v = dz(u)*U
    @equation p s*u == v
    # This interior-only derivative check deliberately omits a boundary condition.
    c = @test_logs (:warn, r"Missing BCs") discretize(p; augment_derived=false)
    A,_ = assemble(c,0.0)
    @test norm(A*e) < 1e-12
    @test norm(reconstruct(c,p,e,0.0,:v)) < 1e-12
    full_cache = @test_logs (:warn, r"Missing BCs") discretize(p)
    full,_ = assemble(full_cache,0.0)
    @test norm(full * [e; zeros(n)]) < 1e-12

    m = Domain(y=Fourier(5,[0,2π]),z=Chebyshev(n,[-1,1]))
    q = EVP(m, variables=[:u], eigenvalue=:s)
    @derive q v dy(dy(v))+v = u
    @equation q s*u == v
    cq = discretize(q; augment_derived=false)
    x = zeros(ComplexF64,5n)
    x[n+1] = 1 # Fourier mode +1 makes the defining equation inconsistent
    @test_throws SingularException reconstruct(cq,q,x,0.0,:v)
    @test_throws SingularException assemble(cq,0.0)
    @test_throws SingularException BiGSTARS.assemble_rows(cq,0.0,0,n)

    # Zero forcing still leaves a free mode. Only an invertible operator
    # determines v = 0 uniquely.
    q = EVP(m, variables=[:u], eigenvalue=:s)
    @derive q v dy(dy(v))+v = 0
    @equation q s*u == v
    cq = discretize(q; augment_derived=false)
    @test_throws SingularException assemble(cq,0.0)
    @test_throws SingularException BiGSTARS.assemble_rows(cq,0.0,0,n)
    @test_throws SingularException reconstruct(cq,q,x,0.0,:v)
    q = EVP(m, variables=[:u], eigenvalue=:s)
    @derive q v v = 0
    @equation q s*u == v
    cq = discretize(q; augment_derived=false)
    @test iszero(assemble(cq,0.0)[1])
    @test iszero(reconstruct(cq,q,x,0.0,:v))

    # A vanishing factor outside v does not make its defining equation solvable.
    m = Domain(x=FourierTransformed(), y=Fourier(5,[0,2π]), z=Chebyshev(n,[-1,1]))
    q = EVP(m, variables=[:u], eigenvalue=:s)
    @derive q v dy(dy(v))+v = u
    @equation q s*u == dx(v)
    cq = discretize(q; augment_derived=false)
    @test_throws SingularException assemble(cq,0.0)
    @test_throws SingularException BiGSTARS.assemble_rows(cq,0.0,0,n)

    p = EVP(d, variables=[:u], eigenvalue=:s)
    p[:a] = 2.0
    p[:U] = gridpoints(d,:z)
    @derive p v v = a*U*u
    @equation p s*u == v
    c = discretize(p; augment_derived=false)
    expected = assemble(c,0.0)[1]*e
    p[:a] = 3.0
    p[:U] .= 0
    @compute_setup c e 0.0
    @compute flat = a*U*u
    @compute grouped = a*(U*u)
    @test flat ≈ grouped ≈ expected
    @test reconstruct(c,p,e,0.0,:v) ≈ expected
    @test reconstruct_all(c,p,e,0.0)[:v] ≈ expected
    @test norm(expected) ≈ 2
end

@testset "Postprocessing shares Fourier block tolerance" begin
    d = Domain(y=Fourier(7,[0,2π]), z=Chebyshev(6,[0,1]))
    Y,Z = meshgrid(d,:y,:z)
    p = EVP(d, variables=[:u], eigenvalue=:s)
    p[:U] = vec(1 .+ 1e-4 .* cos.(Y))
    @derive p v v = U*u
    @equation p s*u == v
    c = discretize(p; coeff_tol=1e-3, augment_derived=false)
    e = [1.0; zeros(c.N_per_var-1)]
    expected = assemble(c,0.0)[1] * e
    @test expected ≈ e
    @test norm(assemble(discretize(p; augment_derived=false),0.0)[1] * e - e) > 1e-5
    for cc in (c, BiGSTARS.restrict_cache_rows(c,0,1),
               discretize(p; coeff_tol=1e-3, augment_derived=false, row_range=(0,0)))
        @compute_setup cc e 0.0
        @compute value = 2*U*u
        @test value ≈ 2*expected
        @test reconstruct(cc,p,e,0.0,:v) ≈ expected
    end
end

@testset "Fourier-only relative truncation and row ownership" begin
    for d in (Domain(y=Fourier(9, [0,2π])),
              Domain(y=Fourier(7, [0,2π]), z=Fourier(5, [-π,π])))
        n = BiGSTARS.total_grid_size(d)
        y = length(d.resolved_dims) == 1 ? gridpoints(d,:y) : first(meshgrid(d, :y, :z))
        x = [cis(0.43j) for j in 1:n]
        for scale in (1e-18, 1.0, 1e18)
            p = EVP(d, variables=[:u], eigenvalue=:s)
            p[:F] = @. scale * (cos(y) + 1e-8sin(2y))
            @equation p s*u == F*u
            for (tol, shifts) in ((0.0, 4), (1e-6, 2))
                c = discretize(p; coeff_tol=tol)
                A, _ = assemble(c,0.0)
                @test nnz(A) == shifts*n
                @test maximum(abs,nonzeros(A)) ≈ scale/2
                @compute_setup c x 0.0
                @compute value = F*u
                @test value ≈ A*x rtol=1e-13
                part = discretize(p; coeff_tol=tol, row_range=(1,4))
                @test BiGSTARS.assemble_rows(part,0.0,1,4)[1] == A[2:4,:]
            end
        end
    end
    d = Domain(y=Fourier(7, [0,2π]), z=Fourier(5, [-π,π]))
    Y,Z = meshgrid(d, :y, :z)
    p = EVP(d, variables=[:u,:v], eigenvalue=:s)
    p[:F] = @. sin(Y) * cos(Z) + 1e-8sin(2Z)
    p[:M] = [sin(i+2j) for i in 1:length(Y), j in 1:length(Y)]
    @equation p s*u == -2dy(F*dz(v)) + F*u - dy(F*M*u)
    @equation p s*F*v == dz(F*dy(u)) + 3F*v
    for tol in (0.0, 1e-6)
        A, B = assemble(discretize(p; coeff_tol=tol), 0.0)
        for (lo,hi) in ((0,1),(2,23),(30,43),(37,70),(70,70))
            part = discretize(p; coeff_tol=tol, row_range=(lo,hi))
            M, N = BiGSTARS.assemble_rows(part, 0.0, lo, hi)
            @test M ≈ A[lo+1:hi,:]
            @test N ≈ B[lo+1:hi,:]
        end
    end
end

@testset "Field scaling and dimensions" begin
    n = 8
    small = 1e-15
    @test BiGSTARS.fourier_multiply_operator([small],n) ≈ small*I(n)
    @test BiGSTARS.multiplication_operator([small*im],n) ≈ im*small*I(n)
    @test iszero(BiGSTARS.multiplication_operator([small],n; tol=1e-14))
    p = EVP(Domain(z=Chebyshev(n,[0,1])), variables=[:u], eigenvalue=:s)
    @test_throws ArgumentError p[:U] = fill(small*im,n)
    for d in (Domain(z=Chebyshev(n,[-1,1])),
              Domain(y=Fourier(5,[0,2π]),z=Chebyshev(n,[-1,1])))
        N = BiGSTARS.total_grid_size(d)
        for scale in (1e-15,1e15)
            p = EVP(d, variables=[:u], eigenvalue=:s)
            p[:U] = fill(scale,N)
            p[:c] = inv(scale)
            @equation p s*u == c*U*u
            A,B = assemble(discretize(p),0.0)
            @test A ≈ B
            q = EVP(d, variables=[:u], eigenvalue=:s)
            q[:U] = scale .* repeat(gridpoints(d,:z).^3, N÷n)
            q[:c] = inv(scale)
            @equation q s*u == c*U*dz(u)
            @bc q left(u) == 0
            r = EVP(d, variables=[:u], eigenvalue=:s)
            r[:V] = gridpoints(d,:z).^3
            @equation r s*u == V*dz(u)
            @bc r left(u) == 0
            @test assemble(discretize(q),0.0)[1] ≈ assemble(discretize(r),0.0)[1]
        end
        for wrong in (ones(n-1),zeros(n-1))
            p = EVP(d, variables=[:u], eigenvalue=:s)
            p[:U] = wrong
            @equation p s*u == U*dz(u)
            @bc p left(u) == 0
            @test_throws DimensionMismatch discretize(p)
        end
    end
end

@testset "Fourier cutoff is independent of equation order and augmentation" begin
    nz, ny = 16, 7
    d = Domain(y=Fourier(ny,[0,2π]), z=Chebyshev(nz,[-1,1]))
    Y,Z = meshgrid(d,:y,:z)
    n = nz * ny
    for amplitude in (0.2, 2e-4), derived in (false, true)
        p = EVP(d, variables=[:u], eigenvalue=:s)
        p[:F] = @. 1 + amplitude*Z*cos(Y)
        if derived
            @derive p v v = F*u
            @equation p s*u == -dz(dz(u)) - dy(dy(u)) + v
        else
            @equation p s*u == -dz(dz(u)) - dy(dy(u)) + F*u
        end
        @bc p left(dz(u)) == 0
        @bc p right(dz(u)) == 0
        for tol in (0.0, 0.35amplitude, 0.6amplitude)
            c = discretize(p; coeff_tol=tol)
            A,B = assemble(c,0.0)
            keep = tol < amplitude/2
            dc = [1.0; zeros(n-1)]
            expected = copy(dc)
            if keep
                expected[nz+2] = expected[n-nz+2] = amplitude/2
            end
            e = derived ? [dc; expected] : dc
            @compute_setup c e 0.0
            @compute term = F*u
            @test term ≈ expected atol=1e-14
            @test A*e ≈ B*(derived ? [term; zeros(n)] : term) atol=1e-13
            part = discretize(p; coeff_tol=tol, row_range=(nz,nz+4))
            @test BiGSTARS.assemble_rows(part,0.0,nz,nz+4)[1] ≈ A[nz+1:nz+4,:]

            modes = eigen(Matrix(A), Matrix(B))
            i = argmin([isfinite(λ) ? abs(λ-1) : Inf for λ in modes.values])
            λ = modes.values[i]
            reference = !keep ? 1.0 : amplitude == 0.2 ? 0.9981017212284 : 0.9999999981014
            @test λ ≈ reference atol=1e-10
            x = modes.vectors[:,i] ./ modes.vectors[1,i]
            @compute_setup c x 0.0
            @compute rhs = -dz(dz(u)) - dy(dy(u)) + F*u
            @test rhs ≈ λ*x[1:n] rtol=1e-8
        end
    end
end

@testset "Projection follows coefficient sums but keeps distinct powers of k" begin
    for d in (Domain(x=FourierTransformed(), y=Fourier(7,[0,2π])),
              Domain(x=FourierTransformed(), y=Fourier(7,[0,2π]), z=Chebyshev(8,[-1,1])))
        p = EVP(d, variables=[:u], eigenvalue=:s)
        Y = length(d.resolved_dims) == 1 ? gridpoints(d,:y) : first(meshgrid(d,:y,:z))
        p[:F] = @. 1 + 0.1cos(Y)
        p[:G] = @. -1 + 0.1cos(Y)
        @equation p s*u == F*u + G*u + dx(F*u)
        c = discretize(p; coeff_tol=0.08)
        e = [1.0; zeros(length(Y)-1)]
        for k in (0.0, 2.0)
            @compute_setup c e k
            @compute split = F*u + G*u + dx(F*u)
            @compute grouped = (F+G)*u + dx(F*u)
            @compute cancelled = F*dy(u) - F*dy(u)
            @test iszero(cancelled)
            @test split ≈ grouped
            @test split ≈ first(assemble(c,k))*e
            @test split[1] ≈ im*k atol=1e-14
            @test split[1+length(Y)÷7] ≈ 0.1
        end
    end
end
