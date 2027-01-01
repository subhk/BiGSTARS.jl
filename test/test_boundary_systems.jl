using Test, BiGSTARS, LinearAlgebra, SparseArrays
using FFTW: fft
using BiGSTARS: chebyshev_boundary_row

@testset "Boundary conditions on physical intervals" begin
    # Differentiate a physical polynomial independently of the endpoint formula.
    n = 10
    a, b = -2.0, 3.0
    z = chebyshev_points(n, a, b)
    coeffs = chebyshev_coefficients(z.^5 .- 2z.^3 .+ 3z .- 7)
    for (side, x) in ((:left, a), (:right, b))
        expected = (x^5 - 2x^3 + 3x - 7, 5x^4 - 6x^2 + 3, 20x^3 - 12x, 60x^2 - 12, 120x)
        for p in 0:4
            row = chebyshev_boundary_row(side, p, n; a, b)
            @test dot(row, coeffs) ≈ expected[p+1] atol=1e-9
        end
    end

    n = 24
    d = Domain(z=Chebyshev(n,[a,b]))
    L = b - a
    # Robin on both ends. The exponential exp(α z) has eigenvalue -α².
    # The other eigenvalues are (mπ/L)².
    p = EVP(d, variables=[:u], eigenvalue=:s)
    p[:α] = 0.75
    @equation p s*u == -dz(dz(u))
    @bc p left(dz(u)-α*u) == 0
    @bc p right(dz(u)-α*u) == 0
    A,B = assemble(discretize(p),0.0)
    λ = filter(isfinite,eigvals(Matrix(A),Matrix(B)))
    for expected in (-0.75^2, (π/L)^2, (2π/L)^2)
        @test minimum(abs, λ .- expected) < 1e-9
    end

    # A simply supported beam needs two values and two curvatures.
    q = EVP(d, variables=[:u], eigenvalue=:s)
    @equation q s*u == dz(dz(dz(dz(u))))
    @bc q left(u) == 0
    @bc q right(u) == 0
    @bc q left(dz(dz(u))) == 0
    @bc q right(dz(dz(u))) == 0
    A,B = assemble(discretize(q),0.0)
    @test iszero(B[end-3:end,:])
    λ = filter(isfinite,eigvals(Matrix(A),Matrix(B)))
    for m in 1:3
        @test minimum(abs, λ .- (m*π/L)^4) < 1e-8
    end

    # u = sin(z-a) satisfies u'(b) - s*u(b) = 0 at L = π/4, s = 1.
    p = EVP(Domain(z=Chebyshev(n,[a,a+π/4])), variables=[:u], eigenvalue=:s)
    @substitution p Surface(w) = dz(w)-s*w
    @equation p s*u == -dz(dz(u))
    rhs = 0.0
    @bc p left(u) == rhs
    @bc p right(Surface(u),z) == rhs
    @test p.bcs[2].is_dynamic
    A,B = assemble(discretize(p),0.0)
    @test iszero(B[end,:])
    @test B[end-1,:] ≈ ones(n)
    @test A[end-1,:] ≈ (8/π) .* (0:n-1).^2
    F = eigen(Matrix(A),Matrix(B))
    i = argmin(map(v -> isfinite(v) ? abs(v-1) : Inf, F.values))
    @test F.values[i] ≈ 1 atol=1e-9
    u = F.vectors[:,i]
    @test abs(sum((-1).^(0:n-1) .* u)) < 1e-10
    @test abs((8/π)*sum((0:n-1).^2 .* u) - F.values[i]*sum(u)) < 1e-9

    # Forward references and template replacement must update the reported
    # condition type without changing a previously assembled pencil.
    p = EVP(d, variables=[:u], eigenvalue=:s)
    @equation p s*u == -dz(dz(u))
    @bc p left(u) == 0
    @bc p right(T(u)) == 0
    @test_throws ErrorException discretize(p)
    @substitution p T(w) = Surface(w)
    @substitution p Surface(w) = dz(w)-s*w
    @test p.bcs[2].is_dynamic
    cache = discretize(p)
    @substitution p Surface(w) = dz(w)
    @test !p.bcs[2].is_dynamic
    @test iszero(assemble(discretize(p),0.0)[2][end-1,:])
    @test assemble(cache,0.0)[2][end-1,:] == ones(n)
end

@testset "Boundary rows for first-order and algebraic systems" begin
    for n in (12,20)
        d = Domain(z=Chebyshev(n,[-1,1]))
        # A dynamic trace on an algebraic field replaces a row in the
        # equation governing that field, even when declarations are reversed.
        p = EVP(d, variables=[:u,:v], eigenvalue=:s)
        @equation p s*v == 2*v
        @equation p s*u == 3*u
        @bc p right(s*u + u) == 0
        A,B = assemble(discretize(p),0.0)
        @test rank(Matrix(A - 0.42B)) == 2n
        @test sort(real.(eigvals(Matrix(A),Matrix(B)))) ≈ [-1;fill(2,n);fill(3,n-1)]

        # Both conditions act on u. Only the equation containing u'' may
        # lose rows, even when it is the second equation.
        for reversed in (false,true)
            p = EVP(d, variables=[:u,:v], eigenvalue=:s)
            if reversed
                @equation p s*v == dz(dz(u))
                @equation p s*u == v
            else
                @equation p s*u == v
                @equation p s*v == dz(dz(u))
            end
            @bc p left(u) == 0
            @bc p right(u) == 0
            c = @test_logs discretize(p)
            A,B = assemble(c,0.0)
            block = reversed ? n : 2n
            @test findall(iszero, eachrow(B)) == [block-1,block]
            @test A[block,1:n] == (-1).^(0:n-1)
            @test A[block-1,1:n] == ones(n)
            λ = filter(isfinite,eigvals(Matrix(A),Matrix(B)))
            @test minimum(abs,λ) > 1.5
            @test minimum(abs,λ .- im*π/2) < 1e-7
            for (lo,hi) in ((0,n),(n,2n))
                cr = discretize(p; row_range=(lo,hi))
                Ar,Br = BiGSTARS.assemble_rows(cr,0.0,lo,hi)
                @test Ar == A[lo+1:hi,:] && Br == B[lo+1:hi,:]
            end
        end

        # The first-order wave system has exactly one constant mode in v.
        p = EVP(d, variables=[:u,:v], eigenvalue=:s)
        @equation p s*u == dz(v)
        @equation p s*v == dz(u)
        @bc p left(u) == 0
        @bc p right(u) == 0
        c = @test_logs discretize(p)
        A,B = assemble(c,0.0)
        @test findall(iszero, eachrow(B)) == [n,2n]
        λ = filter(isfinite,eigvals(Matrix(A),Matrix(B)))
        @test count(x -> abs(x)<1e-8, λ) == 1
        @test minimum(abs,λ .- im*π/2) < 1e-7

        # A first-order reduction with an auxiliary flux needs one tau
        # row in each equation, even though both conditions act on u.
        p = EVP(d, variables=[:u], eigenvalue=:s)
        @derive p v v = dz(u)
        @equation p s*u == -dz(v)
        @bc p left(u) == 0
        @bc p right(u) == 0
        c = @test_logs discretize(p)
        A,B = assemble(c,0.0)
        @test A[n,1:n] == (-1).^(0:n-1)
        @test A[2n,1:n] == ones(n)
        λ = filter(isfinite,eigvals(Matrix(A),Matrix(B)))
        @test minimum(abs,λ .- (π/2)^2) < 1e-7
        @test minimum(abs,λ) > 2.4
    end

    # A chain of four first-order equations must give the same spectrum
    # as a simply supported fourth-order beam, even with all data on u.
    n = 20
    d = Domain(z=Chebyshev(n,[0,1]))
    p = EVP(d, variables=[:u,:v,:w,:q], eigenvalue=:s)
    @equation p dz(u) == v
    @equation p dz(v) == w
    @equation p dz(w) == q
    @equation p s*u == dz(q)
    @bc p left(u) == 0
    @bc p right(u) == 0
    @bc p left(dz(dz(u))) == 0
    @bc p right(dz(dz(u))) == 0
    c = @test_logs discretize(p)
    A,B = assemble(c,0.0)
    @test rank(Matrix(A - 0.42B)) == 4n
    λ = filter(isfinite, eigvals(Matrix(A),Matrix(B)))
    @test minimum(abs,λ) ≈ π^4 atol=1e-7
    @test minimum(abs,λ .- (2π)^4) < 1e-6
    for lo in 0:n:3n
        cr = discretize(p; row_range=(lo,lo+n))
        Ar,Br = BiGSTARS.assemble_rows(cr,0.0,lo,lo+n)
        @test Ar == A[lo+1:lo+n,:] && Br == B[lo+1:lo+n,:]
    end

    p = EVP(d, variables=[:u], eigenvalue=:s)
    @derive p v v = dz(u)
    @derive p w w = dz(v)
    @derive p q q = dz(w)
    @equation p s*u == dz(q)
    @bc p left(u) == 0
    @bc p right(u) == 0
    @bc p left(dz(dz(u))) == 0
    @bc p right(dz(dz(u))) == 0
    c = @test_logs discretize(p)
    A,B = assemble(c,0.0)
    λ = filter(isfinite,eigvals(Matrix(A),Matrix(B)))
    @test minimum(abs,λ) ≈ π^4 atol=1e-7

    # Both forms are -u'' + u'. A derivative on the auxiliary flux adds
    # order, whereas an undifferentiated flux adds no order above u''.
    for flux_derivative in (true,false)
        p = EVP(d, variables=[:u], eigenvalue=:s)
        @derive p v v = dz(u)
        if flux_derivative
            @equation p s*u == -dz(v) + dz(u)
        else
            @equation p s*u == -dz(dz(u)) + v
        end
        @bc p left(u) == 0
        @bc p right(u) == 0
        for aug in (true,false)
            c = @test_logs discretize(p; augment_derived=aug)
            A,B = assemble(c,0.0)
            λ = filter(isfinite,eigvals(Matrix(A),Matrix(B)))
            @test minimum(abs,λ) ≈ π^2+0.25 atol=1e-8
            @test minimum(abs,λ .- (4π^2+0.25)) < 1e-7
        end
        @bc p right(dz(u)) == 0
        for aug in (true,false)
            @test_throws ArgumentError discretize(p; augment_derived=aug)
        end
    end

    # A condition on an algebraic copy or flux of u must preserve its
    # defining equation. The two formulations impose Dirichlet or Neumann
    # conditions on the same second-order problem.
    for derived in (true,false), flux in (true,false)
        p = EVP(d, variables=derived ? [:u] : [:u,:v], eigenvalue=:s)
        @equation p s*u == -dz(dz(u))
        if derived
            if flux
                @derive p v v = dz(u)
            else
                @derive p v v = u
            end
        elseif flux
            @equation p v == dz(u)
        else
            @equation p v == u
        end
        @bc p left(v) == 0
        @bc p right(v) == 0
        c = @test_logs discretize(p)
        A,B = assemble(c,0.0)
        @test A[n-1:n,n+1:end] == [ones(n)'; ((-1).^(0:n-1))']
        @test rank(Matrix(A - 0.42B)) == 2n
        λ = filter(isfinite,eigvals(Matrix(A),Matrix(B)))
        @test count(x -> abs(x)<1e-8, λ) == (flux ? 1 : 0)
        @test minimum(abs,λ .- π^2) < 1e-8
        @bc p right(dz(v)) == 0
        @test_throws ArgumentError discretize(p)
    end

    # Forcing v with u does not give u a second integration constant.
    p = EVP(d, variables=[:u,:v], eigenvalue=:s)
    @equation p s*u == dz(u)
    @equation p s*v == dz(v) + u
    @bc p left(u) == 0
    @bc p right(u) == 0
    @test_throws ArgumentError discretize(p)
end

@testset "Diagnostic equations retain their rows and identify dependent traces" begin
    n = 16
    d = Domain(x=FourierTransformed(), z=Chebyshev(n,[0,1]))
    function diagnostic(derived)
        p = EVP(d, variables=derived ? [:u] : [:u,:v], eigenvalue=:s)
        @equation p s*u == -dz(dz(u))
        if derived
            @derive p v v = dz(u)
        else
            @equation p v == dz(u)
        end
        return p
    end
    for derived in (true,false)
        p = diagnostic(derived)
        @bc p left(v) == 0
        @bc p right(u) == 0
        A,B = assemble(discretize(p),0.0)
        E = eigen(Matrix(A), Matrix(B))
        i = argmin([isfinite(λ) ? abs(λ) : Inf for λ in E.values])
        @test E.values[i] ≈ (π/2)^2 atol=1e-9
        u,v = E.vectors[1:n,i], E.vectors[n+1:end,i]
        @test abs(dot(chebyshev_boundary_row(:left,1,n;a=0.0,b=1.0),u)) < 1e-9
        @test abs(dot(chebyshev_boundary_row(:left,0,n),v)) < 1e-9
        for rows in (nothing, (0,0), (n,2n))
            p = diagnostic(derived)
            @bc p left(u) == 0
            @bc p right(u) == 0
            @bc p left(v) == 0
            @test_throws ArgumentError discretize(p;row_range=rows)

            p = diagnostic(derived)
            @bc p left(v,z,v) == 0
            @bc p right(u) == 0
            @test_throws ArgumentError discretize(p;row_range=rows)

            p = diagnostic(derived)
            @bc p left(dz(u)) == 0
            @bc p left(v) == 0
            @test_throws ArgumentError discretize(p;row_range=rows)

            p = diagnostic(derived)
            @bc p left(v-dz(u)) == 0
            @bc p right(u) == 0
            @test_throws ArgumentError discretize(p;row_range=rows)
        end
        p = diagnostic(derived)
        @bc p left(v + dx(u)) == 0
        @bc p left(dz(u)) == 0
        c = discretize(p)
        @test_throws ArgumentError assemble(c,0.0)
        @test size(first(assemble(c,0.5))) == (2n,2n)
    end

    # A chain of scaled copies, in a different order from the unknowns.
    p = EVP(d,variables=[:v,:u,:w],eigenvalue=:s)
    @equation p s*u == -dz(dz(u))
    @equation p w == -2*v
    @equation p 2*v == dz(u)
    @bc p left(w + dz(u)) == 0
    @bc p right(u) == 0
    @test_throws ArgumentError discretize(p)

    # Transformed derivatives in a diagnostic definition can turn an
    # otherwise independent trace into an identity at a particular k.
    p = EVP(d, variables=[:u], eigenvalue=:s)
    @derive p v v = dx(dz(u))
    @equation p s*u == -dz(dz(u))
    @bc p left(v) == 0
    @bc p right(u) == 0
    c = discretize(p)
    @test_throws ArgumentError assemble(c,0.)
    @test_throws ArgumentError BiGSTARS._sweep_wavenumbers(c,[1.,0.])
    A,B = assemble(c,1.2)
    @test rank(Matrix(A - 0.42B)) == 2n

    p = EVP(d, variables=[:u,:v], eigenvalue=:s)
    @equation p s*u == -dz(dz(u))
    @equation p 2dx(u) == v
    @bc p left(v-2dx(u)) == 0
    @bc p right(u) == 0
    @test_throws ArgumentError discretize(p)
end

@testset "Diagnostic sums and eigenvalue-dependent identities" begin
    n = 24
    d = Domain(z=Chebyshev(n,[0.,1.]))
    function problem(derived, dynamic)
        p = EVP(d, variables=derived ? [:u] : [:u,:v], eigenvalue=:s)
        @equation p s*u == -dz(dz(u))
        if dynamic
            if derived
                @derive p v v = s*u + dz(u)
            else
                @equation p v == s*u + dz(u)
            end
        elseif derived
            @derive p v v = u + dz(u)
        else
            @equation p v == u + dz(u)
        end
        p
    end
    for derived in (true,false)
        p = problem(derived, true)
        @bc p left(u) == 0
        @bc p right(u) == 0
        A,B = assemble(discretize(p), 0.)
        modes = eigen(Matrix(A), Matrix(B))
        i = argmin([isfinite(v) ? abs(v-π^2) : Inf for v in modes.values])
        λ = modes.values[i]
        @test λ ≈ π^2 atol=1e-9
        u,v = modes.vectors[1:n,i], modes.vectors[n+1:end,i]
        j = 0:n-1
        u0, v0 = sum((-1.).^j .* u), sum((-1.).^j .* v)
        slope = -2sum((-1.).^j .* j.^2 .* u)
        @test abs(v0 - λ*u0 - slope) < 1e-9
        @test abs(slope) / abs(sum(cospi.(j./2) .* u)) ≈ π atol=1e-9
        @bc p left(v) == 0
        for rows in (nothing, (0,0), (0,n), (n,2n))
            @test_throws ArgumentError discretize(p; row_range=rows)
        end
        q = problem(derived, true)
        @bc q left(v,z,v) == 0
        @test_throws ArgumentError discretize(q)
        for dynamic in (true,false)
            q = problem(derived, dynamic)
            @bc q left(v) == 0
            if dynamic
                @bc q left(s*u + dz(u)) == 0
            else
                @bc q left(u + dz(u)) == 0
            end
            @test_throws ArgumentError discretize(q)
            q = problem(derived, dynamic)
            if dynamic
                @bc q left(v - s*u - dz(u)) == 0
            else
                @bc q left(v - u - dz(u)) == 0
            end
            @bc q right(u) == 0
            @test_throws ArgumentError discretize(q)
        end
    end
    for mode in (:same, :identity, :independent)
        p = EVP(d,variables=[:u,:v],eigenvalue=:s)
        @equation p s*u == v
        @equation p s*v == dz(dz(u))
        @bc p left(u) == 0
        if mode == :same
            @bc p left(v) == 0
        elseif mode == :identity
            @bc p right(v - s*u) == 0
        else
            @bc p right(v) == 0
            A,B = assemble(discretize(p), 0.)
            @test rank(Matrix(A-.42B)) == 2n
            continue
        end
        @test_throws ArgumentError discretize(p)
    end
end

@testset "Exact cancellations and loss of differential order" begin
    n = 16
    d = Domain(x=FourierTransformed(), y=FourierTransformed(), z=Chebyshev(n,[0.,1.]))
    function beam(kind)
        p = EVP(d,variables=[:u],eigenvalue=:s)
        p[:a] = p[:b] = 2.0
        @substitution p D4(t) = dz(dz(dz(dz(t))))
        if kind == :reference
            @equation p s*u == -dz(dz(u))
        elseif kind == :difference
            @equation p s*u == -dz(dz(u)) + (a-b)*D4(u)
        elseif kind == :both
            @equation p s*u + a*D4(u) == -dz(dz(u)) + D4(b*u)
        elseif kind == :k
            @equation p s*u == -dz(dz(u)) + dx(D4(u))
        elseif kind == :mixed
            @equation p s*u == -dz(dz(u)) + dx(D4(u)) - dy(D4(u))
        elseif kind == :pole
            @equation p s*u == -dz(dz(u)) + D4(u) + dx(dx(D4(u)))
        else
            @equation p s*u == -dz(dz(u)) + 1e-16*D4(u)
        end
        @bc p left(u) == 0
        @bc p right(u) == 0
        p
    end
    reference = assemble(discretize(beam(:reference)), 0.)
    for kind in (:difference,:both)
        p = beam(kind)
        @test assemble(discretize(p),0.) == reference
        @bc p left(dz(u)) == 0
        @bc p right(dz(u)) == 0
        @test_throws ArgumentError discretize(p)
        @test_throws ArgumentError discretize(p;row_range=(0,0))
    end
    for kind in (:k,:mixed,:pole,:tiny)
        p = beam(kind)
        @bc p left(dz(u)) == 0
        @bc p right(dz(u)) == 0
        c = discretize(p)
        @test size(first(assemble(c;k_x=2.,k_y=0.5))) == (n,n)
        kind == :tiny && continue
        k = kind == :pole ? 1. : 0.
        @test_throws ArgumentError assemble(c,k)
        @test_throws ArgumentError BiGSTARS._sweep_wavenumbers(c,[k])
        if kind == :mixed
            @test_throws ArgumentError assemble(c;k_x=2.,k_y=2.)
        end
        for local_c in (discretize(p;row_range=(0,1)), BiGSTARS.restrict_cache_rows(c,0,1))
            @test_throws ArgumentError BiGSTARS.assemble_rows(local_c,k,0,1)
            @test_throws ArgumentError BiGSTARS._assemble_csr(local_c,k,0,1)
        end
    end
    p = EVP(Domain(y=Fourier(8,[0,2π])),variables=[:u,:v],eigenvalue=:s)
    @equation p s*u == u + v - v
    @equation p s*u == 2*u
    @test_throws ArgumentError discretize(p)
    p = EVP(d,variables=[:u],eigenvalue=:s)
    @derive p v v - dx(dz(dz(v))) = u
    @derive_bc p v left(v) == 0
    @derive_bc p v right(v) == 0
    @equation p s*u == v
    for aug in (false,true)
        @test_throws ArgumentError assemble(discretize(p;augment_derived=aug),0.)
    end
    for outer in (false,true)
        q = EVP(d,variables=[:u],eigenvalue=:s)
        if outer
            @derive q v v = dz(dz(u))
            @equation q s*u == dx(v)
        else
            @derive q v v = dx(dz(dz(u)))
            @equation q s*u == v
        end
        @bc q left(u) == 0
        @bc q right(u) == 0
        for aug in (false,true)
            c = discretize(q;augment_derived=aug)
            @test_throws ArgumentError assemble(c,0.)
            @test_throws ArgumentError BiGSTARS._sweep_wavenumbers(c,[1.,0.])
            @test size(first(assemble(c,1.))) == (c.N_total,c.N_total)
        end
    end
    # A second derivative survives via v at k=0. Prefer this matching
    # over the equally high direct derivative with a vanishing factor.
    q = EVP(d,variables=[:u],eigenvalue=:s)
    @derive q v v = dz(dz(u))
    @equation q s*u == -v + dx(dz(dz(u)))
    @bc q left(u) == 0
    @bc q right(u) == 0
    for aug in (false,true), k in (0.,0.5)
        A,B = assemble(discretize(q;augment_derived=aug),k)
        modes = filter(isfinite, eigvals(Matrix(A),Matrix(B)))
        @test minimum(abs, modes .- (1 - im*k)*π^2) < 1e-8
    end
end

@testset "Boundary validation before ownership filtering" begin
    d = Domain(z=Chebyshev(8,[-1,1]))
    function second_order(d)
        p = EVP(d, variables=[:u], eigenvalue=:s)
        @equation p s*u == -dz(dz(u))
        return p
    end
    function invalid_everywhere(p)
        @test_throws ArgumentError discretize(p)
        @test_throws ArgumentError discretize(p; row_range=(0,0))
    end
    p = second_order(d)
    @test_throws ArgumentError BiGSTARS.add_bc!(p,:other,:z,BiGSTARS.VarNode(:u))
    @test_throws ArgumentError @bc p right(u,x) == 0
    @test_throws ArgumentError chebyshev_boundary_row(:top,0,8)
    @test_throws ArgumentError chebyshev_boundary_row(:left,-1,8)
    @test isempty(p.bcs)

    @bc p left(u) == 0
    @bc p left(2*u) == 0
    invalid_everywhere(p)
    p = second_order(d)
    @bc p left(u) == 0
    @bc p left(s*u) == 0
    invalid_everywhere(p)
    p = second_order(d)
    @bc p left(u) == 0
    @bc p right(u-u) == 0
    invalid_everywhere(p)
    p = second_order(d)
    p[:F] = 1 .- gridpoints(d,:z)
    @bc p left(u) == 0
    @bc p right(F*dz(u)) == 0
    invalid_everywhere(p)
    p = second_order(d)
    @bc p left(u) == 0
    @bc p right(u) == 0
    @bc p right(dz(u)) == 0
    invalid_everywhere(p)
    p = second_order(d)
    @bc p left(u,z,u) == 0
    @bc p right(u,z,u) == 0
    @bc p right(dz(u),z,u) == 0
    invalid_everywhere(p)

    # Turning off the fourth derivative must restore the second-order
    # basis and the two available boundary rows, even for a sampled field.
    reference = second_order(d)
    @bc reference left(u) == 0
    @bc reference right(u) == 0
    expected = assemble(discretize(reference),0.0)
    for zero_factor in (0.0, zeros(8))
        p = EVP(d, variables=[:u], eigenvalue=:s)
        p[:a] = zero_factor
        @equation p s*u == -dz(dz(u)) + a*dz(dz(dz(dz(u))))
        @bc p left(u) == 0
        @bc p right(u) == 0
        c = @test_logs discretize(p)
        @test assemble(c,0.0) == expected
        @bc p right(dz(u)) == 0
        invalid_everywhere(p)
    end

    # Every periodic sample needs an independent condition. The third
    # sample alone loses the boundary equation for this coefficient.
    mixed = Domain(y=Fourier(5,[0,2π]), z=Chebyshev(8,[-1,1]))
    p = second_order(mixed)
    F = ones(8,5)
    F[1,3] = 0
    p[:F] = F
    @bc p left(u) == 0
    @bc p right(F*u) == 0
    invalid_everywhere(p)

    p = second_order(Domain(z=Chebyshev(2,[-1,1])))
    @bc p left(dz(u)) == 0
    @bc p right(dz(u)) == 0
    invalid_everywhere(p)  # identical on the space of linear polynomials

    # A nonfinite profile cannot be treated as a differentiable constant.
    for bad in (Inf, NaN)
        p = second_order(d)
        p[:F] = fill(bad, 8)
        @bc p left(dz(F)*u + u) == 0
        @bc p right(u) == 0
        invalid_everywhere(p)
    end

    # The exact endpoint derivative is zero. Tiny DCT errors must not
    # supply a second independent trace after column equilibration.
    for n in (8, 16, 33), scale in (1e-18, 1.0, 1e18)
        dom = Domain(z=Chebyshev(n, [-1,1]))
        z = gridpoints(dom, :z)
        p = second_order(dom)
        p[:F] = scale .* (1 .+ (z .+ 1).^2)
        @bc p left(dz(F*u)) == 0
        @bc p left(dz(u)) == 0
        invalid_everywhere(p)

        p = second_order(dom)
        p[:F] = scale .* (1 .+ (z .- 1).^2)
        @bc p right(dz(F)*u + F*dz(u)) == 0
        @bc p right(dz(u)) == 0
        invalid_everywhere(p)

        p = second_order(dom)
        p[:F] = scale .* (z .+ 1).^2
        @bc p left(dz(F*u)) == 0
        @bc p right(u) == 0
        invalid_everywhere(p)

        # A resolved slope stays nonzero even for a very small profile.
        p = second_order(dom)
        p[:F] = scale .* (z .+ 1)
        @bc p left(dz(F*u)) == 0
        @bc p right(u) == 0
        A, _ = assemble(discretize(p), 0.0)
        @test A[end,:] ≈ scale .* (-1.0).^(0:n-1)
    end
    p = second_order(mixed)
    Y, Z = meshgrid(mixed, :y, :z)
    p[:F] = @. 1 + (Z+1)^2 + (Z+1)*sin(Y)
    @bc p left(dz(F*u)) == 0
    @bc p left(dz(u)) == 0
    invalid_everywhere(p)  # only the y=0 column has zero slope at the left boundary

    p = second_order(mixed)
    p[:F] = @. 1 + (Z+1)^2
    p[:G] = 1 .+ (gridpoints(mixed, :z) .+ 1).^2
    @bc p left(dz(2*F*G)*u + 2*F*G*dz(u)) == 0
    @bc p left(dz(u)) == 0
    invalid_everywhere(p)

    # Two independent traces, with widely differing scales. A and B
    # separately have rank one, but A-sB has rank two for generic s.
    p = second_order(d)
    @bc p left(1e-18*u) == 0
    @bc p right(1e18*s*dz(u)) == 0
    c = @test_logs discretize(p)
    A,B = assemble(c,0.0)
    @test A[8,1] == 1e-18
    @test B[7,2] == -1e18
end

@testset "Wavenumber-dependent constraints" begin
    d = Domain(x=FourierTransformed(), y=FourierTransformed(), z=Chebyshev(9,[-1,1]))
    p = EVP(d, variables=[:u], eigenvalue=:s)
    @equation p s*u == -dz(dz(u))
    @bc p left(u) == 0
    @bc p right(dx(u)-dy(u)) == 0
    c = discretize(p)
    A,B = assemble(c; k_x=2.0,k_y=0.5)
    @test A[8,:] ≈ fill(1.5im,9)
    @test iszero(B[8:9,:])
    @test_throws ArgumentError assemble(c; k_x=0.5,k_y=0.5)
    @test_throws ArgumentError assemble(c; k_x=Inf,k_y=0.5)

    d = Domain(x=FourierTransformed(), z=Chebyshev(8,[-1,1]))
    p = EVP(d, variables=[:u], eigenvalue=:s)
    @equation p s*u == -dz(dz(u))
    @bc p left(u) == 0
    @bc p left(u + dx(dz(u))) == 0
    c = discretize(p)
    @test_throws ArgumentError assemble(c,0.0)
    @test_throws ArgumentError BiGSTARS._assemble_B_full(c,0.0)
    A,B = assemble(c,1.0)
    @test rank(Matrix(A-0.5B)) == 8
    for cr in (c, BiGSTARS.restrict_cache_rows(c,0,1), discretize(p;row_range=(0,1)))
        @test_throws ArgumentError BiGSTARS.assemble_rows(cr,0.0,0,1)
        Ar,Br = BiGSTARS.assemble_rows(cr,1.0,0,1)
        @test Ar == A[1:1,:] && Br == B[1:1,:]
    end
end

@testset "Derived boundary conditions in both formulations" begin
    n = 18
    a,b = -0.5,2.5
    d = Domain(x=FourierTransformed(),z=Chebyshev(n,[a,b]))
    p = EVP(d, variables=[:u], eigenvalue=:s)
    @derive p v dz(dz(v)) = u
    @equation p s*u == v
    @test_throws ArgumentError @derive_bc p v left(v,x) == 0
    @test_throws ArgumentError @derive_bc p v right(dx(v)) == 0
    @test isempty(p.derived_vars[:v].bcs)
    rhs = 0.0
    @derive_bc p v left(v,z) == rhs
    @derive_bc p v right(dz(v),z) == rhs
    for aug in (true,false)
        c = @test_logs discretize(p;augment_derived=aug)
        A,B = assemble(c,0.0)
        E = eigen(Matrix(A), Matrix(B))
        expected = -(2(b-a)/π)^2
        m = argmin(map(λ -> isfinite(λ) ? abs(λ-expected) : Inf, E.values))
        @test E.values[m] ≈ expected atol=1e-8
        v = reconstruct(c,p,E.vectors[:,m],0.0,:v)
        @test abs(sum((-1).^(0:n-1) .* v)) < 1e-9
        @test abs(sum((0:n-1).^2 .* v)) < 1e-9
        if !aug
            u = [1.0;zeros(n-1)]
            x = gridpoints(d,:z) .- a
            expected_v = chebyshev_coefficients(x.^2 ./ 2 .- (b-a).*x)
            @test reconstruct(c,p,u,0.0,:v) ≈ expected_v
        end
    end
    # Too many or repeated constraints may not overwrite extra interior rows.
    @derive_bc p v right(v) == 0
    for aug in (true,false)
        @test_throws ArgumentError discretize(p;augment_derived=aug)
    end
    q = EVP(d, variables=[:u], eigenvalue=:s)
    @derive q v dz(dz(v)) = u
    @equation q s*u == v
    @derive_bc q v right(dz(v)) == 0
    @derive_bc q v right(dz(v)) == 0
    for aug in (true,false)
        @test_throws ArgumentError discretize(q;augment_derived=aug)
    end

    # A diagnostic variable has no boundary rows of its own. Conditions
    # on its value must act on the full augmented system.
    q = EVP(d, variables=[:u], eigenvalue=:s)
    @derive q v v = u
    @equation q s*u == -dz(dz(u))
    @derive_bc q v left(v) == 0
    for aug in (true,false)
        @test_throws ArgumentError discretize(q;augment_derived=aug)
    end
    empty!(q.derived_vars[:v].bcs)
    @bc q left(v) == 0
    @bc q right(v) == 0
    @test_throws ArgumentError discretize(q;augment_derived=false)
    @test_logs discretize(q)
end

@testset "Mixed boundary data on a Fourier-coupled auxiliary operator" begin
    # Use x for the boundary-normal direction. For v = f(x) cos(y),
    # f = x² - 4x satisfies f(0) = f'(2) = 0. The defining operator
    # couples Fourier modes through its coefficient 2 + cos(y).
    n, ny = 8, 7
    d = Domain(x=Chebyshev(n,[0,2]), y=Fourier(ny,[0,2π]))
    p = EVP(d, variables=[:u], eigenvalue=:s)
    Y,X = meshgrid(d,:y,:x)
    p[:F] = 2 .+ cos.(Y)
    @derive p v dx(dx(v)) + dy(dy(v)) - F*v = u
    @derive_bc p v left(v,x) == 0
    @derive_bc p v right(dx(v),x) == 0
    @equation p s*u == v
    modes(P) = vec(fft(hcat([chebyshev_coefficients(c) for c in eachcol(P)]...),2) ./ ny)
    V = (X.^2 .- 4X) .* cos.(Y)
    v = modes(V)
    u = modes(2cos.(Y) .- (3 .+ cos.(Y)) .* V)
    for aug in (true,false)
        c = @test_logs discretize(p; augment_derived=aug)
        state = aug ? [u;v] : u
        expected = aug ? [v;zeros(n*ny)] : v
        A,B = assemble(c,0.0)
        @test A*state ≈ expected atol=1e-10
        @test B*state ≈ (aug ? [u;zeros(n*ny)] : u) atol=1e-10
        @test reconstruct(c,p,state,0.0,:v) ≈ v atol=1e-10
        lo,hi = c.N_total-n-2,c.N_total
        cr = discretize(p; augment_derived=aug,row_range=(lo,hi))
        Ar,Br = BiGSTARS.assemble_rows(cr,0.0,lo,hi)
        @test Ar ≈ A[lo+1:hi,:] && Br ≈ B[lo+1:hi,:]
        @test reconstruct(cr,p,state,0.0,:v) ≈ v atol=1e-10
    end
end

@testset "Physical residuals of coupled Fourier boundary conditions" begin
    # Evaluate the boundary expressions independently on physical y points.
    # The upper and lower traces have different coefficients and wavenumbers.
    for ny in (5,6)
        n = 9
        a,b = -0.5, 2.5
        d = Domain(z=Chebyshev(n,[a,b]), y=Fourier(ny,[0,2π]), x=FourierTransformed())
        p = EVP(d, variables=[:u,:v], eigenvalue=:s)
        y,z = gridpoints(d,:y,:z)
        Y,Z = meshgrid(d,:y,:z)
        p[:F] = (2 .+ cos.(Y)) .* (1 .+ Z.^2)
        p[:G] = 1 .+ z ./ 5
        @equation p s*u == -dz(dz(u))
        @equation p s*v == dz(v)
        @bc p left(dz(dz(F*u)) + 0.75*dx(dz(v*G)) + s*F*dz(u)) == 0
        @bc p right(dz(F)*u + F*dz(u) + s*(v + dx(u))) == 0
        @bc p left(v) == 0
        c = @test_logs discretize(p)
        # u(z,y) = (1+z+z³) exp(2iy), v(z,y) = (2-z²) exp(-iy)
        u = zeros(ComplexF64,n,ny)
        v = similar(u)
        fill!(v,0)
        u[:,3] = chebyshev_coefficients(1 .+ z .+ z.^3)
        v[:,end] = chebyshev_coefficients(2 .- z.^2)
        state = [vec(u);vec(v)]
        U = cis.(2y)
        V = cis.(-y)
        H = 2 .+ cos.(y)
        s = 0.4 - 0.7im
        for k in (-1.25,0.0,0.8)
            A,B = assemble(c,k)
            r = (A - s*B)*state
            lower = H .* U .* (2*(1+a+a^3) + 4a*(1+3a^2) + (1+a^2)*6a +
                                s*(1+a^2)*(1+3a^2)) +
                    0.75im*k .* V .* (-2a*(1+a/5)+(2-a^2)/5)
            upper = H .* U .* (2b*(1+b+b^3) + (1+b^2)*(1+3b^2)) +
                    s .* ((2-b^2) .* V + im*k*(1+b+b^3) .* U)
            @test to_physical(r[n:n:n*ny],:fourier) ≈ lower atol=1e-10
            @test to_physical(r[n-1:n:n*ny],:fourier) ≈ upper atol=1e-10
            @test to_physical(r[n*ny+n:n:end],:fourier) ≈ (2-a^2) .* V atol=1e-10
            for (lo,hi) in ((0,0),(n-2,n),(n+2,n*ny+2),(2n*ny-1,2n*ny))
                local_cache = discretize(p;row_range=(lo,hi))
                Ar,Br = BiGSTARS.assemble_rows(local_cache,k,lo,hi)
                @test Ar ≈ A[lo+1:hi,:] && Br ≈ B[lo+1:hi,:]
            end
        end
    end
end

@testset "Eady growth rates and buoyancy at both lids" begin
    # The inviscid, y-independent mode of the Eady examples at Ri = 1.
    # Its exact growth rate depends on both eigenvalue-dependent conditions.
    for n in (16,24)
        d = Domain(x=FourierTransformed(), z=Chebyshev(n,[0,1]))
        p = EVP(d, variables=[:psi], eigenvalue=:s)
        p[:U] = gridpoints(d,:z) .- 0.5
        @substitution p Lap(f) = dx(dx(f)) + dz(dz(f))
        @equation p s*Lap(psi) == -U*dx(Lap(psi))
        @bc p left(s*dz(psi) + U*dx(dz(psi)) - dx(psi)) == 0
        @bc p right(s*dz(psi) + U*dx(dz(psi)) - dx(psi)) == 0
        cache = @test_logs discretize(p)
        for k in (-1.6,0.1,1.0,2.0)
            h = abs(k)/2
            growth = sqrt((coth(h)-h)*(h-tanh(h)))
            A,B = assemble(cache,k)
            F = eigen(Matrix(A),Matrix(B))
            i = argmax(map(λ -> isfinite(λ) ? real(λ) : -Inf, F.values))
            λ = F.values[i]
            @test λ ≈ growth atol=1e-9
            coeffs = F.vectors[:,i]
            for t in (-1,1)
                m = 0:n-1
                value = sum(t.^m .* coeffs)
                slope = 2t * sum(m.^2 .* t.^m .* coeffs)
                @test abs((λ + im*k*t/2)*slope - im*k*value) < 1e-9
            end
        end
    end
end

@testset "A forced algebraic field with its own mass has no spare rows" begin
    n = 24
    d = Domain(z=Chebyshev(n,[0,1]))
    function flux(kind)
        p = EVP(d, variables=kind in (:derived,:named) ? [:u] : [:u,:v], eigenvalue=:s)
        @equation p s*u == -dz(dz(u))
        if kind === :derived
            @derive p v (s+1)*v = dz(u)
        elseif kind === :named
            @substitution p H(t) = (s+1)*t
            @derive p H_v = dz(u)
        elseif kind === :sample
            p[:F] = ones(n)
            @equation p v == F*dz(u)
        elseif kind === :time
            @equation p s*v == dz(u)
        else
            @equation p dz(u) == s*v + v
        end
        p
    end
    for kind in (:derived,:named,:sample,:time,:reversed)
        p = flux(kind)
        @bc p left(u) == 0
        @bc p right(u) == 0
        c = @test_logs discretize(p)
        A,B = assemble(c,0.)
        E = eigen(Matrix(A),Matrix(B))
        i = argmin([isfinite(x) ? abs(x-π^2) : Inf for x in E.values])
        λ = E.values[i]
        @test λ ≈ π^2 atol=1e-9
        @compute_setup c E.vectors[:,i] 0.
        @compute slope = dz(u)
        @compute value = v
        factor = kind === :sample ? 1.0 : kind === :time ? λ : λ+1
        @test factor .* value ≈ slope atol=1e-10

        @bc p left(v) == 0
        q = flux(kind)
        @bc q left(v,z,v) == 0
        t = flux(kind)
        @bc t left(v) == 0
        @bc t left(dz(u)) == 0
        for rows in (nothing, (0,n), (n,2n), (0,0))
            @test_throws ArgumentError discretize(p;row_range=rows)
            @test_throws ArgumentError discretize(q;row_range=rows)
            @test_throws ArgumentError discretize(t;row_range=rows)
        end
        valid = flux(kind)
        @bc valid left(v) == 0
        @bc valid right(u) == 0
        A,B = assemble(discretize(valid),0.)
        @test rank(Matrix(A-0.42B)) == 2n
        @test minimum(abs, filter(isfinite,eigvals(Matrix(A),Matrix(B))) .- (π/2)^2) < 1e-9
    end

    # The two conditions on v already imply the same values of u at nonzero s.
    p = EVP(d, variables=[:u], eigenvalue=:s)
    @derive p v dz(dz(v)) = u
    @derive_bc p v left(v) == 0
    @derive_bc p v right(v) == 0
    @equation p s*u == v
    @bc p left(u) == 0
    @bc p right(u) == 0
    for aug in (false,true)
        @test_throws ArgumentError discretize(p;augment_derived=aug)
    end
end

@testset "Equivalent sampled and differential terms cancel before choosing rows" begin
    n = 18
    d = Domain(y=Fourier(5,[0,2π]),z=Chebyshev(n,[0,1]))
    function problem(kind)
        p = EVP(d,variables=[:u],eigenvalue=:s)
        p[:F] = ones(n)
        p[:G] = 1 .+ gridpoints(d,:z)
        p[:H] = 2 .* p[:G]
        @substitution p D4(v) = dz(dz(dz(dz(v))))
        if kind === :samples
            @equation p s*u == -dz(dz(u)) + F*D4(u) - D4(u)
        elseif kind === :commute
            @equation p s*u == -dz(dz(u)) + dy(D4(u)) - D4(dy(u))
        elseif kind === :inside
            @equation p s*u == -dz(dz(u)) + D4(2*G*u) - D4(H*u)
        elseif kind === :profiles
            @equation p s*u == -dz(dz(u)) + 2*G*D4(u) - H*D4(u)
        elseif kind === :matrix
            p[:M] = Diagonal(1:5n)
            @equation p s*u == -dz(dz(u)) + M*(2*G*D4(u) - H*D4(u))
        else
            @equation p s*u == -dz(dz(u))
        end
        @bc p left(u) == 0
        @bc p right(u) == 0
        p
    end
    reference = assemble(discretize(problem(:regular)),0.)
    for kind in (:samples,:commute,:inside,:profiles,:matrix)
        p = problem(kind)
        c = @test_logs discretize(p)
        @test assemble(c,0.) == reference
        @bc p left(dz(u)) == 0
        @bc p right(dz(u)) == 0
        @test_throws ArgumentError discretize(p)
        @test_throws ArgumentError discretize(p;row_range=(0,0))
    end
    p = problem(:profiles)
    p[:H] .= nextfloat.(p[:H])
    @bc p left(dz(u)) == 0
    @bc p right(dz(u)) == 0
    @test_logs discretize(p)  # the fourth derivative is small but nonzero

    # A separately supplied small correction survives cancellation of
    # much larger terms, even when it appears between those terms.
    for kind in (:profiles, :scalars, :uniform_sum)
        r = EVP(Domain(z=Chebyshev(n,[0,1])), variables=[:u], eigenvalue=:s)
        r[:G] = 1 .+ gridpoints(r.domain,:z)
        r[:H] = 2 .* r[:G]
        r[:small] = 1e-30
        @substitution r D4(t) = dz(dz(dz(dz(t))))
        if kind == :profiles
            @equation r s*u == 2*G*D4(u) + small*D4(u) - H*D4(u)
        elseif kind == :scalars
            @equation r s*u == D4(u) + small*D4(u) - D4(u)
        else
            r[:J] = 3 .- r[:G]
            @equation r s*u == small*D4(u) - 3*D4(u) + G*D4(u) + J*D4(u)
        end
        @bc r left(u) == 0
        @bc r right(u) == 0
        @bc r left(dz(u)) == 0
        @bc r right(dz(u)) == 0
        A = first(assemble(discretize(r),0.0))
        @test A[1,5] ≈ 1e-30 * 2^4 * 192  # d⁴T₄/dz⁴ on [0,1]
    end

    q = EVP(Domain(x=FourierTransformed(),z=Chebyshev(n,[0,1])),
            variables=[:u],eigenvalue=:s)
    q[:G] = gridpoints(q.domain,:z)
    q[:H] = 2 .* q[:G]
    @substitution q D4(t) = dz(dz(dz(dz(t))))
    @equation q s*u == -dz(dz(u)) + 2*G*D4(u) + dx(dx(H*D4(u)))
    @bc q left(u) == 0
    @bc q right(u) == 0
    @bc q left(dz(u)) == 0
    @bc q right(dz(u)) == 0
    c = discretize(q)
    @test_throws ArgumentError assemble(c,1.0)
    @test_throws ArgumentError BiGSTARS._sweep_wavenumbers(c,[0.,-1.])
    @test size(first(assemble(c,nextfloat(1.0)))) == (n,n)
    q[:H][end] = nextfloat(q[:H][end])
    @test size(first(assemble(discretize(q),1.0))) == (n,n)
end

@testset "A wavenumber can change the equation matching" begin
    n = 18
    d = Domain(x=FourierTransformed(),z=Chebyshev(n,[0,1]))
    for flip in (false,true)
        p = EVP(d,variables=[:u,:v],eigenvalue=:s)
        @substitution p D(t) = dz(dz(t))
        @substitution p T(t) = D(t) + dx(D(t))
        @equation p s*u == -dx(D(u)) - T(v)
        @equation p s*v == -dx(D(v)) - T(u)
        flip && reverse!(p.equations)
        @bc p left(u) == 0
        @bc p right(u) == 0
        @bc p left(v) == 0
        @bc p right(v) == 0
        c = discretize(p)
        @test BiGSTARS._sweep_wavenumbers(c,[1.,0.]) == [1.,0.]
        for k in (0.,1e-9,1.)
            A,B = assemble(c;k_x=k)
            eig = filter(isfinite,eigvals(Matrix(A),Matrix(B)))
            @test minimum(abs,eig .+ π^2) < 1e-8
            @test minimum(abs,eig .- π^2*(1+2im*k)) < 1e-8
            for (lo,hi) in ((0,0), (0,n), (n,2n))
                part = discretize(p;row_range=(lo,hi))
                @test BiGSTARS.assemble_rows(part,k,lo,hi) == (A[lo+1:hi,:], B[lo+1:hi,:])
            end
        end
    end
    # A standalone dynamic trace needs a surviving mass term, not a z derivative.
    p = EVP(d,variables=[:u],eigenvalue=:s)
    @equation p s*dx(u) == u
    @bc p right(s*u+u) == 0
    c = discretize(p)
    @test_throws ArgumentError assemble(c,0.)
    @test size(first(assemble(c,1.))) == (n,n)
end

@testset "A transformed field cannot disappear on an unbordered grid" begin
    for spec in (Fourier(8,[0,2π]), Chebyshev(8,[0,1])), direct in (true,false)
        d = Domain(x=FourierTransformed(),y=spec)
        p = EVP(d,variables=[:u,:v],eigenvalue=:s)
        if direct
            @equation p s*u == u + dx(v)
        else
            @equation p s*u == u + v + dx(dx(v))
        end
        @equation p s*u == 2*u
        bad = direct ? 0. : 1.
        c = discretize(p)
        @test_throws ArgumentError assemble(c,bad)
        @test_throws ArgumentError assemble(c;k_x=bad)
        A,B = assemble(c,2.)
        @test rank(Matrix(A-0.42B)) == 16
        for (lo,hi) in ((0,0),(1,7),(8,16)), part in
            (BiGSTARS.restrict_cache_rows(c,lo,hi), discretize(p;row_range=(lo,hi)))
            @test_throws ArgumentError BiGSTARS._sweep_wavenumbers(part,[2.,bad])
            @test_throws ArgumentError BiGSTARS.assemble_rows(part,bad,lo,hi)
            @test_throws ArgumentError BiGSTARS._assemble_csr(part,bad,lo,hi)
            @test BiGSTARS.assemble_rows(part,2.,lo,hi) == (A[lo+1:hi,:],B[lo+1:hi,:])
        end
    end
end
