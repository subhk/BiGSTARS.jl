using BiGSTARS
using LinearAlgebra
using SparseArrays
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

@testset "Folded complex multipliers preserve both components" begin
    for mixed in (false,true)
        z = Chebyshev(12, [-1,1])
        d = mixed ? Domain(y=Fourier(6,[0,2π]), z=z) : Domain(z=z)
        Z = gridpoints(d,:z)
        F = 2 .+ Z
        if mixed
            Y,Zgrid = meshgrid(d,:y,:z)
            F = @. 2 + Zgrid + cos(Y)
        end
        H = 2 .* Z .- 1
        c = 0.3 + 0.7im
        p = EVP(d, variables=[:u], eigenvalue=:s)
        q = EVP(d, variables=[:u], eigenvalue=:s)
        for problem in (p,q)
            problem[:F], problem[:H], problem[:c] = F,H,c
        end
        @test_throws ArgumentError p[:bad] = c .* H
        @equation p s*u == (F+c*H)*u + (F+c*H)*dz(u)
        @equation q s*u == F*u + c*H*u + F*dz(u) + c*H*dz(u)
        @bc p left(dz((F+c*H)*u)) == 0
        @bc q left(dz(F*u) + c*dz(H*u)) == 0
        cp,cq = discretize(p),discretize(q)
        A,B = assemble(cp, 0.)
        Aq,Bq = assemble(cq, 0.)
        @test A ≈ Aq && B ≈ Bq
        x = [cis(j/5) for j in 1:cp.N_total]
        @compute_setup cp x 0
        @compute folded = (F+c*H)*u
        @compute split = F*u + c*H*u
        @test folded ≈ split
        @test Set(keys(p.parameters)) == Set(keys(cp.source_problem.parameters)) == Set((:F,:H,:c))
    end
end

@testset "Supplied operators act on Chebyshev T coefficients" begin
    n = 24
    d = Domain(z=Chebyshev(n, [-1,1]))
    # Exact first derivative in T coefficients. This matrix does not commute
    # with the conversion of an equation into the second derivative basis.
    M = zeros(n,n)
    for j in 1:n-1, i in j-1:-2:0
        M[i+1,j+1] = i == 0 ? j : 2j
    end
    p = EVP(d, variables=[:u], eigenvalue=:s)
    p[:M] = M
    p[:D] = Diagonal(1.0:n)
    @equation p s*u == M*u - dz(dz(u))
    q = EVP(d, variables=[:u], eigenvalue=:s)
    @equation q s*u == dz(u) - dz(dz(u))
    for prob in (p,q)
        @bc prob left(u) == 0
        @bc prob right(u) == 0
    end
    c = discretize(p)
    A,B = assemble(c, 0.0)
    ref, mass = assemble(discretize(q), 0.0)
    @test A ≈ ref
    @test B == mass
    λ = filter(isfinite, eigvals(Matrix(A),Matrix(B)))
    @test minimum(abs, λ) ≈ (π^2+1)/4 atol=1e-10

    u = ComplexF64[sin(j) + im*cos(j) for j in 1:n]
    initial = copy(u)
    @compute_setup c u 0.0
    @compute flat = 2*M*u
    @compute grouped = 2*(M*u)
    @compute composed = M*D*u
    @compute combined = (M+2*D)*u
    @test flat ≈ grouped ≈ 2*M*u
    @test composed ≈ M*(p[:D]*u)
    @test combined ≈ (M+2*p[:D])*u
    @test u == initial

    r = EVP(d, variables=[:u], eigenvalue=:s)
    r[:M], r[:D] = sparse(M), p[:D]
    @equation r s*M*D*u == -dz(dz(u))
    @bc r left(u) == 0
    @bc r right(u) == 0
    _, Br = assemble(discretize(r), 0.0)
    @test Br ≈ B*M*p[:D]
end

@testset "Supplied complex Fourier operators" begin
    d = Domain(y=Fourier(7, [0,2π]))
    p = EVP(d, variables=[:u], eigenvalue=:s)
    M = spdiagm(0 => im .* [0,1,2,3,-3,-2,-1])
    p[:M] = M
    @test p[:M] === M
    @test_throws ArgumentError (p[:F] = fill(1+im, 7, 1))
    @equation p s*u == M*u
    c = discretize(p)
    @test first(assemble(c, 0.0)) ≈ M
    x = ComplexF64.(1:7)
    @compute_setup c x 0.0
    @compute applied = 2*M*u
    @test applied ≈ 2*M*x
end

@testset "Right-hand matrices compose into the state in assembly and @compute" begin
    d = Domain(y=Fourier(7, [0,2π]))
    x = ComplexF64[1,0,0,0,0,0,0]
    for (form, expected) in ((:derivative, im), (:right, 2), (:left, 2), (:outer, 0))
        p = EVP(d, variables=[:u], eigenvalue=:s)
        p[:M] = sparse([2], [1], [1.0], 7, 7)
        p[:D] = Diagonal(1.0:7)
        if form == :derivative
            @substitution p op(t) = dy(t)*M
        elseif form == :right
            @substitution p op(t) = D*t*M
        elseif form == :left
            @substitution p op(t) = D*M*t
        else
            @substitution p op(t) = M*dy(t)
        end
        @equation p s*u == op(u)
        c = discretize(p)
        A, _ = assemble(c, 0.0)
        @compute_setup c x 0.0
        @compute y = op(u)
        @test (A*x)[2] == expected
        @test y ≈ A*x
        @compute scaled = op(u)*3
        @test scaled ≈ 3y
    end
end

@testset "Sampled fields are multiplied before projection" begin
    n = 8
    d = Domain(z=Chebyshev(n, [-1,1]))
    z = gridpoints(d, :z)
    x = zeros(ComplexF64, n)
    x[end] = 1
    for form in (:fg, :gf, :nested, :right, :square)
        p = EVP(d, variables=[:u], eigenvalue=:s)
        p[:F], p[:G] = z, z.^2
        if form == :fg
            @substitution p op(t) = F*G*t
        elseif form == :gf
            @substitution p op(t) = G*F*t
        elseif form == :nested
            @substitution p op(t) = F*(G*t)
        elseif form == :right
            @substitution p op(t) = F*t*G
        else
            @substitution p op(t) = F*F*t
        end
        @equation p s*u == op(u)
        c = discretize(p)
        @test length(p.parameters) == 2
        @compute_setup c x 0.0
        @compute y = op(u)
        A, _ = assemble(c, 0.0)
        # z^3*T7 = (T10 + 3T8 + 3T6 + T4)/8, z^2*T7 = (T9 + 2T7 + T5)/4.
        expected = form == :square ? [0,0,0,0,0,1/4,0,1/2] : [0,0,0,0,1/8,0,3/8,0]
        @test A*x ≈ expected
        @test y ≈ expected
    end
    # A supplied matrix between profiles prevents fusion.
    p = EVP(d, variables=[:u], eigenvalue=:s)
    p[:F], p[:M] = z, Diagonal(1.0:n)
    @equation p s*u == F*M*F*u
    c = discretize(p)
    @compute_setup c x 0.0
    @compute y = F*M*F*u
    @test y ≈ [0,0,0,0,0,7/4,0,7/4]
    @test first(assemble(c, 0.0))*x ≈ y

    # A transformed derivative is a scalar, so there is still just one
    # projection of the multiplier. A resolved derivative stays in place.
    d = Domain(x=FourierTransformed(), z=Chebyshev(n, [-1,1]))
    p = EVP(d, variables=[:u], eigenvalue=:s)
    p[:F] = z
    @equation p s*u == F*dx(F*u)
    c = discretize(p)
    @compute_setup c x 0.5
    @compute q = F*dx(F*u)
    @test q ≈ 0.5im .* [0,0,0,0,0,1/4,0,1/2]
    @test q ≈ first(assemble(c, 0.5))*x
    @compute r = F*dz(F*u)
    @compute r_inner = F*u
    @compute_setup c r_inner 0.5
    @compute r_outer = F*dz(u)
    @test r ≈ r_outer

    # A vanishing product cannot change the equation basis or BC count.
    p = EVP(d, variables=[:u], eigenvalue=:s)
    p[:F], p[:G] = z .< 0, z .> 0
    @equation p s*u == u + F*G*dz(dz(u))
    c = @test_logs discretize(p)
    A, B = assemble(c, 0.0)
    @test A == B == I(n)
    p[:F] = p[:G] = fill(1e200, n)
    @test_throws ArgumentError discretize(p)
end

@testset "Field products preserve the highest resolved modes" begin
    n, ny = 12, 5
    d = Domain(z=Chebyshev(n, [-1,1]), y=Fourier(ny, [0,2π]))
    Y,Z = meshgrid(d, :y, :z)
    z = gridpoints(d,:z)
    P = @. 2 + Z^3 + 0.1cos(Y)
    for (F,G) in ((2 .+ z.^3, ones(n)), (P, ones(n)), (vec(P), ones(n)))
        function pencil(which)
            p = EVP(d, variables=[:u], eigenvalue=:s)
            p[:F], p[:G] = F, G
            p[:M] = sparse(1.0I, n*ny, n*ny)
            if which == :plain
                @equation p s*u == -F*dz(dz(u)) + u
            elseif which == :flat
                @equation p s*u == -F*G*dz(dz(u)) + u
            elseif which == :operator
                @equation p s*u == -F*M*dz(dz(u)) + u
            elseif which == :negated
                @equation p s*u == -(F*M)*dz(dz(u)) + u
            elseif which == :right
                @equation p s*u == -dz(dz(u))*(F*G) + u
            else
                @equation p s*u == -F*(G*dz(dz(u))) + u
            end
            @bc p left(u) == 0
            @bc p right(u) == 0
            return p
        end
        A,B = assemble(discretize(pencil(:plain)), 0.0)
        # u = T11 - T9 has zero traces. The C^(2)_8 coefficient of
        # -z^3*u'' is -98/33 by the three-term recurrence, including
        # the contribution from the mode beyond the truncated T grid.
        @test A[9,12] - A[9,10] ≈ -98/33
        for which in (:flat, :right, :grouped, :operator, :negated)
            p = pencil(which)
            M,N = assemble(discretize(p), 0.0)
            @test M ≈ A
            @test N == B
            rows = discretize(p; row_range=(7,16))
            @test BiGSTARS.assemble_rows(rows, 0.0, 7, 16)[1] ≈ A[8:16,:]
        end
    end
    # Exercise both profile broadcasting and a nonzero Fourier shift in a
    # second-order equation, including the highest retained interior rows.
    for F in (z.^3, @. Z^3 * (1 + 0.1cos(Y)))
        G = z.^4
        H = F .* G
        function product_cache(form; kwargs...)
            p = EVP(d, variables=[:u], eigenvalue=:s)
            p[:F], p[:G], p[:H] = F, G, H
            if form == :reference
                @equation p s*u == -(2 + H)*dz(dz(u))
            elseif form == :fg
                @equation p s*u == -(2 + F*G)*dz(dz(u))
            else
                @equation p s*u == -(2 + G*F)*dz(dz(u))
            end
            @bc p left(u) == 0
            @bc p right(u) == 0
            return discretize(p; kwargs...)
        end
        A, B = assemble(product_cache(:reference), 0.0)
        for form in (:fg, :gf)
            M, N = assemble(product_cache(form), 0.0)
            @test M ≈ A
            @test N == B
            rows = product_cache(form; row_range=(7,16))
            @test BiGSTARS.assemble_rows(rows, 0.0, 7, 16)[1] ≈ A[8:16,:]
        end
    end
end
