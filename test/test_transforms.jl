using Test
using FFTW

@testset "Transform Round-Trips" begin

    @testset "Large finite intervals and Fourier coefficients" begin
        d = Domain(z=Chebyshev(10, [0.0,1e308]))
        points = [0.,5e307,1e308]
        @test to_physical([0.,1.], d, :z; x=points) ≈ [-1.,0.,1.]
        @test to_physical([1e308,0.], :fourier) == [1e308,1e308]
        @test to_coefficients([1e308,1e308], :fourier) == [1e308,0.]
        @test_throws ArgumentError to_coefficients([NaN,0.], :fourier)
        @test to_physical(ComplexF64[0.,1e308], :fourier) == [1e308,-1e308]
        @test_throws ArgumentError to_physical([1e308,1e308], :fourier)
    end

    @testset "Complex Chebyshev samples and empty expansions" begin
        for n in (2,7,12)
            z = chebyshev_points(n)
            f = @. (1+z) + im*(2-z^2)
            c = to_coefficients(f,:chebyshev)
            @test to_physical(c,:chebyshev;x=z) ≈ f
            @test chebyshev_coefficients(view(f,:)) ≈ c
            @test real.(c) ≈ chebyshev_coefficients(real.(f))
            @test imag.(c) ≈ chebyshev_coefficients(imag.(f))
        end
        @test_throws ArgumentError chebyshev_evaluate(Float64[],[0.])
        @test_throws ArgumentError to_physical(ComplexF64[],:chebyshev;x=[0.])
        @test isempty(chebyshev_evaluate([1.],Float64[]))
        shifted = Base.IdentityUnitRange(0:1)
        @test_throws ArgumentError chebyshev_evaluate(shifted, [0.])
        @test_throws ArgumentError chebyshev_evaluate([1.], shifted)
    end

    @testset "Filtered single Fourier mode" begin
        d = Domain(y=Fourier(1, [0, 2π]))
        for order in (1, 2), f in ([4.0], [3.0+2im])
            @test differentiate(f, d, :y; order, filter=:exp) == zero(f)
        end
        @test BiGSTARS._fourier_filter(:exp, [0.0], 0) == [1.0]
    end

    @testset "Chebyshev: physical -> coefficients -> physical" begin
        N = 32
        x = chebyshev_points(N)
        f = @. sin(π * x)
        c = chebyshev_coefficients(f)
        f_reconstructed = chebyshev_evaluate(c, x)
        @test maximum(abs.(f_reconstructed - f)) < 1e-10
    end

    @testset "Chebyshev: known polynomial" begin
        N = 16
        x = chebyshev_points(N)
        # f(x) = 3 + 2x - x^2 = 3*T_0 + 2*T_1 + (-1/2)*T_0 + (-1/2)*T_2
        #       = 2.5*T_0 + 2*T_1 - 0.5*T_2
        f = @. 3.0 + 2.0 * x - x^2
        c = chebyshev_coefficients(f)
        @test abs(c[1] - 2.5) < 1e-12
        @test abs(c[2] - 2.0) < 1e-12
        @test abs(c[3] - (-0.5)) < 1e-12
        for k in 4:N
            @test abs(c[k]) < 1e-12
        end
    end

    @testset "Fourier: physical -> coefficients -> physical" begin
        N = 32
        L = 2π
        x = fourier_points(N, L)
        f = @. sin(x) + 0.5 * cos(3x)
        c = to_coefficients(f, :fourier)
        f_reconstructed = to_physical(c, :fourier)
        @test maximum(abs.(f_reconstructed - f)) < 1e-10
    end

    @testset "chebyshev_evaluate with Clenshaw" begin
        # T_0 = 1 everywhere
        c = [1.0, 0.0, 0.0, 0.0]
        x = [-1.0, -0.5, 0.0, 0.5, 1.0]
        @test chebyshev_evaluate(c, x) ≈ ones(5)

        # T_1 = x
        c = [0.0, 1.0, 0.0, 0.0]
        @test chebyshev_evaluate(c, x) ≈ x

        # T_2 = 2x^2 - 1
        c = [0.0, 0.0, 1.0, 0.0]
        @test chebyshev_evaluate(c, x) ≈ @. 2x^2 - 1
    end

    @testset "differentiate: Chebyshev on [-1,1]" begin
        domain = Domain(z = Chebyshev(N=32, lower=-1.0, upper=1.0))
        z = gridpoints(domain, :z)

        # d/dz(z^3) = 3z^2
        f = z .^ 3
        df = differentiate(f, domain, :z)
        @test maximum(abs.(df - 3.0 .* z .^ 2)) < 1e-10

        # d²/dz²(z^3) = 6z
        d2f = differentiate(f, domain, :z; order=2)
        @test maximum(abs.(d2f - 6.0 .* z)) < 1e-8
    end

    @testset "differentiate: Chebyshev on [0,1]" begin
        domain = Domain(z = Chebyshev(N=32, lower=0.0, upper=1.0))
        z = gridpoints(domain, :z)

        # d/dz(sin(πz)) = π*cos(πz)
        f = sin.(π .* z)
        df = differentiate(f, domain, :z)
        @test maximum(abs.(df - π .* cos.(π .* z))) < 1e-8
    end

    @testset "differentiate: Fourier (no filter)" begin
        domain = Domain(y = Fourier(N=32, L=2π))
        y = gridpoints(domain, :y)

        # d/dy(sin(y)) = cos(y)
        f = sin.(y)
        df = differentiate(f, domain, :y)
        @test maximum(abs.(df - cos.(y))) < 1e-10

        # d²/dy²(sin(y)) = -sin(y)
        d2f = differentiate(f, domain, :y; order=2)
        @test maximum(abs.(d2f - (-sin.(y)))) < 1e-10
    end

    @testset "differentiate: Fourier with filters" begin
        domain = Domain(y = Fourier(N=32, L=2π))
        y = gridpoints(domain, :y)
        f = sin.(y)

        # Exponential filter — should still be accurate for well-resolved sin(y)
        df_exp = differentiate(f, domain, :y; filter=:exp)
        @test maximum(abs.(df_exp - cos.(y))) < 1e-8

        # 2/3 rule — sin(y) is mode 1, well within 2/3 cutoff
        df_23 = differentiate(f, domain, :y; filter=Symbol("2/3"))
        @test maximum(abs.(df_23 - cos.(y))) < 1e-10

        # Custom filter — identity (no effect)
        df_custom = differentiate(f, domain, :y; filter=(k, kmax) -> 1.0)
        @test maximum(abs.(df_custom - cos.(y))) < 1e-10
    end

    @testset "to_physical domain-aware: maps physical points to reference" begin
        # Coefficients of f(z)=z on a non-[-1,1] domain. Evaluating at the physical
        # grid points must reproduce z (the reference-coords overload would be wrong
        # by the affine map). Covers the visualization.md usage.
        domain = Domain(z = Chebyshev(N=16, lower=0.0, upper=1.0))
        z = gridpoints(domain, :z)
        c = chebyshev_coefficients(z)                       # f(z) = z
        v_phys = to_physical(c, domain, :z; x=z)            # physical x, mapped internally
        @test maximum(abs.(v_phys - z)) < 1e-12

        # A physical point between nodes also maps correctly.
        zq = [0.3, 0.7]
        @test maximum(abs.(to_physical(c, domain, :z; x=zq) - zq)) < 1e-12

        # Fourier coord ignores x and inverse-FFTs.
        dy = Domain(y = Fourier(N=16, L=2π))
        yp = gridpoints(dy, :y)
        fc = to_coefficients(sin.(yp), :fourier)
        @test maximum(abs.(to_physical(fc, dy, :y) - sin.(yp))) < 1e-10
    end

    @testset "differentiate: complex input (Fourier keeps imaginary)" begin
        domain = Domain(y = Fourier(N=32, L=2π))
        y = gridpoints(domain, :y)
        f = exp.(im .* y)                                   # d/dy = i·e^{iy}
        df = differentiate(f, domain, :y)
        @test eltype(df) <: Complex
        @test maximum(abs.(df - im .* exp.(im .* y))) < 1e-10
    end

    @testset "differentiate: complex input (Chebyshev)" begin
        domain = Domain(z = Chebyshev(N=32, lower=-1.0, upper=1.0))
        z = gridpoints(domain, :z)
        f = (z .^ 3) .+ im .* (z .^ 2)                      # d/dz = 3z² + i·2z
        df = differentiate(f, domain, :z)
        @test eltype(df) <: Complex
        @test maximum(abs.(df - (3.0 .* z .^ 2 .+ im .* 2.0 .* z))) < 1e-8
    end

    @testset "differentiate: real input stays real" begin
        domain = Domain(z = Chebyshev(N=16, lower=0.0, upper=1.0))
        z = gridpoints(domain, :z)
        df = differentiate(z .^ 2, domain, :z)
        @test eltype(df) <: Real
    end

end

@testset "Normalized transforms and products near the Float64 limit" begin
    for n in (2, 7, 32)
        d = Domain(y=Fourier(n,[0,2π]), z=Chebyshev(n,[-1,1]))
        for c in (1e308, complex(1.3e308,1.3e308))
            f = fill(c, n)
            for (coord, kind) in ((:y, :fourier), (:z, :chebyshev))
                coeffs = to_coefficients(f, kind)
                @test first(coeffs) == c
                @test all(iszero, coeffs[2:end])
                @test all(iszero, differentiate(f, d, coord))
            end
        end
    end
    n = 32
    d = Domain(y=Fourier(n,[0,2π]))
    y = gridpoints(d, :y)
    f = 1e307 .* cos.(y)
    @test differentiate(f,d,:y) ./ 1e307 ≈ -sin.(y) atol=2e-14
    @test_throws ArgumentError differentiate(1e308 .* cos.(3y), d, :y)
    @test_throws ArgumentError to_coefficients([Inf, Inf], :chebyshev)
    @test_throws ArgumentError to_coefficients([floatmax(Float64),floatmax(Float64),
                                              -floatmax(Float64),-floatmax(Float64)], :chebyshev)
    z = chebyshev_points(n)
    @test chebyshev_coefficients(1e307 .* z) ./ 1e307 ≈ [0.0, 1.0, zeros(n-2)...] atol=2e-14
    vertical = Domain(z=Chebyshev(n,[-1,1]))
    @test_throws ArgumentError differentiate(1e308 .* z.^2,vertical,:z)
    linear = EVP(vertical, variables=[:u], eigenvalue=:s)
    @equation linear s*u == u
    @compute_setup discretize(linear) [0.0; 1e308; zeros(n-2)] 0.0
    @compute slope = dz(u)
    @test slope == [1e308; zeros(n-1)]
    p = EVP(d, variables=[:u,:v], eigenvalue=:s)
    p[:F] = f
    @equation p s*u == F*u
    @equation p s*v == v
    c = discretize(p)
    A, _ = assemble(c,0.0)
    dc = [1.0; zeros(n-1)]
    @test A[1:n,1:n] * dc ./ 1e307 ≈ to_coefficients(cos.(y),:fourier) atol=2e-14
    @compute_setup c [dc; dc] 0.0
    @compute product = F*u
    @test product ./ 1e307 ≈ to_coefficients(cos.(y),:fourier) atol=2e-14
    for b in (1.0, 1e-308)
        @compute_setup c [1e308 .* dc; b .* dc] 0.0
        @compute product = u*v
        @test product ≈ (1e308*b) .* dc
    end
    @compute_setup c [1e308 .* dc; 2 .* dc] 0.0
    @test_throws ArgumentError (@compute overflow = u*v)

    mixed = Domain(y=Fourier(n,[0,2π]), z=Chebyshev(9, [-1,1]))
    Y,Z = meshgrid(mixed,:y,:z)
    q = EVP(mixed, variables=[:u], eigenvalue=:s)
    q[:F] = @. 1e307 * (1 + Z*cos(Y))
    @equation q s*u == F*u
    cache = discretize(q; coeff_tol=0.4)
    e = [1.0; zeros(length(Y)-1)]
    expected = copy(e)
    expected[11] = expected[end-7] = 0.5
    @test first(assemble(cache,0.0)) * e ./ 1e307 ≈ expected atol=2e-14
    @compute_setup cache e 0.0
    @compute product = F*u
    @test product ./ 1e307 ≈ expected atol=2e-14
end
