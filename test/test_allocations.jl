using Test, BiGSTARS, LinearAlgebra, SparseArrays

# Compare warmed Julia heap traffic with the actual sparse arrays. Fixed
# headroom covers expression lowering and allocator differences across Julia
# releases. Neither compilation nor native solver memory belongs in this test.
function _warmed_bytes(f::F) where F
    f()
    return @allocated f()
end

_csc_bytes(M) = sizeof(M.colptr) + sizeof(rowvals(M)) + sizeof(nonzeros(M))

@testset "Periodic convolution stores only retained shifts and owned rows" begin
    n = 32
    d = Domain(y=Fourier(n, [0,2π]), z=Fourier(n, [0,2π]))
    Y, Z = meshgrid(d, :y, :z)
    p = EVP(d, variables=[:u], eigenvalue=:s)
    p[:F] = @. cos(Y)*cos(Z)
    @equation p s*u == F*u
    c = discretize(p)
    A = first(assemble(c, 0.0))
    @test nnz(A) == 4n^2
    x = reshape([cis(0.123j) for j in 1:n^2], n, n)
    expected = sum(circshift(x, (dy,dz)) for dy in (-1,1), dz in (-1,1)) ./ 4
    @test A*vec(x) ≈ vec(expected)
    @compute_setup c vec(x) 0.0
    @compute y = F*u
    @test y ≈ vec(expected)
    @test _warmed_bytes(() -> discretize(p)) < 1024^2
    # A delta in physical space has an entirely full spectrum. Even then
    # building a single output row should allocate only linear storage.
    for shifts in (4, n^2)
        if shifts == n^2
            p[:F] = zeros(n,n)
            p[:F][1,1] = 1
        end
        one_row() = discretize(p; row_range=(n+1,n+2))
        @test _warmed_bytes(one_row) < 512*1024
        row = first(BiGSTARS.assemble_rows(one_row(), 0.0, n+1, n+2))
        @test nnz(row) == shifts
        @test shifts == 4 ? row == A[n+2:n+2,:] : all(==(1/n^2), nonzeros(row))
    end
end

@testset "Only the sampled column and diagonal-scaled output row are needed" begin
    n = 1024
    p = EVP(Domain(y=Fourier(n,[0,2π])), variables=[:u], eigenvalue=:s)
    batch = zeros(n,256)
    batch[1,100] = 1
    p[:F] = view(batch, :, 100)
    p[:M] = Diagonal(ComplexF64[j + im for j in 1:n])
    @equation p s*u == M*F*u
    build() = discretize(p; row_range=(7,8))
    @test _warmed_bytes(build) < 512*1024
    c = build()
    @test Base.summarysize(c) < 256*1024
    batch[1,100] = 0
    p[:M][8,8] = -1
    row = first(BiGSTARS.assemble_rows(c, 0.0, 7, 8))
    @test nnz(row) == n
    @test all(==((8+im)/n), nonzeros(row))
    @compute_setup c ones(n) 0
    @compute out = M*F*u
    @test out[8] ≈ 8+im
end

@testset "Diagonal Fourier elimination uses linear storage" begin
    n = 1024
    p = EVP(Domain(y=Fourier(n,[0,2π])), variables=[:u], eigenvalue=:s)
    @derive p v v - dy(dy(v)) = u
    @equation p s*u == v
    c = discretize(p; augment_derived=false)
    @test _warmed_bytes(() -> assemble(c, 0.0)) < 1024^2
    A, B = assemble(c, 0.0)
    modes = [0:n÷2-1; -n÷2:-1]
    @test nnz(A) == nnz(B) == n
    @test diag(A) ≈ 1 ./ (1 .+ modes.^2)
    @test reconstruct(c, p, ones(n), 0., :v) ≈ diag(A)
    q = EVP(p.domain, variables=[:u], eigenvalue=:s)
    @derive q v dy(dy(v)) = u
    @equation q s*u == v
    singular = discretize(q; augment_derived=false)
    @test_throws SingularException assemble(singular, 0.)
    @test_throws SingularException reconstruct(singular, q, ones(n), 0., :v)
end

@testset "Products of known sums stay linear in the number of factors" begin
    p = EVP(Domain(y=Fourier(16,[0,2π])), variables=[:u], eigenvalue=:s)
    p[:F] = fill(0.4,16)
    p[:H] = fill(0.6,16)
    @substitution p P(t) = (F+H)*(F+H)*(F+H)*(F+H)*(F+H)*t
    @equation p s*u == P(P(u))
    c = discretize(p)
    @test _warmed_bytes(() -> discretize(p)) < 512*1024
    x = ones(16)
    @test first(assemble(c, 0.0))*x ≈ x
    @compute_setup c x 0.0
    product() = @compute out = P(P(u))
    @test product() ≈ x
    @test _warmed_bytes(product) < 512*1024

    # Complex scalars may be multiplied by real physical samples.
    p[:c] = 1im
    @substitution p P(t) = (F+c*H)*(F+c*H)*(F+c*H)*(F+c*H)*(F+c*H)*t
    complex_cache = discretize(p)
    @test _warmed_bytes(() -> discretize(p)) < 512*1024
    @compute_setup complex_cache x 0.0
    @test product() ≈ first(assemble(complex_cache,0.0))*x ≈ (0.4+0.6im)^10 * x
    @test _warmed_bytes(product) < 512*1024

    q = EVP(Domain(z=Chebyshev(16,[-1,1])), variables=[:u], eigenvalue=:s)
    q[:F], q[:H] = p[:F], p[:H]
    @substitution q P(t) = (F+H)*(F+H)*(F+H)*(F+H)*(F+H)*t
    @equation q s*u == dz(u)
    @bc q left(P(P(u))) == 0
    @test _warmed_bytes(() -> discretize(q)) < 512*1024
    @test first(assemble(discretize(q), 0.0))[end,:] == (-1.).^(0:15)
end

@testset "Bounded Chebyshev transform plans" begin
    # Each task transforms T₂ on its own grid. Exercise eviction while
    # other transforms can still hold references to the same plans.
    jobs = map(repeat(4:20, 2)) do n
        Threads.@spawn begin
            values = [cospi(2j / (n-1)) for j in 0:n-1]
            coeffs = BiGSTARS.chebyshev_coefficients(values)
            coeffs[3] -= 1
            maximum(abs, coeffs) < 1e-13
        end
    end
    @test all(fetch.(jobs))
    @test length(BiGSTARS._dct1_plan_cache) <= BiGSTARS._DCT1_PLAN_LIMIT
    @test BiGSTARS._dct1_plan(16) === BiGSTARS._dct1_plan(16)
end

@testset "Sparse allocation regressions" begin
    ny, nz = 128, 32
    d = Domain(x=FourierTransformed(), y=Fourier(ny, [0, 2π]), z=Chebyshev(nz, [-1, 1]))
    p = EVP(d, variables=[:u], eigenvalue=:s)
    @equation p s*u == dz(dz(u)) + dy(dy(u)) + dx(dx(u))
    @bc p left(dz(u) + u) == 0
    @bc p right(dz(u) + s*dx(u)) == 0
    cache = discretize(p)
    storage = sum(_csc_bytes, values(cache.A_components)) + sum(_csc_bytes, values(cache.B_components))
    @test _warmed_bytes(() -> discretize(p)) < 2storage + 256*1024
    # A single owned row must not trigger a full-grid derivative lift.
    @test _warmed_bytes(() -> discretize(p; row_range=(0, 1))) < 1024^2

    A, B = assemble(cache, 1.25)
    @test _warmed_bytes(() -> assemble(cache, 1.25)) < 2*(_csc_bytes(A) + _csc_bytes(B)) + 64*1024
    @test _warmed_bytes(() -> BiGSTARS._to_csr(A)) < sum(sizeof, BiGSTARS._to_csr(A)) + 64*1024
    csr() = BiGSTARS._assemble_csr(cache, 1.25, 0, cache.N_total)
    capacity = sum(rows -> sum(sizeof, rows), csr())
    @test _warmed_bytes(csr) < capacity + 128*1024
    @test csr() == map(BiGSTARS._to_csr, (A, B))
    # The single-active-power shortcut still returns independent CSC arrays.
    A0, B0 = assemble(cache, 0.0)
    for (out, source) in ((A0, cache.A_components[()]), (B0, cache.B_components[()]))
        @test out == source
        @test out.colptr !== source.colptr
        @test rowvals(out) !== rowvals(source)
        @test nonzeros(out) !== nonzeros(source)
    end

    @testset "Refill owned CSR rows, including vanishing powers" begin
        rs, re = nz + 5, 7nz - 1
        for c in (cache, discretize(p; row_range=(rs, re)))
            for (side, components) in enumerate((c.A_components, c.B_components))
                work = BiGSTARS._union_template(components, rs, re, cache.N_total)
                values_buffer = work.vals
                for k in (1.25, 0.0, -0.7)
                    kv = BiGSTARS._k_values(c, k)
                    BiGSTARS._fill_union_values!(work, components, kv)
                    expected = assemble(cache, k)[side][rs+1:re, :]
                    @test work.vals === values_buffer
                    # CSR keeps explicit zeros at positions absent for this k.
                    trans = SparseMatrixCSC(cache.N_total, re-rs, Int.(work.rowptr) .+ 1,
                                            Int.(work.colind) .+ 1, copy(work.vals))
                    @test sparse(transpose(trans)) == expected
                    @test _warmed_bytes(() -> BiGSTARS._fill_union_values!(work, components, kv)) < 8192
                end
            end
        end
    end

    @testset "Periodic boundary convolution" begin
        d2 = Domain(y=Fourier(48, [0, 2π]), z=Chebyshev(24, [-1, 1]))
        q = EVP(d2, variables=[:v], eigenvalue=:s)
        Y, Z = meshgrid(d2, :y, :z)
        q[:F] = @. exp(0.7cos(Y)) + Z
        @equation q s*v == dz(dz(v))
        @bc q left(v) == 0
        @bc q right(dz(F*v)) == 0
        c = discretize(q)
        size_ab = sum(_csc_bytes, assemble(c, 0.0))
        @test _warmed_bytes(() -> discretize(q)) < 3size_ab + 512*1024
    end
end

@testset "Postprocessing without full multiplication matrices" begin
    @testset "Products of computed sums stay grouped" begin
        d = Domain(z=Chebyshev(16, [-1,1]))
        p = EVP(d, variables=[:u,:v], eigenvalue=:s)
        p[:F] = ones(16)
        @equation p s*u == u
        @equation p s*v == v
        c = discretize(p)
        @compute_setup c fill(0.02,32) 0.0
        product() = @compute y = F*(u+v)*(u+v)*(u+v)*(u+v)*(u+v)*(u+v)*(u+v)
        @compute expected = (u+v)*(u+v)*(u+v)*(u+v)*(u+v)*(u+v)*(u+v)
        @test product() ≈ expected
        @test _warmed_bytes(product) < 256*1024
    end

    for d in (Domain(x=FourierTransformed(), z=Chebyshev(9, [-2, 1]), y=Fourier(7, [0, 4])),
              Domain(x=FourierTransformed(), y=Fourier(7, [0, 4]), z=Fourier(9, [-2, 1])))
        p = EVP(d, variables=[:u,:v], eigenvalue=:s)
        Y, Z = meshgrid(d, :y, :z)
        p[:F] = vec(@. cos(1.5Y) + sin(2.7Z))
        @equation p s*u == dy(u)
        @equation p s*v == dx(v)
        c = discretize(p; coeff_tol=1e-6)
        n = c.N_per_var
        x = ComplexF64[sin(1.23j) + im*cos(0.84j) for j in 1:2n]
        original = copy(x)
        u, v = x[1:n], x[n+1:end]
        @compute_setup c x 0.7
        @compute deriv = dz(dz(u)) + dy(dx(v))
        @compute product = u*v
        @compute scaled = F*v
        # Compare to explicitly constructed operators, including the two
        # different coefficient layouts and the physical field's cutoff.
        Dy = BiGSTARS.discretize_expr_in_T(BiGSTARS.DerivNode(BiGSTARS.VarNode(:u), :y), p, n)
        Dz = BiGSTARS.discretize_expr_in_T(BiGSTARS.DerivNode(BiGSTARS.VarNode(:u), :z), p, n)
        M = isnothing(BiGSTARS._find_chebyshev_dim(d)) ?
            BiGSTARS._fourier_2d_coeff_multiply(reshape(u, 9, 7)) :
            BiGSTARS._build_2d_coeff_multiply(u, d, :z, :y)
        F = BiGSTARS.discretize_expr_in_T(BiGSTARS.ParamNode(:F), p, n,
                                          BiGSTARS.DiscretizationContext(1e-6))
        @test deriv ≈ Dz*(Dz*u) + 0.7im*(Dy*v)
        @test product ≈ M*v
        @test scaled ≈ F*v
        @test x == original
    end

    d = Domain(y=Fourier(32, [0, 2π]), z=Chebyshev(24, [-1, 1]))
    p = EVP(d, variables=[:u], eigenvalue=:s)
    @equation p s*u == dy(u)
    c = discretize(p)
    x = ComplexF64[sin(1.23j) + im*cos(0.84j) for j in 1:c.N_total]
    @compute_setup c x 0.7
    compute_square() = @compute square = u*u
    @test _warmed_bytes(compute_square) < 5*sizeof(x) + 64*1024

    # T₁*(1-2T₂) = -T₃. A perturbation below the entry cutoff must
    # disappear after the two contributions to T₁ have been summed.
    # The last Fourier shift also wraps the input back to the first mode.
    left, right = zeros(ComplexF64, 6, 5), zeros(ComplexF64, 6, 5)
    left[1, 1], left[2, 1], left[3, 1] = 1, 2.4e-14, -2 + 2e-14
    left[1, end] = im
    right[2, 2] = 1
    expected = zeros(ComplexF64, 6, 5)
    expected[4, 2] = left[3, 1] / 2
    expected[2, 1] = im
    @test BiGSTARS._mixed_product(vec(left), vec(right), 6, 5) == vec(expected)
end

@testset "Multiplication operator allocations" begin
    # A grouped coefficient must retain the banded ultraspherical product.
    # Converting u'' back to T first creates a nearly dense vertical block.
    d = Domain(y=Fourier(16, [0,2π]), z=Chebyshev(128, [-1,1]))
    p = EVP(d, variables=[:u], eigenvalue=:s)
    p[:F] = 2 .+ gridpoints(d, :z).^3
    p[:G] = ones(128)
    @equation p s*u == -F*G*dz(dz(u)) + u
    @bc p left(u) == 0
    @bc p right(u) == 0
    @test _warmed_bytes(() -> discretize(p)) < 2*1024^2
    @test nnz(assemble(discretize(p), 0.0)[1]) < 12*128*16

    # Compare the column recurrence with the full padded Jacobi recurrence.
    # The field is complex and has zeros inside its band.
    for n in (3, 12), order in (1, 3)
        a = ComplexF64[0.1+0.4im, 0, -0.2, 0.51im, 0, 0.7, 0.82im]
        padded = n + length(a)
        J = zeros(padded, padded)
        for j in 1:padded-1
            J[j+1,j] = j / (2*(j-1+order))
            J[j,j+1] = (j+2order-1) / (2*(j+order))
        end
        previous, current = Matrix{Float64}(I, padded, padded), J
        ref = a[1] * previous + a[2] * current
        for m in 3:length(a)
            previous, current = current, 2J * current - previous
            ref .+= a[m] .* current
        end
        actual = BiGSTARS.ultraspherical_multiplication_operator(a, n, order)
        @test actual ≈ ref[1:n, 1:n]
    end
    a = ComplexF64[sin(0.42j) + im*cos(1.31j) for j in 1:32]
    @test _warmed_bytes(() -> BiGSTARS.ultraspherical_multiplication_operator(a, 32, 2)) < 256*1024

    # Resolve both layouts of a fully sampled coefficient. Check row ownership
    # across the last two traces of one mode and the start of the next mode.
    ny, nz = 24, 12
    d = Domain(z=Chebyshev(nz, [-1.7, 0.2]), y=Fourier(ny, [0.1, 4.1]))
    Y, Z = meshgrid(d, :y, :z)
    field = @. 1.8 + cos(0.1Y) + sin(0.2Y)*Z + Z^2 + cos(2Y)*sqrt(1.9+Z)
    rs, re = 4nz-3, 4nz+2
    for f in (field, vec(field))
        p = EVP(d, variables=[:u], eigenvalue=:s)
        p[:F] = f
        @equation p s*u == F*dy(u) + dz(dz(u))
        @bc p left(u) == 0
        @bc p right(u) == 0
        restricted() = discretize(p; row_range=(rs, re))
        @test _warmed_bytes(restricted) < 2*1024^2
        A, B = assemble(discretize(p), 0.0)
        rows = BiGSTARS.assemble_rows(restricted(), 0.0, rs, re)
        @test rows[1] ≈ A[rs+1:re, :]
        @test rows[2] ≈ B[rs+1:re, :]
        ref = BiGSTARS.discretize_expr(only(p.equations).rhs, p, ny*nz, 2)
        interior = [i for i in axes(A,1) if mod1(i, nz) <= nz-2]
        @test A[interior, :] ≈ ref[interior, :]
    end
end

@testset "Nested Fourier products on owned rows" begin
    for matrix in (false, true)
        sizes = map((512, 1024)) do n
            d = Domain(y=Fourier(n,[0,2π]))
            p = EVP(d, variables=[:u], eigenvalue=:s)
            p[:F] = 1 .+ 0.5 .* cos.(gridpoints(d,:y))
            p[:G] = [1.0; zeros(n-1)]
            if matrix
                p[:M] = Diagonal(im .* [0:n÷2-1; -n÷2:-1])
                @equation p s*u == F*M*G*u
            else
                @equation p s*u == F*dy(G*u)
            end
            build() = discretize(p; row_range=(1,2))
            row = first(BiGSTARS.assemble_rows(build(),0.0,1,2))
            # At output mode 1 the intermediate modes are 1, 0, and 2,
            # weighted by 1, 1/4, and 1/4. Each input contributes 1/n.
            @test nnz(row) == n
            @test all(x -> x ≈ 1.5im/n, nonzeros(row))
            _warmed_bytes(build)
        end
        @test sizes[2] < 3sizes[1]
        @test sizes[2] < 2 * 1024^2
    end

    # The same row traversal must wrap independently on each periodic axis.
    d = Domain(y=Fourier(7,[0,2π]), z=Fourier(6,[-1,1]))
    Y,Z = meshgrid(d,:y,:z)
    p = EVP(d, variables=[:u], eigenvalue=:s)
    p[:F] = @. cos(Y) * (1 + sin(π*Z))
    p[:G] = reshape([sin(j^2) for j in 1:length(Y)], size(Y))
    p[:M] = Diagonal([cis(j/7) for j in 1:length(Y)])
    @equation p s*u == dy(G*dz(F*M*G*dy(u)))
    full = first(assemble(discretize(p),0.0))
    for (lo,hi) in ((0,1), (4,16), (39,42))
        c = discretize(p; row_range=(lo,hi))
        @test first(BiGSTARS.assemble_rows(c,0.0,lo,hi)) ≈ full[lo+1:hi,:]
    end

    sizes = map((256, 512)) do ny
        nz = 8
        d = Domain(y=Fourier(ny,[0,2π]), z=Chebyshev(nz,[-1,1]))
        p = EVP(d, variables=[:u], eigenvalue=:s)
        p[:F] = zeros(nz,ny)
        p[:F][:,1] .= 1
        @equation p s*u == dy(F*u)
        build() = discretize(p; row_range=(nz,nz+1))
        row = first(BiGSTARS.assemble_rows(build(),0.0,nz,nz+1))
        expected = zeros(ComplexF64,nz*ny)
        expected[1:nz:end] .= im/ny
        @test vec(Array(row)) ≈ expected
        _warmed_bytes(build)
    end
    @test sizes[2] < 3sizes[1]
    @test sizes[2] < 6 * 1024^2

    # Inner and outer Fourier derivatives apply to different mode indices.
    nz, ny = 8, 7
    d = Domain(y=Fourier(ny,[0,2π]), z=Chebyshev(nz,[-1,1]))
    Y,Z = meshgrid(d,:y,:z)
    p = EVP(d, variables=[:u], eigenvalue=:s)
    p[:F] = @. cos(Y) * Z
    @equation p s*u == 2dy(dy(F*dy(u)))
    x = [cis(0.13j) for j in 1:length(Y)]
    full = discretize(p)
    @compute_setup full x 0.0
    @compute expected = 2dy(dy(F*dy(u)))
    @test first(assemble(full,0.0))*x ≈ expected
    for (lo,hi) in ((0,1), (7,18), (45,56))
        c = discretize(p; row_range=(lo,hi))
        @test first(BiGSTARS.assemble_rows(c,0.0,lo,hi))*x ≈ expected[lo+1:hi]
    end
end

@testset "Sampled Chebyshev profiles use linear workspace in @compute" begin
    for ny in (1, 5), broadband in (false, true)
        sizes = map((512, 1024)) do nz
            z = Chebyshev(nz,[-1,1])
            d = ny == 1 ? Domain(z=z) : Domain(y=Fourier(ny,[0,2π]), z=z)
            p = EVP(d, variables=[:u,:v], eigenvalue=:s)
            p[:F] = broadband ? [1.0; zeros(nz-1)] : 1 .+ gridpoints(d,:z).^2
            @equation p s*u == u
            @equation p s*v == v
            c = discretize(p)
            coeffs = chebyshev_coefficients(p[:F])
            u = zeros(ComplexF64,nz,ny)
            u[1,:] .= cis.(1:ny)
            v = zeros(ComplexF64,nz,ny)
            v[:,1] .= coeffs
            @compute_setup c [vec(u); vec(v)] 0.0
            sampled() = @compute a = F*u
            @compute from_fields = v*u
            @test sampled() ≈ from_fields
            @test sampled() ≈ vec(coeffs * u[1:1,:])
            _warmed_bytes(sampled)
        end
        @test sizes[2] < 3sizes[1]
        @test sizes[2] < 1024^2
    end
end
