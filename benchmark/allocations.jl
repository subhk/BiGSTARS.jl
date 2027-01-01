# Run from the repository root with julia --project=. benchmark/allocations.jl
# For a distributed sweep use an environment with the MPI extension installed.
using BiGSTARS
using LinearAlgebra: Diagonal
using Printf

# Exclude compilation and report cumulative Julia allocations separately from
# the storage reachable through the returned value. Both are in binary MiB.
function report(f, label)
    result = f()
    bytes = minimum((@allocated f()) for _ in 1:3)
    @printf("%-35s %12.3f %12.3f\n", label, bytes / 2^20, Base.summarysize(result) / 2^20)
    return result
end

function eady()
    d = Domain(x=FourierTransformed(), y=Fourier(60, [0, 1]), z=Chebyshev(30, [0, 1]))
    p = EVP(d, variables=[:psi], eigenvalue=:s)
    z = gridpoints(d, :z)
    p[:U] = z .- 0.5
    p[:E] = 1e-12
    @substitution p LapH(A) = dx(dx(A)) + dy(dy(A))
    @substitution p Lap(A) = LapH(A) + dz(dz(A))
    @equation p s*Lap(psi) == -U*dx(Lap(psi)) + E*LapH(Lap(psi))
    @bc p left(s*dz(psi) + U*dx(dz(psi)) - dx(psi)) == 0
    @bc p right(s*dz(psi) + U*dx(dz(psi)) - dx(psi)) == 0
    return p
end

function serial()
    @printf("%-35s %12s %12s\n", "Julia $(VERSION) (MiB)", "allocated", "retained")
    for (name, ny, nz) in (("Dirichlet", 128, 32), ("Varying boundary", 64, 32))
        d = Domain(x=FourierTransformed(), y=Fourier(ny, [0, 2π]), z=Chebyshev(nz, [-1, 1]))
        p = EVP(d, variables=[:u], eigenvalue=:s)
        @bc p left(u) == 0
        if name == "Dirichlet"
            @equation p s*u == dz(dz(u))
            @bc p right(u) == 0
        else
            Y, Z = meshgrid(d, :y, :z)
            p[:F] = @. 2 + sin(Y) + 0.2cos(3Y) + Z
            @equation p s*u == dz(dz(u)) + dy(dy(u)) + dx(dx(u))
            @bc p right(dz(F*u) + s*dx(u)) == 0
        end
        measure_problem(p, name)
    end
    measure_problem(eady(), "Eady")
    d = Domain(y=Fourier(32, [0, 2π]), z=Fourier(32, [0, 2π]))
    p = EVP(d, variables=[:u], eigenvalue=:s)
    Y, Z = meshgrid(d, :y, :z)
    p[:F] = @. cos(Y) * cos(Z)
    @equation p s*u == F*u
    measure_problem(p, "Periodic 32 × 32")
    d = Domain(y=Fourier(32, [0, 2π]), z=Chebyshev(24, [-1, 1]))
    p = EVP(d, variables=[:u], eigenvalue=:s)
    @equation p s*u == dy(u)
    cache = discretize(p)
    @compute_setup cache [cis(0.13j) for j in 1:cache.N_total] 0.1
    report("Field product 32 × 24") do
        @compute square = u*u
    end
    coefficient_workloads()
end

function coefficient_workloads()
    n = 1024
    d = Domain(y=Fourier(n, [0,2π]))
    # Keep the 32 MiB parent outside the measurement. Only a column
    # should be reachable through the returned cache.
    batch = zeros(n,4096)
    batch[1,1] = 1
    p = EVP(d, variables=[:u], eigenvalue=:s)
    p[:F] = view(batch, :, 1)
    @equation p s*u == F*u
    report(() -> discretize(p; row_range=(1,2)), "Periodic column view, one row")

    q = EVP(d, variables=[:u], eigenvalue=:s)
    q[:F] = copy(p[:F])
    q[:M] = Diagonal(ones(n))
    @equation q s*u == M*F*u
    report(() -> discretize(q; row_range=(1,2)), "Diagonal × impulse, one row")

    r = EVP(d, variables=[:u], eigenvalue=:s)
    r[:F] = 1 .+ 0.5 .* cos.(gridpoints(d,:y))
    r[:G] = copy(p[:F])
    @equation r s*u == F*dy(G*u)
    report(() -> discretize(r; row_range=(1,2)), "F × dy(G × u), one row")

    mixed = Domain(y=Fourier(512,[0,2π]), z=Chebyshev(8,[-1,1]))
    m = EVP(mixed, variables=[:u], eigenvalue=:s)
    m[:F] = zeros(8,512)
    m[:F][:,1] .= 1
    @equation m s*u == dy(F*u)
    report(() -> discretize(m; row_range=(8,9)), "Mixed dy(F × u), one row")

    t = EVP(Domain(z=Chebyshev(n,[-1,1])), variables=[:u], eigenvalue=:s)
    t[:F] = copy(p[:F])
    @equation t s*u == u
    @compute_setup discretize(t) [1.0; zeros(n-1)] 0.
    report("Sampled impulse × T₀, 1024 modes") do
        @compute field = F*u
    end

    a = EVP(d, variables=[:u], eigenvalue=:s)
    @derive a v v - dy(dy(v)) = u
    @equation a s*u == v
    legacy = discretize(a; augment_derived=false)
    report(() -> assemble(legacy, 0.), "Diagonal elimination, 1024 modes")

    b = EVP(Domain(y=Fourier(16, [0,2π])), variables=[:u], eigenvalue=:s)
    b[:F], b[:H] = fill(0.4,16), fill(0.6,16)
    @substitution b P(t) = (F+H)*(F+H)*(F+H)*(F+H)*(F+H)*t
    @equation b s*u == P(P(u))
    cache = report(() -> discretize(b), "Ten profile sums, build")
    @compute_setup cache ones(16) 0.
    report("Ten profile sums, evaluate") do
        @compute field = P(P(u))
    end
end

function measure_problem(p, name)
    cache = report(() -> discretize(p), "$name build")
    report(() -> assemble(cache, 0.1), "$name assemble")
    report(() -> discretize(p; row_range=(0, 1)), "$name build one row")
end

function distributed(reuse)
    cache = discretize_distributed(eady())
    rank = MPI.Comm_rank(MPI.COMM_WORLD)
    ks = collect(0.7:0.1:1.2)
    sweep() = solve(cache, ks; sigma_0=0.21, nev=4, n_tries=0, reuse_factorization=reuse)
    rank == 0 && @printf("%-35s %12s %12s\n", "Julia $(VERSION) (MiB)", "allocated", "retained")
    results = report(sweep, "Eady rank $rank, reuse=$reuse")
    if rank == 0
        for (k, result) in zip(ks, results)
            growth = sqrt((coth(k/2) - k/2) * (k/2 - tanh(k/2)))
            @assert result.converged && minimum(abs, result.eigenvalues .- growth) < 1e-6
        end
    end
end

if "--mpi" in ARGS
    import MPI, PetscWrap, SlepcWrap
    distributed("--reuse" in ARGS)
else
    serial()
end
