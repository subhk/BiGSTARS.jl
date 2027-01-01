module BiGSTARSMPIExt

using BiGSTARS
using BiGSTARS: _assemble_csr, _csr_block_nnz_split, _eps_options,
                _sigma_schedule, _group_indices, _petsc_ownership, _prefer_target_batch,
                _target_distance_key,
                SolverResults, ConvergenceHistory, _mode_residual_norms, _is_finite_mode,
                _discretize_n_total, _union_block_nnz, _union_template, _fill_union_values!
using MPI
using PetscWrap
using SlepcWrap
using LinearAlgebra: SingularException
using Printf: @printf

# ==============================================================================
# BiGSTARSMPIExt — distributed eigensolver backend over SLEPc/PETSc, the package's
# sole eigensolve backend (loaded when MPI, PetscWrap, SlepcWrap are all imported).
#
# Each rank builds its owned rows of A,B directly (discretize with row_range)
# and inserts them into a distributed PETSc MatMPIAIJ.
# SLEPc's EPS solves the generalized pencil
# with a shift-and-invert spectral transform; an adaptive-σ loop retargets the
# transform per attempt via EPSSetTarget until the eigenvalue at the shift is
# stable. Eigenvectors are gathered to rank 0, where SolverResults is built.
#
# API target: PetscWrap 0.1.5 or 0.2.x, SlepcWrap 0.1.x (see the shim block below).
# The static solver options enter the PETSc options database via SlepcInitialize(opts)
# at init time (no programmatic nev/tol/ST setters in these wrappers); only the numeric
# σ target is set per attempt, programmatically, via the wrapped EPSSetTarget. With
# -st_type sinvert, SLEPc uses the EPS target as the shift, so STSetShift (unwrapped)
# is not needed. Runtime numerics (convergence, eigenvector layout) are verified by the
# mpi.yml CI job on a complex PETSc/SLEPc, not locally.
# ==============================================================================

# ------------------------------------------------------------------------------
# PetscWrap 0.1.5 / 0.2.x name shim
#
# PetscWrap 0.2 renamed its whole C-style surface to method-style names on wrapper
# types: MatCreate → create(Mat, comm), MatSetValues → setValues, VecGetArray →
# getArray, and so on. Only the NAMES changed — argument orders are identical,
# getOwnershipRange is still 0-based, and getArray still returns (array, ref) — so
# one binding layer covers both generations with no behavioral difference.
#
# Both are supported deliberately. Registry SlepcWrap 0.1.3 pins PetscWrap 0.1.5
# (and MPI ≤ 0.19), which is what mpi.yml resolves, so 0.1.5 is the generation the
# numerics are CI-verified against. Running on PetscWrap 0.2 additionally requires a
# SlepcWrap fork, since upstream SlepcWrap has no 0.2-compatible release.
#
# `isdefined` is resolved when this extension is precompiled, against the PetscWrap
# already loaded, so @static compiles away to the branch that matches it.
# ------------------------------------------------------------------------------
@static if isdefined(PetscWrap, :createVecs)          # PetscWrap ≥ 0.2
    _pw_mat_create(comm)                = PetscWrap.create(PetscWrap.Mat, comm)
    _pw_set_sizes(M, m, n, Mg, Ng)      = PetscWrap.setSizes(M, m, n, Mg, Ng)
    _pw_set_from_options(M)             = PetscWrap.setFromOptions(M)
    _pw_ownership_range(M)              = PetscWrap.getOwnershipRange(M)
    _pw_set_up(M)                       = PetscWrap.setUp(M)
    _pw_set_values(M, m, rows, n, cols, vals, mode) =
        PetscWrap.setValues(M, m, rows, n, cols, vals, mode)
    _pw_assembly_begin(M)               = PetscWrap.assemblyBegin(M, MAT_FINAL_ASSEMBLY)
    _pw_assembly_end(M)                 = PetscWrap.assemblyEnd(M, MAT_FINAL_ASSEMBLY)
    _pw_create_vecs(A)                  = PetscWrap.createVecs(A)
    _pw_mat_mult(A, x, y)               = PetscWrap.mult(A, x, y)
    _pw_mat_destroy(A)                  = PetscWrap.destroy(A)
    _pw_vec_duplicate(v)                = PetscWrap.duplicate(v)
    _pw_vec_get_array(v)                = PetscWrap.getArray(v)
    _pw_vec_restore_array(v, ref)       = PetscWrap.restoreArray(v, ref)
    _pw_vec_destroy(v)                  = PetscWrap.destroy(v)

    const _PW_HAS_SEQ_PREALLOC = isdefined(PetscWrap, :SeqAIJSetPreallocation)
    const _PW_HAS_MPI_PREALLOC = isdefined(PetscWrap, :MPIAIJSetPreallocation)
    _pw_seq_prealloc(M, nnz)     = PetscWrap.SeqAIJSetPreallocation(M, PetscInt(0), nnz)
    _pw_mpi_prealloc(M, d, o)    = PetscWrap.MPIAIJSetPreallocation(M, PetscInt(0), d,
                                                                    PetscInt(0), o)
else                                                   # PetscWrap 0.1.x
    _pw_mat_create(comm)                = PetscWrap.MatCreate(comm)
    _pw_set_sizes(M, m, n, Mg, Ng)      = PetscWrap.MatSetSizes(M, m, n, Mg, Ng)
    _pw_set_from_options(M)             = PetscWrap.MatSetFromOptions(M)
    _pw_ownership_range(M)              = PetscWrap.MatGetOwnershipRange(M)
    _pw_set_up(M)                       = PetscWrap.MatSetUp(M)
    _pw_set_values(M, m, rows, n, cols, vals, mode) =
        PetscWrap.MatSetValues(M, m, rows, n, cols, vals, mode)
    _pw_assembly_begin(M)               = PetscWrap.MatAssemblyBegin(M, MAT_FINAL_ASSEMBLY)
    _pw_assembly_end(M)                 = PetscWrap.MatAssemblyEnd(M, MAT_FINAL_ASSEMBLY)
    _pw_create_vecs(A)                  = PetscWrap.MatCreateVecs(A)
    _pw_mat_mult(A, x, y)               = PetscWrap.MatMult(A, x, y)
    _pw_mat_destroy(A)                  = PetscWrap.MatDestroy(A)
    _pw_vec_duplicate(v)                = PetscWrap.VecDuplicate(v)
    _pw_vec_get_array(v)                = PetscWrap.VecGetArray(v)
    _pw_vec_restore_array(v, ref)       = PetscWrap.VecRestoreArray(v, ref)
    _pw_vec_destroy(v)                  = PetscWrap.VecDestroy(v)

    const _PW_HAS_SEQ_PREALLOC = isdefined(PetscWrap, :MatSeqAIJSetPreallocation)
    const _PW_HAS_MPI_PREALLOC = isdefined(PetscWrap, :MatMPIAIJSetPreallocation)
    _pw_seq_prealloc(M, nnz)     = PetscWrap.MatSeqAIJSetPreallocation(M, PetscInt(0), nnz)
    _pw_mpi_prealloc(M, d, o)    = PetscWrap.MatMPIAIJSetPreallocation(M, PetscInt(0), d,
                                                                       PetscInt(0), o)
end

# SLEPc/PETSc may only be initialized once per process. Track init + the options
# string. The static options enter the database at init; the per-attempt σ target
# is set via EPSSetTarget, so the string never changes per solve.
const _SLEPC_INITED = Ref(false)
const _SLEPC_OPTS = Ref{String}("")

function _ensure_mpi_initialized()
    MPI.Finalized() && throw(ArgumentError("MPI has already been finalized"))
    MPI.Initialized() && return
    # The MPI.jl 0.19 exit hook calls jl_current_exception without the task
    # argument required by Julia 1.11+. Use Julia's public exit code instead.
    # Older MPI releases may not expose the keyword. MPI.jl 0.20 manages its
    # own hook, and externally initialized MPI remains caller-owned.
    if Base.pkgversion(MPI) < v"0.20" && hasmethod(MPI.Init, Tuple{}, (:finalize_atexit,))
        MPI.Init(; finalize_atexit=false)
        atexit() do code
            # Finalization is collective. Avoid hanging on a failed rank.
            iszero(code) && !MPI.Finalized() && MPI.Finalize()
        end
    else
        MPI.Init()
    end
    return nothing
end

# The registered wrappers do not both expose these queries. Inspect the
# native state so a caller's pre-initialized library stays caller-owned.
function _petsc_initialized()
    flag = Ref{Cint}(0)
    err = ccall((:PetscInitialized, PetscWrap.libpetsc), Cint, (Ref{Cint},), flag)
    iszero(err) || error("PetscInitialized failed with code $err")
    return !iszero(flag[])
end

function _slepc_initialized()
    flag = Ref{Cint}(0)
    err = ccall((:SlepcInitialized, SlepcWrap.libslepc), Cint, (Ref{Cint},), flag)
    iszero(err) || error("SlepcInitialized failed with code $err")
    return !iszero(flag[])
end

function _init_library!(initialized, start, stop, opts)
    initialized() && return
    if hasmethod(start, Tuple{String}, (:finalize_atexit,))
        start(opts; finalize_atexit=false)
    else
        start(opts)
    end
    # Both hook stacks run in reverse registration order. PETSc is started
    # separately, so SlepcFinalize alone will not release it.
    cleanup = () -> initialized() && stop()
    if isdefined(MPI, :add_finalize_hook!)
        MPI.add_finalize_hook!(cleanup)
    else
        # MPI.jl 0.19 has no finalize hooks. Register after MPI.Init so
        # cleanup precedes MPI.Finalize on normal, collective shutdown.
        atexit() do code
            iszero(code) && !MPI.Finalized() && cleanup()
        end
    end
    return nothing
end

"""Throw a clear error if PETSc was built with real scalars (results would be wrong)."""
function _assert_complex_scalars()
    if !(PetscScalar <: Complex)
        error("BiGSTARS.solve requires a complex-scalar PETSc/SLEPc build " *
              "(configure with --with-scalar-type=complex); got PetscScalar=$(PetscScalar).")
    end
end

# ------------------------------------------------------------------------------
# Build the distributed PETSc matrix from the local CSR rows
# ------------------------------------------------------------------------------

"""Fill a PETSc matrix from the CSR arrays of its owned rows `[rstart,rend)`."""
function _fill_mat!(M, rows, rstart::Integer, rend::Integer, comm::MPI.Comm)
    rowptr, colind, vals = rows
    d_nnz, o_nnz = _csr_block_nnz_split(rowptr, colind, 0, rend - rstart, rstart, rend)
    _prealloc!(M, MPI.Comm_size(comm), d_nnz, o_nnz) || _pw_set_up(M)
    _collective_step(comm, "row insertion") do
        _insert_rows!(M, rstart, rowptr, colind, vals)
    end
    _pw_assembly_begin(M)
    _pw_assembly_end(M)
    return M
end

# Every union entry, including zeros, is inserted at each k. The same CSR
# arrays and PetscWrap row buffers last for the entire sweep.
function _refill_mat!(M, work, components, k_vals, comm)
    _collective_step(comm, "row update") do
        csr = _fill_union_values!(work.csr, components, k_vals)
        _insert_rows!(M, csr.rstart, csr.rowptr, csr.colind, csr.vals, work.buffers)
    end
    _pw_assembly_begin(M)
    _pw_assembly_end(M)
    return M
end

function _prepare_union!(M, components, rstart, rend, N, comm)
    csr = _collective_step(comm, "sparsity pattern") do
        _union_template(components, rstart, rend, N)
    end
    d_nnz, o_nnz = _union_block_nnz(csr)
    _prealloc!(M, MPI.Comm_size(comm), d_nnz, o_nnz) || _pw_set_up(M)
    return (; csr, buffers=_insertion_buffers(csr.rowptr))
end

# PETSc and SLEPc own native memory. Release handles on failed setup or
# solve as well as on successful completion of a single k or a whole sweep.
function _with_pencil(f, cache, N, comm)
    A = _pw_mat_create(comm)
    B = eps = nothing
    try
        B = _pw_mat_create(comm)
        for M in (A, B)
            _pw_set_sizes(M, PETSC_DECIDE, PETSC_DECIDE, PetscInt(N), PetscInt(N))
            _pw_set_from_options(M)
        end
        rows = _pw_ownership_range(A)
        rows == _pw_ownership_range(B) || error("PETSc row ownership differs between A and B")
        isnothing(cache.row_range) || rows == cache.row_range ||
            throw(ArgumentError("PETSc rows $rows differ from cache rows $(cache.row_range)"))
        eps = EPSCreate(comm)
        EPSSetFromOptions(eps)
        return f(eps, A, B, rows...)
    finally
        isnothing(eps) || EPSDestroy(eps)
        isnothing(B) || _pw_mat_destroy(B)
        _pw_mat_destroy(A)
    end
end

# All participants must finish a stage or leave it with the same failure
# before entering the next collective. Only communicate a rank on success.
# Wrapper exceptions can hold native handles, so broadcast a diagnostic
# instead of serializing arbitrary exceptions. Keep public input errors
# and the singular pivot error for legacy eliminated operators.
function _agree_on_failure(comm, failure, stage)
    rank = Int(MPI.Comm_rank(comm))
    source = MPI.Allreduce(isnothing(failure) ? -1 : rank, max, comm)
    source < 0 && return nothing
    reported = if rank == source
        failure isa Union{ArgumentError,SingularException} ? failure :
            ErrorException("solve: $stage failed on rank $source: $(sprint(showerror, failure))")
    end
    throw(MPI.bcast(reported, source, comm))
end

function _collective_step(f, comm, stage)
    MPI.Comm_size(comm) == 1 && return f()
    failure = nothing
    result = try
        f()
    catch err
        failure = err
        nothing
    end
    _agree_on_failure(comm, failure, stage)
    return result
end

function _fill_pencil!(A, B, cache, k, rstart, rend, comm)
    # Only ranks owning a legacy derived term form its inverse.
    A_rows, B_rows = _collective_step(comm, "row assembly") do
        _assemble_csr(cache, k, rstart, rend)
    end
    _fill_mat!(A, A_rows, rstart, rend, comm)
    _fill_mat!(B, B_rows, rstart, rend, comm)
    return nothing
end

function _prealloc!(M, nproc::Integer, d_nnz, o_nnz)
    if nproc == 1
        if _PW_HAS_SEQ_PREALLOC
            _pw_seq_prealloc(M, convert(Vector{PetscInt}, d_nnz))
            return true
        end
    else
        if _PW_HAS_MPI_PREALLOC
            _pw_mpi_prealloc(M, convert(Vector{PetscInt}, d_nnz), convert(Vector{PetscInt}, o_nnz))
            return true
        end
    end
    return false
end

# PetscWrap requires concrete vectors. Reuse one set sized for the longest
# row, passing the actual count to MatSetValues on every insertion.
function _insertion_buffers(rowptr)
    width = maximum(i -> rowptr[i+1] - rowptr[i], 1:length(rowptr)-1; init=0)
    return (Vector{PetscInt}(undef, 1), Vector{PetscInt}(undef, width),
            Vector{PetscScalar}(undef, width))
end

function _insert_rows!(M, rstart::Integer, local_rowptr, local_colind, local_vals,
                       buffers=_insertion_buffers(local_rowptr))
    row, cols, vals = buffers
    for r in 1:length(local_rowptr)-1
        start = local_rowptr[r] + 1
        n = local_rowptr[r + 1] - local_rowptr[r]
        iszero(n) && continue
        row[1] = rstart + r - 1
        copyto!(cols, 1, local_colind, start, n)
        copyto!(vals, 1, local_vals, start, n)
        _pw_set_values(M, PetscInt(1), row, PetscInt(n), cols, vals, INSERT_VALUES)
    end
    return M
end

# ------------------------------------------------------------------------------
# Gather eigenpairs to rank 0
# ------------------------------------------------------------------------------

function _with_vec_array(f, v)
    data, ref = _pw_vec_get_array(v)
    try
        return f(data)
    finally
        _pw_vec_restore_array(v, ref)
    end
end

function _gather_eigenpairs(eps, A, B, nconv::Integer, N::Integer, comm::MPI.Comm, tol)
    rank = MPI.Comm_rank(comm)
    λ = rank == 0 ? Vector{ComplexF64}(undef, nconv) : ComplexF64[]
    Χ = rank == 0 ? Matrix{ComplexF64}(undef, N, nconv) : zeros(ComplexF64, 0, 0)
    iszero(nconv) && return λ, Χ
    rstart, rend = _pw_ownership_range(A)
    counts = Cint.(MPI.Allgather(Int(rend - rstart), comm))
    kept = 0

    vr, vi = _pw_create_vecs(A)
    Avr = Bvr = nothing
    try
        Avr = _pw_vec_duplicate(vr)
        Bvr = _pw_vec_duplicate(vr)
        for ie in 0:(nconv - 1)
            vpr, _, _, _ = EPSGetEigenpair(eps, ie, vr, vi)
            _pw_mat_mult(A, vr, Avr)
            _pw_mat_mult(B, vr, Bvr)
            norms = _with_vec_array(Avr) do ax
                _with_vec_array(Bvr) do bx
                    _mode_residual_norms(vpr, ax, bx)
                end
            end
            _is_finite_mode(vpr, MPI.Allreduce(norms, max, comm), tol) || continue

            kept += 1
            # Blocking gather reads PETSc storage before restore and writes
            # directly into the final column of the result matrix.
            recv = rank == 0 ? MPI.VBuffer(view(Χ, :, kept), counts) : nothing
            _with_vec_array(vr) do data
                MPI.Gatherv!(convert(Vector{ComplexF64}, data), recv, 0, comm)
            end
            rank == 0 && (λ[kept] = ComplexF64(vpr))
        end
    finally
        isnothing(Avr) || _pw_vec_destroy(Avr)
        isnothing(Bvr) || _pw_vec_destroy(Bvr)
        _pw_vec_destroy(vr)
        _pw_vec_destroy(vi)
    end
    if rank == 0 && kept < nconv
        return λ[1:kept], Χ[:, 1:kept]
    end
    return λ, Χ
end

# ------------------------------------------------------------------------------
# Adaptive-σ solve of one pencil (collective across all ranks)
# ------------------------------------------------------------------------------

"""
    _run_sigma_schedule(eps, A, B, N, comm; nev, which, tol, sigma_0, n_tries, Δσ₀, incre, ϵ, verbose)
        -> SolverResults

Solve using a caller-owned, configured `eps` and assembled `A`, `B`.
Reset the operators before each target to invalidate previous eigenpairs.
Rank 0 broadcasts the stop flag before the next collective solve.
"""
function _run_sigma_schedule(eps, A, B, N::Integer, comm::MPI.Comm;
                             nev, which, tol, sigma_0, n_tries, Δσ₀, incre, ϵ, verbose)
    rank = MPI.Comm_rank(comm)
    t0 = MPI.Wtime()
    schedule = which === :LM ? _sigma_schedule(sigma_0, n_tries, Δσ₀, incre) : [0.0]
    hist = ConvergenceHistory()
    λ_prev = nothing
    best_λ = ComplexF64[]
    best_Χ = rank == 0 ? zeros(ComplexF64, N, 0) : zeros(ComplexF64, 0, 0)
    final_shift = first(schedule)

    # The wrappers turn native failures into untyped assertions. Avoid a
    # singular retry when a residual-checked eigenvalue already identifies
    # the pole. Never suppress an unknown native failure or the initial solve.
    singular = falses(length(schedule))
    attempt = 1
    while attempt <= length(schedule)
        σ = schedule[attempt]
        # EPSSetOperators resets the solved state even when A and B are unchanged.
        EPSSetOperators(eps, A, B)
        which === :LM && EPSSetTarget(eps, PetscScalar(σ))
        nconv = _collective_step(comm, "EPSSolve at shift $σ") do
            EPSSolve(eps)
            EPSGetConverged(eps)
        end
        λ, Χ = _gather_eigenpairs(eps, A, B, nconv, N, comm, tol)

        next_attempt = attempt + 1
        if rank == 0
            push!(hist.attempts, σ)
            if !isempty(λ)
                # History records what each shifted solve targeted. Rank the
                # returned eigenpairs against the original request throughout.
                lead = which === :LM ? argmin(x -> _target_distance_key(x, σ), λ) : first(λ)
                push!(hist.converged, true)
                push!(hist.eigenvalues, lead)
                push!(hist.errors, "")
                if which === :LM
                    for j in next_attempt:length(schedule)
                        singular[j] && continue
                        singular[j] = any(x -> BiGSTARS._at_shift(x, schedule[j], tol, σ), λ)
                    end
                    distance = x -> _target_distance_key(x, sigma_0)
                    ordered = issorted(λ; by=distance)
                    perm = ordered ? eachindex(λ) : sortperm(λ; by=distance)
                    candidate = ordered ? λ : λ[perm]
                    if _prefer_target_batch(candidate, best_λ, sigma_0, nev, tol)
                        best_λ = candidate
                        best_Χ = ordered ? Χ : Χ[:, perm]
                        final_shift = σ
                    end
                else
                    # SLEPc already ordered the single extremal solve.
                    best_λ, best_Χ = λ, Χ
                end
                # After a failed initial solve, search both directions
                # before accepting agreement between neighboring retries.
                if λ_prev !== nothing && (first(hist.converged) || attempt > n_tries + 1) &&
                        BiGSTARS._stable_leads(lead, λ_prev, ϵ)
                    next_attempt = length(schedule) + 1
                end
                λ_prev = lead
                verbose && @printf("  ✓ σ=%.6f  λ₁=%.6f%+.6fi\n", σ, real(lead), imag(lead))
            else
                λ_prev = nothing
                push!(hist.converged, false)
                push!(hist.eigenvalues, NaN + 0im)
                push!(hist.errors, nconv == 0 ? "no convergence" : "no finite eigenpair passed the residual check")
                verbose && @printf("  ✗ σ=%.6f  no convergence\n", σ)
            end
            while next_attempt <= length(schedule) && singular[next_attempt]
                skipped = schedule[next_attempt]
                push!(hist.attempts, skipped)
                push!(hist.converged, false)
                push!(hist.eigenvalues, NaN + 0im)
                push!(hist.errors, "skipped singular shift at a previously converged eigenvalue")
                verbose && @printf("  Skipped singular retry at σ=%.6f\n", skipped)
                next_attempt += 1
            end
        end
        # One collective covers stopping, skipping and continuing for all ranks.
        attempt = MPI.bcast(next_attempt, 0, comm)
    end

    solve_time = MPI.Wtime() - t0
    if rank == 0
        hist.final_shift = final_shift
        converged = !isempty(best_λ)
        return SolverResults(best_λ, best_Χ, converged, :Slepc, final_shift,
                             length(hist.attempts), solve_time, hist)
    else
        return SolverResults(ComplexF64[], zeros(ComplexF64, 0, 0), false, :Slepc,
                             final_shift, 0, solve_time, ConvergenceHistory())
    end
end

"""Build and release one PETSc pencil per wavenumber."""
function _solve_one_adaptive(cache, k, N::Integer, comm::MPI.Comm; kwargs...)
    return _with_pencil(cache, N, comm) do eps, A, B, rstart, rend
        _fill_pencil!(A, B, cache, k, rstart, rend, comm)
        _run_sigma_schedule(eps, A, B, N, comm; kwargs...)
    end
end

"""Reuse path: preallocate `A`,`B` ONCE for the union pattern and create one `eps`, then per
wavenumber in `ks` refill values in place and run the σ schedule on the same objects. With
`-st_pc_factor_reuse_ordering` MUMPS reuses the LU ordering across wavenumbers. Returns one
`SolverResults` per entry of `ks` (in order). Requires `isempty(cache.derived_caches)` —
enforced by the `reuse_factorization` guard in `solve`."""
function _solve_group_reused(cache, ks, N::Integer, comm::MPI.Comm; kwargs...)
    isempty(ks) && return SolverResults[]
    return _with_pencil(cache, N, comm) do eps, A, B, rstart, rend
        workA = _prepare_union!(A, cache.A_components, rstart, rend, N, comm)
        workB = _prepare_union!(B, cache.B_components, rstart, rend, N, comm)
        out = Vector{SolverResults}(undef, length(ks))
        for (i, k) in enumerate(ks)
            k_vals = BiGSTARS._k_values(cache, k)
            _refill_mat!(A, workA, cache.A_components, k_vals, comm)
            _refill_mat!(B, workB, cache.B_components, k_vals, comm)
            out[i] = _run_sigma_schedule(eps, A, B, N, comm; kwargs...)
        end
        return out
    end
end

# ------------------------------------------------------------------------------
# Public solve methods + SLEPc init
# ------------------------------------------------------------------------------

function _check_option(name, value, expected)
    value isa expected || throw(ArgumentError(
        "solve: expected $expected for $name, got $(typeof(value))"))
end

function BiGSTARS.solve(cache::BiGSTARS.DiscretizationCache, k_values;
                        sigma_0=nothing, nev=1, which=:LM,
                        tol=1e-10, maxiter=300, ncv=0,
                        mat_solver=:mumps, eps_type=:krylovschur,
                        n_tries=8, Δσ₀=0.2, incre=1.2, ϵ=nothing,
                        ngroups=1, manage_init=true,
                        reuse_factorization=false, verbose=false, kwargs...)
    # MPI.jl populates COMM_WORLD only through its own MPI.Init(); the C-level
    # MPI_Init PETSc runs inside SlepcInitialize does NOT. Init MPI.jl first, then
    # let PETSc reuse the already-initialized MPI.
    _ensure_mpi_initialized()
    world = MPI.COMM_WORLD
    P = MPI.Comm_size(world)
    wrank = MPI.Comm_rank(world)
    # A rank with invalid input or incompatible local rows must notify its
    # peers before they enter PETSc initialization or split the communicator.
    ks, options, opts, group_size = _collective_step(world, "input validation") do
        # Dispatch and keyword assertions happen before a rank can join
        # this collective. Validate even missing and unknown options here.
        isempty(kwargs) || throw(ArgumentError("Unknown solve options: $(keys(kwargs))"))
        _check_option(:k_values, k_values, AbstractVector)
        for (name, value) in pairs((; sigma_0, tol, Δσ₀, incre))
            _check_option(name, value, Real)
            isfinite(Float64(value)) || throw(ArgumentError("$name must be finite"))
        end
        if !isnothing(ϵ)
            _check_option(:ϵ, ϵ, Real)
            isfinite(Float64(ϵ)) && ϵ >= 0 ||
                throw(ArgumentError("ϵ must be finite and nonnegative"))
        end
        for (name, value) in pairs((; nev, maxiter, ncv, n_tries, ngroups))
            _check_option(name, value, Integer)
        end
        for (name, value) in pairs((; which, mat_solver, eps_type))
            _check_option(name, value, Symbol)
        end
        for (name, value) in pairs((; manage_init, reuse_factorization, verbose))
            _check_option(name, value, Bool)
        end
        # An application can finalize the solver libraries while MPI is
        # still active. Reject stale or missing state before creating objects.
        if !manage_init || _SLEPC_INITED[]
            _petsc_initialized() && _slepc_initialized() ||
                throw(ArgumentError("solve requires initialized PETSc and SLEPc libraries"))
        end
        n_tries >= 0 || throw(ArgumentError("n_tries must be nonnegative"))
        maxiter > 0 || throw(ArgumentError("maxiter must be positive"))
        ncv == 0 || ncv >= nev || throw(ArgumentError("ncv must be zero or at least nev"))
        (1 ≤ ngroups ≤ P) ||
            error("solve: ngroups=$(ngroups) must be in 1:$(P) (number of MPI ranks)")
        (P % ngroups == 0) ||
            error("solve: nprocs=$(P) is not divisible by ngroups=$(ngroups)")
        psize = P ÷ ngroups
        expected = _petsc_ownership(cache.N_total, psize, wrank % psize)
        isnothing(cache.row_range) || cache.row_range == expected ||
            throw(ArgumentError("Cache row ownership differs from the requested MPI split. " *
                                "Use the same ngroups in discretize_distributed and solve."))
        if reuse_factorization && !isempty(cache.derived_caches)
            error("solve: reuse_factorization=true is not supported for caches with derived-variable " *
                  "terms (non-empty derived_caches, i.e. discretize(...; augment_derived=false) with " *
                  "@derive vars) — their dense H(k) block is not in the union preallocation. " *
                  "Use augment_derived=true (the default) or reuse_factorization=false.")
        end
        values = BiGSTARS._sweep_wavenumbers(cache, k_values)
        settings = (; nev=Int(nev), which, tol=Float64(tol), sigma_0=Float64(sigma_0),
                    n_tries=Int(n_tries), Δσ₀=Float64(Δσ₀), incre=Float64(incre),
                    ϵ=isnothing(ϵ) ? nothing : Float64(ϵ))
        settings.nev > 0 || throw(ArgumentError("nev must be positive"))
        flags = _eps_options(; nev=settings.nev, which, tol=settings.tol,
                             maxiter=Int(maxiter), ncv=Int(ncv),
                             mat_solver=String(mat_solver), eps_type=String(eps_type),
                             reuse_factorization)
        return values, settings, flags, psize
    end
    # Individually valid arguments can still send ranks into different
    # collectives or combine rows evaluated at different k. Compare the
    # normalized sweep once, before creating any PETSc objects.
    if P > 1
        config = (cache.N_total, group_size, ks, options, opts, manage_init)
        reference = MPI.bcast(config, 0, world)
        MPI.Allreduce(Int(config != reference), max, world) == 0 ||
            throw(ArgumentError("All MPI ranks must agree on the problem size, wavenumbers, " *
                                "group count and solver settings."))
    end
    if manage_init
        if !_SLEPC_INITED[]
            # Some SLEPc builds require explicit PETSc initialization.
            _init_library!(_petsc_initialized, PetscInitialize, PetscFinalize, opts)
            _init_library!(_slepc_initialized, SlepcInitialize, SlepcFinalize, opts)
            _SLEPC_INITED[] = true
            _SLEPC_OPTS[] = opts
        elseif opts != _SLEPC_OPTS[]
            error("solve: SLEPc is already initialized in this process with " *
                  "different options, and PETSc/SLEPc options can only be set once " *
                  "per process. Restart Julia for new solver settings, or pass " *
                  "manage_init=false and drive SlepcInitialize yourself.\n" *
                  "  initialized with: $(_SLEPC_OPTS[])\n  requested now:    $(opts)")
        end
    end
    _assert_complex_scalars()

    nk = length(ks)
    # Only non-root ranks need empty markers. Every root result is replaced
    # by a solved eigenpair or an explicit convergence failure.
    results = wrank == 0 ? Vector{SolverResults}(undef, nk) : SolverResults[
        SolverResults(ComplexF64[], zeros(ComplexF64, 0, 0), false, :Slepc,
                      Float64(sigma_0), 0, 0.0, ConvergenceHistory()) for _ in 1:nk]

    group_id = wrank ÷ group_size
    group_comm = ngroups == 1 ? world : MPI.Comm_split(world, group_id, wrank)
    grank = MPI.Comm_rank(group_comm)
    local_pairs = Tuple{Int,SolverResults}[]
    idxs = _group_indices(nk, ngroups, group_id)
    N = cache.N_total
    failure = nothing
    try
        if reuse_factorization
            verbose && grank == 0 &&
                println("solve: group $(group_id)  reuse_factorization  $(length(idxs)) k-values  N=$(N)")
            rs = _solve_group_reused(cache, view(ks, idxs), N, group_comm; options..., verbose)
            if grank == 0
                for (j, i) in enumerate(idxs)
                    push!(local_pairs, (i, rs[j]))
                end
            end
        else
            for i in idxs
                verbose && grank == 0 &&
                    println("solve: group $(group_id)  k=$(ks[i])  N=$(N)  σ₀=$(sigma_0)  nev=$(nev)")
                r = _solve_one_adaptive(cache, ks[i], N, group_comm; options..., verbose)
                grank == 0 && push!(local_pairs, (i, r))
            end
        end
    catch err
        ngroups == 1 && rethrow()
        failure = err
    finally
        ngroups > 1 && MPI.free(group_comm)
    end
    # This collective runs once per sweep, including groups with no work.
    # No result send or receive may start when another group failed.
    ngroups > 1 && _agree_on_failure(world, failure, "wavenumber group $group_id")

    # Collect group-root results to global rank 0 (point-to-point over WORLD).
    if ngroups == 1
        wrank == 0 && for (i, r) in local_pairs
            results[i] = r
        end
    else
        TAG = 7777
        if wrank == 0
            for (i, r) in local_pairs                 # own group's results
                results[i] = r
            end
            for g in 1:(ngroups - 1)                   # the other groups' roots
                pairs, _ = MPI.recv(g * group_size, TAG, world)
                for (i, r) in pairs
                    results[i] = r
                end
            end
        elseif grank == 0
            MPI.send(local_pairs, 0, TAG, world)       # group root → global root
        end
    end

    return results
end

"""Single-problem overload (no wavenumber sweep)."""
function BiGSTARS.solve(cache::BiGSTARS.DiscretizationCache; kwargs...)
    return BiGSTARS.solve(cache, [0.0]; kwargs...)
end

function BiGSTARS.discretize_distributed(prob; ngroups=1, augment_derived=true, kwargs...)
    _ensure_mpi_initialized()
    world = MPI.COMM_WORLD
    P = MPI.Comm_size(world)
    wrank = MPI.Comm_rank(world)
    # A conversion or operator build can fail only on the ranks owning
    # the affected equation. No rank may enter solve with a partial cache.
    cache = _collective_step(world, "distributed discretization") do
        # Keyword type assertions in the signature would throw on a
        # single rank before it could participate in the failure check.
        ngroups isa Integer && 1 ≤ ngroups ≤ P && P % ngroups == 0 ||
            throw(ArgumentError("discretize_distributed: ngroups=$ngroups must divide $P MPI ranks"))
        augment_derived isa Bool ||
            throw(ArgumentError("discretize_distributed: augment_derived must be a Bool"))
        haskey(kwargs, :row_range) && throw(ArgumentError(
            "discretize_distributed assigns row_range using the MPI group layout"))
        psize = P ÷ ngroups
        N_total = _discretize_n_total(prob; augment_derived)
        rows = _petsc_ownership(N_total, psize, wrank % psize)
        BiGSTARS.discretize(prob; augment_derived, row_range=rows, kwargs...)
    end
    if P > 1
        config = (cache.N_total, cache.N_per_var, ngroups, augment_derived, cache.reconstruct_memo.coeff_tol)
        reference = MPI.bcast(config, 0, world)
        MPI.Allreduce(Int(config != reference), max, world) == 0 ||
            throw(ArgumentError("All ranks must agree on the problem size and discretization settings"))
    end
    return cache
end

end # module
