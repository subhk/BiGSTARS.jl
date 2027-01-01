# ==============================================================================
# mpi_prep.jl - Pure-Julia matrix preparation for the distributed SLEPc backend.
#
# Assemble owned rows directly in PETSc's zero-based CSR format. The MPI
# extension consumes the arrays, but unit tests need no native libraries.
# ==============================================================================

# Visit columns in ascending order. Each row's last insertion is also its
# accumulator for any other contributions at the same (row, column).
struct _CSRBuilder{C,V}
    seen::Vector{Int32}
    rowptr::Vector{Int32}
    colind::C
    vals::V
end

@inline function _add_entry!(dest::_CSRBuilder, col, row, value)
    if dest.seen[row] != col
        dest.seen[row] = col
        j = dest.rowptr[row] += Int32(1)
        if dest.colind !== nothing
            dest.colind[j] = col - 1
            dest.vals[j] = value
        end
    elseif dest.colind !== nothing
        dest.vals[dest.rowptr[row]] += value
    end
    return nothing
end

function _build_csr(visit, seen, ncols, ::Type{T}) where T
    ncols <= typemax(Int32) || throw(OverflowError("CSR column indices exceed Int32"))
    nrows = length(seen)
    rowptr = zeros(Int32, nrows + 1)
    visit(_CSRBuilder(fill!(seen, 0), rowptr, nothing, nothing))
    total = 0
    for row in 1:nrows
        count = rowptr[row]
        rowptr[row] = total
        total += count
        total <= typemax(Int32) || throw(OverflowError("CSR row offsets exceed Int32"))
    end

    # Use each row's start as a moving cursor, then restore the starts by
    # shifting the final (exclusive) end positions one place to the right.
    colind = Vector{Int32}(undef, total)
    vals = Vector{T}(undef, total)
    visit(_CSRBuilder(fill!(seen, 0), rowptr, colind, vals))
    for row in nrows:-1:1
        rowptr[row + 1] = rowptr[row]
    end
    rowptr[1] = 0
    return rowptr, colind, vals
end

"""Convert a sparse matrix to zero-based CSR without a sparse transpose."""
function _to_csr(A::SparseMatrixCSC)
    return _build_csr(Vector{Int32}(undef, size(A, 1)), size(A, 2), eltype(A)) do dest
        for col in axes(A, 2), i in nzrange(A, col)
            _add_entry!(dest, col, rowvals(A)[i], nonzeros(A)[i])
        end
    end
end

function _component_csr(part::_Component, seen, ncols)
    return _build_csr(seen, ncols, ComplexF64) do dest
        for col in 1:ncols
            _add_column!(dest, part, col, nothing)
        end
    end
end

function _assemble_csr(cache, k::Float64, rstart::Integer, rend::Integer)
    A, B = _pencil_blocks(cache, _k_values(cache, k), Int(rstart), Int(rend))
    seen = Vector{Int32}(undef, rend - rstart)
    rows = _component_csr(A, seen, cache.N_total), _component_csr(B, seen, cache.N_total)
    # Validate actual weighted values. A union template's temporary
    # unweighted sums can overflow even when the requested pencil is finite.
    for csr in rows
        _check_entries(last(csr))
    end
    return rows
end

"""
    _csr_row_block(rowptr, colind, vals, rstart::Integer, rend::Integer)
        -> (local_rowptr::Vector{Int32}, local_colind::Vector{Int32}, local_vals)

Extract the contiguous global row range `[rstart, rend)` (0-based, half-open) from
0-based CSR arrays. Column indices stay global (PETSc `MatSetValues` takes global
columns); `local_rowptr` is re-based to start at 0. Sized for one MPI rank's owned
rows, ready to scatter and insert.
"""
function _csr_row_block(rowptr::AbstractVector{<:Integer},
                        colind::AbstractVector{<:Integer},
                        vals::AbstractVector,
                        rstart::Integer, rend::Integer)
    nrows = rend - rstart
    nrows ≥ 0 || throw(ArgumentError("rend ($rend) < rstart ($rstart)"))
    kstart = rowptr[rstart + 1]                 # 0-based offset of first owned entry
    kend = rowptr[rend + 1]                     # 0-based offset past last owned entry
    local_rowptr = Vector{Int32}(undef, nrows + 1)
    @inbounds for r in 0:nrows
        local_rowptr[r + 1] = Int32(rowptr[rstart + r + 1] - kstart)
    end
    local_colind = Int32.(@view colind[(kstart + 1):kend])
    local_vals = collect(@view vals[(kstart + 1):kend])
    return local_rowptr, local_colind, local_vals
end

"""
    _csr_block_nnz_split(rowptr, colind, rstart, rend, cstart, cend)
        -> (d_nnz::Vector{Int32}, o_nnz::Vector{Int32})

Per-row nonzero counts for the owned global row range `[rstart, rend)` (0-based,
half-open), split by the diagonal column-ownership range `[cstart, cend)`:
`d_nnz[i]` counts entries whose column lies in `[cstart, cend)` (the on-process
"diagonal block" of a PETSc `MatMPIAIJ`), `o_nnz[i]` counts the rest (off-diagonal
block). Exact counts — feeding these to `MatMPIAIJSetPreallocation` means PETSc
never has to grow a row mid-insert. For a single rank pass `cstart=0, cend=N`
(every entry is diagonal). Pure-Julia, so it is unit-tested without PETSc.
"""
function _csr_block_nnz_split(rowptr::AbstractVector{<:Integer},
                              colind::AbstractVector{<:Integer},
                              rstart::Integer, rend::Integer,
                              cstart::Integer, cend::Integer)
    nrows = rend - rstart
    nrows ≥ 0 || throw(ArgumentError("rend ($rend) < rstart ($rstart)"))
    d_nnz = Vector{Int32}(undef, nrows)
    o_nnz = Vector{Int32}(undef, nrows)
    @inbounds for i in 1:nrows
        k0 = rowptr[rstart + i] + 1          # 0-based CSR offset → 1-based Julia
        k1 = rowptr[rstart + i + 1]
        d = 0; o = 0
        for k in k0:k1
            c = colind[k]                    # 0-based global column index
            (cstart ≤ c < cend) ? (d += 1) : (o += 1)
        end
        d_nnz[i] = Int32(d); o_nnz[i] = Int32(o)
    end
    return d_nnz, o_nnz
end

# A sweep needs just one CSR pattern, a values buffer and one cursor per local
# row. Keep the union of all powers, including structurally stored zeros.
struct _UnionCSR
    rowptr::Vector{Int32}
    colind::Vector{Int32}
    vals::Vector{ComplexF64}
    cursor::Vector{Int32}
    rstart::Int
end

function _union_template(components, rstart::Integer, rend::Integer, N::Integer)
    0 <= rstart <= rend <= N || throw(ArgumentError("Invalid union row range [$rstart,$rend)"))
    nrows = Int(rend - rstart)
    part = _component_blocks(components, nothing, rstart, rend, N)
    cursor = Vector{Int32}(undef, nrows)
    rowptr, colind, vals = _component_csr(part, cursor, Int(N))
    return _UnionCSR(rowptr, colind, fill!(vals, 0), cursor, rstart)
end

function _union_block_nnz(work::_UnionCSR)
    n = length(work.cursor)
    return _csr_block_nnz_split(work.rowptr, work.colind, 0, n, work.rstart, work.rstart + n)
end

"""Sum k-power components directly into a sweep's fixed CSR storage."""
function _fill_union_values!(work::_UnionCSR, components, k_vals)
    fill!(work.vals, 0)  # a power can vanish at the next k, including at k=0
    n = length(work.cursor)
    for (powers, M) in components
        weight = _k_coeff(powers, k_vals)
        (iszero(weight) || nnz(M) == 0) && continue
        offset = size(M, 1) == n ? 0 : work.rstart
        copyto!(work.cursor, 1, work.rowptr, 1, n)
        # Each CSC walk visits a given row's columns in ascending order, so
        # its cursor only moves forward through the union for this component.
        for col in axes(M, 2), i in nzrange(M, col)
            row = rowvals(M)[i] - offset
            1 <= row <= n || continue
            j = work.cursor[row] + 1
            last = work.rowptr[row + 1]
            while j <= last && work.colind[j] < col - 1
                j += 1
            end
            j <= last && work.colind[j] == col - 1 ||
                throw(ArgumentError("Component entry outside the CSR union pattern"))
            work.cursor[row] = j
            value = nonzeros(M)[i]
            work.vals[j] += isone(weight) ? value : weight * value
        end
    end
    _check_entries(work.vals)
    return work
end

"""
    _group_indices(nk, ngroups, group_id) -> Vector{Int}

1-based indices of `1:nk` assigned to group `group_id` (0-based) under a
round-robin split into `ngroups` groups: index `i` goes to group `(i-1) % ngroups`.
Pure-Julia, so the across-wavenumber routing is unit-tested without MPI. Returns
an empty vector when a group gets no work (more groups than wavenumbers).
"""
function _group_indices(nk::Integer, ngroups::Integer, group_id::Integer)
    return Int[i for i in 1:nk if (i - 1) % ngroups == group_id]
end

# Normalize the entire sweep before any rank starts its subset. A conversion
# failure on just one group would strand its peers in the result gather.
function _sweep_wavenumbers(cache, values)
    ks = Vector{Float64}(undef, length(values))
    for (i, k) in enumerate(values)
        ks[i] = _wavenumber(k)
        if !isempty(cache.boundary_forms) || !isempty(cache.order_checks)
            _check_boundary_wavenumber(cache, _k_values(cache, ks[i]))
        end
        # A scalar sweep uses the same k for every transformed direction.
        # Check powers even on ranks where a component has no stored rows.
        for components in (cache.A_components, cache.B_components), powers in keys(components)
            _k_coeff(powers, ks[i])
        end
    end
    return ks
end

"""
    _petsc_ownership(N, nproc, rank) -> (rstart, rend)

PETSc's default contiguous row split (`PETSC_DECIDE`) for an `N`-row object over
`nproc` ranks: rank `r` owns `N÷nproc` rows, plus one extra for the first
`N % nproc` ranks. Returns the 0-based half-open owned range `[rstart, rend)`.
Pure-Julia replica of PETSc's `PetscSplitOwnership`, so a rank's owned rows can be
computed WITHOUT a PETSc probe (and unit-tested without MPI). The PETSc matrix
built later uses the same split. The solver checks both matrices against
the cache's `row_range` before insertion.
"""
function _petsc_ownership(N::Integer, nproc::Integer, rank::Integer)
    base = N ÷ nproc
    rem  = N % nproc
    rstart = rank * base + min(rank, rem)
    rend   = rstart + base + (rank < rem ? 1 : 0)
    return rstart, rend
end

"""
    _sigma_schedule(σ₀, n_tries, Δσ₀, incre) -> Vector{Float64}

Adaptive shift schedule: `σ₀` first, then `n_tries` geometrically growing
increments above and below it (`Δσ₀ * incre^(i-1) * base`, where `base = |σ₀|`,
floored to `1.0` when `σ₀ == 0` so the retries actually vary instead of all
re-targeting zero). Pure-Julia, so the adaptive-σ logic is unit-tested without
PETSc. Mirrors the schedule the old serial solver used.
"""
function _sigma_schedule(σ₀::Real, n_tries::Integer, Δσ₀::Real, incre::Real)
    n_tries >= 0 || throw(ArgumentError("n_tries must be nonnegative"))
    base = abs(σ₀) > 0 ? abs(σ₀) : 1.0
    up = Float64[Δσ₀ * incre^(i - 1) * base for i in 1:n_tries]
    shifts = vcat(Float64(σ₀), σ₀ .+ up, σ₀ .- up)
    all(isfinite, shifts) || throw(ArgumentError("All target shifts must be finite"))
    return shifts
end

# Map BiGSTARS `which` to a SLEPc EPS option. `:LM` means "nearest the shift",
# matching the existing shift-and-invert convention (target magnitude). Used by
# the MPI extension; kept here (pure-Julia) so it is unit-testable without PETSc.
const _WHICH_OPT = Dict(
    :LM => "target_magnitude",
    :LR => "largest_real",
    :SR => "smallest_real",
    :LI => "largest_imaginary",
    :SI => "smallest_imaginary",
)

"""
    _eps_options(; nev, which, tol, maxiter, ncv, mat_solver, eps_type, reuse_factorization=false) -> String

Build the PETSc/SLEPc options-database string that configures one distributed
solve: Krylov-Schur EPS, shift-and-invert ST, with a parallel LU (direct)
factorization for the inner solves. The numeric target is NOT placed here — it
is set per attempt via `EPSSetTarget`, so the static options stay invariant across
σ attempts and wavenumbers. Pure-Julia (no PETSc), so it is unit-tested while CI
verifies the solve.
"""
function _eps_options(; nev, which, tol, maxiter, ncv, mat_solver, eps_type,
                      reuse_factorization::Bool=false)
    haskey(_WHICH_OPT, which) || throw(ArgumentError("unsupported which=$which"))
    isfinite(tol) && tol > 0 || throw(ArgumentError("tol must be finite and positive"))
    transform = which === :LM ? "sinvert" : "shift"
    # Julia uses SIGSEGV to synchronize GC across threads. Letting PETSc
    # install and then pop its handlers resets Julia's handler to SIG_DFL.
    opts = "-no_signal_handler " *
           "-eps_type $(eps_type) " *
           "-eps_gen_non_hermitian " *                # generalized non-Hermitian pencil (EPS_GNHEP)
           "-eps_nev $(nev) " *
           "-eps_tol $(tol) " *
           "-eps_max_it $(maxiter) " *
           "-eps_$(_WHICH_OPT[which]) " *
           "-st_type $(transform) " *
           "-st_pc_type lu " *
           "-st_pc_factor_mat_solver_type $(mat_solver) "
    ncv > 0 && (opts *= "-eps_ncv $(ncv) ")
    if reuse_factorization
        # Reuse the LU ordering/fill across re-factorizations of a same-pattern operator
        # (the k-sweep keeps the sparsity pattern fixed); MUMPS then redoes numeric only.
        opts *= "-st_pc_factor_reuse_ordering true -st_pc_factor_reuse_fill true "
    end
    return opts
end

"""
    sparse_from_csr(csr) -> SparseMatrixCSC

Rebuild a `SparseMatrixCSC` from a `(rowptr, colind, vals)` CSR tuple produced by
[`_to_csr`](@ref) (0-based indices). Used on rank 0 to recover the mass matrix `B`
for the singular-`B` mode filter. Pure-Julia (no PETSc), so it is CI-testable.
"""
function sparse_from_csr(csr)
    rowptr, colind, vals = csr
    N = length(rowptr) - 1
    # The CSR arrays are exactly the CSC storage of the transpose (indices are
    # sorted within each row by construction) — rebuild directly, no COO re-sort.
    At = SparseMatrixCSC(N, N, Int.(rowptr) .+ 1, Int.(colind) .+ 1, Vector(vals))
    return sparse(transpose(At))
end

"""
    _place_in_block_rows(mat, eq_idx, var_idx, N_per_var, N_vars, rstart, rend) -> SparseMatrixCSC

Row-restricted `place_in_block`: an `(rend-rstart) × (N_per_var*N_vars)` sparse
matrix equal to `place_in_block(mat, eq_idx, var_idx, N_vars, N_per_var)[rstart+1:rend, :]`.
`rstart`/`rend` are 0-based half-open global rows. Only the `eq_idx` block rows that
intersect `[rstart,rend)` carry `mat`'s rows, at the `var_idx` column block.
"""
function _place_in_block_rows(mat::AbstractMatrix, eq_idx::Integer, var_idx::Integer,
                              N_per_var::Integer, N_vars::Integer,
                              rstart::Integer, rend::Integer)
    N_total = N_per_var * N_vars
    nrows = rend - rstart
    bs = (eq_idx - 1) * N_per_var          # 0-based block row start
    be = eq_idx * N_per_var
    cs = (var_idx - 1) * N_per_var         # 0-based block col start
    lo = max(bs, rstart); hi = min(be, rend)
    I = Int[]; J = Int[]; V = ComplexF64[]
    if lo < hi
        sub = mat[(lo - bs + 1):(hi - bs), :]      # mat rows for the overlap (1-based)
        rv = rowvals(sub); nz = nonzeros(sub)
        for col in 1:size(sub, 2)
            for idx in nzrange(sub, col)
                push!(I, rv[idx] + (lo - rstart))  # 1-based row in the output slice
                push!(J, cs + col)                 # global column (1-based)
                push!(V, nz[idx])
            end
        end
    end
    return sparse(I, J, V, nrows, N_total)
end

"""
    restrict_cache_rows(cache, rstart, rend) -> DiscretizationCache

Return a cache whose components (`A_components`/`B_components`) are
sliced to the owned global rows `[rstart,rend)` (0-based half-open), with
`row_range=(rstart,rend)` set. `derived_caches` are kept full (k-dependent `H(k)`).
Errors if `cache` is already restricted. Pure (no MPI/PETSc).
"""
function restrict_cache_rows(cache, rstart::Integer, rend::Integer)
    cache.row_range === nothing ||
        throw(ArgumentError("cache already restricted to $(cache.row_range)"))
    function _slice_rows(d)
        out = empty(d)
        for (kp, M) in d
            out[kp] = M[(rstart + 1):rend, :]
        end
        return out
    end
    return DiscretizationCache(_slice_rows(cache.A_components), _slice_rows(cache.B_components),
        cache.derived_caches, cache.N_total, cache.N_per_var, cache.N_vars,
        cache.domain, cache.derived_var_order, (Int(rstart), Int(rend)),
        ReconstructMemo(cache.reconstruct_memo.coeff_tol), cache.source_problem, cache.boundary_forms,
        cache.order_checks)
end

"""
    assemble_rows(cache, k, rstart, rend) -> (A_rows, B_rows)

Owned-row slice of the assembled pencil: each is an `(rend-rstart) × N_total`
`SparseMatrixCSC` equal to `assemble(cache,k)[rstart+1:rend, :]`, built WITHOUT
materializing any full N×N matrix. `rstart`/`rend` are 0-based half-open global rows.
When `cache.row_range` is set (restricted cache), the k-components are already
sliced and are summed directly; the requested range must match exactly.
"""
function assemble_rows(cache, k::Float64, rstart::Integer, rend::Integer)
    return _assemble_pencil(cache, _k_values(cache, k), Int(rstart), Int(rend))
end

"""
    _assemble_B_full(cache, k) -> SparseMatrixCSC

The full mass matrix `B = Σ_p k^p · B_components[p]` (B has no derived terms).
Cheap; built on the group root for the singular-`B` spurious-mode filter when the
distributed path means no rank holds a full `B`.
"""
function _assemble_B_full(cache, k::Float64)
    cache.row_range === nothing ||
        throw(ArgumentError("_assemble_B_full needs a full (unrestricted) cache; got " *
            "row_range=$(cache.row_range). Its B_components are row-sliced — use assemble_rows."))
    k_vals = _k_values(cache, k)
    _check_boundary_wavenumber(cache, k_vals)
    N = cache.N_total
    B = _component_blocks(cache.B_components, k_vals, 0, N, N)
    return _build_component(B, N, N)
end
