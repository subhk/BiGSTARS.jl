# Assemble directly in compressed sparse column order. Keeping a reference to a
# small operator per term lets us repeat it over Fourier modes without building
# a Kronecker product, or a second copy of every entry as (row, column, value).
struct _MatrixBlock
    matrix::SparseMatrixCSC{ComplexF64,Int}
    row_offset::Int   # local to the requested slice, may be negative
    col_offset::Int   # global
    width::Int        # number of columns including all repetitions
    scale::Float64
    input_modes::Union{Nothing,Vector{ComplexF64}}
    shift::Int        # output mode minus input mode, modulo the mode count
    output_modes::Union{Nothing,Vector{ComplexF64}}
end

struct _Component
    matrices::Vector{_MatrixBlock}
    traces::Vector{_TraceBlock}
end
_Component() = _Component(_MatrixBlock[], _TraceBlock[])

# Pass one counts distinct rows in each column. Pass two writes their indices
# and sums duplicates in a scratch vector. The column number is a timestamp
# so the workspace only needs clearing between passes, never between columns.
mutable struct _ColumnBuilder{R,T}
    seen::Vector{Int}
    rows::R  # nothing for the counting pass
    sums::Vector{T}
    next::Int
end

@inline function _add_entry!(dest::_ColumnBuilder, col, row, value)
    if dest.seen[row] != col
        dest.seen[row] = col
        if dest.rows !== nothing
            dest.rows[dest.next] = row
            dest.sums[row] = value
        end
        dest.next += 1
    elseif dest.rows !== nothing
        dest.sums[row] += value
    end
    return nothing
end

function _add_column!(dest, part::_Component, col, tau)
    nrows = length(dest.seen)
    for block in part.matrices
        j = col - block.col_offset - 1
        0 <= j < block.width || continue
        M = block.matrix
        input, z = block.width == size(M, 2) ? (0, j) : divrem(j, size(M, 2))
        output = iszero(block.shift) ? input : mod(input + block.shift, block.width ÷ size(M, 2))
        offset = block.row_offset + output * size(M, 1)
        (offset >= nrows || offset + size(M, 1) <= 0) && continue
        for i in nzrange(M, z + 1)
            row = offset + rowvals(M)[i]
            1 <= row <= nrows || continue
            tau !== nothing && tau[row] && continue
            value = nonzeros(M)[i]
            isone(block.scale) || (value *= block.scale)
            isnothing(block.input_modes) || (value *= block.input_modes[input + 1])
            isnothing(block.output_modes) || (value *= block.output_modes[output + 1])
            _add_entry!(dest, col, row, value)
        end
    end
    for trace in part.traces
        _trace_column(trace, col) do row, value
            _add_entry!(dest, col, row, value)
        end
    end
    return nothing
end

_column_workspace(nrows, T=ComplexF64) = (Vector{Int}(undef, nrows), Vector{T}(undef, nrows))

function _check_entries(values)
    all(isfinite, values) || throw(ArgumentError("Nonfinite entries in assembled operator"))
    return nothing
end

function _build_component(part::_Component, nrows::Int, ncols::Int, tau=nothing, workspace=nothing)
    if nrows == 0 || (isempty(part.matrices) && isempty(part.traces))
        return spzeros(ComplexF64, nrows, ncols)
    end
    # Even at unit weight the returned matrix must be independent of the cache.
    if tau === nothing && length(part.matrices) == 1 && isempty(part.traces)
        block = only(part.matrices)
        M = block.matrix
        first = 1 - block.row_offset
        last = nrows - block.row_offset
        if size(M, 2) == ncols && isnothing(block.input_modes) &&
           isnothing(block.output_modes) && 1 <= first <= last <= size(M, 1)
            out = nrows == size(M, 1) ? copy(M) : M[first:last, :]
            isone(block.scale) || (nonzeros(out) .*= block.scale)
            _check_entries(nonzeros(out))
            return out
        end
    end

    scratch = isnothing(workspace) ? _column_workspace(nrows) : workspace
    M = _build_columns(ncols, scratch) do dest, col
        _add_column!(dest, part, col, tau)
    end
    _check_entries(nonzeros(M))
    return M
end

function _build_columns(visit, ncols, workspace)
    seen, sums = workspace
    ptr = Vector{Int}(undef, ncols + 1)
    counter = _ColumnBuilder(fill!(seen, 0), nothing, sums, 1)
    ptr[1] = 1
    for col in 1:ncols
        visit(counter, col)
        ptr[col + 1] = counter.next
    end

    rows = Vector{Int}(undef, ptr[end] - 1)
    vals = similar(sums, length(rows))
    writer = _ColumnBuilder(fill!(seen, 0), rows, sums, 1)
    for col in 1:ncols
        visit(writer, col)
        entries = ptr[col]:ptr[col + 1]-1
        indices = view(rows, entries)
        issorted(indices) || sort!(indices; alg=QuickSort)
        for i in entries
            vals[i] = sums[rows[i]]
        end
    end
    return SparseMatrixCSC(length(seen), ncols, ptr, rows, vals)
end

# With k_vals=nothing, include every power to construct the fixed union pattern
# for a sweep. Explicit zeros (including cancellations) must remain stored.
function _component_blocks(components, k_vals, rstart, rend, N)
    part = _Component()
    for (powers, M) in components
        weight = isnothing(k_vals) ? 1.0 : _k_coeff(powers, k_vals)
        (nnz(M) == 0 || iszero(weight)) && continue
        offset = size(M, 1) == rend - rstart ? 0 : -rstart
        push!(part.matrices, _MatrixBlock(M, offset, 0, N, weight, nothing, 0, nothing))
    end
    return part
end
