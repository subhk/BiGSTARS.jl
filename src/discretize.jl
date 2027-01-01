#══════════════════════════════════════════════════════════════════════════════#
#  Discretize: expression tree → sparse matrices, k-separated caching         #
#══════════════════════════════════════════════════════════════════════════════#

# ──────────────────────────────────────────────────────────────────────────────
#  Cache type
# ──────────────────────────────────────────────────────────────────────────────

"""
Mutable memo carried by a `DiscretizationCache` so `reconstruct` does not
rebuild the (eigenvector-independent) inverse operator and RHS matrices for
every eigenvector. `rhs` is k-independent; `Hk` is keyed by `(field, k)` and
size-capped because non-diagonal inverses can be dense. The lock protects
both dictionaries when multiple tasks share one cache.
"""
struct ReconstructMemo
    rhs::Dict{Symbol, Vector{Tuple{Int, KPowerKey, SparseMatrixCSC{ComplexF64, Int}}}}
    Hk::Dict{Tuple{Symbol, Float64}, SparseMatrixCSC{ComplexF64, Int}}
    coeff_tol::Float64
    lock::ReentrantLock
end
ReconstructMemo(coeff_tol::Float64=0.0) = ReconstructMemo(
    Dict{Symbol, Vector{Tuple{Int, KPowerKey, SparseMatrixCSC{ComplexF64, Int}}}}(),
    Dict{Tuple{Symbol, Float64}, SparseMatrixCSC{ComplexF64, Int}}(), coeff_tol, ReentrantLock())

"""Pre-computed info for a derived variable, used to rebuild H(k) during assembly."""
struct DerivedVarCache
    # The operator matrix WITHOUT the k² term (k-independent part only)
    op_k0::SparseMatrixCSC{ComplexF64, Int}
    # Coefficient of k² in the operator (from dx(dx(...)) → -k² * I)
    op_k2_coeff::ComplexF64
    # Per-wavenumber operator components for multi-FourierTransformed domains.
    op_k_components::Dict{KPowerKey, SparseMatrixCSC{ComplexF64, Int}}
    # BCs for the inversion (boundary bordering)
    bcs::Vector{BoundaryCondition}
    # A homogeneous definition can have no RHS terms and still need an
    # invertibility check in each equation that uses the derived variable.
    equation_blocks::BitSet
    # (eq_idx, var_idx, rhs_k_powers, coeff_matrix, rhs_matrix)
    terms::Vector{Tuple{Int, Int, KPowerKey, SparseMatrixCSC{ComplexF64, Int}, SparseMatrixCSC{ComplexF64, Int}}}
end

"""Cache of pre-discretized sparse matrix components, separated by k-power."""
struct DiscretizationCache
    A_components::Dict{KPowerKey, SparseMatrixCSC{ComplexF64, Int}}
    B_components::Dict{KPowerKey, SparseMatrixCSC{ComplexF64, Int}}
    derived_caches::Dict{Symbol, DerivedVarCache}
    N_total::Int
    N_per_var::Int
    N_vars::Int
    domain::Domain
    derived_var_order::Vector{Symbol}
    row_range::Union{Nothing, Tuple{Int, Int}}
    # Memo for `reconstruct`: per-field RHS term matrices (k-independent) and
    # H(k) per (field, k). H(k) is near-dense, so the H memo is size-capped.
    reconstruct_memo::ReconstructMemo
    source_problem::Union{EVP,Nothing}
    # Small structural checks shared by all ranks, including empty row slices.
    boundary_forms::Vector{_BoundaryForm}
    order_checks::Vector{_WavenumberCheck}
end

DiscretizationCache(A, B, derived, n, nper, nvars, domain, order, rows, memo::ReconstructMemo,
                    source::Union{EVP,Nothing}=nothing, forms=_BoundaryForm[]) =
    DiscretizationCache(A, B, derived, n, nper, nvars, domain, order, rows, memo, source, forms,
                        _WavenumberCheck[])

const FieldMultiplyCacheKey = Tuple{Symbol, Symbol, Union{Nothing, Symbol}}
const FieldOpCacheKey = Tuple{Symbol, Int}  # (field_name, cheb_order)

"""Scratch cache used while building one `DiscretizationCache`."""
mutable struct DiscretizationContext
    field_t_cache::Dict{FieldMultiplyCacheKey, SparseMatrixCSC{ComplexF64, Int}}
    field_t_hits::Int
    field_t_misses::Int
    s_full_cache::Dict{Int, SparseMatrixCSC{ComplexF64, Int}}      # S_full per cheb_order
    s_inv_full_cache::Dict{Int, SparseMatrixCSC{ComplexF64, Int}}  # S_inv_full (N_per_var) per cheb_order
    sinv_1d_cache::Dict{Int, SparseMatrixCSC{ComplexF64, Int}}     # S_inv_1d (N_z) per cheb_order
    s_mf_sinv_cache::Dict{FieldOpCacheKey, SparseMatrixCSC{ComplexF64, Int}}  # S*M_f*S_inv per (field, order)
    coeff_tol::Float64                                                        # Fourier-block drop tolerance (0 = exact)
end

function DiscretizationContext(coeff_tol::Float64=0.0)
    return DiscretizationContext(
        Dict{FieldMultiplyCacheKey, SparseMatrixCSC{ComplexF64, Int}}(),
        0,
        0,
        Dict{Int, SparseMatrixCSC{ComplexF64, Int}}(),
        Dict{Int, SparseMatrixCSC{ComplexF64, Int}}(),
        Dict{Int, SparseMatrixCSC{ComplexF64, Int}}(),
        Dict{FieldOpCacheKey, SparseMatrixCSC{ComplexF64, Int}}(),
        coeff_tol,
    )
end

# coeff_tol carried on the per-call context. Zero adds no user truncation
# beyond the relative roundoff threshold of each multiplier.
_ctx_coeff_tol(ctx::Union{Nothing, DiscretizationContext}) = ctx === nothing ? 0.0 : ctx.coeff_tol

function DiscretizationCache(A_components::Dict{KPowerKey, SparseMatrixCSC{ComplexF64, Int}},
                             B_components::Dict{KPowerKey, SparseMatrixCSC{ComplexF64, Int}},
                             derived_caches::Dict{Symbol, DerivedVarCache},
                             N_total::Int, N_per_var::Int, N_vars::Int, domain::Domain,
                             derived_var_order::Vector{Symbol}=Symbol[])
    return DiscretizationCache(A_components, B_components, derived_caches,
                               N_total, N_per_var, N_vars, domain, derived_var_order, nothing,
                               ReconstructMemo())
end

function _k_coeff(key::KPowerKey, k_vals::Union{Float64,Dict{Symbol,Float64}})
    coeff = 1.0
    for (name, power) in key
        k = k_vals isa Float64 ? k_vals : get(k_vals, name, 0.0)
        coeff *= k^power
        isfinite(coeff) || throw(ArgumentError("Nonfinite weight for wavenumber powers $key at $k_vals"))
    end
    return coeff
end

function _wavenumber(value)
    value isa Real || throw(ArgumentError("Wavenumbers must be real, got $value"))
    k = Float64(value)
    isfinite(k) || throw(ArgumentError("Wavenumbers must be finite, got $value"))
    return k
end

function _normalize_k_values(domain::Domain, kwargs)
    transformed = domain.transformed_dims
    valid_dim_names = Set(transformed)
    valid_k_names = Set(Symbol(:k_, dim) for dim in transformed)
    k_vals = Dict{Symbol, Float64}()

    for (name, val) in kwargs
        name_sym = Symbol(name)
        val_float = _wavenumber(val)
        if name_sym in valid_dim_names
            k_name = Symbol(:k_, name_sym)
            if haskey(k_vals, k_name) && k_vals[k_name] != val_float
                error("Conflicting values provided for wavenumber :$k_name")
            end
            k_vals[k_name] = val_float
        elseif name_sym in valid_k_names
            if haskey(k_vals, name_sym) && k_vals[name_sym] != val_float
                error("Conflicting values provided for wavenumber :$name_sym")
            end
            k_vals[name_sym] = val_float
        else
            expected = String[]
            for dim in transformed
                push!(expected, string(dim))
                push!(expected, string(:k_, dim))
            end
            expected_msg = isempty(expected) ? "none; this domain has no FourierTransformed coordinates" :
                           join(expected, ", ")
            error("Unknown wavenumber keyword :$name_sym. Expected one of: $expected_msg")
        end
    end

    return k_vals
end

function _add_component!(components::Dict{KPowerKey, SparseMatrixCSC{ComplexF64, Int}},
                         key::KPowerKey,
                         block::SparseMatrixCSC{ComplexF64, Int})
    if haskey(components, key)
        components[key] = components[key] + block
    else
        components[key] = block
    end
    return components
end

# Offsets are in the output matrix. The writer clips every block to [1,nrows].
function _scatter_block!(buffers, key, mat, eq_idx, var_idx, nper, rstart=0, modes=nothing, shift=0;
                         first_row=0, output_modes=nothing)
    row_offset = (eq_idx - 1) * nper + first_row - rstart
    col_offset = (var_idx - 1) * nper
    block = _MatrixBlock(mat, row_offset, col_offset, nper, 1.0, modes, shift, output_modes)
    push!(get!(_Component, buffers, key).matrices, block)
    return buffers
end

# Zero (and drop) all stored entries in the given rows — one O(nnz) pass.
function _zero_sparse_rows!(M::SparseMatrixCSC{ComplexF64, Int}, rows::Set{Int})
    rv = rowvals(M); vals = nonzeros(M)
    for idx in eachindex(vals)
        (rv[idx] in rows) && (vals[idx] = zero(ComplexF64))
    end
    return dropzeros!(M)
end

function _finalize_components(buffers, nrows, ncols=nrows, tau=nothing, workspace=nothing)
    out = Dict{KPowerKey, SparseMatrixCSC{ComplexF64, Int}}()
    for (key, part) in buffers
        M = _build_component(part, nrows, ncols, tau, workspace)
        out[key] = isnothing(tau) ? M : dropzeros!(M)
    end
    return out
end

function Base.show(io::IO, c::DiscretizationCache)
    println(io, "DiscretizationCache")
    println(io, "  System size: $(c.N_total) x $(c.N_total) ($(c.N_vars) variables, $(c.N_per_var) per var)")
    a_keys = collect(keys(c.A_components))
    b_keys = collect(keys(c.B_components))
    println(io, "  A components (", length(a_keys), " k-power keys)")
    println(io, "  B components (", length(b_keys), " k-power keys)")
    total_nnz = sum(nnz, values(c.A_components); init=0) +
                sum(nnz, values(c.B_components); init=0)
    density = total_nnz / (2 * c.N_total^2) * 100
    println(io, "  Total nnz: ", total_nnz, " (", @sprintf("%.2f", density), "% dense)")
    if !isempty(c.derived_caches)
        for (name, dc) in c.derived_caches
            println(io, "  Derived :$name — $(length(dc.terms)) terms, " *
                        "k² coeff=$(dc.op_k2_coeff) (H recomputed per-k)")
        end
    end
end

# ──────────────────────────────────────────────────────────────────────────────
#  Validation
# ──────────────────────────────────────────────────────────────────────────────

_stored_entries(A) = A
_stored_entries(A::SparseArrays.AbstractSparseArray) = nonzeros(A)
_stored_entries(A::Diagonal) = A.diag
_stored_entries(A::Union{Adjoint,Transpose}) = _stored_entries(parent(A))

function _validate_parameter(name, value, n, nz, shape)
    if value isa Number
        isfinite(ComplexF64(value)) || throw(ArgumentError("Nonfinite parameter :$name"))
        return
    end
    value isa AbstractArray || throw(ArgumentError("Parameter :$name must be numeric"))
    operator = _is_operator(value, n)
    if !operator
        valid = value isa AbstractVector ? length(value) in (nz,n) :
                size(value) == shape || (nz != n && size(value) == (nz,1))
        valid || throw(DimensionMismatch(
            "Parameter :$name has size $(size(value)). Expected a vector of length $nz or $n, " *
            "a field of size $shape, or a $n × $n operator"))
    end
    # Recheck mutable inputs at discretization, before any ownership filtering.
    for x in _stored_entries(value)
        x isa Number && isfinite(ComplexF64(x)) && (operator || isreal(x)) ||
            throw(ArgumentError("Parameter :$name must contain finite numbers and sampled fields must be real"))
    end
end

function validate_problem(prob::EVP)
    n_vars = length(prob.variables)
    n_eqs = length(prob.equations)
    n_vars == n_eqs ||
        error("Need $n_vars equations for $n_vars variables, got $n_eqs")

    resolved = prob.domain.resolved_dims
    length(resolved) <= 2 || error("At most two resolved dimensions are supported")
    count(dim -> prob.domain.coords[dim] isa ChebyshevBasisSpec, resolved) <= 1 ||
        error("At most one resolved Chebyshev dimension is supported")
    n = total_grid_size(prob.domain)
    cheb = _find_chebyshev_dim(prob.domain)
    nz = isnothing(cheb) ? n : get_N(prob.domain, cheb)
    fast = isnothing(cheb) && !isempty(resolved) ? get_N(prob.domain, last(resolved)) : nz
    shape = (fast, n ÷ fast)
    for (name, value) in prob.parameters
        _validate_parameter(name, value, n, nz, shape)
    end
end

# ──────────────────────────────────────────────────────────────────────────────
#  Core: expression tree → sparse matrix for a single resolved-direction term
# ──────────────────────────────────────────────────────────────────────────────

"""
    discretize_expr(expr, prob, N_per_var, highest_cheb_order) -> SparseMatrixCSC

Convert an expression tree (no wavenumber or substitution nodes) to a sparse
matrix in coefficient space. This handles the 1D Chebyshev case; for 2D with
both Fourier and Chebyshev, Kronecker products are needed.
"""
function _try_scalar(expr::ExprNode, prob::EVP)::Union{ComplexF64, Nothing}
    if expr isa ConstNode
        return ComplexF64(expr.value)
    elseif expr isa ParamNode && haskey(prob.parameters, expr.name) &&
           prob.parameters[expr.name] isa Number
        return ComplexF64(prob.parameters[expr.name])
    elseif expr isa UnaryOpNode && expr.op == :-
        inner = _try_scalar(expr.expr, prob)
        return isnothing(inner) ? nothing : -inner
    elseif expr isa BinaryOpNode && expr.op == :*
        l = _try_scalar(expr.left, prob)
        r = _try_scalar(expr.right, prob)
        return (isnothing(l) || isnothing(r)) ? nothing : l * r
    end
    return nothing
end

function _is_coefficient(expr::ExprNode, prob::EVP, n::Int; operators=false)
    if expr isa ParamNode
        return operators || !_is_operator(prob.parameters[expr.name], n)
    elseif expr isa UnaryOpNode
        return _is_coefficient(expr.expr, prob, n; operators)
    elseif expr isa BinaryOpNode
        return _is_coefficient(expr.left, prob, n; operators) &&
               _is_coefficient(expr.right, prob, n; operators)
    end
    return expr isa ConstNode || expr isa EigenvalueNode
end

# Apply a known coefficient to either an operator or a computed vector.
# Each leaf acts on the current result, so multiplying by a scalar does
# not build a scaled identity and matrix factors retain their written order.
function _apply_coefficient(apply, expr, input, prob)
    scalar = _try_scalar(expr, prob)
    isnothing(scalar) || return isone(scalar) ? input : scalar .* input
    if expr isa ParamNode
        return apply(expr, input)
    elseif expr isa UnaryOpNode
        result = _apply_coefficient(apply, expr.expr, input, prob)
        return expr.op == :- ? -result : result
    elseif expr isa BinaryOpNode && expr.op == :*
        right = _apply_coefficient(apply, expr.right, input, prob)
        return _apply_coefficient(apply, expr.left, right, prob)
    elseif expr isa BinaryOpNode && expr.op in (:+, :-)
        # Fourier field evaluation may transform its input vector in place.
        left = _apply_coefficient(apply, expr.left, copy(input), prob)
        right = _apply_coefficient(apply, expr.right, input, prob)
        return expr.op == :+ ? left + right : left - right
    end
    throw(ArgumentError("Expected a coefficient, got $expr"))
end

function discretize_expr(expr::ExprNode, prob::EVP, N_per_var::Int, highest_cheb_order::Int,
                         ctx::Union{Nothing, DiscretizationContext}=nothing)
    domain = prob.domain

    if expr isa VarNode
        # Identity converted to C^(highest_cheb_order), lifted to full grid
        return _full_conversion(domain, highest_cheb_order, ctx)

    elseif expr isa ParamNode
        val = prob.parameters[expr.name]
        if val isa Number
            return ComplexF64(val) .* _full_conversion(domain, highest_cheb_order, ctx)
        elseif _is_operator(val, N_per_var)
            return _full_conversion(domain, highest_cheb_order, ctx) * val
        else
            _field_param_is_zero(expr, prob) && return spzeros(ComplexF64, N_per_var, N_per_var)
            return _converted_field_multiply(expr, prob, N_per_var, highest_cheb_order, ctx)
        end

    elseif expr isa ConstNode
        return ComplexF64(expr.value) .* _full_conversion(domain, highest_cheb_order, ctx)

    elseif expr isa DerivNode
        coord = expr.coord
        spec = domain.coords[coord]

        if spec isa ChebyshevBasisSpec
            order = count_chained_derivs(expr, coord)
            inner_expr = unwrap_chained_derivs(expr, coord)

            scale = 2.0 / (spec.upper - spec.lower)
            N = spec.N

            # Build 1D derivative chain: D_{order-1} * ... * D_0
            D_chain_1d = sparse(ComplexF64(1.0) * I, N, N)
            for p in 0:order-1
                D_chain_1d = ComplexF64(scale) .* differentiation_operator(p, N) * D_chain_1d
            end

            # Convert from C^(order) to C^(highest)
            S_rest_1d = ComplexF64.(get_conversion_operator(domain, coord, order, highest_cheb_order))

            # Lift the combined 1D operator to full grid
            op_1d = S_rest_1d * D_chain_1d
            D_full = _lift_to_2d(op_1d, coord, domain)
            inner_expr isa VarNode && return D_full

            # Inner expression in T basis (no conversion)
            inner_mat_T = discretize_expr_in_T(inner_expr, prob, N_per_var, ctx)

            return D_full * inner_mat_T

        elseif spec isa FourierBasisSpec
            D_1d = fourier_diff_operator(spec.N, spec.L, 1)
            D_full = _lift_to_2d(D_1d, coord, domain)
            expr.expr isa VarNode && highest_cheb_order == 0 && return D_full
            inner_mat = discretize_expr(expr.expr, prob, N_per_var, highest_cheb_order, ctx)
            return D_full * inner_mat
        else
            error("Cannot differentiate in FourierTransformed direction (should have been lowered)")
        end

    elseif expr isa BinaryOpNode
        if expr.op == :+
            return discretize_expr(expr.left, prob, N_per_var, highest_cheb_order, ctx) +
                   discretize_expr(expr.right, prob, N_per_var, highest_cheb_order, ctx)
        elseif expr.op == :-
            return discretize_expr(expr.left, prob, N_per_var, highest_cheb_order, ctx) -
                   discretize_expr(expr.right, prob, N_per_var, highest_cheb_order, ctx)
        elseif expr.op == :*
            lv = _try_scalar(expr.left, prob)
            rv = _try_scalar(expr.right, prob)
            if !isnothing(lv) && !isnothing(rv)
                return (lv * rv) .* _full_conversion(domain, highest_cheb_order, ctx)
            elseif !isnothing(lv)
                return lv .* discretize_expr(expr.right, prob, N_per_var, highest_cheb_order, ctx)
            elseif !isnothing(rv)
                return rv .* discretize_expr(expr.left, prob, N_per_var, highest_cheb_order, ctx)
            end
            cheb_dim = _find_chebyshev_dim(domain)
            if !isnothing(cheb_dim)
                # Apply all sampled factors in the equation basis, including
                # a grouped product such as (F*G)*dz(dz(u)).
                for (factor, operand) in ((expr.left, expr.right), (expr.right, expr.left))
                    _is_coefficient(factor, prob, N_per_var) || continue
                    G = discretize_expr(operand, prob, N_per_var, highest_cheb_order, ctx)
                    return _apply_coefficient(factor, G, prob) do param, op
                        _field_times_operator(param, op, prob, cheb_dim, highest_cheb_order, N_per_var, ctx)
                    end
                end
                # For (F*M)*u, apply the supplied matrix M before the
                # outer field F. Only the part starting at M needs T.
                prefix = expr.left
                if prefix isa UnaryOpNode
                    inner = BinaryOpNode(:*, prefix.expr, expr.right)
                    return discretize_expr(UnaryOpNode(prefix.op, inner), prob, N_per_var, highest_cheb_order, ctx)
                elseif prefix isa BinaryOpNode && prefix.op == :* &&
                       _is_coefficient(prefix, prob, N_per_var; operators=true)
                    inner = BinaryOpNode(:*, prefix.right, expr.right)
                    return discretize_expr(BinaryOpNode(:*, prefix.left, inner), prob, N_per_var, highest_cheb_order, ctx)
                end
            end
            # Supplied matrices act on T coefficients. Compose the complete
            # operator in that basis before the single equation conversion.
            M = discretize_expr_in_T(expr, prob, N_per_var, ctx)
            return highest_cheb_order == 0 ? M : _full_conversion(domain, highest_cheb_order, ctx) * M
        end

    elseif expr isa UnaryOpNode
        if expr.op == :-
            return -discretize_expr(expr.expr, prob, N_per_var, highest_cheb_order, ctx)
        end
    end

    error("Cannot discretize: $(typeof(expr))")
end

"""
Discretize expression in the T basis (no conversion to C^(p)).
Used as input to derivative operators.
"""
function discretize_expr_in_T(expr::ExprNode, prob::EVP, N_per_var::Int,
                              ctx::Union{Nothing, DiscretizationContext}=nothing)
    domain = prob.domain

    if expr isa VarNode
        return sparse(ComplexF64(1.0) * I, N_per_var, N_per_var)

    elseif expr isa ParamNode
        val = prob.parameters[expr.name]
        cheb_dim = _find_chebyshev_dim(domain)
        if val isa Number
            return ComplexF64(val) * sparse(I, N_per_var, N_per_var)
        elseif _is_operator(val, N_per_var)
            return ComplexF64.(val)
        else
            isnothing(cheb_dim) && return _fourier_field_multiply(val, domain, _ctx_coeff_tol(ctx))
            return _field_multiply_T_lifted(expr, prob, N_per_var, cheb_dim, ctx)
        end

    elseif expr isa ConstNode
        return ComplexF64(expr.value) * sparse(I, N_per_var, N_per_var)

    elseif expr isa BinaryOpNode
        if expr.op == :*
            expr.left isa VarNode && return discretize_expr_in_T(expr.right, prob, N_per_var, ctx)
            expr.right isa VarNode && return discretize_expr_in_T(expr.left, prob, N_per_var, ctx)
            left = discretize_expr_in_T(expr.left, prob, N_per_var, ctx)
            right = discretize_expr_in_T(expr.right, prob, N_per_var, ctx)
            if _is_coefficient(expr.right, prob, N_per_var) && _has_linear_variable(expr.left)
                return right * left
            end
            return left * right
        elseif expr.op == :+
            return discretize_expr_in_T(expr.left, prob, N_per_var, ctx) +
                   discretize_expr_in_T(expr.right, prob, N_per_var, ctx)
        elseif expr.op == :-
            return discretize_expr_in_T(expr.left, prob, N_per_var, ctx) -
                   discretize_expr_in_T(expr.right, prob, N_per_var, ctx)
        end

    elseif expr isa UnaryOpNode && expr.op == :-
        return -discretize_expr_in_T(expr.expr, prob, N_per_var, ctx)

    elseif expr isa DerivNode
        coord = expr.coord
        spec = domain.coords[coord]
        if spec isa FourierBasisSpec
            # Fourier derivatives: diagonal operator in coefficient space
            D_1d = fourier_diff_operator(spec.N, spec.L, 1)
            D_full = _lift_to_2d(D_1d, coord, domain)
            expr.expr isa VarNode && return D_full
            inner_mat = discretize_expr_in_T(expr.expr, prob, N_per_var, ctx)
            return D_full * inner_mat
        elseif spec isa ChebyshevBasisSpec
            # Nested Chebyshev derivatives (e.g., from D4 = D2(D2(...))).
            # Apply D_chain then convert back to T via S^{-1} so the
            # result stays in T basis for the caller.
            order = count_chained_derivs(expr, coord)
            inner = unwrap_chained_derivs(expr, coord)
            scale = 2.0 / (spec.upper - spec.lower)
            N = spec.N

            D_chain_1d = sparse(ComplexF64(1.0) * I, N, N)
            for p in 0:order-1
                D_chain_1d = ComplexF64(scale) .* differentiation_operator(p, N) * D_chain_1d
            end

            # D_chain maps T → C^(order). Convert back to T via S^{-1}
            # (memoized per order on the build context — dense O(N³) solve).
            S_inv_1d = if !isnothing(ctx)
                get!(ctx.sinv_1d_cache, order) do
                    S_1d = ComplexF64.(get_conversion_operator(domain, coord, 0, order))
                    sparse(Matrix(S_1d) \ Matrix(ComplexF64(1.0) * I, N, N))
                end
            else
                S_1d = ComplexF64.(get_conversion_operator(domain, coord, 0, order))
                sparse(Matrix(S_1d) \ Matrix(ComplexF64(1.0) * I, N, N))
            end

            # Lift the combined 1D operator to full grid (Kronecker product)
            op_1d = S_inv_1d * D_chain_1d
            D_full = _lift_to_2d(op_1d, coord, domain)
            inner isa VarNode && return D_full

            inner_T = discretize_expr_in_T(inner, prob, N_per_var, ctx)
            return D_full * inner_T
        else
            error("Cannot differentiate in FourierTransformed direction in T basis")
        end
    end

    error("Cannot discretize in T basis: $(typeof(expr))")
end

function _find_chebyshev_dim(domain::Domain)
    for dim in domain.resolved_dims
        if domain.coords[dim] isa ChebyshevBasisSpec
            return dim
        end
    end
    return nothing
end

function _find_fourier_dim(domain::Domain)
    for dim in domain.resolved_dims
        if domain.coords[dim] isa FourierBasisSpec
            return dim
        end
    end
    return nothing
end

# For a product of scalars, z profiles and derivatives, the y derivatives
# commute with every other factor. Separate their diagonal Fourier multiplier
# from the small Chebyshev operator. A sampled 2D field or a supplied matrix
# can couple modes and must retain its original composition order.
function _separate_modes(expr, prob, y, nz)::Union{Nothing,Tuple{ExprNode,Int}}
    if expr isa ParamNode
        value = prob.parameters[expr.name]
        (value isa Number || (value isa AbstractArray && length(value) == nz)) || return nothing
    elseif expr isa DerivNode || expr isa UnaryOpNode
        inner = _separate_modes(expr.expr, prob, y, nz)
        isnothing(inner) && return nothing
        term, power = inner
        expr isa UnaryOpNode && return UnaryOpNode(expr.op, term), power
        expr.coord == y && return term, power + 1
        return DerivNode(term, expr.coord), power
    elseif expr isa BinaryOpNode
        expr.op == :* || return nothing
        left = _separate_modes(expr.left, prob, y, nz)
        isnothing(left) && return nothing
        right = _separate_modes(expr.right, prob, y, nz)
        isnothing(right) && return nothing
        return BinaryOpNode(:*, left[1], right[1]), left[2] + right[2]
    end
    return expr, 0
end

function _mode_workspace(prob, z, coeff_tol)
    y = _find_fourier_dim(prob.domain)
    (isnothing(y) || isnothing(z)) && return nothing
    spec = prob.domain.coords[y]
    spec.N == 1 && return nothing
    vertical = EVP(prob)
    vertical.domain = Domain(; z => prob.domain.coords[z])
    return (; y, spec, nz=prob.domain.coords[z].N, vertical, ctx=DiscretizationContext(coeff_tol),
            diagonals=Dict{Int,Vector{ComplexF64}}(),
            fields=Dict{FieldOpCacheKey,Vector{SparseMatrixCSC{ComplexF64,Int}}}())
end

function _mode_factors(workspace, power)
    power == 0 && return nothing
    return get!(workspace.diagonals, power) do
        _fourier_diagonal(workspace.spec.N, workspace.spec.L, power)
    end
end

# A y derivative surrounding the product acts on the shifted output
# mode. Keep it separate from y derivatives inside the operand.
function _field_product(expr, prob, nper, y, scale=one(ComplexF64), output_power=0)
    if expr isa UnaryOpNode && expr.op == :-
        return _field_product(expr.expr, prob, nper, y, -scale, output_power)
    elseif expr isa DerivNode && expr.coord == y
        return _field_product(expr.expr, prob, nper, y, scale, output_power + 1)
    end
    expr isa BinaryOpNode && expr.op == :* || return nothing
    for (factor, operand) in ((expr.left, expr.right), (expr.right, expr.left))
        scalar = _try_scalar(factor, prob)
        isnothing(scalar) || return _field_product(operand, prob, nper, y, scale * scalar, output_power)
        field = _extract_field_param(factor, prob, nper)
        isnothing(field) && continue
        param, weight = field
        length(prob.parameters[param.name]) == nper && return param, scale * weight, operand, output_power
    end
    return nothing
end

function _foreach_term_block(emit, expr, prob, nper, order, ctx, workspace)
    if !isnothing(workspace)
        nz = workspace.nz
        factors = _separate_modes(expr, prob, workspace.y, nz)
        if !isnothing(factors)
            term, power = factors
            op = discretize_expr(term, workspace.vertical, nz, order, workspace.ctx)
            return emit(op, _mode_factors(workspace, power), 0, nothing)
        end
        product = _field_product(expr, prob, nper, workspace.y)
        if !isnothing(product)
            param, scale, operand, output_power = product
            factors = _separate_modes(operand, prob, workspace.y, nz)
            if !isnothing(factors)
                return _foreach_field_block(emit, workspace, param, scale, factors, order, output_power)
            end
        end
    end
    return emit(discretize_expr(expr, prob, nper, order, ctx), nothing, 0, nothing)
end

function _foreach_field_block(emit, workspace, param, scale, factors, order, output_power)
    term, power = factors
    nz, ny = workspace.nz, workspace.spec.N
    prob, ctx = workspace.vertical, workspace.ctx
    field = prob.parameters[param.name]
    blocks = get!(workspace.fields, (param.name, order)) do
        _field_fourier_blocks(vec(field), nz, ny, order, ctx.coeff_tol)
    end
    shifts, _ = _active_shifts(blocks, nz, ny, 0.0)
    modes = _mode_factors(workspace, power)
    output_modes = _mode_factors(workspace, output_power)
    G = discretize_expr(term, prob, nz, order, ctx)
    for shift in shifts
        M = blocks[shift + 1] * G
        isone(scale) || (nonzeros(M) .*= scale)
        emit(M, modes, shift, output_modes)
    end
    return nothing
end

# ──────────────────────────────────────────────────────────────────────────────
#  Kronecker product helpers for multi-dimensional lifting
# ──────────────────────────────────────────────────────────────────────────────

"""
    _build_2d_field_multiply(f_vec, domain, cheb_dim, fourier_dim, highest_cheb_order)

Build the full 2D multiplication operator for a field f(y,z) in mixed
Fourier-Chebyshev coefficient space with conversion to C^(highest_cheb_order).

The operator has block-Toeplitz structure:
    M_f[block(m₁, m₂)] = S · M_z(f̂_{(m₁-m₂) mod Ny})

where f̂_m(z) are the Fourier modes of f, and M_z builds the Chebyshev
multiplication operator from z-coefficients.

State vector ordering: z varies fastest.
"""
function _build_2d_field_multiply(f_vec::AbstractVector, domain::Domain,
                                   cheb_dim::Symbol, fourier_dim::Symbol,
                                   highest_cheb_order::Int; coeff_tol::Float64=0.0)
    N_z = domain.coords[cheb_dim].N
    N_y = domain.coords[fourier_dim].N
    blocks = _field_fourier_blocks(f_vec, N_z, N_y, 0, coeff_tol)
    if highest_cheb_order > 0
        S = ComplexF64.(get_conversion_operator(domain, cheb_dim, 0, highest_cheb_order))
        for i in eachindex(blocks)
            blocks[i] = S * blocks[i]
        end
    end
    return _assemble_2d_block_toeplitz(blocks, N_z, N_y)
end

# Choose shifts in one basis, before multiplying or converting the field.
# Matrix norms after conversion depend on the order of the equation.
function _mixed_field_coefficients(f_vec, nz, ny, coeff_tol)
    coeffs = _normalized_fft(reshape(_working_samples(f_vec), nz, ny), 2)
    for mode in eachcol(coeffs)
        mode .= chebyshev_coefficients(mode)
    end
    if coeff_tol > 0
        scale = maximum(_component_max, coeffs)
        iszero(scale) && return coeffs
        norms = [sqrt(sum(z -> abs2(z / scale), mode)) for mode in eachcol(coeffs)]
        cutoff = coeff_tol * maximum(norms)
        for (mode, magnitude) in zip(eachcol(coeffs), norms)
            magnitude <= cutoff && fill!(mode, 0)
        end
    end
    return coeffs
end

function _field_fourier_blocks(f_vec, nz, ny, order, coeff_tol=0.0)
    f_hat = _mixed_field_coefficients(f_vec, nz, ny, coeff_tol)
    tol = _field_cutoff(f_hat, 1e-14)
    blocks = Vector{SparseMatrixCSC{ComplexF64, Int}}(undef, ny)
    for (i, coeffs) in enumerate(eachcol(f_hat))
        blocks[i] = order == 0 ? multiplication_operator(coeffs, nz; tol) :
                    ultraspherical_multiplication_operator(coeffs, nz, order; tol)
    end
    return blocks
end

"""
Banded 2D field multiplication operator directly in the C^(λ) ultraspherical
basis (λ ≥ 1). Same Fourier-block-Toeplitz structure as `_build_2d_field_multiply`,
but each z-block is the banded ultraspherical multiplication operator for that
Fourier mode of the field — avoiding the dense inverse-conversion `S_z⁻¹` and
keeping the operator sparse (fill ∝ band/N_z).
"""
function _build_2d_field_multiply_banded(f_vec::AbstractVector, domain::Domain,
                                         cheb_dim::Symbol, fourier_dim::Symbol, λ::Int;
                                         coeff_tol::Float64=0.0)
    N_z = domain.coords[cheb_dim].N
    N_y = domain.coords[fourier_dim].N

    blocks = _field_fourier_blocks(f_vec, N_z, N_y, λ, coeff_tol)
    return _assemble_2d_block_toeplitz(blocks, N_z, N_y)
end

"""
Banded full-grid C^(λ) multiplication operator for a field parameter, or
`nothing` when `highest_cheb_order == 0` (T basis — no conversion, handled by
the caller's fallback). Unifies the 1D (z-only, lifted) and 2D (varies in y and
z) cases; both stay sparse (banded ultraspherical, no dense `S⁻¹`).
"""
function _field_banded_operator(param::ParamNode, prob::EVP, cheb_dim::Symbol,
                                highest_cheb_order::Int, N_per_var::Int;
                                coeff_tol::Float64=0.0)
    highest_cheb_order >= 1 || return nothing
    domain = prob.domain
    N_z = domain.coords[cheb_dim].N
    f_vec = vec(prob.parameters[param.name])
    fourier_dim = _find_fourier_dim(domain)

    if isnothing(fourier_dim) || length(f_vec) == N_z
        # 1D (z-only) field
        c = chebyshev_coefficients(f_vec)
        M_z = ComplexF64.(ultraspherical_multiplication_operator(c, N_z, highest_cheb_order))
        return size(M_z, 1) == N_per_var ? M_z : _lift_to_2d(M_z, cheb_dim, domain)
    else
        # 2D (y, z) field
        return _build_2d_field_multiply_banded(f_vec, domain, cheb_dim, fourier_dim, highest_cheb_order;
                                               coeff_tol=coeff_tol)
    end
end

"""
Discretize `f · G`, a field parameter `f` times an already-built operator `G`.
Uses the banded C^(λ) multiplication (1D or 2D field, sparse) for Chebyshev
order ≥ 1; falls back to the T-basis multiply (`S·M_f·S⁻¹`) for order 0.
"""
function _field_times_operator(param::ParamNode, G, prob::EVP, cheb_dim::Symbol,
                               highest_cheb_order::Int, N_per_var::Int,
                               ctx::Union{Nothing, DiscretizationContext})
    banded = _field_banded_operator(param, prob, cheb_dim, highest_cheb_order, N_per_var;
                                    coeff_tol=_ctx_coeff_tol(ctx))
    isnothing(banded) || return banded * G
    M_f = _field_multiply_T(param, ComplexF64(1.0), prob, cheb_dim, ctx)
    return _apply_field_multiply(M_f, G, prob.domain, cheb_dim, highest_cheb_order,
                                 N_per_var, ctx, param.name)
end

"""
Build the full 2D multiplication operator from mixed Fourier-Chebyshev
coefficient data. Unlike `_build_2d_field_multiply`, `c_vec` is already in
coefficient space with z coefficients varying fastest.
"""
function _build_2d_coeff_multiply(c_vec::AbstractVector, domain::Domain,
                                  cheb_dim::Symbol, fourier_dim::Symbol)
    spec_z = domain.coords[cheb_dim]
    spec_y = domain.coords[fourier_dim]
    N_z = spec_z.N
    N_y = spec_y.N
    N_total = N_y * N_z

    length(c_vec) == N_total ||
        throw(DimensionMismatch("Coefficient vector has length $(length(c_vec)), expected $N_total"))

    return _assemble_2d_block_toeplitz(_coefficient_blocks(c_vec, N_z, N_y), N_z, N_y)
end

function _coefficient_blocks(c_vec, nz, ny)
    coeffs = convert(Vector{ComplexF64}, c_vec)
    tol = _field_cutoff(coeffs, 1e-14)
    return [multiplication_operator(mode, nz; tol) for mode in eachcol(reshape(coeffs, nz, ny))]
end

function _active_shifts(Mz_blocks, N_z, N_y, coeff_tol)
    length(Mz_blocks) == N_y ||
        throw(DimensionMismatch("Expected $N_y Fourier blocks, got $(length(Mz_blocks))"))

    # Relative drop of near-zero Fourier-mode blocks: treat block dm as zero when its norm is
    # ≤ coeff_tol × the largest block norm — truncating the field's y-spectrum (smooth field ⇒
    # exponential decay ⇒ tiny error). Reference is the MAX block (not DC: zero-mean fields have
    # DC ≈ 0). coeff_tol = 0 keeps every nonzero block (exact, current behavior).
    keep = trues(N_y)
    if coeff_tol > 0
        norms = [iszero(nnz(b)) ? 0.0 : norm(nonzeros(b)) for b in Mz_blocks]
        all(isfinite, norms) || throw(ArgumentError("Nonfinite Fourier block norm"))
        mx = maximum(norms)
        if mx > 0
            for dm in 1:N_y
                keep[dm] = norms[dm] > coeff_tol * mx
            end
            ndrop = count(!, keep)
            if ndrop > 0
                kept_frac = sqrt(sum(abs2, norms[keep]) / sum(abs2, norms))
                @debug "block-Toeplitz coeff_tol drop" coeff_tol kept=(N_y - ndrop) total=N_y dropped_frac=(1 - kept_frac)
            end
        end
    end

    shifts = Int[]
    entries = 0
    for (i, block) in enumerate(Mz_blocks)
        size(block) == (N_z, N_z) ||
            throw(DimensionMismatch("Block $i has size $(size(block)), expected ($N_z, $N_z)"))
        keep[i] && nnz(block) > 0 || continue
        push!(shifts, i - 1)
        entries += nnz(block)
    end
    return shifts, entries
end

function _assemble_2d_block_toeplitz(Mz_blocks::AbstractVector{<:SparseMatrixCSC{ComplexF64, Int}},
                                     N_z::Int, N_y::Int; coeff_tol::Float64=0.0)
    # A block column is a cyclic shift of the same nonempty z blocks.
    # Start at the wrap point so row indices are already sorted within
    # every CSC column. The exact size is known before we allocate.
    shifts, entries = _active_shifts(Mz_blocks, N_z, N_y, coeff_tol)
    n = N_z * N_y
    ptr = Vector{Int}(undef, n + 1)
    rows = Vector{Int}(undef, entries * N_y)
    vals = Vector{ComplexF64}(undef, length(rows))
    pos = 1
    ptr[1] = pos
    for input in 0:N_y-1
        split = searchsortedfirst(shifts, N_y - input)
        for col in 1:N_z
            for group in (split:length(shifts), 1:split-1), i in group
                shift = shifts[i]
                block = Mz_blocks[shift + 1]
                offset = mod(input + shift, N_y) * N_z
                for idx in nzrange(block, col)
                    rows[pos] = offset + rowvals(block)[idx]
                    vals[pos] = nonzeros(block)[idx]
                    pos += 1
                end
            end
            ptr[input*N_z + col + 1] = pos
        end
    end
    return SparseMatrixCSC(n, n, ptr, rows, vals)
end

# Fourier-only grids use circular convolution along each periodic axis. In two
# resolved dimensions the second declared coordinate is the contiguous index.
function _periodic_shape(domain, n)
    length(domain.resolved_dims) == 2 || return (n, 1)
    slow, fast = domain.resolved_dims
    return (get_N(domain, fast), get_N(domain, slow))
end

function _periodic_coefficients(values, domain, coeff_tol)
    n = total_grid_size(domain)
    length(values) == n || throw(DimensionMismatch("Expected $n periodic field samples"))
    coeffs = _normalized_fft(reshape(_working_samples(values), _periodic_shape(domain, n)))
    # Set one relative threshold for the entire spectrum. A per-column
    # threshold would retain shifts in columns consisting only of FFT noise.
    tol = _field_cutoff(coeffs, max(1e-14, coeff_tol))
    for i in eachindex(coeffs)
        abs(coeffs[i]) <= tol && (coeffs[i] = 0)
    end
    return coeffs
end

function _fourier_field_multiply(values, domain::Domain, coeff_tol=0.0)
    return _fourier_2d_coeff_multiply(_periodic_coefficients(values, domain, coeff_tol))
end

_periodic_input(out, shift, nfast, nslow) =
    1 + mod(out[1] - shift[1], nfast) + nfast * mod(out[2] - shift[2], nslow)

# On a complete grid each retained shift contributes one entry per
# input column. Visit output rows in order so the result is sorted CSC.
function _fourier_2d_coeff_multiply(coeffs::AbstractMatrix)
    _check_multiplier(coeffs, 0.0)
    nfast, nslow = size(coeffs)
    n = length(coeffs)
    shifts = findall(!iszero, coeffs)
    outputs = CartesianIndices(coeffs)
    ptr = [1 + j * length(shifts) for j in 0:n]
    cursor = copy(ptr)
    indices = Vector{Int}(undef, ptr[end]-1)
    vals = Vector{ComplexF64}(undef, length(indices))
    for r in 1:n, s in shifts
        col = _periodic_input(outputs[r], s, nfast, nslow)
        i = cursor[col]
        indices[i] = r
        vals[i] = coeffs[s]
        cursor[col] += 1
    end
    return SparseMatrixCSC(n, n, ptr, indices, vals)
end

# One CSC column per requested output row, walking the product from the
# outside in. Each shift contributes only to the modes reached so far.
# Even a cascade of broadband convolutions never needs an n×n intermediate.
function _shift_periodic_rows(M, coeffs)
    nfast, nslow = size(coeffs)
    shifts = findall(!iszero, coeffs)
    outputs = CartesianIndices(coeffs)
    return _build_columns(size(M, 2), _column_workspace(length(coeffs))) do dest, col
        for i in nzrange(M, col)
            out = outputs[rowvals(M)[i]]
            weight = nonzeros(M)[i]
            for s in shifts
                input = _periodic_input(out, s, nfast, nslow)
                _add_entry!(dest, col, input, weight * coeffs[s])
            end
        end
    end
end

# Specialize on the actual matrix type stored in the parameter dictionary.
function _scale_periodic_rows!(M, outer)
    for i in eachindex(nonzeros(M))
        row = rowvals(M)[i]
        nonzeros(M)[i] *= outer[row,row]
    end
    return M
end

function _periodic_term_rows(expr, prob, n, ctx, rows)
    lo, hi = rows
    M = SparseMatrixCSC(n, hi-lo, collect(1:hi-lo+1), collect(lo+1:hi), ones(ComplexF64, hi-lo))
    while !(expr isa VarNode)
        if expr isa DerivNode
            spec = prob.domain.coords[expr.coord]
            diag = _fourier_diagonal(spec.N, spec.L, 1)
            nfast = first(_periodic_shape(prob.domain, n))
            fast = expr.coord == last(prob.domain.resolved_dims)
            for i in eachindex(nonzeros(M))
                r = rowvals(M)[i] - 1
                nonzeros(M)[i] *= diag[1 + (fast ? r % nfast : r ÷ nfast)]
            end
            expr = expr.expr
        elseif expr isa BinaryOpNode && expr.op == :*
            scale = _try_scalar(expr.left, prob)
            if !isnothing(scale)
                nonzeros(M) .*= scale
            elseif _sampled_field(expr.left, prob, n)
                field = prob.parameters[expr.left.name]
                M = _shift_periodic_rows(M, _periodic_coefficients(field, prob.domain, ctx.coeff_tol))
            elseif expr.left isa ParamNode && _is_operator(prob.parameters[expr.left.name], n)
                outer = prob.parameters[expr.left.name]
                # General matrices can couple arbitrary modes.
                isdiag(outer) || return nothing
                _scale_periodic_rows!(M, outer)
            else
                return nothing
            end
            expr = expr.right
        else
            return nothing
        end
    end
    return copy(transpose(M))
end

# Real and complex coefficient vectors use the same truncation and scaling.
const _complex_multiplication_operator = multiplication_operator

"""
    _lift_to_2d(op_1d, dim, domain) -> SparseMatrixCSC

Lift a 1D operator to the full resolved 2D space using Kronecker products.

For a domain with resolved dims [y(Fourier, N_y), z(Chebyshev, N_z)]:
- A Chebyshev operator `op_z` (N_z × N_z) becomes `I_y ⊗ op_z` (N_y*N_z × N_y*N_z)
- A Fourier operator `op_y` (N_y × N_y) becomes `op_y ⊗ I_z` (N_y*N_z × N_y*N_z)

Ordering convention: z varies fastest (column-major), consistent with vec(Y × Z grid).
"""
function _lift_to_2d(op_1d::AbstractMatrix, dim::Symbol, domain::Domain)
    resolved = domain.resolved_dims
    length(resolved) == 1 && return op_1d  # 1D: no lifting needed

    # 2D case: find which dimension this operator acts on
    @assert length(resolved) == 2 "Only 1D and 2D resolved domains supported"

    dim1, dim2 = resolved
    if domain.coords[dim1] isa ChebyshevBasisSpec && domain.coords[dim2] isa FourierBasisSpec
        dim1, dim2 = dim2, dim1  # mixed domains always store Chebyshev coefficients contiguously
    end
    N1 = get_N(domain, dim1)
    N2 = get_N(domain, dim2)

    block = op_1d isa SparseMatrixCSC ? op_1d : sparse(op_1d)
    if dim == dim1
        # First resolved dim: op ⊗ I_2
        return kron(block, sparse(ComplexF64(1.0) * I, N2, N2))
    elseif dim == dim2
        # Second resolved dim: I_1 ⊗ op
        return kron(sparse(ComplexF64(1.0) * I, N1, N1), block)
    else
        error("Dimension :$dim not in resolved dims $resolved")
    end
end

"""Identity operator on the full resolved grid."""
function _full_identity(domain::Domain)
    N = total_grid_size(domain)
    return sparse(ComplexF64(1.0) * I, N, N)
end

"""Conversion operator S_{0→p} lifted to the full resolved grid."""
function _full_conversion(domain::Domain, highest_cheb_order::Int,
                          ctx::Union{Nothing, DiscretizationContext}=nothing)
    if !isnothing(ctx)
        cached = get(ctx.s_full_cache, highest_cheb_order, nothing)
        !isnothing(cached) && return cached
    end
    cheb_dim = _find_chebyshev_dim(domain)
    result = if isnothing(cheb_dim)
        _full_identity(domain)
    else
        S = ComplexF64.(get_conversion_operator(domain, cheb_dim, 0, highest_cheb_order))
        _lift_to_2d(S, cheb_dim, domain)
    end
    isnothing(ctx) || (ctx.s_full_cache[highest_cheb_order] = result)
    return result
end

"""
Extract field parameter info from an expression that may be wrapped in negation
or scalar multiplication. Returns (ParamNode, scalar_factor) or nothing.
"""
# A field parameter whose value array is identically zero contributes a zero
# operator (field · anything = 0). Detecting it lets discretize skip building the
# (potentially dense 2D Fourier block-Toeplitz) multiply operator entirely — a big
# saving when a model sets background fields to zero in some limit.
_field_param_is_zero(param::ParamNode, prob::EVP) =
    haskey(prob.parameters, param.name) &&
    (v = prob.parameters[param.name]; v isa AbstractArray && all(iszero, v))

function _extract_field_param(expr::ExprNode, prob::EVP, n=total_grid_size(prob.domain))
    if expr isa ParamNode && haskey(prob.parameters, expr.name) &&
       !(prob.parameters[expr.name] isa Number) &&
       !_is_operator(prob.parameters[expr.name], n)
        return (expr, ComplexF64(1.0))
    elseif expr isa UnaryOpNode && expr.op == :-
        inner = _extract_field_param(expr.expr, prob, n)
        return isnothing(inner) ? nothing : (inner[1], -inner[2])
    elseif expr isa BinaryOpNode && expr.op == :*
        # Check for scalar * field_param
        sv = _try_scalar(expr.left, prob)
        if !isnothing(sv)
            fp = _extract_field_param(expr.right, prob, n)
            return isnothing(fp) ? nothing : (fp[1], sv * fp[2])
        end
        sv = _try_scalar(expr.right, prob)
        if !isnothing(sv)
            fp = _extract_field_param(expr.left, prob, n)
            return isnothing(fp) ? nothing : (fp[1], sv * fp[2])
        end
    end
    return nothing
end

"""Build T-basis multiplication operator for a field parameter with scaling. Returns 1D (N_z) or full 2D (N_per_var)."""
function _field_multiply_T(param::ParamNode, scale::ComplexF64, prob::EVP, cheb_dim::Symbol,
                           ctx::Union{Nothing, DiscretizationContext}=nothing)
    domain = prob.domain
    spec = domain.coords[cheb_dim]
    N_z = spec.N
    f_vec = vec(prob.parameters[param.name])
    fourier_dim = _find_fourier_dim(domain)

    key = (param.name, cheb_dim, fourier_dim)
    if !isnothing(ctx) && haskey(ctx.field_t_cache, key)
        ctx.field_t_hits += 1
        M = ctx.field_t_cache[key]
        return scale == ComplexF64(1.0) ? M : scale * M
    end

    M = if !isnothing(fourier_dim)
        N_y = domain.coords[fourier_dim].N
        if length(f_vec) == N_y * N_z
            _build_2d_field_multiply(f_vec, domain, cheb_dim, fourier_dim, 0;
                                     coeff_tol=_ctx_coeff_tol(ctx))
        elseif length(f_vec) == N_z
            c = chebyshev_coefficients(f_vec)
            ComplexF64.(multiplication_operator(c, N_z))
        else
            error("Field parameter :$(param.name) has length $(length(f_vec)), " *
                  "expected $N_z (1D) or $(N_y*N_z) (2D)")
        end
    else
        length(f_vec) == N_z ||
            error("Field parameter :$(param.name) has length $(length(f_vec)), expected $N_z")
        c = chebyshev_coefficients(f_vec)
        ComplexF64.(multiplication_operator(c, N_z))
    end

    if !isnothing(ctx)
        ctx.field_t_misses += 1
        ctx.field_t_cache[key] = M
    end

    return scale == ComplexF64(1.0) ? M : scale * M
end

function _converted_field_multiply(param::ParamNode, prob::EVP, N_per_var::Int,
                                   highest_cheb_order::Int,
                                   ctx::Union{Nothing, DiscretizationContext})
    domain = prob.domain
    cheb_dim = _find_chebyshev_dim(domain)
    isnothing(cheb_dim) && return _fourier_field_multiply(prob.parameters[param.name], domain, _ctx_coeff_tol(ctx))

    M_t = _field_multiply_T(param, ComplexF64(1.0), prob, cheb_dim, ctx)
    if size(M_t, 1) == N_per_var
        return highest_cheb_order == 0 ? M_t : _full_conversion(domain, highest_cheb_order, ctx) * M_t
    else
        S_1d = ComplexF64.(get_conversion_operator(domain, cheb_dim, 0, highest_cheb_order))
        return _lift_to_2d(S_1d * M_t, cheb_dim, domain)
    end
end

function _field_multiply_T_lifted(param::ParamNode, prob::EVP, N_per_var::Int,
                                  cheb_dim::Symbol,
                                  ctx::Union{Nothing, DiscretizationContext})
    M_t = _field_multiply_T(param, ComplexF64(1.0), prob, cheb_dim, ctx)
    return size(M_t, 1) == N_per_var ? M_t : _lift_to_2d(M_t, cheb_dim, prob.domain)
end

"""
    _apply_field_multiply(M_f, G, domain, cheb_dim, highest, N_per_var, ctx, field_name)

Fallback field multiplication via `S * M_f * S^{-1} * G` (T-basis operator `M_f`
converted around the operand). Used only for Chebyshev order 0; order ≥ 1 fields
are built directly as banded operators by [`_field_banded_operator`].
"""
function _apply_field_multiply(M_f, G, domain, cheb_dim, highest_cheb_order, N_per_var,
                                ctx::Union{Nothing, DiscretizationContext}=nothing,
                                field_name::Union{Symbol, Nothing}=nothing)
    spec = domain.coords[cheb_dim]
    N_z = spec.N

    if size(M_f, 1) == N_per_var
        # 2D field (varies in y and z), or order-0 1D field: S * M_f * S^{-1} * G.
        # Cache S * M_f * S^{-1} per (field_name, cheb_order) — reused across equations.
        S_M_Sinv = if !isnothing(ctx) && !isnothing(field_name)
            key = (field_name, highest_cheb_order)
            get!(ctx.s_mf_sinv_cache, key) do
                S_full     = _full_conversion(domain, highest_cheb_order, ctx)
                S_inv_full = _full_conversion_inv(domain, highest_cheb_order, ctx)
                S_full * M_f * S_inv_full
            end
        else
            S_full     = _full_conversion(domain, highest_cheb_order, ctx)
            S_inv_full = _full_conversion_inv(domain, highest_cheb_order, ctx)
            S_full * M_f * S_inv_full
        end
        return S_M_Sinv * G
    else
        # 1D field in a 2D domain. Order 0 → multiply in T basis (no conversion);
        # the order ≥ 1 banded path is handled above when coefficients are given,
        # this dense product is a defensive fallback.
        op_1d = if highest_cheb_order == 0
            M_f
        else
            S_1d = ComplexF64.(get_conversion_operator(domain, cheb_dim, 0, highest_cheb_order))
            S_inv_1d = if !isnothing(ctx)
                get!(ctx.sinv_1d_cache, highest_cheb_order) do
                    sparse(Matrix(S_1d) \ Matrix(ComplexF64(1.0) * I, N_z, N_z))
                end
            else
                sparse(Matrix(S_1d) \ Matrix(ComplexF64(1.0) * I, N_z, N_z))
            end
            S_1d * M_f * S_inv_1d
        end
        op_full = _lift_to_2d(op_1d, cheb_dim, domain)
        return op_full * G
    end
end

"""Inverse of the full conversion operator (I_y ⊗ S_z^{-1})."""
function _full_conversion_inv(domain::Domain, highest_cheb_order::Int,
                               ctx::Union{Nothing, DiscretizationContext}=nothing)
    if !isnothing(ctx)
        cached = get(ctx.s_inv_full_cache, highest_cheb_order, nothing)
        !isnothing(cached) && return cached
    end
    cheb_dim = _find_chebyshev_dim(domain)
    if isnothing(cheb_dim)
        result = _full_identity(domain)
        isnothing(ctx) || (ctx.s_inv_full_cache[highest_cheb_order] = result)
        return result
    end
    spec = domain.coords[cheb_dim]
    N_z = spec.N
    S_1d = ComplexF64.(get_conversion_operator(domain, cheb_dim, 0, highest_cheb_order))
    S_inv_1d = if !isnothing(ctx)
        get!(ctx.sinv_1d_cache, highest_cheb_order) do
            sparse(Matrix(S_1d) \ Matrix(ComplexF64(1.0) * I, N_z, N_z))
        end
    else
        sparse(Matrix(S_1d) \ Matrix(ComplexF64(1.0) * I, N_z, N_z))
    end
    result = _lift_to_2d(S_inv_1d, cheb_dim, domain)
    isnothing(ctx) || (ctx.s_inv_full_cache[highest_cheb_order] = result)
    return result
end

# ──────────────────────────────────────────────────────────────────────────────
#  Derived variable resolution
# ──────────────────────────────────────────────────────────────────────────────

"""
    _sparse_block_inverse(op, domain; bcs=[]) -> SparseMatrixCSC

Compute the inverse of an operator, with optional boundary bordering for BCs.

For block-diagonal operators (Fourier×Chebyshev), each N_z×N_z block is
inverted independently — O(N_y × N_z³) instead of O((N_y*N_z)³).

When `bcs` are provided, the last rows of each block are replaced with
BC rows before inversion (boundary bordering). This ensures the inverse
is unique for operators with null spaces (e.g., dz(dz(v)) = rhs needs BCs).
"""
function _sparse_block_inverse(op::AbstractMatrix, domain::Domain;
                                bcs::Vector{BoundaryCondition}=BoundaryCondition[])
    cheb_dim = _find_chebyshev_dim(domain)
    fourier_dim = _find_fourier_dim(domain)
    N = size(op, 1)

    N_z = isnothing(cheb_dim) ? N : get_N(domain, cheb_dim)
    nblocks = N ÷ N_z
    if isempty(bcs) && isdiag(op)
        # In particular, a constant-coefficient Fourier operator needs
        # one checked reciprocal per mode, even on a purely periodic grid.
        entries = Vector{ComplexF64}(undef, N)
        for i in 1:N
            value = ComplexF64(op[i,i])
            isfinite(value) || throw(ArgumentError("Nonfinite diagonal entry at mode $i"))
            iszero(value) && throw(SingularException(i))
            entries[i] = inv(value)
        end
        _check_entries(entries)
        return spdiagm(0 => entries)
    end
    boundary_rows = Vector{Float64}[]
    for bc in bcs
        iszero(bc.rhs) || throw(ArgumentError("Derived-variable boundary conditions must be homogeneous"))
        spec = domain.coords[bc.coord]
        push!(boundary_rows, chebyshev_boundary_row(bc.side, count_bc_deriv_order(bc.expr),
                                                   N_z; a=spec.lower, b=spec.upper))
    end
    length(boundary_rows) <= N_z || throw(ArgumentError("Too many derived-variable boundary conditions"))

    # For a bordered system M v = P rhs, P zeros the tau rows. Multiplying
    # inv(M) by P is equivalent to zeroing those columns of the inverse.
    function bordered_inverse!(M)
        n = size(M, 1)
        for start in 0:N_z:n-1, (i, row) in enumerate(boundary_rows)
            r = start + N_z - i + 1
            M[r, :] .= 0
            M[r, start+1:start+N_z] .= row
        end
        # There is no inverse on a singular Fourier block. A zero inverse
        # silently discards incompatible forcing, including at nonzero modes.
        H = inv(lu!(M))
        for start in 0:N_z:n-1, i in eachindex(boundary_rows)
            H[:, start + N_z - i + 1] .= 0
        end
        return sparse(H)
    end

    if isnothing(fourier_dim) || isnothing(cheb_dim)
        return bordered_inverse!(Matrix{ComplexF64}(op))
    end

    op_sp = sparse(op)
    rows = rowvals(op_sp)
    vals = nonzeros(op_sp)
    for col in axes(op_sp, 2), idx in nzrange(op_sp, col)
        if (col - 1) ÷ N_z != (rows[idx] - 1) ÷ N_z && !iszero(vals[idx])
            return bordered_inverse!(Matrix{ComplexF64}(op_sp))
        end
    end

    block = zeros(ComplexF64, N_z, N_z)
    inverses = Vector{SparseMatrixCSC{ComplexF64,Int}}(undef, nblocks)
    for m in 0:nblocks-1
        offset = m * N_z
        fill!(block, 0)
        for j in 1:N_z, idx in nzrange(op_sp, offset + j)
            iszero(vals[idx]) && continue
            block[rows[idx] - offset, j] = vals[idx]
        end
        inverses[m+1] = bordered_inverse!(block)
    end
    return blockdiag(inverses...)
end

"""
Discretize an operator expression (like Dh2) applied to a dummy variable.
Returns the operator matrix (N_per_var × N_per_var) in C^(0) = T basis.
"""
function _discretize_operator(expr::ExprNode, dummy::Union{Symbol,Nothing}, prob::EVP,
                              N_per_var::Int,
                              ctx::Union{Nothing, DiscretizationContext}=nothing)
    expr isa WavenumberNode && return _full_identity(prob.domain)
    if !isnothing(dummy) && any(!=(dummy), collect_var_names(expr))
        throw(ArgumentError("Expected an operator on :$dummy, got $expr"))
    end
    # Use the same product ordering and derivative basis as the augmented path.
    return sparse(discretize_expr_in_T(expr, prob, N_per_var, ctx))
end

# The defining RHS is independent of the equation that uses the derived
# variable. Assembly and reconstruction share its discretization and tolerance.
function _derived_rhs_matrices(terms, prob, n, ctx)
    rhs = Tuple{Int, KPowerKey, SparseMatrixCSC{ComplexF64, Int}}[]
    for kt in terms
        idx = find_target_variable(kt.expr, prob.variables)
        mat = _discretize_operator(kt.expr, nothing, prob, n, ctx)
        push!(rhs, (idx, kt.k_powers, mat))
    end
    return rhs
end

function _store_derived_term!(dc, dname, rhs, kt, eq_idx, eq_order, prob, n, ctx)
    push!(dc.equation_blocks, eq_idx)
    isempty(rhs) && return
    coeff = _extract_coefficient_of_var(kt.expr, dname, prob, n, eq_order, ctx)
    # Work in T throughout coeff * H(k) * rhs, converting the result only once.
    converted = _full_conversion(prob.domain, eq_order, ctx) * coeff
    for (idx, powers, mat) in rhs
        push!(dc.terms, (eq_idx, idx, _merge_k_powers(kt.k_powers, powers), converted, mat))
    end
end

function _derived_inverse(dc, k_vals, domain)
    op = dc.op_k0
    for (powers, mat) in dc.op_k_components
        coeff = _k_coeff(powers, k_vals)
        iszero(coeff) || (op = op + coeff * mat)
    end
    return _sparse_block_inverse(op, domain; bcs=dc.bcs)
end

function _replace_var(expr::ExprNode, from::Symbol, to::Symbol)
    if expr isa VarNode
        return expr.name == from ? VarNode(to) : expr
    elseif expr isa DerivNode
        return DerivNode(_replace_var(expr.expr, from, to), expr.coord)
    elseif expr isa BinaryOpNode
        return BinaryOpNode(expr.op,
                            _replace_var(expr.left, from, to),
                            _replace_var(expr.right, from, to))
    elseif expr isa UnaryOpNode
        return UnaryOpNode(expr.op, _replace_var(expr.expr, from, to))
    elseif expr isa SubstitutionNode
        return SubstitutionNode(expr.name,
                                ExprNode[_replace_var(arg, from, to) for arg in expr.args])
    end
    return expr
end

"""
Extract the coefficient operator of a derived variable from a linear term.
Works in **T basis** — no S conversion included. The caller applies S once.

This accepts differentiated operators such as `dz(B0 * v)` by replacing the
derived variable with a dummy and discretizing the whole linear operator.
"""
function _extract_coefficient_of_var(expr::ExprNode, var_name::Symbol,
                                      prob::EVP, N_per_var::Int, eq_order::Int,
                                      ctx::Union{Nothing, DiscretizationContext}=nothing)
    vars = collect_var_names(expr)
    var_name in vars || error("Expression does not contain $var_name: $expr")

    others = filter(!=(var_name), vars)
    isempty(others) ||
        error("Derived-variable term for $var_name also contains variables $others: $expr")

    dummy = :_derived_coeff_dummy
    op_expr = _replace_var(expr, var_name, dummy)
    return _discretize_operator(op_expr, dummy, prob, N_per_var, ctx)
end

# ──────────────────────────────────────────────────────────────────────────────
#  Augment EVP: promote derived variables to regular variables
# ──────────────────────────────────────────────────────────────────────────────

"""
    _augment_derived_problem(prob::EVP) -> (augmented_prob, derived_order)

Rewrite an EVP with derived variables into an equivalent plain multi-variable
EVP: each derived variable `v` (defined by `Op(v) = rhs`) becomes a regular
variable governed by the constraint equation `0 == Op(v) - rhs`, and its
`@derive_bc` boundary conditions become ordinary BCs on `v`. The returned
problem has `derived_vars` empty, so the standard `discretize` machinery
assembles it as a sparse augmented system (no operator inverse).

Returns `(augmented_prob, derived_order)`. If there are no derived variables,
returns `(prob, Symbol[])`. Leaves `prob` and the active problem unchanged.
"""
function _augment_derived_problem(prob::EVP)
    isempty(prob.derived_vars) && return prob, Symbol[]

    derived_order = collect(keys(prob.derived_vars))

    # Augment a private workspace without replacing the user's active EVP.
    new_prob = EVP(prob)
    new_prob.variables = vcat(prob.variables, derived_order)
    new_prob.equations = copy(prob.equations)
    new_prob.bcs = copy(prob.bcs)
    new_prob.derived_vars = Dict{Symbol,DerivedVariable}()

    # For each derived variable, add a constraint equation and promote its BCs
    for dname in derived_order
        dvar = prob.derived_vars[dname]
        # Build Op(v) as a SubstitutionNode referencing the stored operator
        op_lhs = SubstitutionNode(dvar.operator_name, ExprNode[VarNode(dname)])
        # Constraint: 0 == Op(v) - rhs  →  lhs=ConstNode(0), rhs=Op(v)-rhs_expr
        constraint_rhs = BinaryOpNode(:-, op_lhs, dvar.rhs)
        push!(new_prob.equations, Equation(ConstNode(0.0), constraint_rhs))
        # Move the derive BCs into the regular BC list
        append!(new_prob.bcs, dvar.bcs)
    end

    return new_prob, derived_order
end

# ──────────────────────────────────────────────────────────────────────────────
#  Block placement for multi-variable systems
# ──────────────────────────────────────────────────────────────────────────────

"""Find which variable a term acts on."""
function find_target_variable(expr::ExprNode, variables::Vector{Symbol})
    vars = collect_var_names(expr)
    isempty(vars) && throw(ArgumentError("Term $expr has no unknown"))
    length(vars) == 1 || error("Term acts on multiple variables: $vars")
    idx = findfirst(==(first(vars)), variables)
    isnothing(idx) && error("Variable $(first(vars)) not in problem")
    return idx
end

"""Place a single-variable block into the full multi-variable system."""
function place_in_block(mat::AbstractMatrix, eq_idx::Int, var_idx::Int,
                        N_vars::Int, N_per_var::Int)
    N_total = N_per_var * N_vars
    result = spzeros(ComplexF64, N_total, N_total)
    rs = (eq_idx - 1) * N_per_var + 1
    cs = (var_idx - 1) * N_per_var + 1
    result[rs:rs+N_per_var-1, cs:cs+N_per_var-1] = mat
    return result
end

"""
Strip the eigenvalue symbol from a multiplicative term.
`sigma * f` → `f`, `-sigma * f` → `-f`, `3 * sigma * f` → `3 * f`.
"""
function _strip_eigenvalue_from_term(expr::ExprNode, eig::Symbol)
    if expr isa EigenvalueNode
        return ConstNode(1.0)
    elseif expr isa BinaryOpNode && expr.op == :*
        if _contains_eigenvalue(expr.left, eig) && !_contains_eigenvalue(expr.right, eig)
            stripped_left = _strip_eigenvalue_from_term(expr.left, eig)
            # If stripping produced ConstNode(1.0), simplify
            if stripped_left isa ConstNode && stripped_left.value == 1.0
                return expr.right
            end
            return BinaryOpNode(:*, stripped_left, expr.right)
        elseif _contains_eigenvalue(expr.right, eig) && !_contains_eigenvalue(expr.left, eig)
            stripped_right = _strip_eigenvalue_from_term(expr.right, eig)
            if stripped_right isa ConstNode && stripped_right.value == 1.0
                return expr.left
            end
            return BinaryOpNode(:*, expr.left, stripped_right)
        else
            # Both sides contain eigenvalue — recurse
            return BinaryOpNode(:*, _strip_eigenvalue_from_term(expr.left, eig),
                                    _strip_eigenvalue_from_term(expr.right, eig))
        end
    elseif expr isa DerivNode
        return DerivNode(_strip_eigenvalue_from_term(expr.expr, eig), expr.coord)
    elseif expr isa UnaryOpNode
        return UnaryOpNode(expr.op, _strip_eigenvalue_from_term(expr.expr, eig))
    else
        return expr
    end
end

# ──────────────────────────────────────────────────────────────────────────────
#  Main discretize function
# ──────────────────────────────────────────────────────────────────────────────

"""
    _discretize_n_total(prob; augment_derived=true) -> Int

Count primary and augmented variable blocks for the PETSc row split before
calling `discretize(prob; row_range=...)`.
"""
function _discretize_n_total(prob::EVP; augment_derived::Bool=true)
    n = length(prob.variables) + (augment_derived ? length(prob.derived_vars) : 0)
    return total_grid_size(prob.domain) * n
end

"""
    discretize(prob::EVP; augment_derived=true, row_range=nothing, coeff_tol=0.0) -> DiscretizationCache

Validate the problem, expand substitutions, lower derivatives, separate by k-power,
and build sparse matrix components. Returns a cache for fast wavenumber assembly.

Pass a zero-based, half-open `row_range=(start, stop)` to build only those
rows. `coeff_tol` in `[0,1)` truncates Fourier shifts relative to the largest
coefficient magnitude on periodic grids. On mixed grids it compares the
Euclidean norms of each shift's Chebyshev coefficients before conversion
to the equation basis. Zero leaves only the multipliers' roundoff cutoffs.

Derived variables (`@derive`) are **augmented** into the system by default: each
becomes a regular unknown governed by its defining equation `Op(v) = rhs`, which
keeps the assembled operator sparse (no dense `Op⁻¹`) and handles operators whose
inverse the legacy path cannot form. Pass `augment_derived=false` to use the legacy
path that eliminates derived variables via an explicit operator inverse (a smaller
but denser system). The augmented form is a singular-`B` descriptor system; `solve`
filters the resulting infinite/spurious modes, but shift-target the physical region.
"""
function discretize(prob::EVP; augment_derived::Bool=true,
                    row_range::Union{Nothing,Tuple{Int,Int}}=nothing,
                    coeff_tol::Float64=0.0)
    (0.0 <= coeff_tol < 1.0) || throw(ArgumentError("coeff_tol=$(coeff_tol) must be in [0, 1)"))
    validate_problem(prob)
    # Freeze parameters (including mutable arrays), substitutions and variable
    # order for postprocessing. Generated derivative fields live only in prob.
    source_problem = _snapshot_problem(prob)

    # Augmented (descriptor) form: rewrite derived variables into regular
    # variables + constraint equations so the assembled operator stays sparse
    # (no Op⁻¹). Record the derived block order for reconstruction.
    derived_var_order = Symbol[]
    if augment_derived && !isempty(source_problem.derived_vars)
        prob, derived_var_order = _augment_derived_problem(source_problem)
    else
        prob = EVP(source_problem)
    end

    N_per_var = total_grid_size(prob.domain)
    N_vars = length(prob.variables)
    N_total = N_per_var * N_vars

    # Owned-row slice. nothing → full build (rstart=0, nrows=N_total): every branch
    # below reduces to the original behavior. Set → build only [rstart,rend) (0-based).
    rstart, rend = row_range === nothing ? (0, N_total) : row_range
    (0 <= rstart <= rend <= N_total) ||
        throw(ArgumentError("row_range=$(row_range) out of [0,$N_total]"))
    nrows = rend - rstart

    A_buffers = Dict{KPowerKey, _Component}()
    B_buffers = Dict{KPowerKey, _Component}()
    ctx = DiscretizationContext(coeff_tol)

    # Compute per-equation highest Chebyshev derivative order.
    # Each equation lives in its own C^(p) basis where p is the max z-derivative
    # in that equation. This avoids over-converting variables that appear in
    # low-order equations (e.g., a constraint with no z-derivatives).
    eq_cheb_orders = Int[]
    # -1 means absent, zero means present without a normal derivative.
    # Include eliminated variables while tracking derivative dependencies.
    bc_variables = isempty(prob.derived_vars) ? prob.variables :
                   vcat(prob.variables, collect(keys(prob.derived_vars)))
    incidence = fill(-1, length(bc_variables), length(bc_variables))
    # Among equally good equation matches prefer highest-order terms
    # that remain present throughout a transformed wavenumber sweep.
    varies = falses(N_vars, N_vars)
    eq_terms = Tuple{Vector{KTerm}, Vector{KTerm}}[]
    cheb_dim = _find_chebyshev_dim(prob.domain)
    for (eq_idx, eq) in enumerate(prob.equations)
        # Validate every equation before filtering by ownership so malformed
        # input fails identically on all ranks. A - σB = RHS - LHS.
        a, b = KTerm[], KTerm[]
        order = 0
        for (side, lhs) in ((eq.rhs, false), (eq.lhs, true))
            for kt in _linear_terms(side, prob; combine=false)
                mass = _contains_eigenvalue(kt.expr, prob.eigenvalue)
                term = mass ? _strip_eigenvalue_from_term(kt.expr, prob.eigenvalue) : kt.expr
                if lhs != mass
                    term = BinaryOpNode(:*, ConstNode(-1.0), term)
                end
                push!(mass ? b : a, KTerm(kt.k_powers, term))
            end
        end
        for group in (a,b), t in _combine_terms!(group, prob)
            term_order = isnothing(cheb_dim) ? 0 : max_deriv_order(t.expr, cheb_dim)
            order = max(order, term_order)
            var = only(collect_var_names(t.expr))
            col = findfirst(==(var), bc_variables)
            isnothing(col) && continue
            previous = incidence[eq_idx,col]
            term_order < previous && continue
            if col <= N_vars
                varies[eq_idx,col] = !isempty(t.k_powers) ||
                                     (term_order == previous && varies[eq_idx,col])
            end
            incidence[eq_idx,col] = term_order
        end
        push!(eq_terms, (a, b))
        push!(eq_cheb_orders, order)
    end

    # Pre-compute derived variable operator components.
    # The operator (e.g., Dh2 = dx² + dy²) is split into k-independent part (dy²)
    # and k² coefficient (-1 from dx²). H(k) = (op_k0 + k² * coeff * I)^{-1}
    # is recomputed per-wavenumber during assemble.
    derived_caches = Dict{Symbol, DerivedVarCache}()
    # The boundary order of an eliminated term is the sum of its outer
    # and RHS orders, less the order of the inverted operator.
    eliminated = Dict{Symbol,Tuple{Int,Vector{KTerm}}}()
    memo = ReconstructMemo(coeff_tol)
    order_checks = _WavenumberCheck[]

    for (dname, dvar) in prob.derived_vars
        all(bc -> iszero(bc.rhs), dvar.bcs) ||
            throw(ArgumentError("Derived-variable boundary conditions must be homogeneous"))
        op = SubstitutionNode(dvar.operator_name, [VarNode(:_dummy_)])
        op_terms = _linear_terms(op, prob)
        idx = findfirst(==(dname), bc_variables)
        op_order = isnothing(cheb_dim) ? 0 :
                   maximum(t -> max_deriv_order(t.expr, cheb_dim), op_terms; init=0)
        incidence[idx,idx] = op_order
        if !isempty(dvar.bcs)
            # The eliminated operator is bordered separately. Check the same
            # endpoint traces as the augmented path before attempting an LU.
            spec = prob.domain.coords[cheb_dim]
            _check_derived_bc_count(dvar, op_order)
            _record_matching!(order_checks, [1]) do _, _
                _order_support((op_terms,KTerm[]), prob, cheb_dim, :_dummy_, length(dvar.bcs))
            end
            subproblem = EVP(prob)
            subproblem.variables = [dname]
            subproblem.derived_vars = Dict{Symbol,DerivedVariable}()
            subproblem.bcs = dvar.bcs
            forms = _boundary_forms(subproblem, spec.N, N_per_var ÷ spec.N)
            _validate_boundary_rank(forms, spec)
        end
        rhs_terms = _linear_terms(dvar.rhs, prob)
        eliminated[dname] = (op_order, rhs_terms)
        for kt in rhs_terms
            col = find_target_variable(kt.expr, prob.variables)
            rhs_order = isnothing(cheb_dim) ? 0 : max_deriv_order(kt.expr, cheb_dim)
            incidence[idx,col] = max(incidence[idx,col], rhs_order)
        end
        any(t -> _contains_eigenvalue(t.expr, prob.eigenvalue), Iterators.flatten((op_terms, rhs_terms))) &&
            throw(ArgumentError("Legacy derived-variable elimination requires eigenvalue-independent definitions"))

        op_k0 = spzeros(ComplexF64, N_per_var, N_per_var)
        op_k2_coeff = ComplexF64(0.0)
        op_k_components = Dict{KPowerKey, SparseMatrixCSC{ComplexF64, Int}}()

        for kt in op_terms
            mat = _discretize_operator(kt.expr, :_dummy_, prob, N_per_var, ctx)
            if isempty(kt.k_powers)
                op_k0 = op_k0 + mat
            else
                _add_component!(op_k_components, kt.k_powers, mat)
            end

            if kt.k_power == 2
                # The k² term is typically a scalar times identity (from dx(dx(v)) → -k²*v)
                # Extract the scalar coefficient
                diag_val = mat[1, 1]
                op_k2_coeff += diag_val
            end
        end

        derived_caches[dname] = DerivedVarCache(op_k0, op_k2_coeff, op_k_components, dvar.bcs, BitSet(),
            Tuple{Int, Int, KPowerKey, SparseMatrixCSC{ComplexF64, Int}, SparseMatrixCSC{ComplexF64, Int}}[])
    end

    # Establish the equation matching before building any owned blocks.
    for (j, name) in enumerate(derived_var_order)
        i = length(source_problem.variables) + j
        _check_derived_bc_count(source_problem.derived_vars[name], max(0, incidence[i,i]))
    end
    bc_orders, owner = _boundary_layout!(incidence, N_vars, varies)
    workspace = nrows == 0 ? nothing : _mode_workspace(prob, cheb_dim, coeff_tol)
    for (eq_idx, (a, b)) in enumerate(eq_terms)
        bs = (eq_idx - 1) * N_per_var
        owned = max(bs, rstart) < min(bs + N_per_var, rend)
        eq_order = eq_cheb_orders[eq_idx]
        for (terms, buffers) in ((a, A_buffers), (b, B_buffers)), kt in terms
            var = only(collect_var_names(kt.expr))
            if haskey(derived_caches, var)
                buffers === B_buffers && throw(ArgumentError(
                    "Derived variables in the mass matrix require augment_derived=true"))
                owned || continue
                rhs = get!(memo.rhs, var) do
                    _derived_rhs_matrices(last(eliminated[var]), prob, N_per_var, ctx)
                end
                _store_derived_term!(derived_caches[var], var, rhs, kt, eq_idx, eq_order,
                                     prob, N_per_var, ctx)
                continue
            end
            var_idx = findfirst(==(var), prob.variables)
            isnothing(var_idx) && throw(ArgumentError("Variable :$var is not in the problem"))
            # Retain the same keys even with no owned rows or retained shifts.
            get!(_Component, buffers, kt.k_powers)
            owned || continue
            if isnothing(cheb_dim) && (rstart > bs || rend < bs + N_per_var)
                rows = (max(0, rstart-bs), min(N_per_var, rend-bs))
                M = _periodic_term_rows(kt.expr, prob, N_per_var, ctx, rows)
                if !isnothing(M)
                    _scatter_block!(buffers, kt.k_powers, M, eq_idx, var_idx, N_per_var, rstart;
                                    first_row=first(rows))
                    continue
                end
            end
            _foreach_term_block(kt.expr, prob, N_per_var, eq_order, ctx, workspace) do mat, modes, shift, output_modes
                _scatter_block!(buffers, kt.k_powers, mat, eq_idx, var_idx, N_per_var, rstart,
                                modes, shift; output_modes)
            end
        end
    end

    # Apply BCs
    bc_powers = Set{KPowerKey}()
    k_dependent_forms = _BoundaryForm[]
    owned_bc_rows = falses(nrows)
    counts = _foreach_boundary_block(prob, N_per_var, N_total; orders=bc_orders, incidence,
                                     owner, eq_terms, k_dependent_forms, row_range=(rstart, rend),
                                     powers_seen=bc_powers) do powers, mass, block
        part = get!(_Component, mass ? B_buffers : A_buffers, powers)
        push!(part.traces, block)
        for mode in block.outputs
            owned_bc_rows[block.firstrow + mode * length(block.trace)] = true
        end
    end

    # Even with no boundary conditions, substituting a wavenumber can
    # remove a whole field or leave two equations with just one field.
    if !isempty(prob.domain.transformed_dims)
        _record_matching!(order_checks, owner) do i, j
            mass_only = iszero(bc_orders[i]) && counts[i] > 0
            required = min(bc_orders[i], counts[i])
            _order_support(eq_terms[i], prob, cheb_dim, prob.variables[j], required;
                           mass_only, eliminated)
        end
    end

    # Each legacy contribution is coeff * H(k) * rhs. Eliminate its tau
    # rows once in coeff, before either serial or distributed assembly.
    if !isempty(derived_caches) && any(owned_bc_rows)
        block_bc_rows = Dict{Int,Set{Int}}()
        for row in findall(owned_bc_rows)
            eq, local_row = divrem(row + rstart - 1, N_per_var)
            push!(get!(Set{Int}, block_bc_rows, eq + 1), local_row + 1)
        end
        for dc in values(derived_caches), (eq, _, _, coeff, _) in dc.terms
            haskey(block_bc_rows, eq) && _zero_sparse_rows!(coeff, block_bc_rows[eq])
        end
    end

    # Register trace powers on both sides, including on ranks without tau rows.
    # Interior rows are masked during construction, before the traces are added.
    for kp in bc_powers
        get!(_Component, A_buffers, kp)
        get!(_Component, B_buffers, kp)
    end
    tau = any(owned_bc_rows) ? owned_bc_rows : nothing
    scratch = _column_workspace(nrows)
    A_components = _finalize_components(A_buffers, nrows, N_total, tau, scratch)
    B_components = _finalize_components(B_buffers, nrows, N_total, tau, scratch)

    return DiscretizationCache(A_components, B_components, derived_caches,
                               N_total, N_per_var, N_vars, prob.domain,
                               derived_var_order, row_range, memo, source_problem, k_dependent_forms,
                               order_checks)
end

"""
    strip_eigenvalue(lhs) -> ExprNode

Strip the eigenvalue node from LHS, returning the remaining expression.
LHS must be of the form `eigenvalue * expr`.
"""
function strip_eigenvalue(lhs::ExprNode)
    if lhs isa BinaryOpNode && lhs.op == :*
        if lhs.left isa EigenvalueNode
            return lhs.right
        elseif lhs.right isa EigenvalueNode
            return lhs.left
        end
        # Recurse into product chains: (sigma * a) * b → a * b
        left_stripped = _try_strip(lhs.left)
        if !isnothing(left_stripped)
            return BinaryOpNode(:*, left_stripped, lhs.right)
        end
        right_stripped = _try_strip(lhs.right)
        if !isnothing(right_stripped)
            return BinaryOpNode(:*, lhs.left, right_stripped)
        end
    end
    error("LHS must be eigenvalue * expr, got: $lhs")
end

function _try_strip(expr::ExprNode)
    if expr isa EigenvalueNode
        return ConstNode(1.0)
    elseif expr isa BinaryOpNode && expr.op == :*
        if expr.left isa EigenvalueNode
            return expr.right
        elseif expr.right isa EigenvalueNode
            return expr.left
        end
        left_stripped = _try_strip(expr.left)
        if !isnothing(left_stripped)
            return BinaryOpNode(:*, left_stripped, expr.right)
        end
        right_stripped = _try_strip(expr.right)
        if !isnothing(right_stripped)
            return BinaryOpNode(:*, expr.left, right_stripped)
        end
    end
    return nothing
end

# ──────────────────────────────────────────────────────────────────────────────
#  Assemble
# ──────────────────────────────────────────────────────────────────────────────

"""
    _k_values(cache, k) -> Dict{Symbol,Float64}

Build the wavenumber dict for a single scalar `k`: `:_total_k => k` when there are
no FourierTransformed directions, else `Symbol(:k_, dim) => k` for each. Shared by
`assemble` and the row-wise `assemble_rows` so they agree exactly.
"""
function _k_values(cache::DiscretizationCache, k::Float64)
    _wavenumber(k)
    k_vals = Dict{Symbol, Float64}()
    if isempty(cache.domain.transformed_dims)
        k_vals[:_total_k] = k
    else
        for dim in cache.domain.transformed_dims
            k_vals[Symbol(:k_, dim)] = k
        end
    end
    return k_vals
end

function assemble(cache::DiscretizationCache, k::Real)
    return _assemble(cache, _k_values(cache, Float64(k)))
end

function _assemble(cache::DiscretizationCache, k_vals::Dict{Symbol, Float64})
    cache.row_range === nothing ||
        throw(ArgumentError("assemble needs a full (unrestricted) cache; got " *
            "row_range=$(cache.row_range). Its components are row-sliced — " *
            "use assemble_rows(cache, k, rstart, rend) instead."))
    return _assemble_pencil(cache, k_vals, 0, cache.N_total)
end

# CSC assembly and PETSc row insertion use the same checked blocks.
function _pencil_blocks(cache, k_vals, rstart, rend)
    0 <= rstart <= rend <= cache.N_total ||
        throw(ArgumentError("row range [$rstart,$rend) out of [0,$(cache.N_total)]"))
    if cache.row_range !== nothing && cache.row_range != (rstart, rend)
        throw(ArgumentError("requested rows ($rstart,$rend) ≠ cache.row_range $(cache.row_range)"))
    end
    _check_boundary_wavenumber(cache, k_vals)
    N, nper = cache.N_total, cache.N_per_var
    A = _component_blocks(cache.A_components, k_vals, rstart, rend, N)
    B = _component_blocks(cache.B_components, k_vals, rstart, rend, N)
    for dc in values(cache.derived_caches)
        # Check invertibility even when the outer coefficient vanishes at
        # this k. Skip definitions that cannot affect any owned equation.
        any(dc.equation_blocks) do eq
            max((eq - 1) * nper, rstart) < min(eq * nper, rend)
        end || continue
        H = _derived_inverse(dc, k_vals, cache.domain)
        for (eq, var, powers, coeff, rhs) in dc.terms
            w = _k_coeff(powers, k_vals)
            iszero(w) && continue
            start = (eq - 1) * nper
            lo, hi = max(start, rstart), min(start + nper, rend)
            lo < hi || continue
            # Restrict the left factor before computing the triple product.
            left = hi - lo == nper ? coeff : coeff[lo-start+1:hi-start, :]
            combined = left * H * rhs
            push!(A.matrices, _MatrixBlock(combined, lo - rstart, (var - 1) * nper,
                                           nper, w, nothing, 0, nothing))
        end
    end
    return A, B
end

function _assemble_pencil(cache, k_vals, rstart, rend)
    A, B = _pencil_blocks(cache, k_vals, rstart, rend)
    nrows, N = rend - rstart, cache.N_total
    scratch = length(A.matrices) > 1 && length(B.matrices) > 1 ? _column_workspace(nrows) : nothing
    return _build_component(A, nrows, N, nothing, scratch), _build_component(B, nrows, N, nothing, scratch)
end

"""
    assemble(cache; k_x=0.0, k_y=0.0, ...) -> (A, B)

Assemble for multiple FourierTransformed directions using keyword wavenumbers.
Each keyword name must match a FourierTransformed coordinate name.

```julia
# Domain with two FourierTransformed directions:
domain = Domain(x=FourierTransformed(), y=FourierTransformed(), z=Chebyshev(N=30, lower=0, upper=1))
cache = discretize(prob)
A, B = assemble(cache; k_x=1.0, k_y=0.5)
```
"""
function assemble(cache::DiscretizationCache; kwargs...)
    k_vals = _normalize_k_values(cache.domain, kwargs)

    # For single FourierTransformed direction, delegate to the simple version
    transformed = cache.domain.transformed_dims
    if length(transformed) == 1 && length(k_vals) <= 1
        k_name = Symbol(:k_, transformed[1])
        k_val = get(k_vals, k_name, 0.0)
        return assemble(cache, k_val)
    end

    return _assemble(cache, k_vals)
end

"""
    _assembled_density(cache) -> Float64

Estimate the fill fraction (nnz / N²) of the assembled operator from the cached
k-components — an upper bound on the per-wavenumber fill. Any derived cache forces
the dense estimate (`1.0`). Retained as an assembly-banding diagnostic for tests;
the SLEPc solve path does not consume it.
"""
function _assembled_density(cache::DiscretizationCache)
    isempty(cache.derived_caches) || return 1.0
    N = cache.N_total
    N == 0 && return 1.0
    pat = spzeros(ComplexF64, N, N)
    for (_, M) in cache.A_components
        pat += M
    end
    return nnz(pat) / (N * N)
end
