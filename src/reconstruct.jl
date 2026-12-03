#══════════════════════════════════════════════════════════════════════════════#
#  Post-processing: reconstruct derived fields and evaluate expressions       #
#══════════════════════════════════════════════════════════════════════════════#

# ──────────────────────────────────────────────────────────────────────────────
#  @compute — evaluate any expression on eigenvector fields
# ──────────────────────────────────────────────────────────────────────────────

"""
    @compute v = -dy(dz(w)) + dx(zeta)

Evaluate a DSL expression on the solved eigenvector fields and assign the result.
Requires `cache`, `eigvec`, and `k` to be in scope (set via `@compute_setup`).

```julia
cache = discretize(prob)
results = solve(cache, [0.1]; sigma_0=0.02)

@compute_setup cache results[1].eigenvectors[:, 1] 0.1

@compute v = -dy(dz(w)) + dx(zeta)
@compute u = -dx(dz(w)) - dy(zeta)
@compute vort = dx(dx(psi)) + dy(dy(psi))
@compute flux = U * dy(b) - E * D2(zeta)
```
"""
macro compute(expr)
    (expr isa Expr && expr.head == :(=) && length(expr.args) == 2) ||
        error("@compute expects: @compute result = expression")

    result_sym = expr.args[1]
    rhs = expr.args[2]
    # Strip begin...end block from assignment RHS
    if rhs isa Expr && rhs.head == :block
        stmts = filter(a -> !(a isa LineNumberNode), rhs.args)
        length(stmts) == 1 && (rhs = stmts[1])
    end

    expr_ast = parse_expr_ast(rhs, :(context.prob))

    return quote
        context = _compute_context()
        $(esc(result_sym)) = _evaluate_expr($expr_ast, context.prob,
            context.cache, context.eigvec, context.k)
    end
end

"""
    @compute_setup cache eigvec k

Set up the context for `@compute`. Call once after solving.

```julia
@compute_setup cache results[1].eigenvectors[:, 1] 0.1
@compute v = -dy(dz(w)) + dx(zeta)
```
"""
macro compute_setup(cache, eigvec, k)
    return :(_set_compute_context!($(esc(cache)), $(esc(eigvec)), $(esc(k))))
end

const _compute_context_key = gensym(:bigstars_compute)

function _set_compute_context!(cache::DiscretizationCache, eigvec::AbstractVector, k::Real)
    length(eigvec) == cache.N_total || throw(DimensionMismatch("Eigenvector length must match the cache size"))
    # Manually constructed caches predate problem metadata. Capture their
    # active problem at setup, as callers did before discretize stored it.
    prob = isnothing(cache.source_problem) ? _get_active_prob() : cache.source_problem
    task_local_storage(_compute_context_key, (; cache, eigvec, k=Float64(k), prob))
    return nothing
end

function _compute_context()
    context = get(task_local_storage(), _compute_context_key, nothing)
    isnothing(context) && error("Call @compute_setup before using @compute in this task")
    return context
end

# Memoized T→T Chebyshev derivative operators, keyed by (N_z, scale). S₀ is
# bidiagonal upper-triangular but its inverse is dense, so building
# D_T = S₀⁻¹·D₀ costs an O(N_z³) dense solve. The operator depends only on
# (N_z, scale), so cache it instead of rebuilding on every derivative evaluation.
const _cheb_DT_cache = Dict{Tuple{Int,Float64}, SparseMatrixCSC{ComplexF64,Int}}()

function _cheb_derivative_operator(N_z::Int, scale::Float64)
    return get!(_cheb_DT_cache, (N_z, scale)) do
        D_0   = ComplexF64(scale) .* differentiation_operator(0, N_z)
        S_0   = ComplexF64.(conversion_operator(0, N_z))
        S_inv = sparse(Matrix(S_0) \ Matrix(ComplexF64(1.0) * I, N_z, N_z))
        S_inv * D_0  # T→T derivative
    end
end

"""
Evaluate an expression tree on eigenvector data.
Walks the tree, applying operators to the coefficient vectors extracted from eigvec.
"""
function _evaluate_expr(expr::ExprNode, prob::EVP, cache::DiscretizationCache,
                        eigvec::AbstractVector, k::Float64)
    N_per_var = cache.N_per_var
    domain = cache.domain

    if expr isa VarNode
        # Extract variable's coefficients from eigenvector
        if expr.name in prob.variables
            var_idx = findfirst(==(expr.name), prob.variables)
            start = (var_idx - 1) * N_per_var + 1
            return ComplexF64.(@view eigvec[start:start+N_per_var-1])
        elseif haskey(prob.derived_vars, expr.name)
            # Derived variable: reconstruct via inverse operator
            return reconstruct(cache, prob, eigvec, k, expr.name)
        else
            error("Unknown variable in @compute: $(expr.name)")
        end

    elseif expr isa ParamNode
        val = prob.parameters[expr.name]
        if val isa Number
            error("Scalar parameter $(expr.name) cannot produce a field alone. " *
                  "Use it as a multiplier: $(expr.name) * variable")
        else
            # Field parameter as a coefficient vector
            # (Not meaningful alone — but could appear in products)
            error("Field parameter $(expr.name) cannot be evaluated alone. " *
                  "Use it as a multiplier: $(expr.name) * variable")
        end

    elseif expr isa ConstNode
        error("Constant $(expr.value) cannot produce a field alone.")

    elseif expr isa DerivNode
        coord = expr.coord
        spec = domain.coords[coord]
        inner_vec = _evaluate_expr(expr.expr, prob, cache, eigvec, k)

        if spec isa FourierTransformed
            # dx → im*k
            return im * k * inner_vec
        elseif spec isa FourierBasisSpec
            # Fourier derivative: diagonal operator
            D_1d = fourier_diff_operator(spec.N, spec.L, 1)
            D_full = _lift_to_2d(D_1d, coord, domain)
            return D_full * inner_vec
        elseif spec isa ChebyshevBasisSpec
            # Chebyshev derivative in T basis: S^{-1} * D_0 (memoized per N_z, scale)
            N_z = spec.N
            scale = 2.0 / (spec.upper - spec.lower)
            D_T = _cheb_derivative_operator(N_z, scale)
            D_full = _lift_to_2d(D_T, coord, domain)
            return D_full * inner_vec
        end

    elseif expr isa BinaryOpNode
        if expr.op == :+
            return _evaluate_expr(expr.left, prob, cache, eigvec, k) +
                   _evaluate_expr(expr.right, prob, cache, eigvec, k)
        elseif expr.op == :-
            return _evaluate_expr(expr.left, prob, cache, eigvec, k) -
                   _evaluate_expr(expr.right, prob, cache, eigvec, k)
        elseif expr.op == :*
            # Check if either side is a scalar
            lv = _try_scalar(expr.left, prob)
            rv = _try_scalar(expr.right, prob)
            if !isnothing(lv)
                return lv .* _evaluate_expr(expr.right, prob, cache, eigvec, k)
            elseif !isnothing(rv)
                return rv .* _evaluate_expr(expr.left, prob, cache, eigvec, k)
            elseif _is_field_param(expr.left, prob)
                right_vec = _evaluate_expr(expr.right, prob, cache, eigvec, k)
                M = discretize_expr_in_T(expr.left, prob, N_per_var)
                return M * right_vec
            elseif _is_field_param(expr.right, prob)
                left_vec = _evaluate_expr(expr.left, prob, cache, eigvec, k)
                M = discretize_expr_in_T(expr.right, prob, N_per_var)
                return M * left_vec
            else
                # Field * field: multiplication in coefficient space
                left_vec = _evaluate_expr(expr.left, prob, cache, eigvec, k)
                right_vec = _evaluate_expr(expr.right, prob, cache, eigvec, k)
                # Build multiplication operator from left, apply to right
                cheb_dim = _find_chebyshev_dim(domain)
                if !isnothing(cheb_dim)
                    fourier_dim = _find_fourier_dim(domain)
                    if !isnothing(fourier_dim)
                        M = _build_2d_coeff_multiply(left_vec, domain, cheb_dim, fourier_dim)
                    else
                        M = _complex_multiplication_operator(ComplexF64.(left_vec), length(left_vec))
                    end
                    return M * right_vec
                else
                    # Fourier-only: convolution
                    M = if length(domain.resolved_dims) == 2
                        nslow, nfast = (get_N(domain, dim) for dim in domain.resolved_dims)
                        _fourier_2d_coeff_multiply(reshape(left_vec, nfast, nslow))
                    else
                        fourier_multiply_operator(left_vec, length(left_vec); tol=0.0)
                    end
                    return M * right_vec
                end
            end
        end

    elseif expr isa UnaryOpNode && expr.op == :-
        return -_evaluate_expr(expr.expr, prob, cache, eigvec, k)

    elseif expr isa SubstitutionNode
        # Expand substitution and evaluate
        expanded = expand_substitutions(expr, prob.substitutions)
        return _evaluate_expr(expanded, prob, cache, eigvec, k)
    end

    error("Cannot evaluate expression: $(typeof(expr))")
end

function _is_field_param(expr::ExprNode, prob::EVP)
    return expr isa ParamNode &&
           haskey(prob.parameters, expr.name) &&
           !(prob.parameters[expr.name] isa Number)
end


"""
    reconstruct(cache, prob, eigvec, k, field_name::Symbol) -> Vector{ComplexF64}

Reconstruct a derived variable's coefficient vector from an eigenvector.

Given the solved eigenvector `eigvec` (containing coefficients for all declared
variables) and wavenumber `k`, computes the derived field using its stored
operator inverse: `v = H(k) * rhs(eigvec)`.

```julia
cache = discretize(prob)
results = solve(cache, [0.1]; sigma_0=0.02)
eigvec = results[1].eigenvectors[:, 1]

# Reconstruct derived variables:
v_coeffs = reconstruct(cache, prob, eigvec, 0.1, :v)
u_coeffs = reconstruct(cache, prob, eigvec, 0.1, :u)
```
"""
function reconstruct(cache::DiscretizationCache, prob::EVP,
                     eigvec::AbstractVector, k::Float64, field_name::Symbol)
    # Augmented (descriptor) form: the derived variable is a real block of the
    # eigenvector — slice it directly instead of recomputing H_k * rhs.
    if !isempty(cache.derived_var_order) && field_name in cache.derived_var_order
        n_real = cache.N_vars - length(cache.derived_var_order)
        di = findfirst(==(field_name), cache.derived_var_order)
        blk = (n_real + di - 1) * cache.N_per_var
        return ComplexF64.(@view eigvec[blk+1 : blk + cache.N_per_var])
    end

    haskey(prob.derived_vars, field_name) ||
        error("No derived variable :$field_name. Available: $(keys(prob.derived_vars))")

    dvar = prob.derived_vars[field_name]
    dc = cache.derived_caches[field_name]
    N_per_var = cache.N_per_var
    N_vars = cache.N_vars
    k_vals = Dict{Symbol, Float64}()
    if isempty(cache.domain.transformed_dims)
        k_vals[:_total_k] = k
    else
        for dim in cache.domain.transformed_dims
            k_vals[Symbol(:k_, dim)] = k
        end
    end

    # H(k) and the discretized RHS term matrices depend only on (field, k) — not
    # on the eigenvector. Memoize them on the cache so reconstructing many
    # eigenvectors (reconstruct_all, evaluate_field) pays the block inverses and
    # the DSL lowering once per (field, k) instead of once per eigenvector.
    memo = cache.reconstruct_memo
    H_k = get!(memo.Hk, (field_name, k)) do
        # H(k) is near-dense (N_per_var²); cap the memo so a k-sweep can't hoard memory.
        length(memo.Hk) >= 8 && empty!(memo.Hk)
        op_k = dc.op_k0
        for (kp, mat) in dc.op_k_components
            coeff = _k_coeff(kp, k_vals)
            coeff == 0.0 && continue
            op_k = op_k + coeff * mat
        end
        _sparse_block_inverse(op_k, cache.domain; bcs=dc.bcs)
    end

    # Expand, lower, and discretize the RHS terms (k-independent) — memoized per field.
    rhs_terms = get!(memo.rhs, field_name) do
        rhs_expanded = expand_substitutions(dvar.rhs, prob.substitutions)
        rhs_lowered = lower_derivatives(rhs_expanded, prob.domain)
        rhs_distributed = distribute_products(rhs_lowered)
        rhs_additive = separate_additive_terms(rhs_distributed)
        terms = Tuple{Int, KPowerKey, SparseMatrixCSC{ComplexF64, Int}}[]
        for rhs_term in rhs_additive
            rhs_k_powers, rhs_reduced = extract_k_powers(rhs_term)
            rhs_mat = _discretize_operator(rhs_reduced, nothing, prob, N_per_var)
            var_idx = find_target_variable(rhs_reduced, prob.variables)
            push!(terms, (var_idx, rhs_k_powers, sparse(ComplexF64.(rhs_mat))))
        end
        terms
    end

    # Accumulate: result = H(k) * Σ (prod(k_i^p_i) * rhs_op * var_coeffs)
    rhs_vec = zeros(ComplexF64, N_per_var)

    for (var_idx, rhs_k_powers, rhs_mat) in rhs_terms
        # Extract this variable's coefficients from the eigenvector
        var_start = (var_idx - 1) * N_per_var + 1
        var_coeffs = @view eigvec[var_start:var_start+N_per_var-1]

        rhs_vec .+= _k_coeff(rhs_k_powers, k_vals) .* (rhs_mat * var_coeffs)
    end

    return H_k * rhs_vec
end

"""
    evaluate_field(cache, prob, eigvec, k, expr_fn) -> Vector{ComplexF64}

Evaluate a general expression on the eigenvector fields.

`expr_fn` is a function that takes a Dict of variable coefficient vectors
and returns the result. Operators from the cache can be applied.

```julia
# Manual field computation:
v_coeffs = evaluate_field(cache, prob, eigvec, 0.1) do fields
    # fields[:w], fields[:zeta], fields[:b] are coefficient vectors
    # Apply operators manually:
    D_y = get_diff_operator(prob.domain, :y, 1)
    D_z_T = ...  # build T-basis z-derivative
    return -D_y * D_z_T * fields[:w] + im * 0.1 * fields[:zeta]
end
```

For derived variables, use `reconstruct(cache, prob, eigvec, k, :v)` instead.
"""
function evaluate_field(fn::Function, cache::DiscretizationCache, prob::EVP,
                        eigvec::AbstractVector, k::Float64)
    N_per_var = cache.N_per_var

    # Build dict of per-variable coefficient vectors
    fields = Dict{Symbol, Vector{ComplexF64}}()
    for (i, var) in enumerate(prob.variables)
        var_start = (i - 1) * N_per_var + 1
        fields[var] = eigvec[var_start:var_start+N_per_var-1]
    end

    # Also add derived variables
    for (dname, _) in prob.derived_vars
        fields[dname] = reconstruct(cache, prob, eigvec, k, dname)
    end

    return fn(fields)
end

"""
    reconstruct_all(cache, prob, eigvec, k) -> Dict{Symbol, Vector{ComplexF64}}

Reconstruct ALL fields (declared variables + derived variables) from an eigenvector.

```julia
fields = reconstruct_all(cache, prob, eigvec, 0.1)
# fields[:w], fields[:zeta], fields[:b] — from eigenvector
# fields[:v], fields[:u] — reconstructed from @derive definitions
```
"""
function reconstruct_all(cache::DiscretizationCache, prob::EVP,
                         eigvec::AbstractVector, k::Float64)
    N_per_var = cache.N_per_var
    fields = Dict{Symbol, Vector{ComplexF64}}()

    # Declared variables: extract from eigenvector
    for (i, var) in enumerate(prob.variables)
        var_start = (i - 1) * N_per_var + 1
        fields[var] = eigvec[var_start:var_start+N_per_var-1]
    end

    # Derived variables: reconstruct via inverse operator
    for (dname, _) in prob.derived_vars
        fields[dname] = reconstruct(cache, prob, eigvec, k, dname)
    end

    return fields
end
