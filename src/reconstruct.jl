#══════════════════════════════════════════════════════════════════════════════#
#  Post-processing: reconstruct derived fields and evaluate expressions       #
#══════════════════════════════════════════════════════════════════════════════#

# ──────────────────────────────────────────────────────────────────────────────
#  @compute — evaluate any expression on eigenvector fields
# ──────────────────────────────────────────────────────────────────────────────

"""
    @compute velocity = v

Evaluate a DSL expression on the solved eigenvector fields and assign the result.
Call `@compute_setup` in the current task with a converged eigenvector.
For example, on rank zero in the Stone problem,

```julia
@compute_setup cache eigvec 0.1
@compute velocity = v
@compute divergence = dy(v) + dz(w)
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
        workspace = EVP(context.prob)
        expanded = _compute_expression($expr_ast, workspace, context.cache.N_per_var, context.k)
        $(esc(result_sym)) = _checked_field(_evaluate_expr(expanded, workspace,
            context.cache, context.eigvec, context.k))
    end
end

function _compute_expression(expr, prob, n, k)
    expanded = _expand_expression(expr, prob)
    _has_array_parameter(expanded, prob) || return expanded
    # Match assembly for linear terms. Keep products of two computed
    # fields grouped so a chain of sums does not expand exponentially.
    can_split(a,b) = _is_coefficient(a, prob, n; operators=true) ||
                     _is_coefficient(b, prob, n; operators=true)
    distributed = distribute_products(expanded, can_split)
    if distributed isa BinaryOpNode && distributed.op in (:+, :-) &&
            all(t -> _field_occurrences(t) == 1, separate_additive_terms(distributed))
        # Combine linear profiles before applying the cutoff, exactly as in
        # assembly. Terms with different powers of k are projected separately.
        terms = _expanded_linear_terms(distributed, prob)
        if isempty(terms)
            field = VarNode(first(collect_var_names(distributed)))
            return BinaryOpNode(:*, ConstNode(0.0), field)
        end
        return mapreduce((a, b) -> BinaryOpNode(:+, a, b), terms) do t
            isempty(t.k_powers) && return t.expr
            return BinaryOpNode(:*, ConstNode(_k_coeff(t.k_powers, k)), t.expr)
        end
    end
    return _normalize_products(distributed, prob, n, k)
end

_field_occurrences(e::ExprNode) = Int(e isa VarNode)
_field_occurrences(e::Union{UnaryOpNode,DerivNode}) = _field_occurrences(e.expr)
_field_occurrences(e::BinaryOpNode) = _field_occurrences(e.left) + _field_occurrences(e.right)

"""
    @compute_setup cache eigvec k

Set up the task-local context for `@compute`. Use a full eigenvector
of length `cache.N_total` and the wavenumber used in its solve.

```julia
@compute_setup cache eigvec 0.1
@compute velocity = v
```
"""
macro compute_setup(cache, eigvec, k)
    return :(_set_compute_context!($(esc(cache)), $(esc(eigvec)), $(esc(k))))
end

const _compute_context_key = gensym(:bigstars_compute)

function _check_eigenvector(cache, eigvec)
    Base.require_one_based_indexing(eigvec)
    length(eigvec) == cache.N_total || throw(DimensionMismatch("Eigenvector length must match the cache size"))
end

function _checked_field(values)
    all(isfinite, values) || throw(ArgumentError("Nonfinite computed field"))
    return values
end

function _set_compute_context!(cache::DiscretizationCache, eigvec::AbstractVector, k::Real)
    _check_eigenvector(cache, eigvec)
    # Manually constructed caches predate problem metadata. Capture their
    # active problem at setup, as callers did before discretize stored it.
    prob = isnothing(cache.source_problem) ? _get_active_prob() : cache.source_problem
    task_local_storage(_compute_context_key, (; cache, eigvec, k=_wavenumber(k), prob))
    return nothing
end

function _compute_context()
    context = get(task_local_storage(), _compute_context_key, nothing)
    isnothing(context) && error("Call @compute_setup before using @compute in this task")
    return context
end

# The expression walker owns its coefficient vectors. Apply derivatives
# directly to those copies without forming full-grid Kronecker products.
function _differentiate_coefficients!(v, domain, coord, k)
    spec = domain.coords[coord]
    if spec isa FourierTransformed
        v .*= im * k
    elseif spec isa FourierBasisSpec
        factors = _fourier_diagonal(spec.N, spec.L, 1)
        if coord == last(domain.resolved_dims) && isnothing(_find_chebyshev_dim(domain))
            reshape(v, spec.N, :) .*= factors
        else
            reshape(v, :, spec.N) .*= transpose(factors)
        end
    else
        # T coefficients of the derivative satisfy b[j-1] = b[j+1] + 2j*a[j]
        # in zero-based indexing, with the constant term halved at the end.
        nz = spec.N
        scale = 2.0 / (spec.upper - spec.lower)
        for offset in 0:nz:length(v)-1
            b, next = zero(ComplexF64), zero(ComplexF64)
            for j in nz-1:-1:1
                # Halve the constant term before summing. Doubling a
                # finite T₁ coefficient first can overflow.
                prev = j == 1 ? next / 2 + scale * v[offset+2] :
                       next + (2j * scale) * v[offset+j+1]
                v[offset+j+1] = b
                b, next = prev, b
            end
            v[offset+1] = b
        end
    end
    return v
end

# These vectors belong to the expression walker. Scale in place by exact
# powers of two if FFTW's unnormalized intermediate sums could overflow.
function _rescale_fourier!(v, power)
    for i in eachindex(v)
        v[i] = complex(ldexp(real(v[i]), power), ldexp(imag(v[i]), power))
    end
    return v
end

function _computed_product(left, right, domain)
    z = _find_chebyshev_dim(domain)
    if isnothing(z)
        n = length(left)
        shape = _periodic_shape(domain, n)
        a, b = maximum(_component_max, left), maximum(_component_max, right)
        isfinite(a) && isfinite(b) || throw(ArgumentError("Nonfinite Fourier factor"))
        power = 0
        if max(a, b) > sqrt(floatmax(Float64)) / (4n * sqrt(n))
            pa, pb = last(frexp(a)), last(frexp(b))
            _rescale_fourier!(left, -pa)
            _rescale_fourier!(right, -pb)
            power = pa + pb
        end
        # Convolution of Fourier coefficients in each periodic dimension.
        product = fft!(reshape(left, shape))
        product .*= fft!(reshape(right, shape))
        result = vec(ifft!(product))
        return iszero(power) ? result : _rescale_fourier!(result, power)
    end
    nz = get_N(domain, z)
    ny = length(left) ÷ nz
    return _mixed_product(left, right, nz, ny)
end

# Stream one column of a Chebyshev multiplication operator at a time.
# Apply it to every Fourier mode before reusing its storage for the next
# column. The entry cutoff follows summation, just as in multiplication_operator.
function _mixed_product(left, right, nz, ny)
    tol = _field_cutoff(left, 1e-14)
    terms = Tuple{Int,ComplexF64}[]
    rows = Vector{Int}(undef, nz)
    column = _ColumnBuilder(zeros(Int, nz), rows, Vector{ComplexF64}(undef, nz), 1)
    input = reshape(right, nz, ny)
    result = zeros(ComplexF64, nz, ny)
    # A vertical profile has just the zero Fourier shift.
    for (shift, mode) in enumerate(eachcol(reshape(left, nz, :)))
        _chebyshev_terms!(terms, mode, tol)
        isempty(terms) && continue
        fill!(column.seen, 0)
        for j in 1:nz
            column.next = 1
            _chebyshev_column!(column, terms, j, nz)
            # Compact surviving indices in place before the circular convolution.
            count = 0
            for i in 1:column.next-1
                row = rows[i]
                abs(column.sums[row]) > tol || continue
                count += 1
                rows[count] = row
            end
            count == 0 && continue
            @inbounds for y in 1:ny
                out = y + shift - 1
                out > ny && (out -= ny)
                v = input[j, y]
                for i in 1:count
                    row = rows[i]
                    result[row, out] = muladd(column.sums[row], v, result[row, out])
                end
            end
        end
    end
    return vec(result)
end

function _apply_computed_factor(factor::ParamNode, v, prob, ctx)
    n = length(v)
    domain = prob.domain
    field = prob.parameters[factor.name]
    _is_operator(field, n) && return field * v
    z = _find_chebyshev_dim(domain)
    if isnothing(z)
        coeffs = _periodic_coefficients(field, domain, _ctx_coeff_tol(ctx))
        return _computed_product(vec(coeffs), v, domain)
    end
    nz = get_N(domain, z)
    ny = n ÷ nz
    coeffs = length(field) == nz ? chebyshev_coefficients(vec(field)) :
             _mixed_field_coefficients(vec(field), nz, ny, _ctx_coeff_tol(ctx))
    return _mixed_product(coeffs, v, nz, ny)
end

"""
Evaluate an expression tree on eigenvector data.
Walks the tree, applying operators to the coefficient vectors extracted from eigvec.
"""
function _evaluate_expr(expr::ExprNode, prob::EVP, cache::DiscretizationCache,
                        eigvec::AbstractVector, k::Float64,
                        ctx=DiscretizationContext(cache.reconstruct_memo.coeff_tol))
    N_per_var = cache.N_per_var
    domain = cache.domain

    if expr isa VarNode
        # Extract variable's coefficients from eigenvector
        if expr.name in prob.variables
            var_idx = findfirst(==(expr.name), prob.variables)
            start = (var_idx - 1) * N_per_var + 1
            return Vector{ComplexF64}(view(eigvec, start:start+N_per_var-1))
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
        inner_vec = _evaluate_expr(expr.expr, prob, cache, eigvec, k, ctx)
        return _differentiate_coefficients!(inner_vec, domain, expr.coord, k)

    elseif expr isa BinaryOpNode
        if expr.op == :+
            return _evaluate_expr(expr.left, prob, cache, eigvec, k, ctx) +
                   _evaluate_expr(expr.right, prob, cache, eigvec, k, ctx)
        elseif expr.op == :-
            return _evaluate_expr(expr.left, prob, cache, eigvec, k, ctx) -
                   _evaluate_expr(expr.right, prob, cache, eigvec, k, ctx)
        elseif expr.op == :*
            for (factor, operand) in ((expr.left, expr.right), (expr.right, expr.left))
                _is_coefficient(factor, prob, N_per_var; operators=true) || continue
                v = _evaluate_expr(operand, prob, cache, eigvec, k, ctx)
                return _apply_coefficient(factor, v, prob) do param, input
                    _apply_computed_factor(param, input, prob, ctx)
                end
            end
            left_vec = _evaluate_expr(expr.left, prob, cache, eigvec, k, ctx)
            right_vec = _evaluate_expr(expr.right, prob, cache, eigvec, k, ctx)
            return _computed_product(left_vec, right_vec, domain)
        end

    elseif expr isa UnaryOpNode && expr.op == :-
        return -_evaluate_expr(expr.expr, prob, cache, eigvec, k, ctx)

    elseif expr isa SubstitutionNode
        # Expand substitution and evaluate
        expanded = expand_substitutions(expr, prob.substitutions)
        return _evaluate_expr(expanded, prob, cache, eigvec, k, ctx)
    end

    error("Cannot evaluate expression: $(typeof(expr))")
end

"""
    reconstruct(cache, prob, eigvec, k, field_name::Symbol) -> Vector{ComplexF64}

Reconstruct a derived variable's coefficient vector from an eigenvector.

The default augmented system stores the derived field in its own block of
the eigenvector. With `augment_derived=false`, reconstruction applies the
inverse of the defining operator to the computed right-hand side.

```julia
v_coeffs = reconstruct(cache, prob, eigvec, 0.1, :v)
```
"""
function reconstruct(cache::DiscretizationCache, prob::EVP,
                     eigvec::AbstractVector, k::Real, field_name::Symbol)
    _check_eigenvector(cache, eigvec)
    k = _wavenumber(k)
    prob = something(cache.source_problem, prob)
    # Augmented (descriptor) form: the derived variable is a real block of the
    # eigenvector — slice it directly instead of recomputing H_k * rhs.
    if !isempty(cache.derived_var_order) && field_name in cache.derived_var_order
        n_real = cache.N_vars - length(cache.derived_var_order)
        di = findfirst(==(field_name), cache.derived_var_order)
        blk = (n_real + di - 1) * cache.N_per_var
        return _checked_field(ComplexF64.(@view eigvec[blk+1 : blk + cache.N_per_var]))
    end

    haskey(prob.derived_vars, field_name) ||
        error("No derived variable :$field_name. Available: $(keys(prob.derived_vars))")

    dvar = prob.derived_vars[field_name]
    dc = cache.derived_caches[field_name]
    N_per_var = cache.N_per_var
    k_vals = _k_values(cache, k)
    _check_boundary_wavenumber(cache, k_vals)
    memo = cache.reconstruct_memo
    # Cache misses can involve a large inverse. Serialize their construction
    # per cache so tasks never build duplicate inverses or race with eviction.
    # Keep strong references for the read-only products outside the lock.
    H_k, rhs_terms = Base.@lock memo.lock begin
        key = (field_name, isempty(dc.op_k_components) ? 0.0 : k)
        H = get(memo.Hk, key, nothing)
        if isnothing(H)
            H = _derived_inverse(dc, k_vals, cache.domain)
            length(memo.Hk) >= 8 && delete!(memo.Hk, first(keys(memo.Hk)))
            memo.Hk[key] = H
        end
        # A rank without a row using this field may still need its RHS.
        rhs = get!(memo.rhs, field_name) do
            workspace = EVP(prob)
            terms = _linear_terms(dvar.rhs, workspace)
            _derived_rhs_matrices(terms, workspace, N_per_var, DiscretizationContext(memo.coeff_tol))
        end
        H, rhs
    end

    # Accumulate: result = H(k) * Σ (prod(k_i^p_i) * rhs_op * var_coeffs)
    rhs_vec = zeros(ComplexF64, N_per_var)

    for (var_idx, rhs_k_powers, rhs_mat) in rhs_terms
        # Extract this variable's coefficients from the eigenvector
        var_start = (var_idx - 1) * N_per_var + 1
        var_coeffs = @view eigvec[var_start:var_start+N_per_var-1]

        mul!(rhs_vec, rhs_mat, var_coeffs, _k_coeff(rhs_k_powers, k_vals), true)
    end

    return _checked_field(H_k * rhs_vec)
end

"""
    evaluate_field(cache, prob, eigvec, k, expr_fn)
    evaluate_field(expr_fn, cache, prob, eigvec, k)

Evaluate a general expression on the eigenvector fields.

`expr_fn` receives a dictionary of coefficient vectors for all declared and
derived variables. The callback can be the first or last argument, or a
`do` block.

```julia
v_coeffs = evaluate_field(cache, prob, eigvec, 0.1, fields -> fields[:v])
v_energy = evaluate_field(cache, prob, eigvec, 0.1) do fields
    sum(abs2, fields[:v])
end
```

Use `reconstruct(cache, prob, eigvec, k, :v)` for just one derived variable.
"""
function evaluate_field(fn::Function, cache::DiscretizationCache, prob::EVP,
                        eigvec::AbstractVector, k::Real)
    return fn(reconstruct_all(cache, prob, eigvec, k))
end

evaluate_field(cache::DiscretizationCache, prob::EVP, eigvec::AbstractVector, k::Real, fn::Function) =
    evaluate_field(fn, cache, prob, eigvec, k)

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
                         eigvec::AbstractVector, k::Real)
    _check_eigenvector(cache, eigvec)
    k = _wavenumber(k)
    prob = something(cache.source_problem, prob)
    N_per_var = cache.N_per_var
    fields = Dict{Symbol, Vector{ComplexF64}}()

    # Declared variables: extract from eigenvector
    for (i, var) in enumerate(prob.variables)
        var_start = (i - 1) * N_per_var + 1
        fields[var] = eigvec[var_start:var_start+N_per_var-1]
        _checked_field(fields[var])
    end

    # Derived variables: reconstruct via inverse operator
    for (dname, _) in prob.derived_vars
        fields[dname] = reconstruct(cache, prob, eigvec, k, dname)
    end

    return fields
end
