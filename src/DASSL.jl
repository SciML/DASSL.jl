module DASSL

export dasslIterator, dasslSolve, dasslSolve!
export DASSLCache, alg_cache

using ArrayInterface: fast_scalar_indexing
using DiffEqBase: DEVerbosity
using LinearAlgebra: I, factorize, lu
using PrecompileTools: @compile_workload, @setup_workload
using SciMLBase: DAEProblem, SciMLBase
using SciMLLogging: SciMLLogging, Standard, @SciMLMessage
using SymbolicIndexingInterface: SymbolicIndexingInterface

import SciMLBase: solve

export dassl

# The SciML common interface that DASSL reexports (see the `export` block below), so that
# `using DASSL` on its own is enough to build a DAE problem, solve it, and inspect the
# result -- the workflow the README and the `dassl` docstring document. The DAE
# initialization algorithms are the ones `initialize_dae!` in src/initialize.jl has
# methods for. Every name stays owned and documented upstream.
using SciMLBase: DAEFunction, DAESolution, DEStats, EnsembleAnalysis, EnsembleDistributed,
    EnsembleProblem, EnsembleSerial, EnsembleSolution, EnsembleSplitThreads,
    EnsembleSummary, EnsembleThreads, NullParameters, successful_retcode

# Reexported SciML common interface; approved via `reexports_allow` in test/qa/qa.jl.
# `DAEProblem` is imported above, `ReturnCode`/`remake` in src/common.jl.
export DAEFunction, DAEProblem, DAESolution, DEStats, EnsembleAnalysis,
    EnsembleDistributed, EnsembleProblem, EnsembleSerial, EnsembleSolution,
    EnsembleSplitThreads, EnsembleSummary, EnsembleThreads, NullParameters, ReturnCode,
    remake, solve, successful_retcode
# DAE initialization algorithms accepted by the `initializealg` keyword; `CheckInit`,
# `NoInit` and `OverrideInit` are imported in src/initialize.jl from SciMLBase,
# `DefaultInit` from DiffEqBase.
export CheckInit, DefaultInit, NoInit, OverrideInit

const MAXORDER = 6
const MAXIT = 10

# Include cache and in-place implementations first
include("cache.jl")

mutable struct JacData{T <: Real, M}
    a::T
    jac::M # Jacobian matrix for the newton solver
end

function _check_fast_scalar_indexing(y0)
    if !fast_scalar_indexing(y0)
        throw(
            ArgumentError(
                "DASSL requires arrays that support fast scalar indexing. " *
                    "GPU arrays (like CuArray, ROCArray) and JLArrays are not supported " *
                    "because the numerical Jacobian computation requires element-wise access. " *
                    "Please use CPU arrays (Vector, Array) or provide an analytical Jacobian."
            )
        )
    end
    return nothing
end

function dasslStep(
        channel,
        F,
        y0::AbstractVector{T},
        tstart::Real;
        reltol = 1.0e-3,
        abstol = 1.0e-5,
        initstep = 1.0e-4,
        maxstep = Inf,
        minstep = 0,
        maxorder = MAXORDER,
        dy0 = nothing,
        tstop = Inf,
        norm = dassl_norm,
        weights = dassl_weights,
        factorize_jacobian = true, # whether to store factorized version of jacobian
        jacobian = numerical_jacobian(F, reltol, abstol, weights), # computes the quantity F/dy+a*dF/dy'
        verbose = DEVerbosity(Standard()),
        args...
    ) where {T <: Number}
    _check_fast_scalar_indexing(y0)
    dy0 = isnothing(dy0) ? zero(y0) : dy0
    n = length(y0)
    jd = JacData(zero(tstart), zeros(T, n, n)) # generate a dummy
    # jacobian, it will be replaced by
    # a real one after running stepper

    ord = 1                # initial method order
    tout = [tstart]         # initial time
    h = initstep         # current step size
    yout = Array{typeof(y0)}(undef, 1)
    yout[1] = y0
    dyout = Array{typeof(y0)}(undef, 1)
    dyout[1] = dy0              # initial guess for dy0
    num_rejected = 0            # number of rejected steps
    num_fail = 0                # number of consecutive failures

    # wrapper around the jacobian function
    if factorize_jacobian
        computejac = (t, y, dy, a) -> factorize(jacobian(t, y, dy, a))
    else
        computejac = jacobian
    end

    # This is the trick to improve on the initial guess for
    # y0.  Basically we run a one iteration of stepper and use the
    # result as the initial derivative
    (
        _,
        _,
        _,
        dyout[1],
        _,
    ) = stepper(
        1, tout, yout, dyout, 10 * eps(one(tstart)), F, jd,
        computejac, weights(y0, 1, 1),
        v -> norm(v, weights(y0, 1, 1)), 1
    )

    while tout[end] < tstop
        hmin = max(4 * eps(one(tstart)), minstep)
        h = min(h, maxstep, tstop - tout[end])

        if h < hmin
            @SciMLMessage("Stepsize too small (h=$h at t=$(tout[end]))", verbose, :dt_min_unstable)
            throw(DomainError("Stepsize too small (h=$h at t=$(tout[end])."))
            break
        elseif num_fail >= -2 / 3 * log(eps(one(tstart)))
            @SciMLMessage("Too many ($num_fail) failed steps in a row (h=$h at t=$(tout[end]))", verbose, :max_iters)
            throw(ErrorException("Too many ($num_fail) failed steps in a row (h=$h at t=$(tout[end])."))
            break
        end

        # error weights
        wt = weights(yout[end], reltol, abstol)
        normy(v) = norm(v, wt)

        (
            status,
            err,
            yn,
            dyn,
            jd,
        ) = stepper(
            ord, tout, yout, dyout, h, F, jd, computejac,
            wt, normy, maxorder
        )

        if status < 0
            # Early failure: Newton iteration failed to converge, reduce
            # the step size and try again
            @SciMLMessage("Newton iteration failed to converge (h=$h at t=$(tout[end]))", verbose, :step_rejected)

            # increase the failure counter
            num_fail += 1
            # keep track of the total number of rejected steps
            num_rejected += 1
            # reduce the step by 25%
            h *= 1 / 4
            continue

        elseif err > 1
            # local error is too large.  Step is rejected, and we try
            # again with new step size and order.
            @SciMLMessage("Local error too large, rejecting step (err=$err, h=$h at t=$(tout[end]))", verbose, :step_rejected)

            # increase the failure counter
            num_fail += 1
            # keep track of the total number of rejected steps
            num_rejected += 1
            # temporarily push the new step to the yout (needed by newStepOrder)
            push!(tout, tout[end] + h)
            push!(yout, yn)
            # determine the new step size and order, excluding the current step
            (r, ord) = newStepOrder(tout, yout, normy, err, ord, num_fail, maxorder)

            # pop the temporary steps
            pop!(tout)
            pop!(yout)
            h *= r
            continue

        else
            ####################
            # step is accepted #
            ####################

            # reset the failure counter
            num_fail = 0

            # save the results
            push!(tout, tout[end] + h)
            push!(yout, yn)
            push!(dyout, dyn)

            # remove old results
            if length(tout) > ord + 3
                popfirst!(tout)
                popfirst!(yout)
                popfirst!(dyout)
            end

            push!(channel, (tout[end], yout[end], dyout[end]))

            # determine the new step size and order, including the current step
            (r, ord) = newStepOrder(tout, yout, normy, err, ord, num_fail, maxorder)

            h *= r
        end
    end
    return
end

"""
    dasslIterator(F, y0, t0; kwargs...)

Create an iterator that solves the DAE system `F(t,y,dy)=0` step-by-step.

This function returns an iterator that yields `(t, y, dy)` tuples at each integration step.
It is useful when you need to monitor the solution during integration or stop early based
on solution values.

# Arguments
- `F`: The DAE residual function with signature `F(t,y,dy)` that returns the residual
- `y0`: Initial value (scalar or vector)
- `t0`: Initial time

# Keyword Arguments
- `reltol=1e-3`: Relative error tolerance
- `abstol=1e-5`: Absolute error tolerance
- `initstep=1e-4`: Initial step size
- `maxstep=Inf`: Maximum step size
- `minstep=0`: Minimum step size (integration stops if step size drops below this)
- `maxorder=6`: Maximum order of the BDF method (1-6)
- `dy0=zero(y0)`: Initial derivative guess
- `tstop=Inf`: Time at which to stop integration
- `jacobian`: Function `(t,y,dy,a)->dF/dy+a*dF/dy'` for computing the Jacobian
- `factorize_jacobian=true`: Whether to factorize the Jacobian before storing

# Example
```julia
F(t, y, dy) = dy .+ y

# Stop integration when solution drops below 0.1
for (t, y, dy) in dasslIterator(F, [1.0], 0.0)
    if y[1] < 0.1
        @show (t, y[1], dy[1])
        break
    end
end
```

See also: [`dasslSolve`](@ref), [`dassl`](@ref)
"""
function dasslIterator(F, y0, t0; args...)
    channel, _ = _start_dassl_producer(F, y0, t0; args...)
    return channel
end

function _start_dassl_producer(F, y0, t0; args...)
    channel = Channel()
    producer = Task(() -> dasslStep(channel, F, y0, t0; args...))
    bind(channel, producer)
    yield(producer)
    return channel, producer
end

"""
    dasslSolve(F, y0, tspan; dy0 = zero(y0), kwargs...)

Solve the DAE system `F(t,y,dy)=0` over the time span `tspan`.

This is the main solving function for DASSL. It returns the complete solution
over the specified time interval.

# Arguments
- `F`: The DAE residual function with signature `F(t,y,dy)` that returns the residual
- `y0`: Initial value (scalar or vector)
- `tspan`: Time span `[t0, tf]` over which to integrate

# Keyword Arguments
- `dy0=zero(y0)`: Initial derivative guess. For consistent initial conditions,
  choose `y0` and `dy0` such that `F(t0,y0,dy0)=0`
- `reltol=1e-3`: Relative error tolerance
- `abstol=1e-5`: Absolute error tolerance
- `initstep=1e-4`: Initial step size
- `maxstep=Inf`: Maximum step size
- `minstep=0`: Minimum step size (integration stops if step size drops below this)
- `maxorder=6`: Maximum order of the BDF method (1-6)
- `jacobian`: Function `(t,y,dy,a)->dF/dy+a*dF/dy'` for computing the Jacobian.
  By default, uses finite differences
- `factorize_jacobian=true`: Whether to factorize the Jacobian before storing
- `norm=dassl_norm`: Custom norm function for error estimation
- `weights=dassl_weights`: Custom weights function for error estimation

# Returns
- `(tout, yout, dyout)`: Tuple of time points, solution values, and derivative values

# Examples
```julia
using DASSL

# Scalar equation
F(t, y, dy) = dy + y
y0 = 1.0
tspan = [0.0, 10.0]
(tn, yn, dyn) = dasslSolve(F, y0, tspan)

# Vector equation (pendulum)
function F(t, y, dy)
    return [
        dy[1] - y[2],      # y[1]=u,   y[2]=v
        dy[2] + sin(y[1]),  # dy[1]=u', dy[2]=v'
    ]
end
y0 = [0.0, 1.0]
(tn, yn, dyn) = dasslSolve(F, y0, tspan)
```

See also: [`dasslIterator`](@ref), [`dassl`](@ref)
"""
function dasslSolve(F, y0::AbstractVector, tspan; dy0 = nothing, args...)
    _check_fast_scalar_indexing(y0)
    dy0 = isnothing(dy0) ? zero(y0) : dy0
    tout = Array{typeof(tspan[1])}(undef, 1)
    yout = Array{typeof(y0)}(undef, 1)
    dyout = Array{typeof(y0)}(undef, 1)
    tout[1] = tspan[1]
    yout[1] = y0
    dyout[1] = dy0
    channel, producer = _start_dassl_producer(F, y0, tspan[1]; dy0 = dy0, tstop = tspan[end], args...)
    for (t, y, dy) in channel
        push!(tout, t)
        push!(yout, y)
        push!(dyout, dy)
        if t >= tspan[end]
            return (tout, yout, dyout)
        end
    end
    # Julia 1.10 can end channel iteration without surfacing the producer's exception.
    wait(producer)
    return (tout, yout, dyout)
end

# A scalar version of dasslSolve, implemented as a wrapper around dasslSolve
function dasslSolve(F, y0::Number, tspan; args...)
    (tout, yout, dyout) = dasslSolve(F, [y0], tspan; args...)
    return (tout, map(first, yout), map(first, dyout))
end

function newStepOrder(
        t::AbstractVector,
        y::AbstractVector,
        normy,
        err,
        k::Integer,
        num_fail::Integer,
        maxorder::Integer
    )
    if length(t) != length(y)
        error("incompatible size of y and t")
    end

    available_steps = length(t) # including the step t_{n+1}

    if num_fail >= 3
        # probably, the step size was drastically decreased for
        # several steps in a row, so we reduce the order to one and
        # further decrease the step size
        (r, order) = (1 / 4, 1)

    elseif num_fail == 1 && available_steps == 1 && err > 1
        # the last step was accepted, increase order to two
        (r, order) = (1 / 4, 1)

    elseif num_fail == 0 && available_steps == 2 && err < 1
        # The first successful step, try increasing the order without changing the step size
        (r, order) = (1, 2)

    elseif available_steps < k + 2
        # we are at the beginning of the integration, we don't have
        # enough steps to run newStepOrderContinuous, we have to rely
        # on a crude order/stepsize selection
        if num_fail == 0
            # previous step was accepted so we can increase the order
            # and the step size
            # (r,order) = (2.0,min(k+1,maxorder))
            (r, order) = ((2 * err + 1 / 10000)^(-1 / (k + 1)), k)
            # (r,order) = (2.0,1)
        else
            # @todo I am not sure about the choice of order
            #
            # previous step was rejected, we have to decrease the step
            # size and order
            (r, order) = (1 / 4, 1)
        end

    else
        # we have at least k+3 previous steps available, so we can
        # safely estimate the order k-2, k-1, k and possibly k+1
        (r, order) = newStepOrderContinuous(t, y, normy, err, k, maxorder)
        # this function prevents from step size changing too rapidly
        r = normalizeStepSize(r, num_fail)

        # if the previous step failed don't increase the order
        if num_fail > 0
            order = min(order, k)
        end
    end

    return r, order
end

function newStepOrderContinuous(
        t::AbstractVector,
        y::AbstractVector,
        normy,
        err,
        k::Integer,
        maxorder::Integer
    )

    # compute the error estimates of methods of order k-2, k-1, k and
    # (if possible) k+1
    errors = errorEstimates(t, y, normy, k)
    errors[k] = err
    ne = length(errors)         # == k or k+1

    # Check if errors form a decreasing or increasing sequence
    # without allocating arrays
    lo = max(k - 2, 1)
    hi = min(ne, maxorder)
    errors_dec = true
    errors_inc = true
    @inbounds for i in lo:(hi - 1)
        if errors[i + 1] >= errors[i]
            errors_dec = false
        end
        if errors[i + 1] <= errors[i]
            errors_inc = false
        end
    end

    if ne == k + 1 && errors_dec
        # If we can estimate the error for k+1 order and the Taylor
        # expansion errors form a decreasing sequence, we can safely
        # increase the order
        order = min(k + 1, maxorder)
    elseif ne > 1 && errors_inc
        # Taylor expansion errors form an increasing sequence, we
        # should decrease the order
        order = max(k - 1, 1)
    else
        # otherwise, leave the current order
        order = k
    end

    # error estimate for the next step
    est = errors[order]

    # initial guess for the new step size multiplier
    r = (2 * est + 1 / 10000)^(-1 / (order + 1))

    return r, order
end

# Based on whether the previous steps were successful we determine
# the new step size
#
# num_fail is the number of steps that failed before this step, r is a
# suggested step size multiplier.
function normalizeStepSize(r, num_fail)
    if num_fail == 0
        # previous step was accepted
        if r >= 2
            r = 2.0
        elseif r < 1
            # choose r from between 0.5 and 0.9
            r = max(1 / 2, min(r, 9 / 10))
        else
            r = 1.0
        end

    elseif num_fail == 1
        # previous step failed, we slightly decrease the step size,
        # the resulting r is between 0.25 and 0.9
        r = max(1 / 4, 9 / 10 * min(r, 1))

    elseif num_fail == 2
        # previous step failed for a second time, error estimates are
        # probably not reliable so decrease the step size
        r = 1 / 4
    end

    return r
end

# this function estimates the errors of methods of order k-2,k-1,k,k+1
# and returns the estimates as an array.
#
# This method requires at least k previous steps (not including the
# predicted step), so the length of tables t and y should be at least
# k+2. In particular, these estimates won't work for the first step.
#
# The error estimates for order `kest` are computed as the maximal
# derivative `err=norm(h^{(kest+1)}*u^{(kest+1)})` of an interpolating
# polynomial constructed from kest+1 steps at
# t_{n+1},...,t_{n-kest}.  So to estimate the error of e.g. order
# `kest=1` we need steps `t_{n+1},t_{n},t_{n-1}`, in general this
# method needs k+1 previous steps and one future step.
#
# additionally, if the previous k+1 steps were made with the same time
# step, we can estimate the error for order k+1.
#

# Check if all step sizes are equal without allocating diff array
function _all_steps_equal(t_view)
    if length(t_view) < 2
        return true
    end
    first_step = t_view[2] - t_view[1]
    @inbounds for i in 3:length(t_view)
        if t_view[i] - t_view[i - 1] != first_step
            return false
        end
    end
    return true
end

# here t is an array of times    t=[t_1, ..., t_n, t_{n+1}]
# and y is an array of solutions y=[y_1, ..., y_n, y_{n+1}]
function errorEstimates(
        t::AbstractVector,
        y::AbstractVector,
        normy,
        k::Integer
    )
    nsteps = length(t)          # available steps (including counting
    # the new n+1'st step)
    h = t[end] - t[end - 1]        # current step size

    if nsteps < k + 2
        error("errorEstimates called with too few steps.")
    end

    # estimates the error for orders [k-2,k-1,k]
    errors = zeros(eltype(t), k)

    @inbounds for i in max(k - 2, 1):k
        # Use views to avoid allocation
        t_view = @view t[(end - (i + 1)):end]
        y_view = @view y[(end - (i + 1)):end]
        maxd = interpolateHighestDerivative(t_view, y_view)
        errors[i] = h^(i + 1) * normy(maxd)
    end

    # compute the estimate the k+1 order only if all the steps were
    # made using the same stepsize
    if nsteps >= k + 3
        t_view = @view t[(end - (k + 2)):end]
        if _all_steps_equal(t_view)
            y_view = @view y[(end - (k + 2)):end]
            maxd = interpolateHighestDerivative(t_view, y_view)
            push!(errors, h^(k + 2) * normy(maxd))
        end
    end

    # return error estimates (this is roughly [ERKM2,ERKM1,ERK,ERKP1]
    # from DASSL)
    return errors
end

# t is an array [t_1,...,t_n] of length n
# y is a matrix [y_1,...,y_n] of size k x l
# h_next is a size of next step
# F encodes the DAE: F(t,y,y')=0
# jd is a bunch of auxiliary data saved between steps (jacobian and last coefficient 'a')
# wt is a vector of weights of the norm
function stepper(
        ord::Integer,
        t::AbstractVector,
        y::AbstractVector,
        dy::AbstractVector,
        h_next::Real,
        F,
        jd::JacData,
        computejac,
        wt,
        normy,
        maxorder::Integer
    )
    l = length(y[1])        # the number of dependent variables

    # Use views to avoid allocations
    tk = @view t[(end - ord + 1):end]
    yk = @view y[(end - ord + 1):end]

    t_next = tk[end] + h_next

    # Compute sum without allocating array
    alphas = zero(eltype(t))
    @inbounds for j in 1:ord
        alphas -= 1 / j
    end

    if length(y) == 1
        # this is the first step, we initialize y0 and dy0 with
        # initial data provided by user
        dy0 = dy[1]
        y0 = y[1] + h_next * dy[1]
        # We assume that dy[1] is given, so we can use Hermite
        # interpolation to get a better approximation to the
        # derivative at point y: dy=a*y+b=2(y-y[1])/h-dy[1]
        a = 2 / h_next
        b = -dy[1] - 2 * y[1] / h_next
    else
        # we use predictor to obtain the starting point for the
        # modified newton method
        #
        # @todo I should optimize the following functions to return a
        # tuple (y0,dy0)
        dy0 = interpolateDerivativeAt(tk, yk, t_next)
        y0 = interpolateAt(tk, yk, t_next)
        a = -alphas / h_next
        b = dy0 - a * y0
    end

    # f_newton is supplied to the modified Newton method.  Zeroes of
    # f_newton give the corrected value of the next step "yc"
    f_newton(yc) = F(t_next, yc, a * yc + b)

    # if called, this function computes the jacobian of f_newton at
    # the point y0 (via first order finite differences or
    # user-supplied functions)
    jac_new() = computejac(t_next, y0, dy0, a)

    # we compute the corrected value "yc", updating the gradient if necessary
    (status, yc, jd) = corrector(
        jd,       # old coefficient a and jacobian
        a,        # current coefficient a
        jac_new,  # this function is called when new jacobian is needed
        y0,       # starting point for modified newton
        f_newton, # we want to find zeroes of this function
        normy
    )     # the norm used to estimate error needs weights

    # Compute alpha values and alpha0 without allocating array
    alpha0 = zero(eltype(t))
    @inbounds for i in 1:ord
        alpha_i = h_next / (t_next - t[end - i + 1])
        alpha0 -= alpha_i
    end

    if length(t) >= ord + 1
        t0 = t[end - ord]
    elseif length(t) >= 2
        # @todo we choose some arbitrary value of t[0], here t[0]:=t[1]-(t[2]-h[1])
        h1 = t[2] - t[1]
        t0 = t[1] - h1
    else
        t0 = t[1] - h_next
    end

    alpha_ord_plus_1 = h_next / (t_next - t0)

    M = max(alpha_ord_plus_1, abs(alpha_ord_plus_1 + alphas - alpha0))
    err::eltype(t) = normy((yc - y0)) * M

    # status<0 means the modified Newton method did not converge
    # err is the local error estimate from taking the step
    # yc is the estimated value at the next step
    return (status, err, yc, a * yc + b, jd)
end

# returns the corrected value yc and status.  If needed it updates
# the jacobian g_old and a_old.

function corrector(
        jd::JacData,
        a_new::T,
        jac_new,
        y0::AbstractVector{Ty},
        f_newton,
        normy
    ) where {T, Ty}

    # if jd.a == 0 the new jacobian is always computed, independently
    # of the value of a_new
    if abs((jd.a - a_new) / (jd.a + a_new)) > 1 / 4
        # old jacobian wouldn't give fast enough convergence, we have
        # to compute a current jacobian
        jd = JacData(a_new, jac_new())
        # run the corrector
        (status, yc) = newton_iteration(x -> (-(jd.jac \ f_newton(x))), y0, normy)
    else
        # old jacobian should give reasonable convergence
        c::T = 2 * jd.a / (a_new + jd.a) # factor "c" is used to speed up the
        # convergence when using an old
        # jacobian

        # reusing the old jacobian
        (status, yc) = newton_iteration(x -> (-c * (jd.jac \ f_newton(x))), y0, normy)

        if status < 0
            # the corrector did not converge, so we recompute jacobian and try again
            jd = JacData(a_new, jac_new())
            # run the corrector again
            (status, yc) = newton_iteration(x -> (-(jd.jac \ f_newton(x))), y0, normy)
        end
    end

    return (status, yc, jd)
end

# this function iterates f until it finds its fixed point, starting
# from f(y0).  The result either satisfies normy(yn-f(yn))=0+... or is
# set back to y0.  Status tells if the fixed point was obtained
# (status==0) or not (status==-1).
function newton_iteration(
        f,
        y0::AbstractVector{T},
        normy
    ) where {T <: Number}

    # first guess comes from the predictor method, then we compute the
    # second guess to get the norm1

    delta::typeof(y0) = f(y0)
    norm1::T = normy(delta)
    yn = y0 + delta

    # after the first iteration the normy turned out to be very small,
    # terminate and return the first correction step

    ep = eps(eltype(abs.(y0))) # this is the epsilon for type y0

    if norm1 < 100 * ep * normy(y0)
        status = 0
        return (status, yn)
    end

    # maximal number of iterations is set by dassl algorithm to 4

    for i in 1:MAXIT
        delta = f(yn)
        normn::T = normy(delta)
        rho = (normn / norm1)^(1 / i)
        yn = yn + delta

        # iteration failed to converge

        if rho > 9 / 10
            status = -1
            return (status, y0)
        end

        err = rho / (1 - rho) * normn

        # iteration converged successfully

        if err < 1 / 3
            status = 0
            return (status, yn)
        end
    end

    # unable to converge after 4 iterations

    status = -1
    return (status, y0)
end

function dassl_norm(v, wt)
    # Avoid allocation by computing sum manually
    s = zero(eltype(v))
    @inbounds for i in eachindex(v, wt)
        s += (v[i] / wt[i])^2
    end
    return sqrt(s / length(v))
end

function dassl_weights(y, reltol, abstol)
    return @. reltol * abs(y) + abstol
end

# returns the value of the interpolation polynomial at the point x0
function interpolateAt(
        x::AbstractVector{T},
        y::AbstractVector,
        x0::T
    ) where {T <: Real}
    n = length(x)
    # Pre-allocate output and accumulate in-place
    p = zero(y[1])

    @inbounds for i in 1:n
        Li = one(T)
        for j in 1:n
            if j != i
                Li *= (x0 - x[j]) / (x[i] - x[j])
            end
        end
        # Use broadcasting in-place to avoid allocation
        p = p .+ Li .* y[i]
    end
    return p
end

# returns the value of the derivative of the interpolation polynomial
# at the point x0
function interpolateDerivativeAt(
        x::AbstractVector{T},
        y::AbstractVector,
        x0::T
    ) where {T <: Real}
    n = length(x)
    p = zero(y[1])

    @inbounds for i in 1:n
        dLi = zero(T)
        for k in 1:n
            if k != i
                dLi1 = one(T)
                for j in 1:n
                    if j != k && j != i
                        dLi1 *= (x0 - x[j]) / (x[i] - x[j])
                    end
                end
                dLi += dLi1 / (x[i] - x[k])
            end
        end
        p = p .+ dLi .* y[i]
    end
    return p
end

# if the interpolating polynomial is given as
# p(x)=a_{k-1}*x^{k-1}+...a_1*x+a_0 then this function returns the
# k-th derivative of p, i.e. (k-1)!*a_{k-1}
function interpolateHighestDerivative(
        x::AbstractVector,
        y::AbstractVector
    )
    n = length(x)
    p = zero(y[1])

    @inbounds for i in 1:n
        Li = one(eltype(x))
        for j in 1:n
            if j != i
                Li *= 1 / (x[i] - x[j])
            end
        end
        p = p .+ Li .* y[i]
    end
    return factorial(n - 1) .* p
end

# generate a function that computes approximate jacobian using forward
# finite differences
function numerical_jacobian(F, reltol, abstol, weights)
    return function numjac(t, y, dy, a)
        ep = eps(one(t))   # this is the machine epsilon
        h = 1 / a           # h ~ 1/a
        wt = weights(y, reltol, abstol)
        # delta for approximation of jacobian.  I removed the
        # sign(h_next*dy0) from the definition of delta because it was
        # causing trouble when dy0==0 (which happens for ord==1)
        sqrt_ep = sqrt(ep)
        delta = @. max(abs(y), abs(h * dy), wt) * sqrt_ep

        b = dy - a * y
        f(y1) = F(t, y1, a * y1 + b)

        n = length(y)
        jac = Array{eltype(y)}(undef, n, n)
        n == 0 && return jac
        f0 = f(y)
        length(f0) == n || throw(DimensionMismatch(lazy"Expected $n residual entries, got $(length(f0))"))
        f0 = collect(f0)
        zero_delta = zero(eltype(delta))
        perturbation = fill(zero_delta, n)
        for i in 1:n
            delta_i = delta[i]
            perturbation[i] = delta_i
            fi = f(y + perturbation)
            perturbation[i] = zero_delta
            length(fi) == n || throw(DimensionMismatch(lazy"Expected $n residual entries, got $(length(fi))"))
            for (j, (perturbed, unperturbed)) in enumerate(zip(fi, f0))
                jac[j, i] = (perturbed - unperturbed) / delta_i
            end
        end

        return jac
    end
end

# Include in-place implementations (needs functions defined above)
include("inplace.jl")

# Include DAE initialization support
include("initialize.jl")

# Include DiffEqBase interface (needs cache and inplace)
include("common.jl")

@setup_workload begin
    @compile_workload begin
        # Precompile the DiffEqBase interface with Float64
        # This is the most common use case
        f_dae = (out, du, u, p, t) -> (out .= du .+ u)
        prob = DAEProblem(
            f_dae, [-1.0], [1.0], (0.0, 0.1), nothing;
            differential_vars = [true]
        )
        sol = solve(prob, dassl())

        # Precompile with a slightly larger system to exercise more code paths
        f_dae2 = (out, du, u, p, t) -> begin
            out[1] = du[1] + u[1] + u[2]
            out[2] = du[2] + u[1] - u[2]
        end
        prob2 = DAEProblem(
            f_dae2, [-1.5, -0.5], [1.0, 0.5], (0.0, 0.1), nothing;
            differential_vars = [true, true]
        )
        sol2 = solve(prob2, dassl())
    end
end

end
