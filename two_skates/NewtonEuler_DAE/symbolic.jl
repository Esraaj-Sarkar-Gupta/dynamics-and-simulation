# ===== Newton--Euler / DAE Algebra ===== #
# No CAS is necessary here. This file documents and checks the
# 3+n skate hand-derived saddle-point matrix.
# Permit standalone: `julia symbolic.jl`.
if abspath(PROGRAM_FILE) == @__FILE__
    include("system.jl")
end

module AnalyticChecks

using LinearAlgebra
using ..System: RigidBodyParams, construct_constraint_matrix,
                construct_system_matrix, construct_rhs_vector

export print_equation_summary, validate_hand_derived_system

function print_equation_summary()
    println("\nNewton--Euler + velocity-constraint DAE:")
    println("  q = [x, y, theta],   u = [q; qdot]")
    println("  A(theta) qdot = 0")
    println("  M qddot = A(theta)' lambda")
    println("  A(theta) qddot = -Adot(theta,qdot) qdot")
    println("  [M -A'; A 0] [qddot; lambda] = [0; -Adot*qdot]")
end

function validate_hand_derived_system(p::RigidBodyParams)
    u = [0.0, 0.0, 0.37, 0.3, -0.2, 0.7]
    A = construct_constraint_matrix(u[3], p)
    K = construct_system_matrix(u, p)
    n = length(p.skates)
    @assert size(K) == (3+n, 3+n)
    @assert isapprox(K[1:3, 4:end], -transpose(A); atol=1e-14)
    @assert isapprox(K[4:end, 1:3], A; atol=1e-14)
    @assert isapprox(K[1:3, 1:3], Diagonal([p.m,p.m,p.IG]); atol=1e-14)
    @assert rank(K) == 3+n
    @assert length(construct_rhs_vector(u, p)) == n
    println("Hand-derived $(3+n)x$(3+n) system: block structure and rank OK")
    return true
end

end # module AnalyticChecks

if abspath(PROGRAM_FILE) == @__FILE__
    using .AnalyticChecks
    print_equation_summary()
end
