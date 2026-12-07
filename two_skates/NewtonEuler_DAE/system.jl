# ===== Two-Skate Rigid-Body Dynamics ===== #
# Newton--Euler / Lagrange--d'Alembert constrained DAE
# 
# 

module System

using LinearAlgebra
using DifferentialEquations

export Skate, RigidBodyParams, body_directions, rotation_matrix,
       construct_constraint_matrix, construct_rhs_vector,
       construct_system_matrix, solve_reactions_and_accelerations,
       skate_ode!, solve_skate_system, one_skate_initial_state,
       two_skate_initial_state, skate_geometry,
       analytic_two_skate_state, contact_positions,
       kinetic_energy, constraint_error, energy_error

const J90 = [0.0 -1.0; 1.0 0.0]

"""Skate contact (a,b) and allowed rolling direction beta, in body coordinates."""
struct Skate
    r::Vector{Float64}
    beta::Float64
end
Skate(a::Real, b::Real, beta::Real) =
    Skate([Float64(a), Float64(b)], Float64(beta))

struct RigidBodyParams
    m::Float64
    IG::Float64
    skates::Vector{Skate}
end

function RigidBodyParams(; m=1.0, IG=0.30,
                         skates=[Skate(0.4, 0.1, 0.0)])
    m > 0 || throw(ArgumentError("Mass must be positive"))
    IG > 0 || throw(ArgumentError("IG must be positive"))
    1 <= length(skates) <= 2 ||
        throw(ArgumentError("This project supports one or two skates"))
    p = RigidBodyParams(Float64(m), Float64(IG), collect(skates))
    A0 = construct_constraint_matrix(0.0, p)
    rank(A0; atol=1e-11) == length(skates) ||
        throw(ArgumentError("Redundant skates: the two skate-normal lines coincide"))
    return p
end

"""Unit rolling tangent and lateral normal in body coordinates."""
function body_directions(s::Skate)
    t = [cos(s.beta), sin(s.beta)]
    n = [-sin(s.beta), cos(s.beta)]
    return t, n
end

rotation_matrix(theta::Real) = [cos(theta) -sin(theta); sin(theta) cos(theta)]

"""A(q)*qdot=0 for one or two fixed-orientation skates."""
function construct_constraint_matrix(theta::Real, p::RigidBodyParams)
    A = zeros(Float64, length(p.skates), 3)
    for (i, s) in enumerate(p.skates)
        t, _ = body_directions(s)
        psi = theta + s.beta
        A[i, 1] = -sin(psi)
        A[i, 2] =  cos(psi)
        A[i, 3] = dot(s.r, t)  # reaction moment arm h_i
    end
    return A
end

"""b = -A_dot(q,qdot)*qdot; acceleration constraints are A*qdd=b."""
function construct_rhs_vector(u, p::RigidBodyParams)
    theta = u[3]
    vx, vy, omega = u[4:6]
    b = zeros(Float64, length(p.skates))
    for (i, s) in enumerate(p.skates)
        psi = theta + s.beta
        b[i] = omega * (cos(psi)*vx + sin(psi)*vy)
    end
    return b
end

"""Construct [M -A'; A 0], with unknown [xdd,ydd,thetadd,lambdas]."""
function construct_system_matrix(u, p::RigidBodyParams)
    A = construct_constraint_matrix(u[3], p)
    n = length(p.skates)
    K = zeros(Float64, 3+n, 3+n)
    K[1,1] = p.m
    K[2,2] = p.m
    K[3,3] = p.IG
    K[1:3, 4:end] .= -transpose(A)
    K[4:end, 1:3] .= A
    return K
end

function solve_reactions_and_accelerations(u, p::RigidBodyParams)
    K = construct_system_matrix(u, p)
    rhs = vcat(zeros(3), construct_rhs_vector(u, p))
    return K \ rhs
end

function skate_ode!(du, u, p::RigidBodyParams, t)
    du[1:3] .= u[4:6]
    z = solve_reactions_and_accelerations(u, p)
    du[4:6] .= z[1:3]
    return nothing
end

function solve_skate_system(u0, tspan, p::RigidBodyParams;
                            saveat=0.025, reltol=1e-10, abstol=1e-10)
    residual = construct_constraint_matrix(u0[3], p) * u0[4:6]
    norm(residual) < 1e-9 ||
        throw(ArgumentError("Initial velocities violate skate constraint: $residual"))
    prob = ODEProblem(skate_ode!, Float64.(u0), tspan, p)
    return solve(prob, Tsit5(); saveat=saveat, reltol=reltol, abstol=abstol)
end

"""Build a constraint-consistent state from one skate's tangential speed U."""
function one_skate_initial_state(p::RigidBodyParams;
                                 x=0.0, y=0.0, theta=0.0,
                                 forward_speed=1.0, omega=0.6)
    length(p.skates) == 1 || throw(ArgumentError("Requires exactly one skate"))
    s = p.skates[1]
    t, n = body_directions(s)
    h = dot(t, s.r)
    v_body = forward_speed*t - h*omega*n
    v_world = rotation_matrix(theta) * v_body
    return [Float64(x), Float64(y), Float64(theta),
            v_world[1], v_world[2], Float64(omega)]
end

"""
Classify two independent skates.
:rotation: their normal lines intersect at a body-fixed point c.
:translation: their normals are parallel but distinct (no rotation allowed).
"""
function skate_geometry(p::RigidBodyParams; parallel_tol=1e-10)
    length(p.skates) == 2 || throw(ArgumentError("Requires two skates"))
    s1, s2 = p.skates
    _, n1 = body_directions(s1)
    _, n2 = body_directions(s2)
    N = hcat(n1, -n2)
    if abs(det(N)) < parallel_tol
        return :translation, nothing
    end
    scalars = N \ (s2.r - s1.r)
    c = s1.r + scalars[1]*n1
    return :rotation, c
end

"""Consistent initial velocities from exact two-skate geometry."""
function two_skate_initial_state(p::RigidBodyParams;
                                 x=0.0, y=0.0, theta=0.0,
                                 omega=0.8, speed=0.9)
    mode, c = skate_geometry(p)
    if mode == :rotation
        v_body = -omega * J90 * c
        angular_speed = omega
    else
        t, _ = body_directions(p.skates[1])
        v_body = speed*t
        angular_speed = 0.0
    end
    v_world = rotation_matrix(theta) * v_body
    return [Float64(x), Float64(y), Float64(theta),
            v_world[1], v_world[2], Float64(angular_speed)]
end

"""Exact solution of two independent, unforced, ideal-skate constraints."""
function analytic_two_skate_state(u0, p::RigidBodyParams, elapsed::Real)
    mode, c = skate_geometry(p)
    if mode == :translation
        return [u0[1] + elapsed*u0[4],
                u0[2] + elapsed*u0[5], u0[3],
                u0[4], u0[5], 0.0]
    end
    omega = u0[6]
    center = u0[1:2] + rotation_matrix(u0[3])*c
    theta = u0[3] + omega*elapsed
    rc_world = rotation_matrix(theta)*c
    pos = center - rc_world
    vel = -omega*J90*rc_world
    return [pos[1], pos[2], theta, vel[1], vel[2], omega]
end

function contact_positions(u, p::RigidBodyParams)
    R = rotation_matrix(u[3])
    return [u[1:2] + R*s.r for s in p.skates]
end

kinetic_energy(u, p::RigidBodyParams) =
    0.5*p.m*(u[4]^2 + u[5]^2) + 0.5*p.IG*u[6]^2

constraint_error(u, p::RigidBodyParams) =
    norm(construct_constraint_matrix(u[3], p)*u[4:6])

function energy_error(sol, p::RigidBodyParams)
    E0 = kinetic_energy(sol.u[1], p)
    return maximum(abs(kinetic_energy(u,p)-E0) for u in sol.u) / max(E0, eps())
end

end # module System
