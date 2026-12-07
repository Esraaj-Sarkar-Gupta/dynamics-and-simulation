module System

using LinearAlgebra

export DoublePendulumParams,
       double_pendulum!, double_pendulum_dae!,
       lagrange_to_cartesian,
       energy_lagrange, energy_cartesian,
       constraint_violation, compare_solutions

# Base.@kwdef to allow keyword instantiation with defaults
# Two point masses m1, m2 on massless rigid rods l1, l2; pivot fixed at the origin.
Base.@kwdef struct DoublePendulumParams
    m1::Float64 = 1.0
    m2::Float64 = 1.0
    l1::Float64 = 1.0
    l2::Float64 = 1.0
    g::Float64  = 9.81
end

# ─────────────────────────────────────────────────────────────────────────────
# 1. Exact solution via Euler–Lagrange
#    State:  u = [θ₁, θ₂, ω₁, ω₂]   (angles measured from the downward vertical)
#    EOM:    A(θ) θ̈ = b(θ, ω)   (2×2 system, solved in closed form with Cramer's rule)
# ─────────────────────────────────────────────────────────────────────────────
function double_pendulum!(du, u, p, t)
    θ1, θ2, ω1, ω2 = u
    m1, m2, l1, l2, g = p.m1, p.m2, p.l1, p.l2, p.g

    Δ = θ1 - θ2
    s, c = sincos(Δ)

    a11 = (m1 + m2) * l1
    a12 = m2 * l2 * c
    a21 = l1 * c
    a22 = l2

    b1 = -m2 * l2 * ω2^2 * s - (m1 + m2) * g * sin(θ1)
    b2 =  l1 * ω1^2 * s      - g * sin(θ2)

    det = a11 * a22 - a12 * a21          # = l1 l2 (m1 + m2 sin²Δ) > 0

    du[1] = ω1
    du[2] = ω2
    du[3] = (b1 * a22 - a12 * b2) / det
    du[4] = (a11 * b2 - a21 * b1) / det
    return nothing
end

# ─────────────────────────────────────────────────────────────────────────────
# 2. DAE formulation in Cartesian coordinates (index-reduced to acceleration level)
#    State:  u = [x₁, y₁, x₂, y₂, ẋ₁, ẏ₁, ẋ₂, ẏ₂]
#    Solve   [ M  Jᵀ ] [ q̈ ]   [ F      ]
#            [ J  0  ] [ λ  ] = [ -J̇ q̇  ]
#    at every right-hand-side evaluation and hand q̈ to the integrator.
# ─────────────────────────────────────────────────────────────────────────────
function double_pendulum_dae!(du, u, p, t)
    x1, y1, x2, y2, vx1, vy1, vx2, vy2 = u
    m1, m2, g = p.m1, p.m2, p.g

    dx,  dy  = x2 - x1,   y2 - y1        # relative position of mass 2
    dvx, dvy = vx2 - vx1, vy2 - vy1      # relative velocity of mass 2

    # Constraint Jacobian J = ∂Φ/∂q (2×4)
    J = [ 2*x1   2*y1   0.0     0.0;
         -2*dx  -2*dy   2*dx    2*dy ]

    # KKT matrix [M Jᵀ; J 0] and right-hand side [F; -J̇q̇]
    A = zeros(6, 6)
    A[1, 1] = m1;  A[2, 2] = m1
    A[3, 3] = m2;  A[4, 4] = m2
    A[1:4, 5:6] .= J'
    A[5:6, 1:4] .= J

    b = [0.0, -m1 * g, 0.0, -m2 * g,
         -2 * (vx1^2 + vy1^2),
         -2 * (dvx^2 + dvy^2)]

    z = A \ b                            # z = [ẍ₁, ÿ₁, ẍ₂, ÿ₂, λ₁, λ₂]

    du[1:4] .= u[5:8]                    # q̇
    du[5:8] .= z[1:4]                    # q̈
    return nothing
end

# ─────────────────────────────────────────────────────────────────────────────
# Helpers / diagnostics
# ─────────────────────────────────────────────────────────────────────────────

# [θ₁, θ₂, ω₁, ω₂]  →  [x₁, y₁, x₂, y₂, ẋ₁, ẏ₁, ẋ₂, ẏ₂]
# (also used to build DAE initial conditions that satisfy Φ = 0 and Φ̇ = 0)
function lagrange_to_cartesian(u, p)
    θ1, θ2, ω1, ω2 = u
    x1  =  p.l1 * sin(θ1);        y1  = -p.l1 * cos(θ1)
    vx1 =  p.l1 * cos(θ1) * ω1;   vy1 =  p.l1 * sin(θ1) * ω1
    x2  = x1  + p.l2 * sin(θ2);        y2  = y1  - p.l2 * cos(θ2)
    vx2 = vx1 + p.l2 * cos(θ2) * ω2;   vy2 = vy1 + p.l2 * sin(θ2) * ω2
    return [x1, y1, x2, y2, vx1, vy1, vx2, vy2]
end

# Total energy from the generalized coordinates, E = T + V
function energy_lagrange(u, p)
    θ1, θ2, ω1, ω2 = u
    T = 0.5 * (p.m1 + p.m2) * p.l1^2 * ω1^2 +
        0.5 * p.m2 * p.l2^2 * ω2^2 +
        p.m2 * p.l1 * p.l2 * ω1 * ω2 * cos(θ1 - θ2)
    V = -(p.m1 + p.m2) * p.g * p.l1 * cos(θ1) - p.m2 * p.g * p.l2 * cos(θ2)
    return T + V
end

# Total energy from Cartesian coordinates, E = T + V
function energy_cartesian(q, p)
    x1, y1, x2, y2, vx1, vy1, vx2, vy2 = q
    return 0.5 * p.m1 * (vx1^2 + vy1^2) + 0.5 * p.m2 * (vx2^2 + vy2^2) +
           p.m1 * p.g * y1 + p.m2 * p.g * y2
end

# Position-level (Φ) and velocity-level (Φ̇) constraint residuals of a Cartesian state
function constraint_violation(q, p)
    x1, y1, x2, y2, vx1, vy1, vx2, vy2 = q
    dx,  dy  = x2 - x1,   y2 - y1
    dvx, dvy = vx2 - vx1, vy2 - vy1
    return (Φ1  = x1^2 + y1^2 - p.l1^2,
            Φ2  = dx^2 + dy^2 - p.l2^2,
            dΦ1 = 2 * (x1 * vx1 + y1 * vy1),
            dΦ2 = 2 * (dx * dvx + dy * dvy))
end

# Compare an Euler–Lagrange solution with a DAE solution on the SAME time grid
# (solve both with identical `saveat`). Returns absolute errors / residuals.
function compare_solutions(sol_lag, sol_dae, p)
    t = sol_lag.t
    @assert length(t) == length(sol_dae.t) && all(isapprox.(t, sol_dae.t)) "solutions must share one time grid (use the same saveat)"
    n = length(t)

    pos_err = zeros(n);  vel_err = zeros(n)
    Φ1  = zeros(n);  Φ2  = zeros(n)
    dΦ1 = zeros(n);  dΦ2 = zeros(n)
    E_lag = zeros(n);  E_dae = zeros(n)

    for i in 1:n
        qL = lagrange_to_cartesian(sol_lag.u[i], p)
        qD = sol_dae.u[i]

        pos_err[i] = norm(qD[1:4] - qL[1:4])
        vel_err[i] = norm(qD[5:8] - qL[5:8])

        c = constraint_violation(qD, p)
        Φ1[i], Φ2[i], dΦ1[i], dΦ2[i] = abs(c.Φ1), abs(c.Φ2), abs(c.dΦ1), abs(c.dΦ2)

        E_lag[i] = energy_lagrange(sol_lag.u[i], p)
        E_dae[i] = energy_cartesian(qD, p)
    end

    E_ref = (p.m1 + p.m2) * p.g * (p.l1 + p.l2)     # characteristic energy scale
    return (; t, pos_err, vel_err, Φ1, Φ2, dΦ1, dΦ2,
              dE_lag = abs.(E_lag .- E_lag[1]) ./ E_ref,
              dE_dae = abs.(E_dae .- E_dae[1]) ./ E_ref)
end

end # module
