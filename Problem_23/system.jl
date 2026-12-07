# Dynamics and Simulation, Esraaj 2026

module SinglePendulum

using LinearAlgebra
using DifferentialEquations

export PenduParameters, pendu_polar!, pendu_cartesian!

struct PenduParameters
    m :: Float64
    g :: Float64
    l :: Float64
end

function pendu_cartesian!(du, u, p::PenduParameters, t)
    x, y, vx, vy = u

    # Build the matrix equation from DAE
    # Refer to report for derivation

    A = [p.m   0.0   x/p.l;
         0.0  p.m    y/p.l;
         x    y     0]

    b = [
        0.0,
        p.m * p.g,
        -(vx^2 + vy^2)
    ]

    # Solve
    Z = A\b
    ax, ay, T = Z[1], Z[2], Z[3]
    
    # Update derivative state in-place
    du[1] = vx
    du[2] = vy
    du[3] = ax
    du[4] = ay

    return nothing
end

# Sample system derived for and written in polar coordinates
# Exact solution
# Refer to the previous section in the report for derivations (many of them)

function pendu_polar!(dw, w, p::PenduParameters, t)
    θ, ω = w

    # Dynamics
    dθ = ω
    dω = -(p.g / p.l) * sin(θ)

    # Inplace updates
    dw[1] = dθ
    dw[2] = dω

    return nothing
end

end # module