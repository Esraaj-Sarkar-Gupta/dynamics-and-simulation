module System

using LinearAlgebra

export PendulumParams
export inverted_pendulum!, inverted_pendulum_rod!
export inverted_pendulum_dae!, inverted_pendulum_rod_dae!

Base.@kwdef struct PendulumParams
    m::Float64   = 1.0
    l::Float64   = 1.0
    g::Float64   = 9.81
    a::Function      # Base acceleration a(t)
    y_b::Function    # Base position y_b(t)
    dy_b::Function   # Base velocity dy_b(t)
end

# 1. Minimal ODE - Point Mass
function inverted_pendulum!(du, u, p, t)
    θ, ω = u[1], u[2]
    du[1] = ω
    du[2] = (1.0 / p.l) * (p.g + p.a(t)) * sin(θ)
    return nothing
end

# 2. Minimal ODE - Uniform Rod
function inverted_pendulum_rod!(du, u, p, t)
    θ, ω = u[1], u[2]
    du[1] = ω
    du[2] = (1.5 / p.l) * (p.g + p.a(t)) * sin(θ)
    return nothing
end

# 3. DAE - Point Mass [x, y, vx, vy]
function inverted_pendulum_dae!(du, u, p, t)
    x, y, vx, vy = u
    yb  = p.y_b(t)
    dyb = p.dy_b(t)
    acc = p.a(t)

    rel_y  = y - yb
    rel_vy = vy - dyb

    A = [p.m   0.0    x;
         0.0   p.m    rel_y;
         x     rel_y  0.0]

    b = [0.0,
         -p.m * p.g,
         -(vx^2 + rel_vy^2) + rel_y * acc]

    Z = A \ b
    ax, ay, λ = Z[1], Z[2], Z[3]

    du[1] = vx
    du[2] = vy
    du[3] = ax
    du[4] = ay
    return nothing
end

# 4. DAE - Uniform Rigid Rod [xc, yc, θ, vxc, vyc, ω]
function inverted_pendulum_rod_dae!(du, u, p, t)
    xc, yc, θ, vxc, vyc, ω = u
    d = p.l / 2.0
    I_com = (1.0 / 12.0) * p.m * p.l^2
    acc = p.a(t)

    sθ, cθ = sin(θ), cos(θ)

    A = [p.m   0.0    0.0        -1.0        0.0;
         0.0   p.m    0.0         0.0       -1.0;
         0.0   0.0    I_com     d*cθ       -d*sθ;
         1.0   0.0   -d*cθ        0.0        0.0;
         0.0   1.0    d*sθ        0.0        0.0]

    b = [0.0,
         -p.m * p.g,
         0.0,
         -d * ω^2 * sθ,
         acc - d * ω^2 * cθ]

    Z = A \ b
    axc, ayc, α, λ1, λ2 = Z[1], Z[2], Z[3], Z[4], Z[5]

    du[1] = vxc
    du[2] = vyc
    du[3] = ω
    du[4] = axc
    du[5] = ayc
    du[6] = α
    return nothing
end

end