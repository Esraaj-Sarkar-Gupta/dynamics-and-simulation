module AwkwardPendulumSystem

export PendulumParams, pendulum_awkward_x!, pendulum_polar!

struct PendulumParams
    m::Float64
    g::Float64
    l::Float64
end

# Awkward 2nd-order ODE parameterized by horizontal coordinate x(t)
# State vector: u = [x, x_dot]
function pendulum_awkward_x!(du, u, p, t)
    x, x_dot = u
    g, l     = p.g, p.l
    
    denom = l^2 - x^2
    
    du[1] = x_dot
    du[2] = -(x * x_dot^2) / denom - (g * x / l^2) * sqrt(denom)
end

# Reference Polar ODE in θ(t)
# State vector: w = [θ, ω]
function pendulum_polar!(dw, w, p, t)
    θ, ω = w
    
    dw[1] = ω
    dw[2] = -(p.g / p.l) * sin(θ)
end

end # module