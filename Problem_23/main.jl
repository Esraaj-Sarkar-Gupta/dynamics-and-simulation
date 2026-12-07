# ===== Dynamics and Simulations ===== #
# Problem 23: Pendulum DAE
#
# Esraaj Sarkar Gupta
# October 2026

using DifferentialEquations
using LinearAlgebra
using Printf
using Plots

include("system.jl")
using .SinglePendulum

# -- System Parameters -- #
params = PenduParameters(1.0, 9.81, 1.0) # m = 1 kg, g = 9.81 m/s², l = 1 m
tspan  = (0.0, 200.0)

# -- Initial Conditions -- #
θ0 = π / 4
ω0 = 0.0

# Cartesian initial state equivalent to θ0
x0  = params.l * sin(θ0)
y0  = params.l * cos(θ0)
vx0 = 0.0
vy0 = 0.0

u0_cartesian = [x0, y0, vx0, vy0]
w0_polar     = [θ0, ω0]

# -- Setup ODE Problems -- #

prob_cartesian = ODEProblem(pendu_cartesian!, u0_cartesian, tspan, params)
prob_polar     = ODEProblem(pendu_polar!,     w0_polar,     tspan, params)

# Integrate using standard Runge-Kutta Tsit5 solver
sol_cartesian = solve(prob_cartesian, Tsit5(), reltol=1e-8, abstol=1e-8)
sol_polar     = solve(prob_polar,     Tsit5(), reltol=1e-8, abstol=1e-8)

# Quantitative evaluation along a uniform time grid
t_grid = range(tspan[1], tspan[2], length=5000)

length_drift = Float64[]
pos_errors   = Float64[]

for t in t_grid
    # Cartesian numerical solution
    x_c, y_c, vx_c, vy_c = sol_cartesian(t)
    
    # Kinematic constraint error: |√(x² + y²) - l|
    r_current = sqrt(x_c^2 + y_c^2)
    push!(length_drift, abs(r_current - params.l))
    
    # Polar reference solution converted to Cartesian (x_p, y_p)
    θ_p, _ = sol_polar(t)
    x_p = params.l * sin(θ_p)
    y_p = params.l * cos(θ_p)
    
    # Position error compared to exact geometry
    push!(pos_errors, sqrt((x_c - x_p)^2 + (y_c - y_p)^2))
end

# -- Print summary statistics -- #
@printf("--- Numerical Comparison (t = 0s to %.1fs) ---\n", tspan[2])
@printf("Initial Length Error |r - l|: %.2e m\n", length_drift[1])
@printf("Max Length Drift     |r - l|: %.2e m\n", maximum(length_drift))
@printf("Final Length Drift   |r - l|: %.2e m\n", length_drift[end])
@printf("Max Cartesian vs Polar Position Error: %.2e m\n", maximum(pos_errors))

# -- 1. Plot Theta vs Time (& Constraint Drift) -- #
θ_cartesian = [atan(sol_cartesian(t)[1], sol_cartesian(t)[2]) for t in t_grid]
θ_polar     = [sol_polar(t)[1] for t in t_grid]

# Angle trajectory comparison
p1 = plot(t_grid, θ_polar, 
          xlabel="Time (s)", ylabel="θ (rad)",
          title="Pendulum Motion: Angle θ(t)",
          label="Polar (Reference)", color=:red, lw=1.5)
plot!(p1, t_grid, θ_cartesian, 
      label="Cartesian (DAE)", color=:blue, linestyle=:dash, lw=1.5)

# Kinematic constraint violation
p2 = plot(t_grid, length_drift, 
          xlabel="Time (s)", ylabel="|r - l| (m)",
          title="Kinematic Constraint Violation (Length Drift)",
          yscale=:log10, label="Constraint Drift", color=:black, lw=1.5)

# Save combined 2-panel figure for the report
output_dir = "Problem_23/figures"
mkpath(output_dir)

plt_report = plot(p1, p2, layout=(2, 1), size=(800, 600))
savefig(plt_report, joinpath(output_dir, "pendulum_motion_and_drift.png"))
@info "Saved motion and drift plots to $(joinpath(output_dir, "pendulum_motion_and_drift.png"))"

# -- Helper function to render a single visualization frame -- #
function render_pendulum_frame(t, sol_cartesian, sol_polar, params, x_circle, y_circle)
    x_c, y_c, _, _ = sol_cartesian(t)
    r_c = sqrt(x_c^2 + y_c^2)
    drift = abs(r_c - params.l)
    
    θ_p, _ = sol_polar(t)
    x_p = params.l * sin(θ_p)
    y_p = params.l * cos(θ_p)
    
    plt = plot(x_circle, y_circle, 
               seriestype = :path, 
               linestyle  = :dash, 
               color      = :gray, 
               alpha      = 0.6, 
               label      = "Constraint Circle (l = $(params.l)m)",
               aspect_ratio = :equal,
               yflip      = true,
               xlims      = (-1.4 * params.l, 1.4 * params.l),
               ylims      = (-1.4 * params.l, 1.4 * params.l),
               xlabel     = "x (m)", 
               ylabel     = "y (m)",
               legend     = :topright
               )

    # Reference polar position (Red)
    plot!(plt, [0, x_p], [0, y_p], color = :red, lw = 1.5, alpha = 0.5, label = "")
    scatter!(plt, [x_p], [y_p], color = :red, markersize = 6, label = "Polar Exact")

    # Cartesian DAE position (Blue)
    plot!(plt, [0, x_c], [0, y_c], color = :blue, lw = 2, label = "")
    scatter!(plt, [x_c], [y_c], color = :blue, markersize = 8, label = "Cartesian DAE")

    title!(plt, @sprintf("t = %5.1fs | Length Error |r - l| = %.2e m", t, drift))
    return plt
end

# -- Geometry Reference Circle (Defined early so snapshot function can access it) -- #
θ_circle = range(0, 2π, length=200)
x_circle = params.l .* sin.(θ_circle)
y_circle = params.l .* cos.(θ_circle)

# -- 2. Save Static Snapshot Frame for LaTeX/Report -- #
snapshot_time = 10.0 # Frame midway where drift is clear
plt_snapshot = render_pendulum_frame(snapshot_time, sol_cartesian, sol_polar, params, x_circle, y_circle)
savefig(plt_snapshot, joinpath(output_dir, "pendulum_snapshot.png"))
@info "Saved static frame snapshot to $(joinpath(output_dir, "pendulum_snapshot.png"))"

# -- 3. Animate and Render to MP4 -- #
@info "Generating animation..."
fps = 30
t_anim = range(0.0, 20.0, step=1.0/fps) 

anim = @animate for t in t_anim
    render_pendulum_frame(t, sol_cartesian, sol_polar, params, x_circle, y_circle)
end

video_path = joinpath(output_dir, "pendulum_drift.mp4")
mp4(anim, video_path, fps=fps)
@info "Saved video to $video_path"