# ===== Dynamics and Simulations ===== #
# Problem: Awkward x-Parameterized Pendulum ODE
#
# Esraaj Sarkar Gupta
# October 2026

using DifferentialEquations
using LinearAlgebra
using Printf
using Plots

include("system.jl")
using .AwkwardPendulumSystem

include("animation.jl")
using .AwkwardPendulumAnimation

# -- System Parameters -- #
params = PendulumParams(1.0, 9.81, 1.0) # m = 1 kg, g = 9.81 m/s², l = 1 m
tspan  = (0.0, 200.0)

# -- Initial Conditions -- #
θ0 = π / 4
ω0 = 0.0

x0    = params.l * sin(θ0)
xdot0 = params.l * ω0 * cos(θ0)

u0_awkward = [x0, xdot0]
w0_polar   = [θ0, ω0]

# -- Setup & Solve ODE Problems -- #
prob_awkward = ODEProblem(pendulum_awkward_x!, u0_awkward, tspan, params)
prob_polar   = ODEProblem(pendulum_polar!,     w0_polar,   tspan, params)

sol_awkward = solve(prob_awkward, Tsit5(), reltol=1e-10, abstol=1e-10)
sol_polar   = solve(prob_polar,   Tsit5(), reltol=1e-10, abstol=1e-10)

# -- Quantitative Evaluation -- #
t_grid = range(tspan[1], tspan[2], length=5000)

x_awkward = [sol_awkward(t)[1] for t in t_grid]
x_exact   = [params.l * sin(sol_polar(t)[1]) for t in t_grid]

abs_errors = abs.(x_awkward .- x_exact)

@printf("--- Numerical Comparison (t = 0s to %.1fs) ---\n", tspan[2])
@printf("Initial Error |x_awk - x_ref|: %.2e m\n", abs_errors[1])
@printf("Max Error     |x_awk - x_ref|: %.2e m\n", maximum(abs_errors))
@printf("Final Error   |x_awk - x_ref|: %.2e m\n", abs_errors[end])

# -- Save Trajectory & Error Plots -- #
output_dir = "Problem_24/figures/"
mkpath(output_dir)

p1 = plot(t_grid, x_exact, 
          label="Polar Reference (l sin θ)", color=:red, lw=1.5,
          xlabel="Time (s)", ylabel="x(t) [m]",
          title="Horizontal Position Trajectory x(t)")
plot!(p1, t_grid, x_awkward, 
      label="Awkward x(t) ODE", color=:blue, linestyle=:dash, lw=1.5)

p2 = plot(t_grid, abs_errors, 
          label="Absolute Error", color=:black, lw=1.5, yscale=:log10,
          xlabel="Time (s)", ylabel="|x_{awk} - x_{ref}| [m]",
          title="Numerical Discrepancy vs Reference")

plt_report = plot(p1, p2, layout=(2, 1), size=(800, 600))
savefig(plt_report, joinpath(output_dir, "awkward_motion_and_error.png"))
@info "Saved trajectory and error plots to $(joinpath(output_dir, "awkward_motion_and_error.png"))"

# -- Save Static Report Snapshot -- #
snapshot_time = 10.0
snapshot_path = joinpath(output_dir, "awkward_pendulum_snapshot.png")
save_snapshot(snapshot_time, sol_awkward, sol_polar, params, snapshot_path)
@info "Saved static frame snapshot to $snapshot_path"

# -- Render Animation Video -- #
@info "Generating animation..."
video_path = joinpath(output_dir, "awkward_pendulum.mp4")
render_animation(sol_awkward, sol_polar, params, video_path, duration=20.0, fps=30)
@info "Saved video to $video_path"