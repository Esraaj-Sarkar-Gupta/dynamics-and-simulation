# main.jl
using DifferentialEquations
using Plots
using Printf

# Include local modules
include("system.jl")
include("animation.jl")

using .System
using .Animation

function main(; θ0 = (π/3, π/6),        # initial angles [θ₁, θ₂] (rad), released from rest
                T = 30.0,                # final time (s)
                dt = 0.01,               # output grid shared by BOTH solutions (s)
                reltol = 1e-8,
                abstol = 1e-10,
                base_dir = joinpath("Problems", "DoublePendulum", "figures"))

    # Specify and create directories for results
    dir_lag = joinpath(base_dir, "lagrange")
    dir_dae = joinpath(base_dir, "dae")
    dir_cmp = joinpath(base_dir, "comparison")
    foreach(mkpath, (dir_lag, dir_dae, dir_cmp))
    println("Initialized save directories under: $base_dir")

    params = DoublePendulumParams(m1 = 1.0, m2 = 1.0, l1 = 1.0, l2 = 1.0, g = 9.81)

    # Initial conditions. The DAE state is built from the angles so that it is
    # consistent with the constraints (Φ = 0 and Φ̇ = 0 at t = 0).
    u0_lag = [θ0[1], θ0[2], 0.0, 0.0]                  # [θ₁, θ₂, ω₁, ω₂]
    u0_dae = lagrange_to_cartesian(u0_lag, params)     # [x₁, y₁, x₂, y₂, ẋ₁, ẏ₁, ẋ₂, ẏ₂]
    tspan  = (0.0, T)

    # Solve both formulations with the same solver, tolerances and output grid
    println("Solving Euler–Lagrange formulation with Tsit5 ...")
    prob_lag = ODEProblem(double_pendulum!, u0_lag, tspan, params)
    sol_lag  = solve(prob_lag, Tsit5(); reltol, abstol, saveat = dt, maxiters = 10^7)

    println("Solving DAE (acceleration-level) formulation with Tsit5 ...")
    prob_dae = ODEProblem(double_pendulum_dae!, u0_dae, tspan, params)
    sol_dae  = solve(prob_dae, Tsit5(); reltol, abstol, saveat = dt, maxiters = 10^7)

    # Map solution states to Cartesian positions [x₁, y₁, x₂, y₂] for plotting
    xy_lag = u -> lagrange_to_cartesian(u, params)[1:4]
    xy_dae = u -> u[1:4]

    # Exports: Euler–Lagrange
    plot_results(sol_lag, params, dir_lag; to_xy = xy_lag, title = "Euler–Lagrange")
    save_snapshot(sol_lag, params, dir_lag; to_xy = xy_lag, t_snap = 2.5)
    animate_pendulum(sol_lag, params, dir_lag; to_xy = xy_lag, fps = 25)

    # Exports: DAE
    plot_results(sol_dae, params, dir_dae; to_xy = xy_dae, title = "DAE")
    save_snapshot(sol_dae, params, dir_dae; to_xy = xy_dae, t_snap = 2.5)
    animate_pendulum(sol_dae, params, dir_dae; to_xy = xy_dae, fps = 25)

    # Comparison: separation, constraint drift, energy drift
    cmp = compare_solutions(sol_lag, sol_dae, params)
    plot_comparison(cmp, dir_cmp)

    println("\nDrift summary  (θ₀ = $(collect(θ0)), reltol = $reltol, abstol = $abstol)")
    println("  retcodes: Euler–Lagrange = $(sol_lag.retcode), DAE = $(sol_dae.retcode)")
    for frac in (0.25, 0.5, 0.75, 1.0)
        i = clamp(round(Int, frac * (length(cmp.t) - 1)) + 1, 1, length(cmp.t))
        @printf("  t = %5.1f s | ‖Δq‖ = %.2e | |Φ₁| = %.2e | |Φ₂| = %.2e | ΔE/E_ref: EL = %.2e, DAE = %.2e\n",
                cmp.t[i], cmp.pos_err[i], cmp.Φ1[i], cmp.Φ2[i], cmp.dE_lag[i], cmp.dE_dae[i])
    end

    return (; sol_lag, sol_dae, cmp, params)
end

# Execute. Try θ0 = (π/2, π/2) for a strongly chaotic release, or loosen/tighten
# reltol and abstol to see how the drift scales with the integrator tolerance.
results = main(θ0 = (π/3, π/6))
