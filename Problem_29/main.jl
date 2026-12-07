using DifferentialEquations
using LinearAlgebra
using Printf
using Plots

include(joinpath(@__DIR__, "system.jl"))
include(joinpath(@__DIR__, "animation.jl"))

using .System
using .Animation

function main(; 
    model_type::Symbol  = :rod, 
    formulation::Symbol = :compare, 
    solver::Symbol      = :tsit5,
    dt::Float64         = 1e-4
)
    model_type in (:rod, :point_mass) || error("Choose :rod or :point_mass.")
    formulation in (:ode, :dae, :compare) || error("Choose :ode, :dae, or :compare.")
    dt > 0 || error("dt must be positive.")
    save_dir = joinpath("Problem_29/figures/viva/", string(model_type), string(formulation), string(solver))
    mkpath(save_dir)
    println("--- Running [$model_type] pendulum using [$formulation] formulation with [$solver] solver ---")

    # High frequency Kapitza driving kinematics
    amp_drive   = 0.05
    omega_drive = 60.0 * 2

    y_b_func(t)  = amp_drive * cos(omega_drive * t)
    dy_b_func(t) = -amp_drive * omega_drive * sin(omega_drive * t)
    a_func(t)    = -amp_drive * (omega_drive^2) * cos(omega_drive * t)

    params = PendulumParams(
        m    = 1.0,
        l    = 1.0,
        g    = 9.81,
        a    = a_func,
        y_b  = y_b_func,
        dy_b = dy_b_func
    )

    # Initial conditions
    θ0, ω0 = 0.1, 0.0
    tspan  = (0.0, 10.0)

    # Select ODE / DAE functions and initial state vectors
    ode_func = model_type == :point_mass ? inverted_pendulum! : inverted_pendulum_rod!
    dae_func = model_type == :point_mass ? inverted_pendulum_dae! : inverted_pendulum_rod_dae!

    u0_ode = [θ0, ω0]
    
    u0_dae = if model_type == :point_mass
        x0  = params.l * sin(θ0)
        y0  = params.y_b(0.0) + params.l * cos(θ0)
        vx0 = params.l * ω0 * cos(θ0)
        vy0 = params.dy_b(0.0) - params.l * ω0 * sin(θ0)
        [x0, y0, vx0, vy0]
    else # :rod
        d   = params.l / 2.0
        xc0  = d * sin(θ0)
        yc0  = params.y_b(0.0) + d * cos(θ0)
        vxc0 = d * ω0 * cos(θ0)
        vyc0 = params.dy_b(0.0) - d * ω0 * sin(θ0)
        [xc0, yc0, θ0, vxc0, vyc0, ω0]
    end

    # Select integration algorithm and solver parameters
    alg, solve_kwargs = if solver == :tsit5
        (Tsit5(), (reltol=1e-9, abstol=1e-9))
    elseif solver == :euler
        (Euler(), (dt=dt, adaptive=false))
    else
        error("Invalid solver: $solver. Choose :tsit5 or :euler.")
    end

    # --- Mode 1: Numerical solution of the Lagrangian ODE ---
    if formulation == :ode
        prob = ODEProblem(ode_func, u0_ode, tspan, params)
        sol  = solve(prob, alg; solve_kwargs...)

        plot_results(sol, save_dir)
        save_snapshot(sol, params, save_dir, t_snap=2.5)
        animate_pendulum(sol, params, save_dir, fps=30)

    # --- Mode 2: Cartesian DAE Only ---
    elseif formulation == :dae
        prob = ODEProblem(dae_func, u0_dae, tspan, params)
        sol  = solve(prob, alg; solve_kwargs...)

        t_grid = range(tspan[1], tspan[2], length=1000)
        θ_dae = model_type == :point_mass ? 
            [atan(sol(t)[1], sol(t)[2] - params.y_b(t)) for t in t_grid] : 
            [sol(t)[3] for t in t_grid]

        p = plot(t_grid, θ_dae, label="θ(t) (DAE)", color=:black, lw=2,
                 xlabel="Time (s)", ylabel="Angle (rad)", title="DAE Solution ($solver)")
        hline!(p, [0.0], label="Vertical", ls=:dash, color=:gray)
        savefig(p, joinpath(save_dir, "trajectory_dae.png"))

    # --- Mode 3: Quantitative Comparison (Both) ---
    elseif formulation == :compare
        prob_ode = ODEProblem(ode_func, u0_ode, tspan, params)
        prob_dae = ODEProblem(dae_func, u0_dae, tspan, params)

        # The Lagrangian equation is exact for this model; its trajectory is
        # numerical. Use a separate, tightly converged reference, independent
        # of the selected Cartesian solver and dt.
        drive_period = 2π / omega_drive
        sol_ref = solve(prob_ode, Vern9(); reltol=1e-12, abstol=1e-13,
                        dtmax=drive_period/100)
        sol_ref_check = solve(prob_ode, Vern9(); reltol=2e-13, abstol=2e-14,
                              dtmax=drive_period/200)
        sol_dae = solve(prob_dae, alg; solve_kwargs...)

        for (name, sol) in (("reference", sol_ref),
                            ("refinement check", sol_ref_check),
                            ("Cartesian", sol_dae))
            # Refuse to extrapolate a failed or incomplete integration.
            string(sol.retcode) in ("Success", "ReturnCode.Success") ||
                error("$name solve failed: $(sol.retcode)")
            sol.t[end] >= tspan[2] || error("$name solve ended early.")
        end

        t_grid = collect(range(tspan[1], tspan[2], length=2000))
        θ_ref = [sol_ref(t)[1] for t in t_grid]
        θ_check = [sol_ref_check(t)[1] for t in t_grid]
        states = [sol_dae(t) for t in t_grid]
        all(u -> all(isfinite, u), states) || error("Nonfinite Cartesian state.")

        θ_dae = if model_type == :point_mass
            # atan(x, y) measures angle from the upward vertical.
            # Unwrap to avoid spurious 2π jumps when the bob rotates.
            raw = [atan(u[1], u[2] - params.y_b(t))
                   for (u, t) in zip(states, t_grid)]
            unwrapped = copy(raw)
            for i in 2:length(raw)
                unwrapped[i] = unwrapped[i-1] +
                    atan(sin(raw[i]-raw[i-1]), cos(raw[i]-raw[i-1]))
            end
            unwrapped
        else
            [u[3] for u in states]
        end

        abs_error = abs.(θ_ref .- θ_dae)
        reference_change = maximum(abs.(θ_ref .- θ_check))
        d = model_type == :point_mass ? params.l : params.l/2
        position_error = [hypot(u[1] - d*sin(θ),
                               u[2] - params.y_b(t) - d*cos(θ))
                          for (u, t, θ) in zip(states, t_grid, θ_ref)]
        constraint_error = if model_type == :point_mass
            [abs(hypot(u[1], u[2]-params.y_b(t))-params.l)
             for (u, t) in zip(states, t_grid)]
        else
            [hypot(u[1]-d*sin(u[3]),
                   u[2]-params.y_b(t)-d*cos(u[3]))
             for (u, t) in zip(states, t_grid)]
        end

        @printf("Cartesian solver: %s\n", string(solver))
        solver == :euler && @printf("Fixed Euler dt: %.1e s\n", dt)
        @printf("Reference refinement discrepancy: %.3e rad\n", reference_change)
        @printf("Max angular error vs reference: %.3e rad\n", maximum(abs_error))
        @printf("Final angular error: %.3e rad\n", abs_error[end])
        @printf("Max Cartesian position error: %.3e m\n", maximum(position_error))
        @printf("Max position constraint drift: %.3e m\n", maximum(constraint_error))
        reference_change > 1e-9 &&
            @warn "Reference refinement discrepancy exceeds 1e-9 rad; tighten the reference."
        # Keep raw errors for reporting; floor only the log-plot values.
        plot_floor = 1e-16
        p1 = plot(t_grid, θ_ref, label="Lagrangian numerical reference",
                  color=:purple, lw=2, xlabel="Time (s)", ylabel="θ (rad)",
                  title="Trajectory comparison ($solver)")
        plot!(p1, t_grid, θ_dae, label="Cartesian acceleration formulation",
              color=:black, ls=:dash, lw=1.5)
        p2 = plot(t_grid, max.(abs_error, plot_floor),
                  label="Angular error (plot floor 1e-16)", color=:red,
                  yscale=:log10, xlabel="Time (s)", ylabel="Angular error (rad)",
                  title="Error against independent reference")
        p3 = plot(t_grid, max.(position_error, plot_floor),
                  label="Position error vs reference", yscale=:log10,
                  xlabel="Time (s)", ylabel="Error (m)",
                  title="Position error and constraint drift")
        plot!(p3, t_grid, max.(constraint_error, plot_floor),
              label="Position constraint drift", ls=:dash)
        plt_comp = plot(p1, p2, p3, layout=(3, 1), size=(950, 950))
        comparison_path = joinpath(save_dir, "ode_vs_dae_comparison.png")
        savefig(plt_comp, comparison_path)
        println("Saved comparison plot to: ", comparison_path)

        open(joinpath(save_dir, "comparison_metrics.csv"), "w") do io
            println(io, "time_s,theta_reference_rad,theta_cartesian_rad,angular_error_rad,position_error_m,constraint_drift_m")
            for i in eachindex(t_grid)
                println(io, join((t_grid[i], θ_ref[i], θ_dae[i], abs_error[i],
                                  position_error[i], constraint_error[i]), ","))
            end
        end
        return (reference=sol_ref, cartesian=sol_dae,
                reference_change=reference_change,
                angular_error=abs_error, position_error=position_error,
                constraint_drift=constraint_error)

    else
        error("Invalid formulation: $formulation. Choose :ode, :dae, or :compare.")
    end
end

# Default drift experiment: compare fixed-step Euler to the independent reference.
# Include this file without automatically running the experiment.
main(model_type=:rod, formulation=:ode, solver=:euler, dt=1e-2)

# Run high-accuracy baseline using Tsit5 adaptive integrator
# main(model_type = :rod, formulation = :compare, solver = :tsit5)