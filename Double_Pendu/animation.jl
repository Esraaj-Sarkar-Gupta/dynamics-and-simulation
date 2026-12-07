module Animation

using Plots
using Printf

export plot_results, render_double_pendulum_frame, animate_pendulum,
       save_snapshot, plot_comparison

# All plotting routines take a keyword `to_xy` that maps a solution state `u`
# to the Cartesian positions [x₁, y₁, x₂, y₂]. This lets the same code draw
# the Euler–Lagrange solution (state = angles) and the DAE solution (state = Cartesian).

# Remove 2π jumps from an angle series
function unwrap(θ::AbstractVector)
    out = collect(float.(θ))
    for i in 2:length(out)
        out[i] -= 2π * round((out[i] - out[i-1]) / 2π)
    end
    return out
end

function plot_results(sol, params, save_dir::String; to_xy, title="Double Pendulum")
    xy = [to_xy(u) for u in sol.u]
    x1 = [q[1] for q in xy];  y1 = [q[2] for q in xy]
    x2 = [q[3] for q in xy];  y2 = [q[4] for q in xy]

    # Angles from the downward vertical, recovered from the Cartesian positions
    θ1 = unwrap(atan.(x1, -y1))
    θ2 = unwrap(atan.(x2 .- x1, -(y2 .- y1)))

    p_ang = plot(sol.t, θ1,
                 label="θ₁(t)", lw=2, color=:steelblue,
                 xlabel="Time (s)", ylabel="Angle (rad)",
                 title="$title: angles")
    plot!(p_ang, sol.t, θ2, label="θ₂(t)", lw=2, color=:crimson)

    p_path = plot(x1, y1,
                  label="Bob 1", lw=1.5, color=:steelblue,
                  xlabel="x (m)", ylabel="y (m)",
                  aspect_ratio=:equal,
                  title="$title: bob paths")
    plot!(p_path, x2, y2, label="Bob 2", lw=1, color=:crimson)

    p = plot(p_ang, p_path, layout=(1, 2), size=(1100, 450))
    file_path = joinpath(save_dir, "trajectory.png")
    savefig(p, file_path)
    println("Saved trajectory plot to: $file_path")
end

# `xy` = [x₁, y₁, x₂, y₂];  `trail` = optional vector of (x, y) points of bob 2
function render_double_pendulum_frame(xy, t, params; trail=nothing)
    x1, y1, x2, y2 = xy[1], xy[2], xy[3], xy[4]
    lim = 1.1 * (params.l1 + params.l2)

    p = plot(; xlim=(-lim, lim), ylim=(-lim, lim),
             aspect_ratio=:equal, legend=false, grid=false,
             title=@sprintf("Time: %.2f s | Double Pendulum", t))

    if trail !== nothing && length(trail) > 1
        plot!(p, first.(trail), last.(trail), lw=1.5, color=:crimson, alpha=0.5)
    end

    # Rigid rods: pivot → bob 1 → bob 2
    plot!(p, [0.0, x1, x2], [0.0, y1, y2], lw=4, color=:black)
    scatter!(p, [0.0], [0.0], marker=(:square, 8, :gray))
    scatter!(p, [x1], [y1], marker=(:circle, 10, :steelblue))
    scatter!(p, [x2], [y2], marker=(:circle, 10, :crimson))
    return p
end

function animate_pendulum(sol, params, save_dir::String; to_xy, fps=25, trail_len=150,
                          filename="pendulum_animation.gif")
    # `sol` was saved on a uniform grid (saveat), so animate by index
    dt     = sol.t[2] - sol.t[1]
    stride = max(1, round(Int, 1 / (fps * dt)))
    xys    = [to_xy(u) for u in sol.u]

    anim = @animate for k in 1:stride:length(sol.t)
        lo    = max(1, k - trail_len * stride)
        trail = [(xys[j][3], xys[j][4]) for j in lo:stride:k]
        render_double_pendulum_frame(xys[k], sol.t[k], params; trail=trail)
    end

    file_path = joinpath(save_dir, filename)
    gif(anim, file_path, fps=max(1, round(Int, 1 / (stride * dt))))
    println("Saved animation to: $file_path")
end

function save_snapshot(sol, params, save_dir::String; to_xy, t_snap=2.5, trail_len=150)
    k  = argmin(abs.(sol.t .- t_snap))
    xy = [to_xy(sol.u[j]) for j in max(1, k - trail_len):k]
    plt = render_double_pendulum_frame(xy[end], sol.t[k], params;
                                       trail=[(q[3], q[4]) for q in xy])
    filepath = joinpath(save_dir, "pendulum_snapshot.png")
    savefig(plt, filepath)
    println("Saved snapshot frame at t=$(sol.t[k])s to: $filepath")
end

# `cmp` is the NamedTuple returned by System.compare_solutions
function plot_comparison(cmp, save_dir::String)
    s   = 2:length(cmp.t)                  # skip t = 0 (exact zeros break log axes)
    t   = cmp.t[s]
    flr(x) = max.(x[s], 1e-17)

    p_state = plot(t, flr(cmp.pos_err), label="‖Δq‖ (positions)", lw=2,
                   yscale=:log10, xlabel="Time (s)", ylabel="Absolute error",
                   title="Separation: DAE vs Euler–Lagrange", legend=:bottomright)
    plot!(p_state, t, flr(cmp.vel_err), label="‖Δv‖ (velocities)", lw=2)

    p_con = plot(t, flr(cmp.Φ1), label="|Φ₁|", lw=2, yscale=:log10,
                 xlabel="Time (s)", ylabel="Constraint residual",
                 title="Constraint drift (DAE solution)", legend=:bottomright)
    plot!(p_con, t, flr(cmp.Φ2),  label="|Φ₂|", lw=2)
    plot!(p_con, t, flr(cmp.dΦ1), label="|dΦ₁/dt|", lw=2, ls=:dash)
    plot!(p_con, t, flr(cmp.dΦ2), label="|dΦ₂/dt|", lw=2, ls=:dash)

    p_en = plot(t, flr(cmp.dE_lag), label="Euler–Lagrange", lw=2, yscale=:log10,
                xlabel="Time (s)", ylabel="|E(t) − E(0)| / E_ref",
                title="Relative energy drift", legend=:bottomright)
    plot!(p_en, t, flr(cmp.dE_dae), label="DAE", lw=2)

    for (name, p) in (("state_error", p_state),
                      ("constraint_violation", p_con),
                      ("energy_drift", p_en))
        file_path = joinpath(save_dir, "$name.png")
        savefig(p, file_path)
        println("Saved comparison plot to: $file_path")
    end

    p_all = plot(p_state, p_con, p_en, layout=(3, 1), size=(900, 1000))
    file_path = joinpath(save_dir, "comparison.png")
    savefig(p_all, file_path)
    println("Saved combined comparison plot to: $file_path")
end

end # Module
