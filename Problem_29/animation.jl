module Animation

using Plots
using Printf

export plot_results, animate_pendulum, save_snapshot, render_pendulum_frame

function plot_results(sol, save_dir::String)
    p = plot(sol.t, sol[1, :], 
             label="θ(t) (rad)", 
             xlabel="Time (s)", 
             ylabel="Angle (rad)", 
             title="Inverted Pendulum Trajectory", 
             lw=2, 
             color=:purple)
             
    hline!(p, [0.0], label="Vertical", ls=:dash, color=:black)
    
    file_path = joinpath(save_dir, "trajectory.png")
    savefig(p, file_path)
    println("Saved trajectory plot to: $file_path")
end

function render_pendulum_frame(u, params, t)
    theta = u[1]
    
    # Kinematics for Cartesian coordinates
    yb = params.y_b(t)
    xb_bob = params.l * sin(theta)
    yb_bob = yb + params.l * cos(theta)
    
    # Plot rigid rod
    p = plot([0, xb_bob], [yb, yb_bob], 
             lw=4, 
             color=:black,
             xlim=(-params.l*1.2, params.l*1.2), 
             ylim=(-params.l*1.2, params.l*1.2), 
             aspect_ratio=:equal, 
             legend=false, 
             grid=false,
             title=@sprintf("Time: %.2f s | Shaking Base", t))
             
    # Scatter bob and oscillating hinge base
    scatter!(p, [xb_bob], [yb_bob], marker=(:circle, 10, :black))
    scatter!(p, [0], [yb], marker=(:square, 8, :gray))
    
    return p
end

function animate_pendulum(sol, params, save_dir::String; fps=30)
    t_steps = range(sol.t[1], sol.t[end], step=1.0/fps)
    
    anim = @animate for t in t_steps
        render_pendulum_frame(sol(t), params, t)
    end
    
    file_path = joinpath(save_dir, "pendulum_animation.gif")
    gif(anim, file_path, fps=fps)
    println("Saved animation to: $file_path")
end

function save_snapshot(sol, params, save_dir::String; t_snap=2.5)
    plt = render_pendulum_frame(sol(t_snap), params, t_snap)
    filepath = joinpath(save_dir, "pendulum_snapshot.png")
    savefig(plt, filepath)
    println("Saved snapshot frame at t=$(t_snap)s to: $filepath")
end

end # Module