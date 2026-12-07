# Gemini 3.6
module AwkwardPendulumAnimation

using Plots
using Printf

export render_pendulum_frame, save_snapshot, render_animation

function render_pendulum_frame(t, sol_awkward, sol_polar, params, x_circle, y_circle)
    # 1. Awkward ODE state
    x_a = sol_awkward(t)[1]
    y_a = sqrt(params.l^2 - x_a^2) # Hanging pendulum convention (y > 0)
    
    # 2. Polar reference state
    θ_p = sol_polar(t)[1]
    x_p = params.l * sin(θ_p)
    y_p = params.l * cos(θ_p)
    
    plt = plot(x_circle, y_circle, 
               seriestype = :path, 
               linestyle  = :dash, 
               color      = :gray, 
               alpha      = 0.6, 
               label      = "Constraint Circle (l = $(params.l)m)",
               aspect_ratio = :equal,
               yflip      = true, # Flips Y-axis so positive y points downwards
               xlims      = (-1.4 * params.l, 1.4 * params.l),
               ylims      = (-1.4 * params.l, 1.4 * params.l),
               xlabel     = "x (m)", 
               ylabel     = "y (m)",
               legend     = :topright)

    # Polar reference bob (Red)
    plot!(plt, [0, x_p], [0, y_p], color = :red, lw = 1.5, alpha = 0.5, label = "")
    scatter!(plt, [x_p], [y_p], color = :red, markersize = 6, label = "Polar Reference")

    # Awkward ODE bob (Blue)
    plot!(plt, [0, x_a], [0, y_a], color = :blue, lw = 2, label = "")
    scatter!(plt, [x_a], [y_a], color = :blue, markersize = 8, label = "Awkward x(t) ODE")

    diff_x = abs(x_a - x_p)
    title!(plt, @sprintf("t = %5.1fs | |x_{awk} - x_{ref}| = %.2e m", t, diff_x))
    return plt
end

function save_snapshot(t_snap, sol_awkward, sol_polar, params, output_path)
    θ_circle = range(0, 2π, length=200)
    x_circle = params.l .* sin.(θ_circle)
    y_circle = params.l .* cos.(θ_circle)
    
    plt = render_pendulum_frame(t_snap, sol_awkward, sol_polar, params, x_circle, y_circle)
    savefig(plt, output_path)
end

function render_animation(sol_awkward, sol_polar, params, video_path; duration=20.0, fps=30)
    θ_circle = range(0, 2π, length=200)
    x_circle = params.l .* sin.(θ_circle)
    y_circle = params.l .* cos.(θ_circle)
    
    t_anim = range(0.0, duration, step=1.0/fps)
    
    anim = @animate for t in t_anim
        render_pendulum_frame(t, sol_awkward, sol_polar, params, x_circle, y_circle)
    end
    
    mp4(anim, video_path, fps=fps)
end

end # module