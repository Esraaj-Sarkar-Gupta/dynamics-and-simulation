# ===== Plotting and GIFs (all visualization stays in this module) ===== #

module Animations

using Plots
using LinearAlgebra
using ..System: RigidBodyParams, rotation_matrix, body_directions,
                contact_positions, kinetic_energy, analytic_two_skate_state,
                constraint_error

export create_trajectory_plot, save_snapshot, create_animation,
       create_energy_plot, create_analytic_comparison_plot,
       create_state_plot, create_constraint_plot

function plot_bounds(sol, p)
    xy = Vector{Vector{Float64}}()
    for u in sol.u
        push!(xy, collect(u[1:2]))
        append!(xy, contact_positions(u, p))
    end
    xs = first.(xy)
    ys = last.(xy)
    xmin, xmax = extrema(xs)
    ymin, ymax = extrema(ys)
    width = max(xmax-xmin, 2.0)
    height = max(ymax-ymin, 2.0)
    margin = 0.15*max(width,height) + 0.6
    return (xmin-margin, xmax+margin), (ymin-margin, ymax+margin)
end

function draw_body!(plt, u, p)
    rG = u[1:2]
    R = rotation_matrix(u[3])
    maxx = max(0.6, maximum(abs(s.r[1]) for s in p.skates)+0.25)
    maxy = max(0.4, maximum(abs(s.r[2]) for s in p.skates)+0.25)
    corners = [[-maxx,-maxy], [maxx,-maxy], [maxx,maxy],
               [-maxx,maxy], [-maxx,-maxy]]
    xy = [rG + R*c for c in corners]
    plot!(plt, first.(xy), last.(xy); color=:black, lw=1.7, label="Rigid body")
    scatter!(plt, [rG[1]], [rG[2]]; color=:black, markersize=5, label="G")

    for (i, skate) in enumerate(p.skates)
        rs = rG + R*skate.r
        t, _ = body_directions(skate)
        tw = R*t
        d = 0.22
        edge1 = rs-d*tw
        edge2 = rs+d*tw
        color = i == 1 ? :red : :green
        plot!(plt, [edge1[1],edge2[1]], [edge1[2],edge2[2]];
              color=color, lw=5, label="Skate $i")
        scatter!(plt,[rs[1]],[rs[2]]; color=color, markersize=3, label="")
    end
    return plt
end

function frame_plot(sol, p, idx, limits; title_prefix="Skate motion")
    xlim, ylim = limits
    plt = plot(; xlims=xlim, ylims=ylim, aspect_ratio=:equal,
                xlabel="x (m)", ylabel="y (m)", grid=true,
                title="$title_prefix (t=$(round(sol.t[idx], digits=2)) s)",
                legend=:topright, size=(900,650))
    plot!(plt, [u[1] for u in sol.u[1:idx]],
               [u[2] for u in sol.u[1:idx]];
          color=:blue, lw=1.8, alpha=0.7, label="G trajectory")
    for j in eachindex(p.skates)
        contact_track = [contact_positions(u,p)[j] for u in sol.u[1:idx]]
        plot!(plt, first.(contact_track), last.(contact_track);
              color=j == 1 ? :red : :green,
              alpha=0.45, lw=1.1, label="Skate $j trajectory")
    end
    draw_body!(plt, sol.u[idx], p)
    return plt
end

function create_trajectory_plot(sol, p::RigidBodyParams, output_dir::String;
                                filename="trajectories.png")
    mkpath(output_dir)
    limits = plot_bounds(sol,p)
    plt = frame_plot(sol,p,length(sol.t),limits; title_prefix="Full trajectories")
    path = joinpath(output_dir,filename)
    savefig(plt,path)
    println("Saved: ", path)
    return path
end

function save_snapshot(sol, p::RigidBodyParams, output_dir::String;
                       frame_idx=nothing, filename="report_snapshot.png")
    mkpath(output_dir)
    idx = isnothing(frame_idx) ? max(1, div(length(sol.t),2)) :
          clamp(frame_idx,1,length(sol.t))
    plt = frame_plot(sol,p,idx,plot_bounds(sol,p); title_prefix="Snapshot")
    path = joinpath(output_dir,filename)
    savefig(plt,path)
    println("Saved: ", path)
    return path
end

function create_animation(sol, p::RigidBodyParams, output_dir::String;
                          filename="skates.gif", fps=25, frame_step=3)
    mkpath(output_dir)
    limits = plot_bounds(sol,p)
    anim = @animate for idx in 1:frame_step:length(sol.t)
        frame_plot(sol,p,idx,limits)
    end
    path = joinpath(output_dir,filename)
    gif(anim,path; fps=fps)
    println("Saved: ", path)
    return path
end

function create_energy_plot(sol, p::RigidBodyParams, output_dir::String;
                            filename="energy_conservation.png")
    mkpath(output_dir)
    E = [kinetic_energy(u,p) for u in sol.u]
    E0 = E[1]
    rel = (E .- E0) ./ max(E0,eps())
    plt = plot(sol.t,rel; xlabel="t (s)",ylabel="(T-T0)/T0",
               title="Kinetic energy conservation", lw=2, label="Energy drift")
    path = joinpath(output_dir,filename)
    savefig(plt,path)
    println("Saved: ", path)
    return path
end

function create_analytic_comparison_plot(sol, p::RigidBodyParams,
                                         output_dir::String;
                                         filename="analytic_vs_numerical.png")
    length(p.skates)==2 || throw(ArgumentError("Analytic comparison is for two skates"))
    mkpath(output_dir)
    exact = [analytic_two_skate_state(sol.u[1],p,t-sol.t[1]) for t in sol.t]
    plt = plot([u[1] for u in sol.u],[u[2] for u in sol.u];
               label="Numerical DAE",lw=2.5, color=:blue,
               aspect_ratio=:equal, xlabel="x (m)",ylabel="y (m)",
               title="Two skates: DAE vs elementary geometry")
    plot!(plt,[u[1] for u in exact],[u[2] for u in exact];
          label="Exact geometry",lw=1.5, color=:orange, ls=:dash)
    path = joinpath(output_dir,filename)
    savefig(plt,path)
    println("Saved: ", path)
    return path
end

"""Angular position and angular velocity as functions of time."""
function create_state_plot(sol, p::RigidBodyParams, output_dir::String;
                           filename="angles_plot.png")
    mkpath(output_dir)
    a = plot(sol.t, [u[3] for u in sol.u];
             xlabel="t (s)",ylabel="theta (rad)",
             lw=2,label="theta",title="Body orientation")
    b = plot(sol.t, [u[6] for u in sol.u];
             xlabel="t (s)",ylabel="omega (rad/s)",
             lw=2,label="omega",title="Angular velocity")
    plt = plot(a,b; layout=(2,1),size=(900,650))
    path = joinpath(output_dir,filename)
    savefig(plt,path)
    println("Saved: ",path)
    return path
end

"""A(q)*qdot is zero for an ideal skate; plot its numerical norm."""
function create_constraint_plot(sol, p::RigidBodyParams, output_dir::String;
                                filename="constraint_residual.png")
    mkpath(output_dir)
    errs = [constraint_error(u,p) for u in sol.u]
    plt = plot(sol.t,errs; xlabel="t (s)",
               ylabel="norm(A(q) * qdot)",
               title="Skate lateral-velocity constraint residual",
               lw=2,label="Constraint residual")
    path = joinpath(output_dir,filename)
    savefig(plt,path)
    println("Saved: ",path)
    return path
end

end # module Animations
