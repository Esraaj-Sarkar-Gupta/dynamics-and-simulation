# ===== Two Skates Dynamics Pipeline ===== #
# One skate first, then two skates (intersecting or parallel normal lines).
# Run with: julia main.jl
# Save plots without opening an interactive GR window (Ubuntu/headless).
ENV["GKSwstype"] = get(ENV,"GKSwstype","100")

include("system.jl")
include("symbolic.jl")
include("animations.jl")

using .System
using .AnalyticChecks
using .Animations
using LinearAlgebra

function run_case(name, p, u0; tspan=(0.0, 8.0), make_gif=true)
    validate_hand_derived_system(p)
    output_dir = joinpath(@__DIR__, "figures", name)
    mkpath(output_dir)
    println("\n================== $name ==================")
    println("Output Directory: ", output_dir)
    println("Initial velocity constraint: ",
            construct_constraint_matrix(u0[3],p)*u0[4:6])

    println("[1/7] Integrating constrained Newton--Euler DAEs...")
    sol = solve_skate_system(u0, tspan, p; saveat=0.025)
    println("      Saved $(length(sol.t)) time steps.")

    max_c = maximum(constraint_error(u,p) for u in sol.u)
    max_E = energy_error(sol,p)
    println("      max ||A(q)qdot||    = $max_c")
    println("      max rel. energy drift = $max_E")

    println("[2/7] Generating trajectory plot...")
    create_trajectory_plot(sol,p,output_dir)
    println("[3/7] Generating snapshot...")
    save_snapshot(sol,p,output_dir)
    println("[4/7] Generating energy diagnostic...")
    create_energy_plot(sol,p,output_dir)
    println("[5/7] Generating angular-state plot...")
    create_state_plot(sol,p,output_dir)
    println("[6/7] Generating skate-constraint residual plot...")
    create_constraint_plot(sol,p,output_dir)

    if length(p.skates)==2
        mode, center = skate_geometry(p)
        println("      Exact motion: ", mode)
        if mode == :rotation
            println("      Body-frame center of rotation: ", center)
        end
        err = maximum(norm(u - analytic_two_skate_state(u0,p,t-tspan[1]))
                      for (u,t) in zip(sol.u,sol.t))
        println("      Max state error vs exact geometry: $err")
        create_analytic_comparison_plot(sol,p,output_dir)
    end

    if make_gif
        println("[7/7] Generating GIF...")
        create_animation(sol,p,output_dir; fps=25, frame_step=3)
    else
        println("[7/7] GIF disabled.")
    end
    return sol
end

function main(; make_gifs=true)
    #print_equation_summary()

    # Part (a): One skate, with generic body offset and orientation.
    p1 = RigidBodyParams(
        m=1.2, IG=0.28,
        skates=[Skate(0.40, 0.15, 0.55)]
    )
    u1 = one_skate_initial_state(p1;
             x=0.0,y=0.0,theta=0.0, forward_speed=1.0, omega=0.5)
    sol1 = run_case("one_skate",p1,u1;
                    tspan=(0.0,8.0),make_gif=make_gifs)

    # Parts (b)-(d): Generic two-skate geometry, intersecting normal lines.
    p2 = RigidBodyParams(
        m=1.2, IG=0.28,
        skates=[Skate(0.60,0.25,0.50),
                Skate(0.60,0.25,0.50)]
    )
    u2 = two_skate_initial_state(p2;
            x=0.0,y=0.0,theta=0.2,omega=0.75)
    sol2 = run_case("two_skates_rotation",p2,u2;
                    tspan=(0.0,8.0),make_gif=make_gifs)

    """
    # Additional allowed case: two parallel skate normal lines that are DISTINCT.
    p3 = RigidBodyParams(
        m=1.2, IG=0.28,
        skates=[Skate(-0.70,-0.20,0.20),
                Skate( 0.70, 0.30,0.20)]
    )
    u3 = two_skate_initial_state(p3;
            x=0.0,y=0.0,theta=0.2,speed=0.9)
    sol3 = run_case("two_skates_translation",p3,u3;
                    tspan=(0.0,6.0),make_gif=make_gifs)

    println("\nAll outputs written to: ", joinpath(@__DIR__,"figures"))
    """
    return sol1,sol2#,sol3
end

if true
    main()
end
