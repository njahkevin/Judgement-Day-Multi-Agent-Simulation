"""Tkinter views that display the separate navigation and simulation code."""

from pathfinding import find_path, path_cost


def show_preview(world, start=(2, 2)):
    # import tkinter here so headless runs never need a display
    import tkinter as tk

    cell_size = 22
    root = tk.Tk()
    root.title("Terminator 2 - stage one navigation")
    root.resizable(False, False)
    status = tk.StringVar()
    use_hazards = tk.BooleanVar(value=True)
    destination = world.safe_zone

    canvas = tk.Canvas(root, width=world.width * cell_size,
                       height=world.height * cell_size, highlightthickness=0)
    canvas.pack(padx=12, pady=12)

    def draw():
        canvas.delete("all")
        route = find_path(world, start, destination, use_hazards.get())
        for y in range(world.height):
            for x in range(world.width):
                cell = (x, y)
                colour = "#edf1f5"
                if cell in world.walls:
                    colour = "#303d4c"
                elif cell in world.hazards:
                    colour = "#f3b44f"
                elif cell == world.safe_zone:
                    colour = "#55bb8a"
                canvas.create_rectangle(x * cell_size, y * cell_size,
                                        (x + 1) * cell_size, (y + 1) * cell_size,
                                        fill=colour, outline="#d1d7df")
        if len(route) > 1:
            points = [coordinate for x, y in route
                      for coordinate in ((x + 0.5) * cell_size, (y + 0.5) * cell_size)]
            canvas.create_line(*points, fill="#346ac4", width=3)
        for cell, label, colour in [(start, "S", "#203d74"),
                                    (destination, "G", "#b62543")]:
            x, y = cell
            canvas.create_oval(x * cell_size + 2, y * cell_size + 2,
                               (x + 1) * cell_size - 2, (y + 1) * cell_size - 2,
                               fill=colour, outline="")
            canvas.create_text((x + 0.5) * cell_size, (y + 0.5) * cell_size,
                               text=label, fill="white")
        if route:
            hazard_steps = sum(cell in world.hazards for cell in route[1:])
            status.set(f"Goal {destination} | moves {len(route) - 1} | "
                       f"cost {path_cost(world, route, use_hazards.get())} | "
                       f"hazard entries {hazard_steps}")
        else:
            status.set(f"No route to {destination}")

    def select_goal(event):
        nonlocal destination
        cell = (event.x // cell_size, event.y // cell_size)
        if world.is_walkable(cell):
            destination = cell
            draw()

    def reset_goal():
        nonlocal destination
        destination = world.safe_zone
        draw()

    canvas.bind("<Button-1>", select_goal)
    tk.Label(root, text="Click open ground to set a goal. S = start, G = goal.").pack()
    tk.Label(root, text="Dark = walls   Orange = hazards   Green = safe zone").pack()
    tk.Checkbutton(root, text="Use hazard costs", variable=use_hazards, command=draw).pack()
    tk.Button(root, text="Reset goal to safe zone", command=reset_goal).pack(pady=4)
    tk.Label(root, textvariable=status).pack(pady=(4, 12))
    draw()
    root.mainloop()


def show_simulation(seed=42, config=None):
    import tkinter as tk
    from dataclasses import replace
    from agents import NAMES
    from simulation import Simulation

    simulation = Simulation(seed, config)
    root = tk.Tk()
    root.title("Terminator 2 - autonomous simulation")
    root.resizable(False, False)
    canvas = tk.Canvas(root, width=660, height=660, highlightthickness=0)
    canvas.grid(row=0, column=0, rowspan=4, padx=12, pady=12)
    sidebar = tk.Frame(root, width=300)
    sidebar.grid(row=0, column=1, sticky="n", padx=(0, 12), pady=12)
    status = tk.StringVar()
    agents_text = tk.StringVar()
    seed_text = tk.StringVar(value=str(seed))
    policy = tk.StringVar(value=simulation.config.policy)
    speed = tk.IntVar(value=5)
    running = False
    timer = None

    def draw():
        canvas.delete("all")
        world = simulation.world
        size = 660 / world.width
        for y in range(world.height):
            for x in range(world.width):
                cell = (x, y)
                colour = "#303d4c" if cell in world.walls else "#f3b44f" if cell in world.hazards else "#55bb8a" if cell == world.safe_zone else "#edf1f5"
                canvas.create_rectangle(x * size, y * size, (x + 1) * size, (y + 1) * size,
                                        fill=colour, outline="#d1d7df")
        for key, agent in simulation.agents.items():
            if not agent.alive:
                continue
            x, y = agent.position
            colour = {"john": "#37824a", "t800": "#346ac4", "t1000": "#b62543"}[key]
            canvas.create_oval(x * size + 2, y * size + 2, (x + 1) * size - 2, (y + 1) * size - 2,
                               fill=colour, outline="")
            canvas.create_text((x + .5) * size, (y + .5) * size, text={"john": "J", "t800": "8", "t1000": "T"}[key], fill="white")
        ending = simulation.outcome.replace("_", " ") if simulation.outcome else "running" if running else "paused"
        status.set(f"Step {simulation.step_count}/{simulation.config.max_steps} | {ending}")
        agents_text.set("\n\n".join(
            f"{NAMES[key]} | {agent.state}\nHP {agent.health}/{agent.max_health} | energy {agent.energy}/{agent.max_energy}\n{agent.reason}"
            for key, agent in simulation.agents.items()))
        run_button.config(text="Pause" if running else "Run", state="disabled" if simulation.outcome else "normal")
        step_button.config(state="disabled" if running or simulation.outcome else "normal")

    def stop():
        nonlocal running, timer
        running = False
        if timer is not None:
            root.after_cancel(timer)
            timer = None

    def advance():
        nonlocal timer
        timer = None
        simulation.step()
        if simulation.outcome:
            stop()
        draw()
        if running:
            timer = root.after(max(1, 1000 // speed.get()), advance)

    def toggle():
        nonlocal running
        if running:
            stop()
            draw()
        else:
            running = True
            advance()

    def reset():
        nonlocal simulation
        stop()
        try:
            new_seed = int(seed_text.get())
        except ValueError:
            status.set("Enter a whole-number seed")
            return
        simulation = Simulation(new_seed, replace(simulation.config, policy=policy.get()))
        draw()

    def close():
        stop()
        root.destroy()

    tk.Label(sidebar, text="Autonomous baseline", font=("Arial", 16, "bold")).pack(pady=(0, 12))
    tk.Label(sidebar, textvariable=status).pack(pady=6)
    buttons = tk.Frame(sidebar)
    buttons.pack(pady=8)
    run_button = tk.Button(buttons, text="Run", command=toggle)
    run_button.pack(side="left", padx=3)
    step_button = tk.Button(buttons, text="Step", command=advance)
    step_button.pack(side="left", padx=3)
    tk.Button(buttons, text="Reset", command=reset).pack(side="left", padx=3)
    tk.Label(sidebar, text="Map seed").pack()
    tk.Entry(sidebar, textvariable=seed_text, width=16).pack(pady=4)
    tk.Label(sidebar, text="Strategy (apply with Reset)").pack()
    tk.OptionMenu(sidebar, policy, "advanced", "baseline").pack(pady=4)
    tk.Scale(sidebar, from_=1, to=20, orient="horizontal", variable=speed, label="Steps per second").pack(pady=8)
    tk.Label(sidebar, textvariable=agents_text, justify="left", wraplength=285).pack(pady=12)
    tk.Label(sidebar, text="J = John | 8 = T-800 | T = T-1000\nOrange = hazard | Green = safety\nMap shows the full observer view", justify="left").pack(pady=10)
    root.protocol("WM_DELETE_WINDOW", close)
    draw()
    root.mainloop()
