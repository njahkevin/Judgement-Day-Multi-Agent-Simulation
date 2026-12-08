"""Run the simulation, a local preview or the retained navigation comparison."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from baseline import direct_path
from environment import create_world
from pathfinding import find_path, path_cost


def navigation_comparison(seed):
    world = create_world(seed)
    start = (2, 2)
    routes = {
        "direct_movement": direct_path(world, start, world.safe_zone),
        "astar_shortest": find_path(world, start, world.safe_zone, False),
        "astar_hazard_aware": find_path(world, start, world.safe_zone, True),
    }
    results = {}
    for name, route in routes.items():
        results[name] = {
            "reached_goal": bool(route) and route[-1] == world.safe_zone,
            "moves": max(0, len(route) - 1),
            "hazard_entries": sum(cell in world.hazards for cell in route[1:]),
            "terrain_cost": path_cost(world, route),
            "path": route,
        }
    return {
        "stage": 1,
        "seed": seed,
        "grid": [world.width, world.height],
        "start": start,
        "goal": world.safe_zone,
        "hazard_cost": world.hazard_cost,
        "python_version": sys.version.split()[0],
        "source_sha256": {
            name: hashlib.sha256((Path(__file__).resolve().parent / name).read_bytes()).hexdigest()
            for name in ["environment.py", "pathfinding.py", "baseline.py", "main.py"]
        },
        "scope": "fixed-map navigation only; no autonomous agent outcomes",
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description="Terminator 2 autonomous simulation")
    parser.add_argument("--seed", type=int, default=42)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--headless", action="store_true", help="run the simulation without a window")
    mode.add_argument("--preview", action="store_true", help="open the stage one map preview")
    mode.add_argument("--navigation", action="store_true", help="print the stage one navigation comparison")
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--policy", choices=("baseline", "advanced"), default="advanced")
    parser.add_argument("--guardian", choices=("reactive", "intercept"), default="intercept")
    parser.add_argument("--routing", choices=("terrain", "threat_aware"), default="threat_aware")
    parser.add_argument("--detection-range", type=int, default=8)
    parser.add_argument("--memory-steps", type=int, default=6)
    parser.add_argument("--no-line-of-sight", action="store_true")
    parser.add_argument("--save-evidence", action="store_true", help="save a complete run and exit")
    args = parser.parse_args()

    if args.save_evidence and args.preview:
        parser.error("--save-evidence runs without a window; use --headless or --navigation")
    if args.navigation:
        evidence = navigation_comparison(args.seed)
        print(json.dumps(evidence, indent=2))
        if args.save_evidence:
            output = Path(__file__).resolve().parent / "results" / f"navigation_seed{args.seed}.json"
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
            print(f"Saved {output}")
        return

    from simulation import Simulation, SimulationConfig
    try:
        config = SimulationConfig(max_steps=args.max_steps, policy=args.policy,
                                  guardian_strategy=args.guardian, route_strategy=args.routing,
                                  detection_range=args.detection_range, memory_steps=args.memory_steps,
                                  line_of_sight=not args.no_line_of_sight)
    except ValueError as error:
        parser.error(str(error))

    if args.headless or args.save_evidence:
        simulation = Simulation(args.seed, config)
        print(json.dumps(simulation.run(), indent=2))
        if args.save_evidence:
            evidence = simulation_evidence(simulation)
            output = Path(__file__).resolve().parent / "results" / f"{args.policy}_seed{args.seed}.json"
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
            print(f"Saved {output}")
        return

    from interface import show_preview, show_simulation
    try:
        if args.preview:
            show_preview(create_world(args.seed))
        else:
            show_simulation(args.seed, config)
    except ImportError as error:
        parser.exit(1, f"The desktop view needs Tkinter: {error}\nUse --headless to run without a window.\n")


def simulation_evidence(simulation):
    source = Path(__file__).resolve().parent
    return {
        "stage": 4,
        "scope": ("baseline autonomous agents with full position information" if simulation.config.policy == "baseline"
                  else "limited perception, expiring memory, guardian choices and threat-aware navigation"),
        "python_version": sys.version.split()[0],
        "source_sha256": {name: hashlib.sha256((source / name).read_bytes()).hexdigest()
                          for name in ["environment.py", "pathfinding.py", "agents.py", "perception.py", "decisions.py", "simulation.py", "main.py"]},
        "world": simulation.display_state()["world"],
        "summary": simulation.summary(),
        "history": simulation.history,
        "decisions": simulation.decisions,
        "events": simulation.events,
    }


if __name__ == "__main__":
    main()
