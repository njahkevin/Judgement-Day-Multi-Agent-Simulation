"""Fixed map families with reproducible terrain and starting positions."""

from random import Random

from agents import create_agents
from environment import GridWorld
from simulation import Simulation


SCENARIOS = ("standard", "open", "corridors")


def create_scenario(name, seed=42, config=None):
    if name not in SCENARIOS:
        raise ValueError(f"unknown scenario: {name}")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if name == "standard":
        return Simulation(seed, config)
    random = Random(seed)
    width = height = 30
    walls = {(x, y) for y in range(height) for x in range(width)
             if x in (0, width - 1) or y in (0, height - 1)}
    if name == "open":
        regions = ((range(3, 6), range(13, 16)), (range(2, 5), range(16, 19)),
                   (range(10, 13), range(12, 17)))
        safe_zone = (27, 14)
    else:
        walls.update((12, y) for y in range(1, 29) if y not in (5, 24))
        walls.update((x, 15) for x in range(1, 29) if x not in (6, 18, 25))
        walls.update((22, y) for y in range(2, 26) if y not in (9, 20))
        regions = ((range(2, 5), range(2, 5)), (range(2, 5), range(5, 8)),
                   (range(15, 19), range(4, 7)))
        safe_zone = (27, 27)
    agents = create_agents()
    for key, (xs, ys) in zip(agents, regions):
        agents[key].position = (random.choice(xs), random.choice(ys))
    reserved = {agent.position for agent in agents.values()} | {safe_zone}
    available = [(x, y) for y in range(1, height - 1) for x in range(1, width - 1)
                 if (x, y) not in walls and (x, y) not in reserved]
    hazards = frozenset(random.sample(available, 45))
    world = GridWorld(width, height, frozenset(walls), hazards, safe_zone)
    return Simulation(seed, config, world, agents)
