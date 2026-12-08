"""Agent data and simple baseline decisions, without any interface code."""

from dataclasses import dataclass

from environment import Position
from pathfinding import find_path, manhattan, path_cost


AGENT_ORDER = ("john", "t800", "t1000")
NAMES = {"john": "John Connor", "t800": "T-800", "t1000": "T-1000"}


@dataclass
class Agent:
    key: str
    position: Position
    health: int
    max_health: int
    energy: int
    max_energy: int
    attack_damage: int
    state: str = "ready"
    reason: str = "Waiting for the first step"
    distance: int = 0
    damage_taken: int = 0
    attacks: int = 0

    @property
    def alive(self):
        return self.health > 0


@dataclass(frozen=True)
class Observation:
    key: str
    position: Position
    health: int
    energy: int

    @property
    def alive(self):
        return self.health > 0


@dataclass(frozen=True)
class Action:
    kind: str
    state: str
    reason: str
    destination: Position | None = None
    target: str | None = None


def create_agents():
    return {
        "john": Agent("john", (2, 2), 100, 100, 16, 16, 0),
        "t800": Agent("t800", (3, 2), 120, 120, 20, 20, 18),
        "t1000": Agent("t1000", (26, 4), 100, 100, 20, 20, 12),
    }


def move_towards(world, actor, goals, observations, state, reason, avoid_hazards=True):
    # treat other living agents as obstacles while planning this step
    blocked = {other.position for other in observations.values()
               if other.alive and other.key != actor.key}
    routes = [find_path(world, actor.position, goal, avoid_hazards, blocked)
              for goal in goals if goal not in blocked]
    routes = [route for route in routes if route]
    if not routes:
        return Action("rest", "blocked", "No unoccupied route to the destination")
    route = min(routes, key=lambda route: (path_cost(world, route, avoid_hazards), len(route)))
    if len(route) == 1:
        return Action("rest", "guard" if state == "follow" else "wait", "Already in position")
    return Action("move", state, reason, destination=route[1])


def choose_action(world, actor, observations, config):
    # every agent chooses from the same positions before anyone acts
    john = observations["john"]
    guardian = observations["t800"]
    enemy = observations["t1000"]
    if actor.energy < config.move_cost:
        return Action("rest", "recover", "Too little energy to move")

    if actor.key == "john":
        if enemy.alive and manhattan(actor.position, enemy.position) <= config.evade_distance:
            occupied = {other.position for other in observations.values()
                        if other.alive and other.key != actor.key}
            candidates = [cell for cell in world.neighbours(actor.position) if cell not in occupied]
            if candidates:
                # use a simple local retreat as the baseline for later improvements
                best = max(candidates, key=lambda cell: (
                    manhattan(cell, enemy.position),
                    -world.movement_cost(cell),
                    -manhattan(cell, world.safe_zone),
                ))
                if manhattan(best, enemy.position) > manhattan(actor.position, enemy.position):
                    return Action("move", "evade", "Move away from the nearby T-1000", destination=best)
            return Action("rest", "blocked", "No retreat increases distance from the T-1000")
        return move_towards(world, actor, [world.safe_zone], observations,
                            "escape", "Follow a hazard-aware route to safety")

    targets = [enemy] if actor.key == "t800" else [john, guardian]
    for target in targets:
        if target.alive and manhattan(actor.position, target.position) == 1:
            if actor.energy < config.attack_cost:
                return Action("rest", "recover", "Recover enough energy for a melee attack")
            return Action("attack", "engage", f"Attack adjacent {NAMES[target.key]}", target=target.key)

    if actor.key == "t800":
        if enemy.alive and manhattan(enemy.position, john.position) <= config.guard_distance:
            return move_towards(world, actor, world.neighbours(enemy.position), observations,
                                "protect", "Approach the adversary threatening John")
        return move_towards(world, actor, world.neighbours(john.position), observations,
                            "follow", "Stay beside John")
    return move_towards(world, actor, world.neighbours(john.position), observations,
                        "pursue", "Approach John for a melee attack", avoid_hazards=False)
