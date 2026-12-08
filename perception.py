"""Range, wall visibility and expiring observations for each agent."""

from dataclasses import asdict, dataclass
from collections.abc import Mapping
from types import MappingProxyType

from agents import Observation
from environment import Position
from pathfinding import manhattan


def line_of_sight(world, start, end):
    # cross the cells touched by the line and block diagonal corner peeking
    if not world.is_walkable(start) or not world.is_walkable(end):
        return False
    x, y = start
    dx, dy = end[0] - x, end[1] - y
    nx, ny = abs(dx), abs(dy)
    sx, sy = (1 if dx > 0 else -1), (1 if dy > 0 else -1)
    ix = iy = 0
    while ix < nx or iy < ny:
        decision = (1 + 2 * ix) * ny - (1 + 2 * iy) * nx
        if decision == 0:
            if not world.is_walkable((x + sx, y)) or not world.is_walkable((x, y + sy)):
                return False
            x, y, ix, iy = x + sx, y + sy, ix + 1, iy + 1
        elif decision < 0:
            x, ix = x + sx, ix + 1
        else:
            y, iy = y + sy, iy + 1
        if not world.is_walkable((x, y)):
            return False
    return True


@dataclass(frozen=True)
class Sighting:
    position: Position
    seen_step: int
    previous_position: Position | None = None
    previous_step: int | None = None


@dataclass(frozen=True)
class Perception:
    step: int
    visible: Mapping[str, Observation]
    memory: Mapping[str, Sighting]

    def record(self):
        return {"step": self.step,
                "visible": {key: asdict(value) for key, value in self.visible.items()},
                "memory": {key: asdict(value) for key, value in self.memory.items()}}


def perceive(world, actor, observations, old_memory, step, config):
    def can_see(position):
        return (manhattan(actor.position, position) <= config.detection_range
                and (not config.line_of_sight or line_of_sight(world, actor.position, position)))

    visible = {key: other for key, other in observations.items()
               if key != actor.key and other.alive and can_see(other.position)}
    memory = {key: sighting for key, sighting in old_memory.items()
              if step - sighting.seen_step <= config.memory_steps}
    for key, sighting in list(memory.items()):
        if key not in visible and can_see(sighting.position):
            del memory[key]
    for key, other in visible.items():
        previous = old_memory.get(key)
        memory[key] = Sighting(other.position, step,
                               previous.position if previous else None,
                               previous.seen_step if previous else None)
    return Perception(step, MappingProxyType(visible), MappingProxyType(memory))


def confidence(sighting, step, memory_steps):
    return max(0, 1 - (step - sighting.seen_step) / (memory_steps + 1))


def predict_position(world, sighting):
    # use only two consecutive sightings to estimate one next step
    old = sighting.previous_position
    if (old is None or sighting.previous_step != sighting.seen_step - 1
            or manhattan(old, sighting.position) != 1):
        return sighting.position
    x, y = sighting.position
    predicted = (x + x - old[0], y + y - old[1])
    return predicted if world.is_walkable(predicted) else sighting.position


def threat_costs(world, sighting, step, config, low_health=False):
    if sighting is None:
        return {}
    weight = config.threat_weight * confidence(sighting, step, config.memory_steps)
    if low_health:
        weight *= 2
    costs = {}
    for y in range(max(0, sighting.position[1] - config.threat_radius),
                   min(world.height, sighting.position[1] + config.threat_radius + 1)):
        for x in range(max(0, sighting.position[0] - config.threat_radius),
                       min(world.width, sighting.position[0] + config.threat_radius + 1)):
            cell = (x, y)
            distance = manhattan(cell, sighting.position)
            if distance <= config.threat_radius and line_of_sight(world, sighting.position, cell):
                costs[cell] = weight * (config.threat_radius + 1 - distance)
    return costs
