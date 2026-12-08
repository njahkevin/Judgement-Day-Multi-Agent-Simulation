"""Grid rules shared by the preview and the later simulation."""

from dataclasses import dataclass
from random import Random


Position = tuple[int, int]


@dataclass(frozen=True)
class GridWorld:
    width: int
    height: int
    walls: frozenset[Position]
    hazards: frozenset[Position]
    safe_zone: Position
    hazard_cost: int = 4

    def __post_init__(self):
        # catch invalid maps before anything starts moving
        if type(self.width) is not int or type(self.height) is not int:
            raise ValueError("grid dimensions must be integers")
        object.__setattr__(self, "walls", frozenset(self.walls))
        object.__setattr__(self, "hazards", frozenset(self.hazards))
        if self.width < 20 or self.height < 20:
            raise ValueError("the grid must be at least 20 by 20")
        if type(self.hazard_cost) is not int or self.hazard_cost < 1:
            raise ValueError("hazard cost must be at least 1")
        if any(not self.in_bounds(cell) for cell in self.walls | self.hazards):
            raise ValueError("map cells must stay inside the grid")
        if self.walls & self.hazards:
            raise ValueError("a cell cannot be both a wall and a hazard")
        if not self.is_walkable(self.safe_zone) or self.safe_zone in self.hazards:
            raise ValueError("the safe zone must be open ground")

    def in_bounds(self, position):
        if (not isinstance(position, tuple) or len(position) != 2
                or any(type(value) is not int for value in position)):
            return False
        x, y = position
        return 0 <= x < self.width and 0 <= y < self.height

    def is_walkable(self, position):
        return self.in_bounds(position) and position not in self.walls

    def neighbours(self, position):
        # keep the order fixed so tied routes are repeatable
        if not self.is_walkable(position):
            return []
        x, y = position
        candidates = [(x + 1, y), (x, y + 1), (x - 1, y), (x, y - 1)]
        return [cell for cell in candidates if self.is_walkable(cell)]

    def movement_cost(self, position, avoid_hazards=True):
        if not self.is_walkable(position):
            raise ValueError("cannot move into a blocked cell")
        if avoid_hazards and position in self.hazards:
            return self.hazard_cost
        return 1


def create_world(seed=42):
    # keep the layout fixed and use the seed only for hazard placement
    width = height = 30
    safe_zone = (27, 27)
    walls = {(x, y) for x in range(width) for y in range(height)
             if x in (0, width - 1) or y in (0, height - 1)}
    walls.update((10, y) for y in range(1, 24) if y not in (8, 19))
    walls.update((20, y) for y in range(6, 29) if y not in (14, 25))
    walls.update((x, 16) for x in range(2, 18) if x not in (6, 14))
    reserved = {(2, 2), (3, 2), (26, 4), safe_zone}
    available = [(x, y) for y in range(1, height - 1)
                 for x in range(1, width - 1)
                 if (x, y) not in walls and (x, y) not in reserved]
    hazards = frozenset(Random(seed).sample(available, 45))
    return GridWorld(width, height, frozenset(walls), hazards, safe_zone)
