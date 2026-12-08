"""A* using four-direction movement and a Manhattan heuristic."""

from heapq import heappop, heappush
from itertools import count
from math import isfinite


def manhattan(first, second):
    return abs(first[0] - second[0]) + abs(first[1] - second[1])


def validate_extra_costs(extra_costs):
    costs = {} if extra_costs is None else extra_costs
    if any(type(value) not in (int, float) or not isfinite(value) or value < 0
           for value in costs.values()):
        raise ValueError("extra route costs must be finite and nonnegative")
    return costs


def find_path(world, start, goal, avoid_hazards=True, blocked=(), extra_costs=None):
    # return no route when either endpoint is outside or blocked
    extra_costs = validate_extra_costs(extra_costs)
    blocked = frozenset(blocked)
    if (not world.is_walkable(start) or not world.is_walkable(goal)
            or start in blocked or goal in blocked):
        return []

    order = count()
    frontier = [(manhattan(start, goal), next(order), 0, start)]
    costs = {start: 0}
    previous = {}

    while frontier:
        _, _, current_cost, current = heappop(frontier)
        if current_cost != costs[current]:
            continue
        if current == goal:
            # work backwards from the goal to rebuild the route
            path = [current]
            while current != start:
                current = previous[current]
                path.append(current)
            return path[::-1]

        for neighbour in world.neighbours(current):
            if neighbour in blocked:
                continue
            new_cost = (current_cost + world.movement_cost(neighbour, avoid_hazards)
                        + extra_costs.get(neighbour, 0))
            if new_cost < costs.get(neighbour, float("inf")):
                costs[neighbour] = new_cost
                previous[neighbour] = current
                priority = new_cost + manhattan(neighbour, goal)
                heappush(frontier, (priority, next(order), new_cost, neighbour))

    return []


def path_cost(world, path, avoid_hazards=True, extra_costs=None):
    # the starting cell does not count as a movement
    extra_costs = validate_extra_costs(extra_costs)
    if any(not world.is_walkable(cell) for cell in path):
        raise ValueError("path contains a blocked cell")
    if any(manhattan(first, second) != 1 for first, second in zip(path, path[1:])):
        raise ValueError("path must use adjacent cells")
    return sum(world.movement_cost(cell, avoid_hazards) + extra_costs.get(cell, 0)
               for cell in path[1:])
