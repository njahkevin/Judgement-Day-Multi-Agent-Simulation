"""Simple navigation retained for the first development comparison."""


def direct_path(world, start, goal):
    # try horizontal movement first and stop if the next cell is blocked
    if not world.is_walkable(start) or not world.is_walkable(goal):
        return []
    path = [start]
    x, y = start
    while (x, y) != goal:
        if x != goal[0]:
            next_cell = (x + (1 if goal[0] > x else -1), y)
        else:
            next_cell = (x, y + (1 if goal[1] > y else -1))
        if not world.is_walkable(next_cell):
            break
        path.append(next_cell)
        x, y = next_cell
    return path
