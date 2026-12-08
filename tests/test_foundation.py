import unittest
from collections import deque
from random import Random

from baseline import direct_path
from environment import GridWorld, create_world
from main import navigation_comparison
from pathfinding import find_path, manhattan, path_cost


def make_world(walls=(), hazards=(), safe_zone=(18, 18)):
    return GridWorld(20, 20, frozenset(walls), frozenset(hazards), safe_zone)


class EnvironmentTests(unittest.TestCase):
    def test_map_is_repeatable_and_reserves_spawn_cells(self):
        world = create_world(42)
        self.assertEqual(world, create_world(42))
        self.assertNotEqual(world.hazards, create_world(43).hazards)
        self.assertEqual(len(world.hazards), 45)
        for cell in [(2, 2), (3, 2), (26, 4), world.safe_zone]:
            self.assertTrue(world.is_walkable(cell))
            self.assertNotIn(cell, world.hazards)

    def test_boundaries_and_blocked_cells(self):
        world = make_world(walls={(1, 0)})
        self.assertEqual(world.neighbours((0, 0)), [(0, 1)])
        for cell in [(-1, 0), (20, 0), (0, -1), (0, 20), (1, 0)]:
            self.assertFalse(world.is_walkable(cell))
            self.assertEqual(world.neighbours(cell), [])

    def test_invalid_worlds_are_rejected(self):
        with self.assertRaises(ValueError):
            GridWorld(19, 20, frozenset(), frozenset(), (1, 1))
        for settings in [dict(walls={(20, 0)}), dict(hazards={(-1, 0)}),
                         dict(walls={(1, 1)}, hazards={(1, 1)}),
                         dict(walls={(18, 18)}), dict(hazards={(18, 18)})]:
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                make_world(**settings)
        with self.assertRaises(ValueError):
            GridWorld(20, 20, frozenset(), frozenset(), (18, 18), 0)


class PathfindingTests(unittest.TestCase):
    def test_start_equals_goal(self):
        self.assertEqual(find_path(make_world(), (1, 1), (1, 1)), [(1, 1)])

    def test_invalid_endpoints(self):
        world = make_world(walls={(1, 1)})
        for start, goal in [((1, 1), (2, 2)), ((2, 2), (1, 1)),
                            ((-1, 0), (2, 2)), ((2, 2), (20, 0)),
                            ((1, 1), (1, 1))]:
            self.assertEqual(find_path(world, start, goal), [])

    def test_path_goes_around_wall(self):
        world = make_world(walls={(2, 0), (2, 1), (2, 2)})
        route = find_path(world, (1, 1), (3, 1))
        self.assertEqual(len(route) - 1, 6)
        self.assertEqual(route[0], (1, 1))
        self.assertEqual(route[-1], (3, 1))
        self.assertTrue(all(world.is_walkable(cell) for cell in route))
        self.assertTrue(all(manhattan(a, b) == 1 for a, b in zip(route, route[1:])))

    def test_unreachable_goal(self):
        world = make_world(walls={(9, y) for y in range(20)})
        self.assertEqual(find_path(world, (1, 1), (18, 18)), [])

    def test_hazard_cost_changes_route(self):
        world = make_world(hazards={(2, 1)})
        shortest = find_path(world, (1, 1), (3, 1), False)
        safer = find_path(world, (1, 1), (3, 1), True)
        self.assertEqual(len(shortest) - 1, 2)
        self.assertIn((2, 1), shortest)
        self.assertNotIn((2, 1), safer)
        self.assertEqual(len(safer) - 1, 4)
        self.assertEqual(path_cost(world, safer), 4)
        self.assertEqual(path_cost(world, shortest), 5)

    def test_empty_route_and_invalid_route_costs(self):
        world = make_world(walls={(1, 0)})
        self.assertEqual(path_cost(world, []), 0)
        self.assertEqual(path_cost(world, [(0, 0)]), 0)
        for route in [[(0, 0), (1, 1)], [(0, 0), (1, 0)]]:
            with self.assertRaises(ValueError):
                path_cost(world, route)

    def test_unweighted_routes_match_breadth_first_search(self):
        # use a separate search to check shortest routes on varied maps
        for seed in range(10):
            random = Random(seed)
            walls = {(x, y) for y in range(20) for x in range(20)
                     if random.random() < 0.25 and (x, y) not in {(0, 0), (19, 19)}}
            world = make_world(walls=walls, safe_zone=(19, 19))
            pending = deque([((0, 0), 0)])
            visited = {(0, 0)}
            expected = None
            while pending:
                cell, distance = pending.popleft()
                if cell == (19, 19):
                    expected = distance
                    break
                for neighbour in world.neighbours(cell):
                    if neighbour not in visited:
                        visited.add(neighbour)
                        pending.append((neighbour, distance + 1))
            route = find_path(world, (0, 0), (19, 19), False)
            with self.subTest(seed=seed):
                self.assertEqual(len(route) - 1 if route else None, expected)

    def test_weighted_routes_match_independent_cost_search(self):
        # choose the cheapest pending cell directly to check weighted results
        for seed in range(5):
            random = Random(seed)
            walls = {(x, y) for y in range(20) for x in range(20)
                     if random.random() < 0.15 and (x, y) not in {(0, 0), (19, 19)}}
            hazards = {(x, y) for y in range(20) for x in range(20)
                       if (x, y) not in walls and (x, y) != (19, 19)
                       and random.random() < 0.3}
            world = make_world(walls=walls, hazards=hazards, safe_zone=(19, 19))
            pending = {(0, 0): 0}
            visited = set()
            expected = None
            while pending:
                cell = min(pending, key=pending.get)
                cost = pending.pop(cell)
                if cell == (19, 19):
                    expected = cost
                    break
                visited.add(cell)
                for neighbour in world.neighbours(cell):
                    if neighbour not in visited:
                        candidate = cost + world.movement_cost(neighbour)
                        pending[neighbour] = min(candidate, pending.get(neighbour, float("inf")))
            route = find_path(world, (0, 0), (19, 19))
            with self.subTest(seed=seed):
                self.assertEqual(path_cost(world, route) if route else None, expected)


class NavigationEvidenceTests(unittest.TestCase):
    def test_direct_baseline_stops_and_astar_reaches_goal(self):
        world = create_world()
        route = direct_path(world, (2, 2), world.safe_zone)
        self.assertEqual(route[-1], (9, 2))
        self.assertNotEqual(route[-1], world.safe_zone)
        self.assertEqual(find_path(world, (2, 2), world.safe_zone)[-1], world.safe_zone)

    def test_comparison_is_repeatable(self):
        self.assertEqual(navigation_comparison(42), navigation_comparison(42))

    def test_all_reserved_spawns_have_routes_across_seeds(self):
        for seed in range(20):
            world = create_world(seed)
            for spawn in [(2, 2), (3, 2), (26, 4)]:
                with self.subTest(seed=seed, spawn=spawn):
                    self.assertTrue(find_path(world, spawn, world.safe_zone))


if __name__ == "__main__":
    unittest.main()
