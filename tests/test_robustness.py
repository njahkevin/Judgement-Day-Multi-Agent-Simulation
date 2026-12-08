import unittest

from agents import Action
from environment import GridWorld, create_world
from simulation import Simulation, SimulationConfig


class RobustnessTests(unittest.TestCase):
    def test_invalid_coordinates_are_never_walkable(self):
        world = create_world()
        for position in [None, (1.5, 1), (True, 1), (1,), (1, 2, 3), [1, 1], "11"]:
            self.assertFalse(world.is_walkable(position))
        for width in [20.5, True, "30"]:
            with self.assertRaises(ValueError):
                GridWorld(width, 20, frozenset(), frozenset(), (18, 18))

    def test_map_terrain_cannot_be_mutated_through_original_inputs(self):
        walls = {(1, 1)}
        world = GridWorld(20, 20, walls, set(), (18, 18))
        walls.add((2, 1))
        self.assertTrue(world.is_walkable((2, 1)))
        self.assertIsInstance(world.walls, frozenset)

    def test_invalid_terrain_values_are_rejected(self):
        for cost in [float("nan"), 1.5, True]:
            with self.assertRaises(ValueError):
                GridWorld(20, 20, frozenset(), frozenset(), (18, 18), cost)
        with self.assertRaises(ValueError):
            GridWorld(20, 20, frozenset({(1.5, 2)}), frozenset(), (18, 18))

    def test_malformed_actions_do_not_advance_the_simulation(self):
        run = Simulation()
        before = run.snapshot()
        for actions in [[], {"unknown": Action("rest", "wait", "test")},
                        {"john": Action("attack", "test", "test", target=[])},
                        {"john": Action("rest", None, "test")}]:
            with self.assertRaises(ValueError):
                run.resolve(actions)
            self.assertEqual(run.snapshot(), before)

    def test_john_does_not_need_enough_energy_for_an_attack_he_cannot_make(self):
        run = Simulation(config=SimulationConfig(attack_cost=18))
        self.assertEqual(run.agents["john"].max_energy, 16)
        self.assertTrue(run.agents["t800"].max_energy >= run.config.attack_cost)

    def test_zero_detection_and_memory_still_terminate(self):
        run = Simulation(config=SimulationConfig(detection_range=0, memory_steps=0, max_steps=5))
        run.run()
        self.assertEqual(run.outcome, "timeout")
        self.assertTrue(all(not decision["perception"]["visible"] for decision in run.decisions))


if __name__ == "__main__":
    unittest.main()
