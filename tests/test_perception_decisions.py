import json
import unittest
from dataclasses import replace
from pathlib import Path
from random import Random

from agents import Observation
from decisions import choose_context_action
from environment import GridWorld
from pathfinding import find_path, path_cost
from perception import Sighting, confidence, line_of_sight, perceive, predict_position, threat_costs
from simulation import Simulation, SimulationConfig


def world(walls=(), safe_zone=(18, 18)):
    return GridWorld(20, 20, frozenset(walls), frozenset(), safe_zone)


def observations(positions=((1, 1), (1, 2), (5, 1))):
    return {key: Observation(key, position, 100, 20)
            for key, position in zip(("john", "t800", "t1000"), positions)}


class PerceptionTests(unittest.TestCase):
    def test_detection_range_includes_boundary(self):
        actors = observations(((1, 1), (1, 2), (4, 3)))
        visible = perceive(world(), actors["john"], actors, {}, 1, SimulationConfig(detection_range=5))
        hidden = perceive(world(), actors["john"], actors, {}, 1, SimulationConfig(detection_range=4))
        self.assertIn("t1000", visible.visible)
        self.assertNotIn("t1000", hidden.visible)
        self.assertNotIn("john", visible.visible)

    def test_walls_hide_agents_and_visibility_can_be_disabled(self):
        actors = observations()
        grid = world(walls={(3, 1)})
        settings = SimulationConfig()
        view = perceive(grid, actors["john"], actors, {}, 1, settings)
        self.assertNotIn("t1000", view.visible)
        view = perceive(grid, actors["john"], actors, {}, 1, replace(settings, line_of_sight=False))
        self.assertIn("t1000", view.visible)

    def test_visibility_is_symmetric_and_blocks_corner_peeking(self):
        grid = world(walls={(2, 1), (7, 8)})
        self.assertFalse(line_of_sight(grid, (1, 1), (2, 2)))
        self.assertTrue(line_of_sight(grid, (3, 3), (3, 3)))
        self.assertFalse(line_of_sight(grid, (-1, 0), (1, 1)))
        for start in [(1, 1), (4, 4), (8, 9)]:
            for end in [(12, 3), (9, 9), (5, 12)]:
                self.assertEqual(line_of_sight(grid, start, end), line_of_sight(grid, end, start))

    def test_memory_survives_out_of_sight_and_expires(self):
        actors = observations(((1, 12), (2, 12), (18, 18)))
        memory = {"t1000": Sighting((5, 1), 1)}
        settings = SimulationConfig(memory_steps=3)
        view = perceive(world(), actors["john"], actors, memory, 4, settings)
        self.assertEqual(view.memory["t1000"].position, (5, 1))
        expired = perceive(world(), actors["john"], actors, memory, 5, settings)
        self.assertNotIn("t1000", expired.memory)

    def test_empty_visible_remembered_cell_is_cleared(self):
        actors = observations(((1, 1), (1, 2), (18, 18)))
        view = perceive(world(), actors["john"], actors, {"t1000": Sighting((5, 1), 1)}, 2, SimulationConfig())
        self.assertNotIn("t1000", view.memory)

    def test_reacquisition_preserves_the_previous_sighting(self):
        actors = observations()
        old = {"t1000": Sighting((4, 1), 1)}
        view = perceive(world(), actors["john"], actors, old, 2, SimulationConfig())
        sighting = view.memory["t1000"]
        self.assertEqual((sighting.position, sighting.seen_step, sighting.previous_position), ((5, 1), 2, (4, 1)))

    def test_perception_mappings_are_immutable(self):
        actors = observations()
        view = perceive(world(), actors["john"], actors, {}, 1, SimulationConfig())
        with self.assertRaises(TypeError):
            view.visible["t1000"] = actors["t800"]
        with self.assertRaises(TypeError):
            view.memory["t1000"] = Sighting((10, 10), 1)

    def test_hidden_death_does_not_reveal_information(self):
        actors = observations(((1, 12), (2, 12), (18, 18)))
        old = {"t1000": Sighting((5, 1), 1)}
        alive = perceive(world(), actors["john"], actors, old, 2, SimulationConfig())
        actors["t1000"] = replace(actors["t1000"], health=0)
        dead = perceive(world(), actors["john"], actors, old, 2, SimulationConfig())
        self.assertEqual(alive.record(), dead.record())

    def test_prediction_requires_consecutive_sightings_and_respects_walls(self):
        sighting = Sighting((5, 1), 2, (4, 1), 1)
        self.assertEqual(predict_position(world(), sighting), (6, 1))
        self.assertEqual(predict_position(world(walls={(6, 1)}), sighting), (5, 1))
        self.assertEqual(predict_position(world(), replace(sighting, previous_step=0)), (5, 1))


class ThreatRoutingTests(unittest.TestCase):
    def test_costs_fade_with_memory_and_increase_at_low_health(self):
        sighting = Sighting((5, 5), 1)
        settings = SimulationConfig(memory_steps=3)
        fresh = threat_costs(world(), sighting, 1, settings)
        stale = threat_costs(world(), sighting, 3, settings)
        weak = threat_costs(world(), sighting, 1, settings, low_health=True)
        self.assertLess(stale[(5, 5)], fresh[(5, 5)])
        self.assertEqual(weak[(5, 5)], fresh[(5, 5)] * 2)
        self.assertEqual(confidence(sighting, 5, 3), 0)
        self.assertEqual(threat_costs(world(), None, 1, settings), {})

    def test_walls_shield_route_costs(self):
        grid = world(walls={(6, y) for y in range(20)})
        costs = threat_costs(grid, Sighting((5, 5), 1), 1, SimulationConfig())
        self.assertNotIn((7, 5), costs)

    def test_invalid_route_costs_are_rejected(self):
        for value in [-1, float("nan"), float("inf"), True]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                find_path(world(), (1, 1), (3, 1), extra_costs={(2, 1): value})

    def test_a_star_chooses_a_lower_cost_detour(self):
        costs = {(2, 1): 20}
        route = find_path(world(), (1, 1), (3, 1), extra_costs=costs)
        self.assertNotIn((2, 1), route)
        self.assertEqual(path_cost(world(), route, extra_costs=costs), 4)

    def test_surcharged_routes_match_independent_minimum_cost_search(self):
        for seed in range(5):
            random = Random(seed)
            walls = {(x, y) for y in range(20) for x in range(20)
                     if (x, y) not in {(0, 0), (19, 19)} and random.random() < .2}
            grid = world(walls, safe_zone=(19, 19))
            costs = {(x, y): random.randrange(8) for y in range(20) for x in range(20)}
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
                for neighbour in grid.neighbours(cell):
                    if neighbour not in visited:
                        candidate = cost + 1 + costs[neighbour]
                        pending[neighbour] = min(candidate, pending.get(neighbour, float("inf")))
            route = find_path(grid, (0, 0), (19, 19), extra_costs=costs)
            self.assertEqual(path_cost(grid, route, extra_costs=costs) if route else None, expected)

    def test_john_changes_route_under_identical_observations(self):
        grid = world(safe_zone=(10, 5))
        actors = observations(((1, 5), (1, 7), (5, 4)))
        settings = SimulationConfig()
        view = perceive(grid, actors["john"], actors, {}, 1, settings)
        terrain = choose_context_action(grid, actors["john"], view, replace(settings, route_strategy="terrain"))
        aware = choose_context_action(grid, actors["john"], view, settings)
        self.assertEqual(terrain.action.destination, (2, 5))
        self.assertEqual(aware.action.destination, (1, 6))

    def test_hidden_enemy_changes_do_not_change_the_decision(self):
        settings = SimulationConfig(detection_range=4)
        decisions = []
        for hidden in [(18, 18), (15, 12)]:
            actors = observations(((1, 1), (1, 2), hidden))
            view = perceive(world(), actors["john"], actors, {}, 1, settings)
            decisions.append(choose_context_action(world(), actors["john"], view, settings))
        self.assertEqual(decisions[0], decisions[1])


class GuardianAndSearchTests(unittest.TestCase):
    def setUp(self):
        self.grid = world()
        self.settings = SimulationConfig(detection_range=20)
        self.actors = observations(((10, 10), (11, 11), (14, 10)))
        self.actor = self.actors["t800"]
        self.view = perceive(self.grid, self.actor, self.actors, {}, 1, self.settings)

    def test_guardian_selects_a_reachable_interception(self):
        decision = choose_context_action(self.grid, self.actor, self.view, self.settings)
        self.assertEqual(decision.action.state, "intercept")
        self.assertEqual(decision.goal, (12, 10))
        self.assertGreater(decision.scores["intercept"], decision.scores["follow"])

    def test_guardian_stays_near_john_when_danger_is_distant(self):
        self.actors["t1000"] = replace(self.actors["t1000"], position=(18, 10))
        view = perceive(self.grid, self.actor, self.actors, {}, 1, self.settings)
        decision = choose_context_action(self.grid, self.actor, view, self.settings)
        self.assertEqual(decision.action.state, "follow")

    def test_guardian_does_not_chase_an_unreachable_interception(self):
        actor = replace(self.actor, position=(1, 10))
        self.actors["t800"] = actor
        view = perceive(self.grid, actor, self.actors, {}, 1, self.settings)
        decision = choose_context_action(self.grid, actor, view, self.settings)
        self.assertEqual(decision.action.state, "follow")
        self.assertNotIn("intercept", decision.scores)

    def test_constant_information_does_not_cause_oscillation(self):
        previous = "ready"
        states = []
        for _ in range(20):
            decision = choose_context_action(self.grid, self.actor, self.view, self.settings, previous)
            previous = decision.action.state
            states.append(previous)
        self.assertEqual(set(states), {"intercept"})

    def test_state_bonus_can_retain_an_existing_choice(self):
        decision = choose_context_action(self.grid, self.actor, self.view,
                                         replace(self.settings, state_bonus=20), "follow")
        self.assertEqual(decision.action.state, "follow")
        self.assertEqual(decision.scores["follow"], 26)

    def test_reactive_guardian_is_available_under_identical_perception(self):
        decision = choose_context_action(self.grid, self.actor, self.view,
                                         replace(self.settings, guardian_strategy="reactive"))
        self.assertEqual(decision.action.state, "protect")

    def test_adversary_searches_and_investigates_without_hidden_tracking(self):
        actors = observations(((1, 1), (1, 2), (15, 15)))
        enemy = actors["t1000"]
        settings = SimulationConfig(detection_range=3)
        view = perceive(self.grid, enemy, actors, {}, 2, settings)
        self.assertEqual(choose_context_action(self.grid, enemy, view, settings).action.state, "search")
        view = perceive(self.grid, enemy, actors, {"john": Sighting((10, 10), 1)}, 2, settings)
        decision = choose_context_action(self.grid, enemy, view, settings)
        self.assertEqual((decision.action.state, decision.goal), ("investigate", (10, 10)))


class StageThreeIntegrationTests(unittest.TestCase):
    def test_configuration_is_validated(self):
        for change in [dict(policy="other"), dict(guardian_strategy="other"), dict(route_strategy="other"),
                       dict(detection_range=-1), dict(memory_steps=True), dict(line_of_sight=1),
                       dict(threat_weight=-1), dict(state_bonus=-1)]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                SimulationConfig(**change)

    def test_decision_records_contain_only_observed_information(self):
        simulation = Simulation(42)
        simulation.step()
        record = simulation.latest_decisions["john"]
        self.assertNotIn("t1000", record["perception"]["visible"])
        self.assertNotIn("t1000", record["perception"]["memory"])
        self.assertIn("t800", record["perception"]["visible"])
        self.assertEqual(record["previous_state"], "ready")

    def test_engine_does_not_pass_a_hidden_enemy_to_johns_policy(self):
        from agents import create_agents
        decisions = []
        grid = world(walls={(2, 1)})
        for hidden in [(4, 1), (18, 18)]:
            agents = create_agents()
            for key, position in zip(agents, [(1, 1), (1, 2), hidden]):
                agents[key].position = position
            simulation = Simulation(world=grid, agents=agents)
            simulation.step()
            decisions.append(simulation.latest_decisions["john"])
        self.assertEqual(decisions[0], decisions[1])

    def test_baseline_reproduces_stage_two_positions_and_resources(self):
        evidence = Path(__file__).resolve().parent / "fixtures" / "baseline_seed42.json"
        original = json.loads(evidence.read_text())["summary"]
        current = Simulation(42, SimulationConfig(policy="baseline"))
        current.run()
        self.assertEqual(json.loads(json.dumps(current.summary()["agents"])), original["agents"])
        self.assertEqual((current.outcome, current.step_count), (original["outcome"], original["step"]))


if __name__ == "__main__":
    unittest.main()
