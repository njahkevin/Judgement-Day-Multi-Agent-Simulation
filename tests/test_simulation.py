import json
import subprocess
import sys
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

from agents import Action, Observation, create_agents
from environment import GridWorld
from main import simulation_evidence
from pathfinding import find_path
from simulation import Simulation, SimulationConfig


def make_simulation(positions=((1, 1), (1, 2), (15, 15)), walls=(), hazards=(),
                    safe_zone=(18, 18), config=None):
    agents = create_agents()
    for key, position in zip(agents, positions):
        agents[key].position = position
    world = GridWorld(20, 20, frozenset(walls), frozenset(hazards), safe_zone)
    return Simulation(42, config=config, world=world, agents=agents)


def move(cell):
    return Action("move", "test", "Controlled movement", destination=cell)


def attack(target):
    return Action("attack", "test", "Controlled attack", target=target)


class ValidationTests(unittest.TestCase):
    def test_invalid_configuration(self):
        for name, value in [("max_steps", 0), ("max_steps", True), ("move_cost", 0),
                            ("attack_cost", -1), ("recovery", 1.5), ("hazard_damage", -1),
                            ("guard_distance", -1), ("evade_distance", -1)]:
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                SimulationConfig(**{name: value})

    def test_invalid_agents_and_seed(self):
        for change in [lambda a: a.pop("john"),
                       lambda a: setattr(a["john"], "position", (3, 2)),
                       lambda a: setattr(a["john"], "position", (-1, 2)),
                       lambda a: setattr(a["john"], "health", 101),
                       lambda a: setattr(a["t800"], "energy", -1),
                       lambda a: setattr(a["t800"], "max_energy", 1),
                       lambda a: setattr(a["john"], "health", 1.5)]:
            agents = create_agents()
            change(agents)
            with self.assertRaises(ValueError):
                Simulation(agents=agents)
        with self.assertRaises(ValueError):
            Simulation(seed=True)

    def test_starting_agents_are_copied(self):
        agents = create_agents()
        simulation = Simulation(agents=agents)
        simulation.agents["john"].health = 5
        self.assertEqual(agents["john"].health, 100)

    def test_observations_are_immutable(self):
        observation = Observation("john", (1, 1), 100, 16)
        with self.assertRaises(FrozenInstanceError):
            observation.position = (2, 1)


class MovementAndResourceTests(unittest.TestCase):
    def test_move_spends_energy_and_counts_distance(self):
        simulation = make_simulation()
        simulation.resolve({"john": move((2, 1))})
        john = simulation.agents["john"]
        self.assertEqual((john.position, john.energy, john.distance), ((2, 1), 15, 1))

    def test_walls_edges_nonadjacent_and_occupied_moves_are_rejected(self):
        for cell in [(-1, 1), (3, 1), (2, 1), (1, 2), (1, 1)]:
            simulation = make_simulation(walls={(2, 1)})
            simulation.resolve({"john": move(cell)})
            self.assertEqual(simulation.agents["john"].position, (1, 1))
            self.assertEqual(simulation.agents["john"].energy, 16)

    def test_swaps_and_following_into_vacated_cells_are_blocked(self):
        simulation = make_simulation()
        simulation.resolve({"john": move((1, 2)), "t800": move((1, 1))})
        self.assertEqual(simulation.agents["john"].position, (1, 1))
        self.assertEqual(simulation.agents["t800"].position, (1, 2))
        simulation.resolve({"john": move((1, 2)), "t800": move((2, 2))})
        self.assertEqual(simulation.agents["john"].position, (1, 1))
        self.assertEqual(simulation.agents["t800"].position, (2, 2))

    def test_contested_destination_has_one_winner_and_priority_rotates(self):
        for waiting_steps, expected in [(0, "john"), (1, "t800")]:
            simulation = make_simulation(positions=((1, 1), (3, 1), (15, 15)))
            for _ in range(waiting_steps):
                simulation.resolve({})
            simulation.resolve({"t800": move((2, 1)), "john": move((2, 1))})
            occupying = [key for key, agent in simulation.agents.items() if agent.position == (2, 1)]
            self.assertEqual(occupying, [expected])

    def test_exhaustion_recovers_before_a_later_move(self):
        simulation = make_simulation()
        john = simulation.agents["john"]
        john.energy = 0
        simulation.step()
        self.assertEqual((john.position, john.energy), ((1, 1), 4))
        self.assertEqual(john.state, "recover")
        simulation.step()
        self.assertEqual((john.distance, john.energy), (1, 3))

    def test_unaffordable_move_does_not_spend_energy(self):
        simulation = make_simulation()
        simulation.agents["john"].energy = 0
        simulation.resolve({"john": move((2, 1))})
        self.assertEqual(simulation.agents["john"].position, (1, 1))
        self.assertEqual(simulation.agents["john"].energy, 0)

    def test_recovery_is_capped_and_does_not_restore_health(self):
        simulation = make_simulation()
        john = simulation.agents["john"]
        john.energy, john.health = 15, 80
        simulation.resolve({})
        self.assertEqual((john.energy, john.health), (16, 80))

    def test_hazards_damage_on_entry_and_while_resting(self):
        simulation = make_simulation(hazards={(2, 1)})
        simulation.resolve({"john": move((2, 1))})
        self.assertEqual(simulation.agents["john"].health, 94)
        simulation.resolve({})
        self.assertEqual(simulation.agents["john"].health, 88)
        self.assertEqual(simulation.agents["john"].damage_taken, 12)

    def test_temporary_occupancy_changes_path_and_handles_blocked_goal(self):
        world = make_simulation().world
        path = find_path(world, (1, 1), (3, 1), blocked={(2, 1)})
        self.assertNotIn((2, 1), path)
        self.assertEqual(len(path) - 1, 4)
        self.assertEqual(find_path(world, (1, 1), (3, 1), blocked={(3, 1)}), [])


class CombatTests(unittest.TestCase):
    def test_melee_damage_energy_and_attack_count(self):
        simulation = make_simulation(positions=((1, 1), (5, 5), (2, 1)))
        simulation.resolve({"t1000": attack("john")})
        self.assertEqual(simulation.agents["john"].health, 88)
        self.assertEqual((simulation.agents["t1000"].energy, simulation.agents["t1000"].attacks), (16, 1))

    def test_out_of_range_diagonal_friendly_and_unaffordable_attacks_fail(self):
        cases = [((4, 1), "john", 20), ((2, 2), "john", 20), ((2, 1), "john", 3), ((2, 1), "t1000", 20)]
        for enemy_position, target, energy in cases:
            simulation = make_simulation(positions=((1, 1), (5, 5), enemy_position))
            simulation.agents["t1000"].energy = energy
            simulation.resolve({"t1000": attack(target)})
            self.assertEqual(simulation.agents["john"].health, 100)
            self.assertEqual(simulation.agents["t1000"].energy, energy)
        simulation = make_simulation()
        simulation.resolve({"john": attack("t800")})
        self.assertEqual(simulation.agents["t800"].health, 120)

    def test_lethal_attacks_are_simultaneous(self):
        simulation = make_simulation(positions=((1, 1), (5, 5), (6, 5)))
        simulation.agents["t800"].health = 12
        simulation.agents["t1000"].health = 18
        simulation.resolve({"t800": attack("t1000"), "t1000": attack("t800")})
        self.assertEqual(simulation.agents["t800"].health, 0)
        self.assertEqual(simulation.agents["t1000"].health, 0)
        self.assertEqual(simulation.outcome, "adversary_eliminated")

    def test_attack_hits_before_target_can_move(self):
        simulation = make_simulation(positions=((1, 1), (5, 5), (2, 1)))
        simulation.resolve({"john": move((1, 0)), "t1000": attack("john")})
        self.assertEqual((simulation.agents["john"].health, simulation.agents["john"].position), (88, (1, 0)))

    def test_killed_mover_cannot_move_and_dead_agents_never_act(self):
        simulation = make_simulation(positions=((1, 1), (5, 5), (6, 5)))
        guardian = simulation.agents["t800"]
        guardian.health = 12
        simulation.resolve({"t800": move((5, 6)), "t1000": attack("t800")})
        self.assertEqual((guardian.health, guardian.position, guardian.distance), (0, (5, 5), 0))
        energy = guardian.energy
        simulation.resolve({"t800": attack("t1000")})
        self.assertEqual((guardian.energy, guardian.state), (energy, "eliminated"))
        self.assertFalse(any(d["agent"] == "t800" and d["step"] == 2 for d in simulation.decisions))

    def test_insufficient_attack_energy_selects_recovery(self):
        simulation = make_simulation(positions=((1, 1), (5, 5), (6, 5)))
        simulation.agents["t800"].energy = 3
        simulation.step()
        self.assertEqual(simulation.agents["t800"].energy, 7)
        self.assertEqual(simulation.agents["t800"].attacks, 0)


class EndingTests(unittest.TestCase):
    def test_escape(self):
        simulation = make_simulation(safe_zone=(2, 1))
        simulation.resolve({"john": move((2, 1))})
        self.assertEqual(simulation.outcome, "escaped")

    def test_john_elimination(self):
        simulation = make_simulation(positions=((1, 1), (5, 5), (2, 1)))
        simulation.agents["john"].health = 5
        simulation.resolve({"t1000": attack("john")})
        self.assertEqual(simulation.outcome, "john_eliminated")
        self.assertEqual(simulation.agents["john"].health, 0)

    def test_adversary_elimination(self):
        simulation = make_simulation(positions=((1, 1), (5, 5), (6, 5)))
        simulation.agents["t1000"].health = 1
        simulation.resolve({"t800": attack("t1000")})
        self.assertEqual(simulation.outcome, "adversary_eliminated")

    def test_timeout_on_exact_limit(self):
        simulation = make_simulation(config=SimulationConfig(max_steps=2))
        simulation.resolve({})
        self.assertIsNone(simulation.outcome)
        simulation.resolve({})
        self.assertEqual((simulation.outcome, simulation.step_count), ("timeout", 2))

    def test_death_wins_over_simultaneous_adversary_elimination(self):
        simulation = make_simulation(positions=((1, 1), (3, 1), (2, 1)))
        simulation.agents["john"].health = 12
        simulation.agents["t1000"].health = 18
        simulation.resolve({"t800": attack("t1000"), "t1000": attack("john")})
        self.assertEqual(simulation.outcome, "john_eliminated")

    def test_combat_death_prevents_escape_and_beats_timeout(self):
        simulation = make_simulation(positions=((1, 1), (5, 5), (2, 1)), safe_zone=(1, 0),
                                     config=SimulationConfig(max_steps=1))
        simulation.agents["john"].health = 12
        simulation.resolve({"john": move((1, 0)), "t1000": attack("john")})
        self.assertEqual(simulation.outcome, "john_eliminated")
        self.assertEqual(simulation.agents["john"].position, (1, 1))

    def test_adversary_elimination_precedes_escape_and_escape_precedes_timeout(self):
        simulation = make_simulation(positions=((1, 1), (5, 5), (6, 5)), safe_zone=(2, 1),
                                     config=SimulationConfig(max_steps=1))
        simulation.agents["t1000"].health = 18
        simulation.resolve({"john": move((2, 1)), "t800": attack("t1000")})
        self.assertEqual(simulation.outcome, "adversary_eliminated")
        simulation = make_simulation(safe_zone=(2, 1), config=SimulationConfig(max_steps=1))
        simulation.resolve({"john": move((2, 1))})
        self.assertEqual(simulation.outcome, "escaped")

    def test_lethal_hazard_precedes_timeout(self):
        simulation = make_simulation(hazards={(2, 1)}, config=SimulationConfig(max_steps=1))
        simulation.agents["john"].health = 6
        simulation.resolve({"john": move((2, 1))})
        self.assertEqual(simulation.outcome, "john_eliminated")

    def test_initial_terminal_states_and_finished_runs_are_frozen(self):
        simulation = make_simulation(safe_zone=(1, 1))
        before = simulation.snapshot()
        self.assertEqual(simulation.outcome, "escaped")
        for _ in range(3):
            self.assertEqual(simulation.step(), before)
        self.assertEqual(len(simulation.history), 1)
        agents = create_agents()
        agents["john"].health = 0
        agents["t1000"].health = 0
        initial = Simulation(agents=agents)
        self.assertEqual(initial.outcome, "john_eliminated")
        self.assertEqual(initial.agents["john"].state, "eliminated")


class AutonomousRunTests(unittest.TestCase):
    def test_complete_runs_repeat_including_events_and_decisions(self):
        first, second = Simulation(42), Simulation(42)
        first.run()
        second.run()
        self.assertEqual(simulation_evidence(first), simulation_evidence(second))

    def test_action_dictionary_order_does_not_change_resolution(self):
        first = make_simulation(positions=((1, 1), (3, 1), (15, 15)))
        second = make_simulation(positions=((1, 1), (3, 1), (15, 15)))
        first.resolve({"john": move((2, 1)), "t800": move((2, 1))})
        second.resolve({"t800": move((2, 1)), "john": move((2, 1))})
        self.assertEqual(first.history, second.history)
        self.assertEqual(first.events, second.events)

    def test_all_agents_act_and_resources_affect_baseline_runs(self):
        simulation = Simulation(42, SimulationConfig(policy="baseline"))
        simulation.run()
        self.assertTrue(all(a.distance > 0 for a in simulation.agents.values()))
        self.assertTrue(any(d["state"] == "evade" for d in simulation.decisions))
        for kind in ["attack", "damage", "recover"]:
            self.assertTrue(any(event["kind"] == kind for event in simulation.events))

    def test_unreachable_escape_ends_in_timeout(self):
        walls = {(x, 10) for x in range(20)}
        simulation = make_simulation(positions=((1, 1), (2, 1), (15, 15)), walls=walls,
                                     config=SimulationConfig(max_steps=5))
        self.assertEqual(simulation.run()["outcome"], "timeout")
        self.assertEqual(simulation.agents["john"].distance, 0)

    def test_invariants_through_varied_seeded_runs(self):
        for seed in range(10):
            simulation = Simulation(seed)
            while simulation.outcome is None:
                simulation.step()
                living = [a for a in simulation.agents.values() if a.alive]
                self.assertEqual(len({a.position for a in living}), len(living))
                for agent in simulation.agents.values():
                    self.assertTrue(simulation.world.is_walkable(agent.position))
                    self.assertTrue(0 <= agent.health <= agent.max_health)
                    self.assertTrue(0 <= agent.energy <= agent.max_energy)
            self.assertLessEqual(simulation.step_count, simulation.config.max_steps)

    def test_headless_entry_point_runs_from_another_directory(self):
        main = str(Path(__file__).resolve().parents[1] / "main.py")
        result = subprocess.run([sys.executable, "-B", main, "--headless", "--max-steps", "1"],
                                cwd="/tmp", text=True, capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["outcome"], "timeout")


if __name__ == "__main__":
    unittest.main()
