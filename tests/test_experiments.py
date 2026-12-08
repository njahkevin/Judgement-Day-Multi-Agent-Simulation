import csv
import gzip
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agents import Action, create_agents
from environment import GridWorld
from experiments import run_batch
from metrics import aggregate_rows, paired_comparisons, run_metrics, wilson_interval
from pathfinding import find_path
from scenarios import SCENARIOS, create_scenario
from simulation import Simulation, SimulationConfig


def completed_run():
    agents = create_agents()
    for key, position in zip(agents, ((1, 1), (1, 2), (18, 18))):
        agents[key].position = position
    grid = GridWorld(20, 20, frozenset(), frozenset({(2, 1)}), (3, 1))
    run = Simulation(world=grid, agents=agents)
    for destination in [(2, 1), (3, 1)]:
        run.resolve({"john": Action("move", "escape", "Controlled move", destination)})
    return run


def metric_row(configuration="reference", seed=0, success=1):
    row = run_metrics(completed_run(), f"test_{configuration}_{seed}", "open", configuration)
    row.update(seed=seed, success=success, outcome="escaped" if success else "john_eliminated",
               john_health=100 if success else 0, john_damage=0 if success else 100)
    return row


class MetricTests(unittest.TestCase):
    def test_run_counts_actual_damage_movement_and_missing_intervention(self):
        row = run_metrics(completed_run(), "test", "open", "reference")
        self.assertEqual((row["steps"], row["john_distance"], row["john_health"]), (2, 2, 94))
        self.assertEqual((row["john_hazard_entries"], row["john_hazard_damage"]), (1, 6))
        self.assertEqual((row["success"], row["john_alive"]), (1, 1))
        self.assertEqual(row["encounter_steps"], 0)
        self.assertIsNone(row["intervention_offset"])

    def test_unfinished_simulations_have_no_final_metrics(self):
        with self.assertRaises(ValueError):
            run_metrics(Simulation(), "test", "standard", "reference")

    def test_timeout_is_not_success_even_if_john_lives(self):
        run = Simulation(config=SimulationConfig(max_steps=1))
        run.resolve({})
        row = run_metrics(run, "test", "standard", "reference")
        self.assertEqual((row["outcome"], row["success"], row["john_alive"]), ("timeout", 0, 1))

    def test_melee_encounter_and_first_attack_use_pre_step_positions(self):
        agents = create_agents()
        for key, position in zip(agents, ((1, 1), (3, 1), (2, 1))):
            agents[key].position = position
        run = Simulation(world=GridWorld(20, 20, frozenset(), frozenset(), (18, 18)),
                         agents=agents, config=SimulationConfig(max_steps=1))
        run.resolve({"t800": Action("attack", "engage", "Controlled attack", target="t1000")})
        row = run_metrics(run, "test", "open", "reference")
        self.assertEqual((row["encounter_steps"], row["first_threat_step"],
                          row["first_guardian_attack_step"], row["intervention_offset"]), (1, 1, 1, 0))

    def test_wilson_intervals_remain_informative_at_extreme_counts(self):
        low, high = wilson_interval(0, 50)
        self.assertAlmostEqual(low, 0)
        self.assertAlmostEqual(high, .0713476, places=6)
        low, high = wilson_interval(50, 50)
        self.assertAlmostEqual(low, .9286524, places=6)
        self.assertAlmostEqual(high, 1)
        for counts in [(0, 0), (2, 1), (-1, 5), (True, 5)]:
            with self.assertRaises(ValueError):
                wilson_interval(*counts)

    def test_aggregation_and_pairing_use_counts_and_matching_seeds(self):
        rows = [metric_row(seed=0), metric_row(seed=1, success=0),
                metric_row("terrain_routing", 0, 0), metric_row("terrain_routing", 1, 1)]
        aggregate = aggregate_rows(rows)
        self.assertEqual(aggregate[0]["successes"], 1)
        self.assertEqual(aggregate[0]["runs"], 2)
        paired = paired_comparisons(rows)[0]
        self.assertEqual((paired["variant_only_success"], paired["reference_only_success"]), (1, 1))
        self.assertEqual(paired["success_rate_difference"], 0)
        self.assertEqual(paired["mean_health_difference"], 0)

    def test_mismatched_and_duplicate_pairs_are_rejected(self):
        for rows in [[metric_row(), metric_row("terrain_routing", 1)],
                     [metric_row(), metric_row(), metric_row("terrain_routing")]]:
            with self.assertRaises(ValueError):
                paired_comparisons(rows)
        with self.assertRaises(ValueError):
            aggregate_rows([])


class ScenarioTests(unittest.TestCase):
    def test_scenarios_repeat_reserve_spawns_and_allow_escape_routes(self):
        for name in SCENARIOS:
            for seed in range(5):
                first, second = create_scenario(name, seed), create_scenario(name, seed)
                self.assertEqual(first.world, second.world)
                self.assertEqual(first.snapshot(), second.snapshot())
                for agent in first.agents.values():
                    self.assertNotIn(agent.position, first.world.hazards)
                    self.assertTrue(find_path(first.world, agent.position, first.world.safe_zone))

    def test_map_families_are_distinct_and_global_random_state_is_untouched(self):
        before = random.getstate()
        worlds = [create_scenario(name).world for name in SCENARIOS]
        self.assertEqual(random.getstate(), before)
        self.assertEqual(len({world.walls for world in worlds}), 3)
        self.assertNotEqual(create_scenario("open", 0).snapshot(), create_scenario("open", 1).snapshot())
        with self.assertRaises(ValueError):
            create_scenario("unknown")


class BatchExportTests(unittest.TestCase):
    def batch(self, path):
        return run_batch(path, [2, 3], ["open"], ["reference", "reactive_guardian"],
                         SimulationConfig(max_steps=5))

    def test_saved_logs_and_manifest_are_repeatable_and_matched(self):
        with tempfile.TemporaryDirectory() as folder:
            first, second = Path(folder) / "first", Path(folder) / "second"
            self.batch(first)
            self.batch(second)
            manifest = json.loads((first / "manifest.json").read_text())
            self.assertEqual(manifest["completed_runs"], 4)
            for name in [*manifest["files_sha256"], "manifest.json"]:
                self.assertEqual((first / name).read_bytes(), (second / name).read_bytes(), name)
            with (first / "runs.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 4)
            for seed in [2, 3]:
                self.assertEqual(len({row["scenario_sha256"] for row in rows if int(row["seed"]) == seed}), 1)
            with gzip.open(first / "decisions.jsonl.gz", "rt") as stream:
                decisions = [json.loads(line) for line in stream]
            self.assertEqual(len(decisions), 4 * 5 * 3)
            self.assertTrue(all("before" in row and "after" in row and "perception" in row for row in decisions))
            with gzip.open(first / "initial_states.jsonl.gz", "rt") as stream:
                self.assertEqual(len(list(stream)), 4)
            self.assertFalse((first / "INCOMPLETE.txt").exists())

    def test_invalid_requests_fail_before_creating_output(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "invalid"
            for changes in [dict(seeds=[]), dict(seeds=[1, 1]), dict(seeds=[True]), dict(seeds=[[]]),
                            dict(scenarios=["unknown"]), dict(selected=["terrain_routing"])]:
                arguments = dict(output=output, seeds=[1], scenarios=["open"], selected=["reference"])
                arguments.update(changes)
                with self.assertRaises(ValueError):
                    run_batch(**arguments)
                self.assertFalse(output.exists())

    def test_existing_results_are_never_silently_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            sentinel = output / "keep.txt"
            sentinel.write_text("keep")
            with self.assertRaises(ValueError):
                self.batch(output)
            self.assertEqual(sentinel.read_text(), "keep")

    def test_failed_run_leaves_an_explicit_incomplete_result(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "failed"
            with patch("experiments.create_scenario", side_effect=RuntimeError("controlled failure")):
                with self.assertRaises(RuntimeError):
                    self.batch(output)
            self.assertTrue((output / "INCOMPLETE.txt").exists())
            self.assertFalse((output / "manifest.json").exists())
            failure = json.loads((output / "failure.json").read_text())
            self.assertEqual((failure["completed_runs"], failure["error_type"]), (0, "RuntimeError"))

    def test_source_changes_prevent_a_completed_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "changed"
            with patch("experiments.source_hashes", side_effect=[{"test": "before"}, {"test": "after"}]):
                with self.assertRaises(RuntimeError):
                    self.batch(output)
            self.assertTrue((output / "INCOMPLETE.txt").exists())
            self.assertFalse((output / "manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
