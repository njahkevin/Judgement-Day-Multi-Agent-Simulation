"""Run matched seed experiments and export reproducible evidence."""

import argparse
import csv
import gzip
import hashlib
import json
import sys
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

from metrics import aggregate_rows, paired_comparisons, run_metrics
from scenarios import SCENARIOS, create_scenario
from simulation import SimulationConfig


CONFIGURATIONS = ("reference", "reactive_guardian", "terrain_routing", "short_detection",
                  "long_detection", "no_line_of_sight")
SOURCE_FILES = ("agents.py", "baseline.py", "environment.py", "pathfinding.py", "perception.py",
                "decisions.py", "simulation.py", "scenarios.py", "metrics.py", "experiments.py", "main.py")


def configurations(base):
    return {
        "reference": base,
        "reactive_guardian": replace(base, guardian_strategy="reactive"),
        "terrain_routing": replace(base, route_strategy="terrain"),
        "short_detection": replace(base, detection_range=4),
        "long_detection": replace(base, detection_range=12),
        "no_line_of_sight": replace(base, line_of_sight=False),
    }


def source_hashes():
    root = Path(__file__).resolve().parent
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in SOURCE_FILES}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_record(stream, value):
    stream.write((json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8"))


@contextmanager
def compressed_log(path):
    # omit gzip timestamps and filenames so identical logs have identical bytes
    with path.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as stream:
            yield stream


def write_summary(path, aggregates, comparisons):
    lines = ["# Experiment results", "", "Success means John escaped or the adversary was eliminated. Timeouts are unsuccessful even if John is alive.", "",
             "Each row is one scenario/configuration group. Confidence intervals are marginal 95% Wilson intervals for success, not paired significance tests.", "",
             "| Scenario | Configuration | Success | 95% interval | Escaped | John eliminated | Timeout | Mean John HP | Mean steps |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for group in aggregates:
        outcomes = group["outcomes"]
        low, high = group["success_ci95"]
        lines.append(f"| {group['scenario']} | {group['configuration']} | {group['successes']}/{group['runs']} | {low:.1%}–{high:.1%} | {outcomes['escaped']} | {outcomes['john_eliminated']} | {outcomes['timeout']} | {group['mean_john_health']:.1f} | {group['mean_steps']:.1f} |")
    lines.extend(["", "## Matched differences from reference", "",
                  "Positive differences favour the variant only for success or remaining health. Duration differences are descriptive because endings differ.", "",
                  "| Scenario | Variant | Pairs | Variant-only success | Reference-only success | Success difference | Mean HP difference | Mean step difference |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"])
    for pair in comparisons:
        lines.append(f"| {pair['scenario']} | {pair['configuration']} | {pair['pairs']} | {pair['variant_only_success']} | {pair['reference_only_success']} | {pair['success_rate_difference'] * 100:+.1f} pp | {pair['mean_health_difference']:+.1f} | {pair['mean_steps_difference']:+.1f} |")
    lines.extend(["", "These results concern the named map families, spawn regions and seed list. They do not establish general effectiveness or real-world behaviour.", "",
                  "Interval formula: [NIST/SEMATECH e-Handbook, confidence intervals for proportions](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm). See `README.md` for evaluation details and interpretation limits.", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def run_batch(output, seeds, scenarios=SCENARIOS, selected=CONFIGURATIONS, base=None, progress=None):
    seeds, scenarios, selected = list(seeds), list(scenarios), list(selected)
    if any(type(seed) is not int for seed in seeds):
        raise ValueError("seeds must be integers")
    if any(type(name) is not str for name in scenarios + selected):
        raise ValueError("scenario and configuration names must be text")
    for label, values in (("seeds", seeds), ("scenarios", scenarios), ("configurations", selected)):
        if not values or len(set(values)) != len(values):
            raise ValueError(f"{label} must be nonempty and unique")
    if any(name not in SCENARIOS for name in scenarios):
        raise ValueError("unknown scenario")
    if "reference" not in selected or any(name not in CONFIGURATIONS for name in selected):
        raise ValueError("select known configurations including reference")
    base = base if base is not None else SimulationConfig()
    if base.policy != "advanced":
        raise ValueError("matched experiments require the advanced policy")
    settings = configurations(base)
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("output must be a new or empty directory; existing results are retained")
    output.mkdir(parents=True, exist_ok=True)
    marker = output / "INCOMPLETE.txt"
    marker.write_text("This experiment is incomplete until manifest.json exists and this marker is removed.\n")
    hashes = source_hashes()
    plan = {"stage": 4, "seeds": seeds, "scenarios": scenarios,
            "configurations": {name: asdict(settings[name]) for name in selected},
            "source_sha256": hashes, "python_version": sys.version.split()[0],
            "expected_runs": len(seeds) * len(scenarios) * len(selected)}
    write_json(output / "plan.json", plan)
    rows, timings = [], []
    expected_worlds = {}
    current = None
    started = perf_counter()
    try:
        with (compressed_log(output / "decisions.jsonl.gz") as decisions,
              compressed_log(output / "events.jsonl.gz") as events,
              compressed_log(output / "initial_states.jsonl.gz") as initial_states,
              (output / "runs.csv").open("w", newline="", encoding="utf-8") as csv_file):
            writer = None
            for scenario in scenarios:
                for name in selected:
                    for seed in seeds:
                        run_started = perf_counter()
                        run_id = f"{scenario}_{name}_seed{seed}"
                        current = {"run_id": run_id, "scenario": scenario, "configuration": name, "seed": seed}
                        simulation = create_scenario(scenario, seed, settings[name])
                        world = simulation.display_state()["world"]
                        initial = simulation.snapshot()
                        signature = hashlib.sha256(json.dumps({"world": world, "initial": initial}, sort_keys=True).encode()).hexdigest()
                        key = (scenario, seed)
                        if expected_worlds.setdefault(key, signature) != signature:
                            raise RuntimeError("matched configurations received different starting conditions")
                        write_record(initial_states, {**current, "config": asdict(settings[name]),
                                                       "world": world, "initial": initial, "scenario_sha256": signature})
                        simulation.run()
                        row = {**run_metrics(simulation, run_id, scenario, name), "scenario_sha256": signature}
                        if writer is None:
                            writer = csv.DictWriter(csv_file, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        rows.append(row)
                        for decision in simulation.decisions:
                            step, actor = decision["step"], decision["agent"]
                            write_record(decisions, {**current, **decision,
                                                     "before": simulation.history[step - 1]["agents"][actor],
                                                     "after": simulation.history[step]["agents"][actor]})
                        for event in simulation.events:
                            write_record(events, {**current, **event})
                        timings.append(perf_counter() - run_started)
                    if progress:
                        progress(f"{scenario} / {name}: {len(seeds)} runs complete ({len(rows)}/{plan['expected_runs']})")
        if source_hashes() != hashes:
            raise RuntimeError("source changed while the experiment was running")
        aggregates = aggregate_rows(rows)
        comparisons = paired_comparisons(rows)
        write_json(output / "aggregates.json", aggregates)
        write_json(output / "paired_comparisons.json", comparisons)
        write_summary(output / "summary.md", aggregates, comparisons)
        elapsed = perf_counter() - started
        write_json(output / "performance.json", {"runs": len(rows), "steps": sum(row["steps"] for row in rows),
                                                  "elapsed_seconds": elapsed, "runs_per_second": len(rows) / elapsed,
                                                  "max_run_seconds": max(timings), "includes_log_export": True})
        products = ("runs.csv", "decisions.jsonl.gz", "events.jsonl.gz", "initial_states.jsonl.gz",
                    "aggregates.json", "paired_comparisons.json", "summary.md", "plan.json")
        manifest = {**plan, "completed_runs": len(rows),
                    "files_sha256": {name: hashlib.sha256((output / name).read_bytes()).hexdigest() for name in products},
                    "performance_note": "performance.json contains nondeterministic timing and is excluded from reproducibility hashes"}
        write_json(output / "manifest.json", manifest)
        marker.unlink()
    except Exception as error:
        write_json(output / "failure.json", {"run": current, "error_type": type(error).__name__, "message": str(error), "completed_runs": len(rows)})
        raise
    return aggregates


def main():
    parser = argparse.ArgumentParser(description="Matched autonomous-agent experiments")
    parser.add_argument("--runs", type=int, default=50, help="seeds per configuration and scenario")
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    parser.add_argument("--configurations", nargs="+", choices=CONFIGURATIONS, default=list(CONFIGURATIONS))
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "results" / "experiments")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    try:
        run_batch(args.output, range(args.start_seed, args.start_seed + args.runs), args.scenarios,
                  args.configurations, SimulationConfig(max_steps=args.max_steps), lambda value: print(value, flush=True))
    except (ValueError, OSError) as error:
        parser.exit(1, f"Experiment could not complete: {error}\n")
    print(f"Saved experiment results to {args.output}")


if __name__ == "__main__":
    main()
