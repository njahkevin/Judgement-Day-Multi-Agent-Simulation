"""Defined run measurements and summaries for matched experiments."""

from collections import Counter, defaultdict
from math import sqrt
from statistics import NormalDist, fmean

from pathfinding import manhattan


OUTCOMES = ("escaped", "adversary_eliminated", "john_eliminated", "timeout")


def wilson_interval(successes, total):
    if (type(successes) is not int or type(total) is not int
            or total < 1 or not 0 <= successes <= total):
        raise ValueError("confidence intervals need valid counts and at least one run")
    z = NormalDist().inv_cdf(.975)
    proportion = successes / total
    denominator = 1 + z * z / total
    centre = (proportion + z * z / (2 * total)) / denominator
    half_width = z * sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total)) / denominator
    return [max(0, centre - half_width), min(1, centre + half_width)]


def run_metrics(simulation, run_id, scenario, configuration):
    if simulation.outcome not in OUTCOMES:
        raise ValueError("metrics require a completed simulation")
    john = simulation.agents["john"]
    guardian = simulation.agents["t800"]
    enemy = simulation.agents["t1000"]
    threat_steps = []
    encounters = 0
    for snapshot in simulation.history[:-1]:
        target = snapshot["agents"]["john"]
        adversary = snapshot["agents"]["t1000"]
        if target["health"] > 0 and adversary["health"] > 0:
            distance = manhattan(target["position"], adversary["position"])
            if distance <= simulation.config.guard_distance:
                threat_steps.append(snapshot["step"] + 1)
            if distance == 1:
                encounters += 1
    guardian_attacks = [event["step"] for event in simulation.events
                        if event["kind"] == "attack" and event["agent"] == "t800"]
    first_threat = threat_steps[0] if threat_steps else None
    first_attack = guardian_attacks[0] if guardian_attacks else None
    positions = [simulation.history[0]["agents"]["john"]["position"]]
    positions.extend(event["destination"] for event in simulation.events
                     if event["kind"] == "move" and event["agent"] == "john")
    states = [decision["state"] for decision in simulation.decisions if decision["agent"] == "t800"]
    return {
        "run_id": run_id, "scenario": scenario, "configuration": configuration,
        "seed": simulation.seed, "outcome": simulation.outcome,
        "success": int(simulation.outcome in ("escaped", "adversary_eliminated")),
        "john_alive": int(john.alive), "steps": simulation.step_count,
        "john_health": john.health, "guardian_health": guardian.health,
        "adversary_health": enemy.health, "john_distance": john.distance,
        "guardian_distance": guardian.distance, "adversary_distance": enemy.distance,
        "john_damage": john.damage_taken, "guardian_attacks": guardian.attacks,
        "adversary_attacks": enemy.attacks,
        "john_hazard_entries": sum(tuple(cell) in simulation.world.hazards for cell in positions[1:]),
        "john_hazard_damage": sum(event["amount"] for event in simulation.events
                                  if event["kind"] == "damage" and event["agent"] == "john" and event["source"] == "hazard"),
        "encounter_steps": encounters, "first_threat_step": first_threat,
        "first_guardian_attack_step": first_attack,
        "intervention_offset": first_attack - first_threat if first_attack is not None and first_threat is not None else None,
        "guardian_state_changes": sum(a != b for a, b in zip(states, states[1:])),
        "john_backtracks": sum(tuple(a) == tuple(c) for a, _, c in zip(positions, positions[1:], positions[2:])),
    }


def aggregate_rows(rows):
    if not rows:
        raise ValueError("no runs to summarise")
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["scenario"], row["configuration"]].append(row)
    result = []
    for (scenario, configuration), group in sorted(grouped.items()):
        counts = Counter(row["outcome"] for row in group)
        successes = sum(row["success"] for row in group)
        result.append({
            "scenario": scenario, "configuration": configuration, "runs": len(group),
            "outcomes": {outcome: counts[outcome] for outcome in OUTCOMES},
            "successes": successes, "success_rate": successes / len(group),
            "success_ci95": wilson_interval(successes, len(group)),
            "escape_rate": counts["escaped"] / len(group),
            "escape_ci95": wilson_interval(counts["escaped"], len(group)),
            "mean_steps": fmean(row["steps"] for row in group),
            "mean_john_health": fmean(row["john_health"] for row in group),
            "mean_john_distance": fmean(row["john_distance"] for row in group),
            "mean_john_damage": fmean(row["john_damage"] for row in group),
            "runs_with_guardian_attack": sum(row["first_guardian_attack_step"] is not None for row in group),
        })
    return result


def paired_comparisons(rows):
    grouped = defaultdict(dict)
    for row in rows:
        group = grouped[row["scenario"], row["configuration"]]
        if row["seed"] in group:
            raise ValueError("duplicate seed in a configuration")
        group[row["seed"]] = row
    comparisons = []
    for (scenario, configuration), group in sorted(grouped.items()):
        if configuration == "reference":
            continue
        reference = grouped.get((scenario, "reference"))
        if reference is None or set(reference) != set(group):
            raise ValueError("paired comparisons require identical reference seeds")
        pairs = [(reference[seed], group[seed]) for seed in sorted(group)]
        comparisons.append({
            "scenario": scenario, "configuration": configuration, "pairs": len(pairs),
            "both_success": sum(a["success"] == b["success"] == 1 for a, b in pairs),
            "both_unsuccessful": sum(a["success"] == b["success"] == 0 for a, b in pairs),
            "reference_only_success": sum(a["success"] == 1 and b["success"] == 0 for a, b in pairs),
            "variant_only_success": sum(a["success"] == 0 and b["success"] == 1 for a, b in pairs),
            "success_rate_difference": fmean(b["success"] - a["success"] for a, b in pairs),
            "mean_health_difference": fmean(b["john_health"] - a["john_health"] for a, b in pairs),
            "mean_steps_difference": fmean(b["steps"] - a["steps"] for a, b in pairs),
        })
    return comparisons
