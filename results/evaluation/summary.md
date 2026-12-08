# Experiment results

Success means John escaped or the adversary was eliminated. Timeouts are unsuccessful even if John is alive.

Each row is one scenario/configuration group. Confidence intervals are marginal 95% Wilson intervals for success, not paired significance tests.

| Scenario | Configuration | Success | 95% interval | Escaped | John eliminated | Timeout | Mean John HP | Mean steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| corridors | long_detection | 50/50 | 92.9%–100.0% | 4 | 0 | 0 | 98.6 | 25.0 |
| corridors | no_line_of_sight | 50/50 | 92.9%–100.0% | 2 | 0 | 0 | 98.3 | 24.3 |
| corridors | reactive_guardian | 50/50 | 92.9%–100.0% | 9 | 0 | 0 | 98.0 | 30.9 |
| corridors | reference | 50/50 | 92.9%–100.0% | 2 | 0 | 0 | 98.7 | 23.4 |
| corridors | short_detection | 50/50 | 92.9%–100.0% | 5 | 0 | 0 | 98.9 | 23.4 |
| corridors | terrain_routing | 50/50 | 92.9%–100.0% | 2 | 0 | 0 | 85.5 | 22.5 |
| open | long_detection | 50/50 | 92.9%–100.0% | 4 | 0 | 0 | 97.6 | 24.7 |
| open | no_line_of_sight | 50/50 | 92.9%–100.0% | 4 | 0 | 0 | 96.9 | 26.0 |
| open | reactive_guardian | 49/50 | 89.5%–99.6% | 6 | 0 | 1 | 93.6 | 45.0 |
| open | reference | 50/50 | 92.9%–100.0% | 4 | 0 | 0 | 96.9 | 26.0 |
| open | short_detection | 49/50 | 89.5%–99.6% | 1 | 1 | 0 | 96.3 | 34.5 |
| open | terrain_routing | 47/50 | 83.8%–97.9% | 8 | 3 | 0 | 66.9 | 19.6 |
| standard | long_detection | 49/50 | 89.5%–99.6% | 20 | 1 | 0 | 93.0 | 45.3 |
| standard | no_line_of_sight | 46/50 | 81.2%–96.8% | 8 | 4 | 0 | 89.6 | 36.9 |
| standard | reactive_guardian | 50/50 | 92.9%–100.0% | 20 | 0 | 0 | 94.8 | 45.2 |
| standard | reference | 49/50 | 89.5%–99.6% | 20 | 1 | 0 | 93.0 | 45.3 |
| standard | short_detection | 48/50 | 86.5%–98.9% | 18 | 1 | 1 | 93.6 | 48.6 |
| standard | terrain_routing | 50/50 | 92.9%–100.0% | 10 | 0 | 0 | 94.2 | 37.1 |

## Matched differences from reference

Positive differences favour the variant only for success or remaining health. Duration differences are descriptive because endings differ.

| Scenario | Variant | Pairs | Variant-only success | Reference-only success | Success difference | Mean HP difference | Mean step difference |
| --- | --- | --- | --- | --- | --- | --- | --- |
| corridors | long_detection | 50 | 0 | 0 | +0.0 pp | -0.1 | +1.6 |
| corridors | no_line_of_sight | 50 | 0 | 0 | +0.0 pp | -0.4 | +0.9 |
| corridors | reactive_guardian | 50 | 0 | 0 | +0.0 pp | -0.7 | +7.5 |
| corridors | short_detection | 50 | 0 | 0 | +0.0 pp | +0.2 | -0.0 |
| corridors | terrain_routing | 50 | 0 | 0 | +0.0 pp | -13.2 | -0.9 |
| open | long_detection | 50 | 0 | 0 | +0.0 pp | +0.7 | -1.3 |
| open | no_line_of_sight | 50 | 0 | 0 | +0.0 pp | +0.0 | +0.0 |
| open | reactive_guardian | 50 | 0 | 1 | -2.0 pp | -3.2 | +19.0 |
| open | short_detection | 50 | 0 | 1 | -2.0 pp | -0.6 | +8.5 |
| open | terrain_routing | 50 | 0 | 3 | -6.0 pp | -30.0 | -6.4 |
| standard | long_detection | 50 | 0 | 0 | +0.0 pp | +0.0 | +0.0 |
| standard | no_line_of_sight | 50 | 1 | 4 | -6.0 pp | -3.4 | -8.3 |
| standard | reactive_guardian | 50 | 1 | 0 | +2.0 pp | +1.9 | -0.0 |
| standard | short_detection | 50 | 0 | 1 | -2.0 pp | +0.6 | +3.4 |
| standard | terrain_routing | 50 | 1 | 0 | +2.0 pp | +1.3 | -8.1 |

These results concern the named map families, spawn regions and seed list. They do not establish general effectiveness or real-world behaviour.

Interval formula: [NIST/SEMATECH e-Handbook, confidence intervals for proportions](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm). See `docs/stage4_review.md` for metric definitions and interpretation limits.
