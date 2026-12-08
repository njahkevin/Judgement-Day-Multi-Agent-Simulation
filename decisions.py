"""Decisions based only on current observations and remembered positions."""

from dataclasses import dataclass, field

from agents import Action, NAMES
from pathfinding import find_path, manhattan, path_cost
from perception import confidence, predict_position, threat_costs


@dataclass
class Decision:
    action: Action
    scores: dict = field(default_factory=dict)
    patrol_index: int = 0
    goal: tuple | None = None


def route_action(world, actor, goals, perception, state, reason, extra_costs=None,
                 avoid_hazards=True):
    blocked = {other.position for other in perception.visible.values()}
    routes = [find_path(world, actor.position, goal, avoid_hazards, blocked, extra_costs)
              for goal in goals]
    routes = [route for route in routes if route]
    if not routes:
        return Action("rest", "blocked", "No known route to the destination"), None
    route = min(routes, key=lambda path: (path_cost(world, path, avoid_hazards, extra_costs), len(path)))
    if len(route) == 1:
        return Action("rest", state, "Hold this position"), route[-1]
    return Action("move", state, reason, destination=route[1]), route[-1]


def patrol(world, actor, perception, index):
    # search fixed map locations without using hidden agent positions
    goals = [world.safe_zone, (2, world.height - 3), (2, 2),
             (world.width - 3, 2), (world.width // 2, world.height // 2)]
    for _ in goals:
        goal = goals[index % len(goals)]
        if actor.position != goal:
            action, destination = route_action(world, actor, [goal], perception, "search", "Search the next patrol location")
            if destination is not None:
                return Decision(action, patrol_index=index, goal=destination)
        index = (index + 1) % len(goals)
    return Decision(Action("rest", "blocked", "No reachable patrol location"), patrol_index=index)


def interception_goal(world, actor, john_position, enemy_sighting, perception):
    predicted = predict_position(world, enemy_sighting)
    approach = find_path(world, predicted, john_position, False)
    blocked = {other.position for other in perception.visible.values()}
    offset = int(predicted != enemy_sighting.position)
    for arrival, cell in enumerate(approach[1:7], start=1 + offset):
        if cell == john_position:
            continue
        route = find_path(world, actor.position, cell, True, blocked)
        if route and len(route) - 1 <= arrival:
            return cell
    return None


def choose_guardian(world, actor, perception, config, previous_state, patrol_index):
    john = perception.memory.get("john")
    enemy = perception.memory.get("t1000")
    if john is None:
        return patrol(world, actor, perception, patrol_index)
    follow, follow_goal = route_action(world, actor, world.neighbours(john.position), perception,
                                       "follow", "Stay near the last observed John position")
    if config.guardian_strategy == "reactive":
        if enemy and manhattan(enemy.position, john.position) <= config.guard_distance:
            action, goal = route_action(world, actor, world.neighbours(enemy.position), perception,
                                        "protect", "Approach the observed threat near John")
            return Decision(action, patrol_index=patrol_index, goal=goal)
        return Decision(follow, patrol_index=patrol_index, goal=follow_goal)

    choices = {"follow": (follow, follow_goal)}
    scores = {"follow": 6 + max(0, manhattan(actor.position, john.position) - 2) * 2}
    if enemy:
        goal = interception_goal(world, actor, john.position, enemy, perception)
        if goal is not None:
            action, goal = route_action(world, actor, [goal], perception, "intercept", "Meet the predicted adversary approach while staying near John")
            if goal is not None:
                danger = max(0, config.guard_distance + 3 - manhattan(enemy.position, john.position))
                leaving = max(0, manhattan(goal, john.position) - config.guard_distance)
                belief = confidence(enemy, perception.step, config.memory_steps)
                scores["intercept"] = danger * 3 * belief + 4 - leaving * 4 - manhattan(actor.position, goal)
                if actor.health <= 30:
                    scores["intercept"] -= 6
                choices["intercept"] = (action, goal)
    if actor.energy < 6:
        scores["recover"] = (6 - actor.energy) * 3
        choices["recover"] = (Action("rest", "recover", "Recover energy before the next encounter"), None)
    # keep the current option when a small score change would cause switching
    if previous_state in scores:
        scores[previous_state] += config.state_bonus
    selected = max(scores, key=scores.get)
    action, goal = choices[selected]
    reason = f"{action.reason}; {selected} score {scores[selected]:.2f}"
    action = Action(action.kind, action.state, reason, action.destination, action.target)
    return Decision(action, scores, patrol_index, goal)


def choose_context_action(world, actor, perception, config, previous_state="ready", patrol_index=0):
    if actor.energy < config.move_cost:
        return Decision(Action("rest", "recover", "Too little energy to move"), patrol_index=patrol_index)
    targets = ("t1000",) if actor.key == "t800" else ("john", "t800") if actor.key == "t1000" else ()
    for key in targets:
        target = perception.visible.get(key)
        if target and manhattan(actor.position, target.position) == 1:
            if actor.energy < config.attack_cost:
                action = Action("rest", "recover", "Recover enough energy for a melee attack")
            else:
                action = Action("attack", "engage", f"Attack visible adjacent {NAMES[key]}", target=key)
            return Decision(action, patrol_index=patrol_index)

    if actor.key == "john":
        enemy = perception.memory.get("t1000")
        aware = config.route_strategy == "threat_aware"
        costs = threat_costs(world, enemy, perception.step, config, actor.health <= 30) if aware else {}
        state = "evade" if aware and enemy and manhattan(actor.position, enemy.position) <= config.evade_distance else "escape"
        reason = "Route around the observed or remembered threat" if costs else "Follow terrain costs to safety"
        action, goal = route_action(world, actor, [world.safe_zone], perception, state,
                                    reason, costs)
        return Decision(action, patrol_index=patrol_index, goal=goal)
    if actor.key == "t800":
        return choose_guardian(world, actor, perception, config, previous_state, patrol_index)
    john = perception.memory.get("john")
    if john:
        visible = "john" in perception.visible
        action, goal = route_action(world, actor, world.neighbours(john.position) if visible else [john.position],
                                    perception, "pursue" if visible else "investigate",
                                    "Pursue visible John" if visible else "Investigate the last observed John position",
                                    avoid_hazards=False)
        return Decision(action, patrol_index=patrol_index, goal=goal)
    return patrol(world, actor, perception, patrol_index)
