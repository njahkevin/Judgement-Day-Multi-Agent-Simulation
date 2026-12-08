"""Deterministic simulation steps for the desktop view and headless runs."""

from collections import Counter
from dataclasses import asdict, dataclass, fields, replace

from agents import AGENT_ORDER, NAMES, Action, Observation, choose_action, create_agents
from decisions import choose_context_action
from environment import create_world
from pathfinding import manhattan
from perception import perceive


@dataclass(frozen=True)
class SimulationConfig:
    max_steps: int = 300
    move_cost: int = 1
    attack_cost: int = 4
    recovery: int = 4
    hazard_damage: int = 6
    guard_distance: int = 5
    evade_distance: int = 3
    policy: str = "advanced"
    guardian_strategy: str = "intercept"
    route_strategy: str = "threat_aware"
    detection_range: int = 8
    memory_steps: int = 6
    line_of_sight: bool = True
    threat_radius: int = 4
    threat_weight: int = 4
    state_bonus: int = 2

    def __post_init__(self):
        choices = {"policy": ("baseline", "advanced"),
                   "guardian_strategy": ("reactive", "intercept"),
                   "route_strategy": ("terrain", "threat_aware")}
        for name, options in choices.items():
            if getattr(self, name) not in options:
                raise ValueError(f"{name} must be one of {options}")
        if type(self.line_of_sight) is not bool:
            raise ValueError("line_of_sight must be true or false")
        for field in fields(self):
            if field.name in choices or field.name == "line_of_sight":
                continue
            value = getattr(self, field.name)
            minimum = 0 if field.name in ("hazard_damage", "guard_distance", "evade_distance",
                                         "detection_range", "memory_steps", "threat_radius",
                                         "threat_weight", "state_bonus") else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"{field.name} must be an integer of at least {minimum}")


class Simulation:
    def __init__(self, seed=42, config=None, world=None, agents=None):
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        self.seed = seed
        self.config = config if config is not None else SimulationConfig()
        self.world = world if world is not None else create_world(seed)
        supplied = agents if agents is not None else create_agents()
        if set(supplied) != set(AGENT_ORDER):
            raise ValueError("the simulation needs John, the T-800 and the T-1000")
        self.agents = {key: replace(supplied[key]) for key in AGENT_ORDER}
        self._validate_agents()
        for agent in self.agents.values():
            if not agent.alive:
                agent.state = "eliminated"
                agent.reason = "Eliminated before the run"
        self.step_count = 0
        self.outcome = None
        self.events = []
        self.decisions = []
        self.history = []
        self.memories = {key: {} for key in AGENT_ORDER}
        self.patrol_indices = {"john": 0, "t800": 2, "t1000": 2}
        self.latest_decisions = {}
        self._check_outcome()
        self.history.append(self.snapshot())

    def _validate_agents(self):
        occupied = set()
        for key, agent in self.agents.items():
            if agent.key != key or not self.world.is_walkable(agent.position):
                raise ValueError("agents need matching keys and walkable starting cells")
            for name in ("health", "max_health", "energy", "max_energy", "attack_damage"):
                if type(getattr(agent, name)) is not int:
                    raise ValueError("agent resources must be integers")
            required_energy = self.config.move_cost if key == "john" else max(self.config.move_cost, self.config.attack_cost)
            if (agent.max_health <= 0 or not 0 <= agent.health <= agent.max_health
                    or agent.max_energy < required_energy
                    or not 0 <= agent.energy <= agent.max_energy or agent.attack_damage < 0):
                raise ValueError("invalid agent health, energy or damage")
            if agent.alive:
                if agent.position in occupied:
                    raise ValueError("living agents cannot share a starting cell")
                occupied.add(agent.position)

    def _event(self, kind, **details):
        self.events.append({"step": self.step_count, "kind": kind, **details})

    def _damage(self, key, amount, source):
        agent = self.agents[key]
        actual = min(agent.health, amount)
        agent.health -= actual
        agent.damage_taken += actual
        self._event("damage", agent=key, amount=actual, source=source)
        if not agent.alive:
            agent.state = "eliminated"
            agent.reason = f"Eliminated by {source}"
            self._event("eliminated", agent=key)

    def _check_outcome(self):
        # losing John takes priority over a simultaneous victory
        if not self.agents["john"].alive:
            outcome = "john_eliminated"
        elif not self.agents["t1000"].alive:
            outcome = "adversary_eliminated"
        elif self.agents["john"].position == self.world.safe_zone:
            outcome = "escaped"
        elif self.step_count >= self.config.max_steps:
            outcome = "timeout"
        else:
            return
        self.outcome = outcome
        self._event("outcome", outcome=outcome)

    def step(self):
        if self.outcome is not None:
            return self.snapshot()
        observations = {key: Observation(key, agent.position, agent.health, agent.energy)
                        for key, agent in self.agents.items()}
        actions = {}
        details = {}
        for key in AGENT_ORDER:
            actor = observations[key]
            if not actor.alive:
                continue
            if self.config.policy == "baseline":
                actions[key] = choose_action(self.world, actor, observations, self.config)
                details[key] = {"information": "full positions", "scores": {}}
                continue
            perception = perceive(self.world, actor, observations, self.memories[key],
                                   self.step_count + 1, self.config)
            self.memories[key] = dict(perception.memory)
            decision = choose_context_action(self.world, actor, perception, self.config,
                                              self.agents[key].state, self.patrol_indices[key])
            self.patrol_indices[key] = decision.patrol_index
            actions[key] = decision.action
            details[key] = {"perception": perception.record(), "scores": decision.scores,
                            "goal": decision.goal, "previous_state": self.agents[key].state}
        return self.resolve(actions, details)

    def resolve(self, actions, details=None):
        # resolve supplied actions too so the same rules can be tested directly
        if self.outcome is not None:
            return self.snapshot()
        if not isinstance(actions, dict):
            raise ValueError("actions must be a dictionary")
        if set(actions) - set(AGENT_ORDER):
            raise ValueError("unknown agent in action list")
        for key, action in actions.items():
            if not isinstance(action, Action) or action.kind not in ("move", "attack", "rest"):
                raise ValueError("actions must be move, attack or rest")
            if (not isinstance(action.state, str) or not isinstance(action.reason, str)
                    or (action.target is not None and not isinstance(action.target, str))):
                raise ValueError("action state, reason and target must be text")
        self.step_count += 1
        active = {key for key in AGENT_ORDER if self.agents[key].alive}
        chosen = {key: actions.get(key, Action("rest", "wait", "No action supplied")) for key in AGENT_ORDER if key in active}
        self.latest_decisions = {}
        for key, action in chosen.items():
            agent = self.agents[key]
            agent.state, agent.reason = action.state, action.reason
            record = {"step": self.step_count, "agent": key, **asdict(action),
                      **(details.get(key, {}) if details else {})}
            self.decisions.append(record)
            self.latest_decisions[key] = record

        # all attacks use the positions at the start of the step
        damage = Counter()
        for key, action in chosen.items():
            actor = self.agents[key]
            if action.kind != "attack":
                continue
            permitted = {"t1000"} if key == "t800" else {"john", "t800"} if key == "t1000" else set()
            target = self.agents.get(action.target)
            if (action.target in permitted and target.alive
                    and manhattan(actor.position, target.position) == 1
                    and actor.energy >= self.config.attack_cost):
                actor.energy -= self.config.attack_cost
                actor.attacks += 1
                damage[action.target] += actor.attack_damage
                self._event("attack", agent=key, target=action.target, damage=actor.attack_damage)
            else:
                self._event("blocked", agent=key, reason="Invalid or unaffordable attack")
        for key in AGENT_ORDER:
            if damage[key]:
                self._damage(key, damage[key], "combat")

        # occupied cells stay blocked even when their occupant plans to leave
        occupied = {agent.position for agent in self.agents.values() if agent.alive}
        moves = {}
        for key, action in chosen.items():
            actor = self.agents[key]
            if not actor.alive:
                continue
            if action.kind == "rest":
                old_energy = actor.energy
                actor.energy = min(actor.max_energy, actor.energy + self.config.recovery)
                if actor.energy > old_energy:
                    self._event("recover", agent=key, amount=actor.energy - old_energy)
            elif action.kind == "move":
                destination = action.destination
                if (destination is not None and self.world.is_walkable(destination)
                        and manhattan(actor.position, destination) == 1
                        and destination not in occupied and actor.energy >= self.config.move_cost):
                    moves[key] = destination
                else:
                    self._event("blocked", agent=key, reason="Occupied, blocked, nonadjacent or unaffordable move")
        # rotate priority so a contested empty cell does not freeze both agents
        offset = (self.step_count - 1) % len(AGENT_ORDER)
        priority = AGENT_ORDER[offset:] + AGENT_ORDER[:offset]
        claimed = set()
        for key in priority:
            if key not in moves:
                continue
            destination = moves[key]
            if destination in claimed:
                self._event("blocked", agent=key, reason="Another agent won this contested cell")
                continue
            claimed.add(destination)
            actor = self.agents[key]
            origin = actor.position
            actor.position = destination
            actor.energy -= self.config.move_cost
            actor.distance += 1
            self._event("move", agent=key, origin=origin, destination=destination)

        for key in AGENT_ORDER:
            actor = self.agents[key]
            if actor.alive and actor.position in self.world.hazards and self.config.hazard_damage:
                self._damage(key, self.config.hazard_damage, "hazard")
        self._check_outcome()
        result = self.snapshot()
        self.history.append(result)
        return result

    def snapshot(self):
        return {
            "step": self.step_count,
            "outcome": self.outcome,
            "agents": {key: asdict(agent) for key, agent in self.agents.items()},
        }

    def run(self):
        while self.outcome is None:
            self.step()
        return self.summary()

    def summary(self):
        return {"seed": self.seed, "config": asdict(self.config), **self.snapshot()}

    def display_state(self):
        return {
            **self.summary(),
            "world": {"width": self.world.width, "height": self.world.height,
                      "walls": sorted(self.world.walls), "hazards": sorted(self.world.hazards),
                      "safe_zone": self.world.safe_zone},
            "names": NAMES,
            "decisions": self.latest_decisions,
            "events": [event for event in self.events if event["kind"] != "move"][-12:],
        }
