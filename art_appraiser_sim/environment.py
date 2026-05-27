from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any


ACTIONS = [
    "orient_head_camera",
    "move_arm_to_label",
    "position_arm_magnifier",
    "adjust_raking_light",
    "inspect_metadata",
    "inspect_material",
    "inspect_date",
    "inspect_culture",
    "inspect_signature",
    "inspect_surface_aging",
    "compare_reference",
    "run_lab_test",
    "decide_authentic",
    "decide_forged",
    "request_expert_review",
]

OBSERVATION_FIELDS = {
    "inspect_metadata": "metadata",
    "inspect_material": "material",
    "inspect_date": "date",
    "inspect_culture": "culture",
    "inspect_signature": "signature",
    "inspect_surface_aging": "aging",
    "compare_reference": "reference",
    "run_lab_test": "lab",
}

ACTION_COST = {
    "orient_head_camera": 0.02,
    "move_arm_to_label": 0.04,
    "position_arm_magnifier": 0.07,
    "adjust_raking_light": 0.06,
    "inspect_metadata": 0.03,
    "inspect_material": 0.05,
    "inspect_date": 0.04,
    "inspect_culture": 0.04,
    "inspect_signature": 0.06,
    "inspect_surface_aging": 0.08,
    "compare_reference": 0.12,
    "run_lab_test": 0.30,
}


@dataclass(frozen=True)
class ReferenceProfile:
    department: str
    date_min: int
    date_max: int
    media: tuple[str, ...]
    cultures: tuple[str, ...]
    classifications: tuple[str, ...]
    periods: tuple[str, ...] = ()


DEFAULT_PROFILES = [
    ReferenceProfile(
        department="The American Wing",
        date_min=1665,
        date_max=1912,
        media=("Gold", "Nickel", "Bronze or copper", "Brass", "Silver", "Pressed glass", "Iron"),
        cultures=("American", "Mexican", "Guatemalan", "British (American market)", "(blank)"),
        classifications=("(blank)",),
    ),
    ReferenceProfile(
        department="Drawings and Prints",
        date_min=1492,
        date_max=1968,
        media=("Etching", "Commercial color lithograph", "Graphite", "Woodcut", "Ink"),
        cultures=("(blank)",),
        classifications=("Prints", "Drawings", "Books", "Photographs"),
    ),
    ReferenceProfile(
        department="Photographs",
        date_min=1867,
        date_max=2009,
        media=("Gelatin silver print", "Albumen silver print", "Platinum print", "Inkjet print"),
        cultures=("(blank)",),
        classifications=("Photographs", "Variable Media"),
    ),
    ReferenceProfile(
        department="Asian Art",
        date_min=1200,
        date_max=1947,
        media=("Ink and color on silk", "Woodblock print", "Bronze", "Lacquered wood", "Ceramic"),
        cultures=("China", "Japan", "Korea", "India", "Iran"),
        classifications=("Paintings", "Prints", "Ceramics", "Furniture", "Sculpture"),
        periods=("Edo period (1615-1868)", "Qing dynasty (1644-1911)", "Goryeo dynasty (918-1392)"),
    ),
    ReferenceProfile(
        department="Greek and Roman Art",
        date_min=600,
        date_max=1750,
        media=("Terracotta", "Glass", "Bronze", "Jasper"),
        cultures=("Greek, Attic", "Roman", "Cypriot", "Minoan"),
        classifications=("Vases", "Terracottas", "Gems", "Sculpture"),
        periods=("Archaic", "Classical", "Early Imperial", "Roman Period"),
    ),
]


@dataclass
class ArtworkCase:
    profile: ReferenceProfile
    authentic: bool
    traits: dict[str, Any]
    anomalies: set[str]


@dataclass
class AppraisalState:
    case: ArtworkCase
    observed: dict[str, Any] = field(default_factory=dict)
    actions_taken: list[str] = field(default_factory=list)
    evidence_score: int = 0
    anomaly_score: int = 0
    cost: float = 0.0
    head_oriented: bool = False
    arm_at_label: bool = False
    magnifier_ready: bool = False
    raking_light_ready: bool = False
    done: bool = False


class AppraisalEnv:
    """Small Gym-like environment for art appraisal procedure learning."""

    def __init__(self, seed: int | None = None, max_steps: int = 12) -> None:
        self.rng = random.Random(seed)
        self.max_steps = max_steps
        self.state: AppraisalState | None = None

    def reset(self) -> tuple[int, dict[str, Any]]:
        self.state = AppraisalState(case=self._make_case())
        return self._state_key(), self._info()

    def step(self, action_index: int) -> tuple[int, float, bool, dict[str, Any]]:
        if self.state is None:
            raise RuntimeError("Call reset() before step().")
        action = ACTIONS[action_index]
        if self.state.done:
            return self._state_key(), 0.0, True, self._info()

        self.state.actions_taken.append(action)
        if action in {"orient_head_camera", "move_arm_to_label", "position_arm_magnifier", "adjust_raking_light"}:
            reward = self._move_humanoid(action)
        elif action in OBSERVATION_FIELDS:
            reward = self._observe(action)
        elif action.startswith("decide_") or action == "request_expert_review":
            reward = self._decide(action)
            self.state.done = True
        else:
            raise ValueError(f"Unknown action: {action}")

        if len(self.state.actions_taken) >= self.max_steps and not self.state.done:
            reward += self._decide("request_expert_review") - 0.2
            self.state.done = True

        return self._state_key(), reward, self.state.done, self._info()

    def legal_actions(self) -> list[int]:
        if self.state is None:
            return list(range(len(ACTIONS)))
        seen = set(self.state.actions_taken)
        actions = []
        for index, action in enumerate(ACTIONS):
            if action in OBSERVATION_FIELDS and action in seen:
                continue
            if action == "orient_head_camera" and self.state.head_oriented:
                continue
            if action == "move_arm_to_label" and self.state.arm_at_label:
                continue
            if action == "position_arm_magnifier" and self.state.magnifier_ready:
                continue
            if action == "adjust_raking_light" and self.state.raking_light_ready:
                continue
            actions.append(index)
        return actions

    def _make_case(self) -> ArtworkCase:
        profile = self.rng.choice(DEFAULT_PROFILES)
        authentic = self.rng.random() < 0.55
        traits = {
            "metadata": f"{profile.department} / {self.rng.choice(profile.classifications)}",
            "department": profile.department,
            "material": self.rng.choice(profile.media),
            "date": self.rng.randint(profile.date_min, profile.date_max),
            "culture": self.rng.choice(profile.cultures),
            "classification": self.rng.choice(profile.classifications),
            "period": self.rng.choice(profile.periods or ("(blank)",)),
            "signature": "consistent",
            "aging": "natural",
            "reference": "close",
            "lab": "consistent",
        }
        anomalies: set[str] = set()
        if not authentic:
            possible = ["material", "date", "culture", "signature", "aging", "reference", "lab"]
            for field_name in self.rng.sample(possible, self.rng.randint(2, 4)):
                anomalies.add(field_name)
                if field_name == "material":
                    traits[field_name] = self.rng.choice(["Acrylic polymer", "Laser print", "Modern synthetic pigment"])
                elif field_name == "date":
                    traits[field_name] = self.rng.choice([profile.date_min - 250, profile.date_max + 120])
                elif field_name == "culture":
                    traits[field_name] = self.rng.choice(["unrelated culture", "conflicting market attribution"])
                    traits["metadata"] = f"{profile.department} / conflicting attribution"
                elif field_name == "signature":
                    traits[field_name] = self.rng.choice(["inconsistent pressure", "anachronistic placement"])
                elif field_name == "aging":
                    traits[field_name] = self.rng.choice(["uniform artificial craquelure", "too clean under magnification"])
                elif field_name == "reference":
                    traits[field_name] = self.rng.choice(["weak style match", "reference mismatch"])
                elif field_name == "lab":
                    traits[field_name] = self.rng.choice(["modern binder detected", "pigment date conflict"])
        return ArtworkCase(profile=profile, authentic=authentic, traits=traits, anomalies=anomalies)

    def _observe(self, action: str) -> float:
        assert self.state is not None
        field_name = OBSERVATION_FIELDS[action]
        self.state.cost += ACTION_COST[action]
        readiness_penalty = self._readiness_penalty(field_name)
        self.state.observed[field_name] = self.state.case.traits[field_name]
        if field_name in self.state.case.anomalies:
            self.state.anomaly_score += 1
            return 0.8 - ACTION_COST[action] - readiness_penalty
        self.state.evidence_score += 1
        return 0.12 - ACTION_COST[action] - readiness_penalty

    def _move_humanoid(self, action: str) -> float:
        assert self.state is not None
        self.state.cost += ACTION_COST[action]
        if action == "orient_head_camera":
            self.state.head_oriented = True
            return 0.18 - ACTION_COST[action]
        if action == "move_arm_to_label":
            self.state.arm_at_label = True
            return 0.12 - ACTION_COST[action]
        if action == "position_arm_magnifier":
            if not self.state.head_oriented:
                self.state.magnifier_ready = True
                return -0.18 - ACTION_COST[action]
            self.state.magnifier_ready = True
            return 0.18 - ACTION_COST[action]
        if action == "adjust_raking_light":
            self.state.raking_light_ready = True
            return 0.16 - ACTION_COST[action]
        return 0.0

    def _readiness_penalty(self, field_name: str) -> float:
        assert self.state is not None
        penalty = 0.0
        if field_name in {"metadata", "date", "culture"} and not self.state.head_oriented:
            penalty += 0.25
        if field_name in {"signature", "material"} and not self.state.magnifier_ready:
            penalty += 0.35
        if field_name == "aging" and not self.state.raking_light_ready:
            penalty += 0.35
        if field_name == "lab" and not self.state.arm_at_label:
            penalty += 0.20
        return penalty

    def _decide(self, action: str) -> float:
        assert self.state is not None
        authentic = self.state.case.authentic
        enough_evidence = len(self.state.observed) >= 3
        found_anomaly = self.state.anomaly_score >= 2

        if action == "decide_authentic":
            if authentic and enough_evidence and not found_anomaly:
                reward = 5.0
            elif authentic:
                reward = 1.5
            else:
                reward = -5.0
        elif action == "decide_forged":
            if not authentic and found_anomaly:
                reward = 5.0
            elif not authentic:
                reward = 1.0
            else:
                reward = -4.0
        elif action == "request_expert_review":
            if not enough_evidence:
                reward = 0.8
            elif not authentic and self.state.anomaly_score == 1:
                reward = 1.2
            else:
                reward = -0.5
        else:
            reward = 0.0

        if not enough_evidence and action != "request_expert_review":
            reward -= 1.0
        reward -= self.state.cost
        return reward

    def _state_key(self) -> int:
        assert self.state is not None
        observed_count = min(len(self.state.observed), 7)
        anomaly_bucket = min(self.state.anomaly_score, 3)
        evidence_bucket = min(self.state.evidence_score, 5)
        budget_bucket = min(int(self.state.cost / 0.2), 4)
        steps = min(len(self.state.actions_taken), 12)
        pose = (
            int(self.state.head_oriented)
            + 2 * int(self.state.arm_at_label)
            + 4 * int(self.state.magnifier_ready)
            + 8 * int(self.state.raking_light_ready)
        )
        return (((((observed_count * 4 + anomaly_bucket) * 6 + evidence_bucket) * 5 + budget_bucket) * 16 + pose) * 13) + steps

    def _info(self) -> dict[str, Any]:
        assert self.state is not None
        return {
            "authentic": self.state.case.authentic,
            "profile": self.state.case.profile.department,
            "observed": dict(self.state.observed),
            "anomalies": sorted(self.state.case.anomalies),
            "actions": list(self.state.actions_taken),
            "cost": round(self.state.cost, 3),
            "humanoid_pose": {
                "head_oriented": self.state.head_oriented,
                "arm_at_label": self.state.arm_at_label,
                "magnifier_ready": self.state.magnifier_ready,
                "raking_light_ready": self.state.raking_light_ready,
            },
            "evidence_score": self.state.evidence_score,
            "anomaly_score": self.state.anomaly_score,
        }
