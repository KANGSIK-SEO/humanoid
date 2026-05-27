from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from .environment import ACTIONS, AppraisalEnv


class QLearningAppraiser:
    def __init__(
        self,
        alpha: float = 0.12,
        gamma: float = 0.92,
        epsilon: float = 0.25,
        seed: int | None = None,
    ) -> None:
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.rng = random.Random(seed)
        self.q: dict[int, list[float]] = defaultdict(lambda: [0.0] * len(ACTIONS))

    def choose_action(self, state: int, legal_actions: list[int], explore: bool = True) -> int:
        if explore and self.rng.random() < self.epsilon:
            return self.rng.choice(legal_actions)
        values = self.q[state]
        return max(legal_actions, key=lambda action: (values[action], -action))

    def train_episode(self, env: AppraisalEnv) -> float:
        state, _ = env.reset()
        total_reward = 0.0
        done = False
        while not done:
            action = self.choose_action(state, env.legal_actions(), explore=True)
            next_state, reward, done, _ = env.step(action)
            total_reward += reward
            future = 0.0 if done else max(self.q[next_state][a] for a in env.legal_actions())
            old = self.q[state][action]
            self.q[state][action] = old + self.alpha * (reward + self.gamma * future - old)
            state = next_state
        return total_reward

    def evaluate(self, env: AppraisalEnv, episodes: int = 200) -> dict[str, Any]:
        correct = 0
        expert_review = 0
        forged_as_authentic = 0
        total_reward = 0.0
        total_steps = 0
        action_counts = {action: 0 for action in ACTIONS}

        for _ in range(episodes):
            state, info = env.reset()
            done = False
            final_action = None
            while not done:
                action_index = self.choose_action(state, env.legal_actions(), explore=False)
                final_action = ACTIONS[action_index]
                action_counts[final_action] += 1
                state, reward, done, info = env.step(action_index)
                total_reward += reward
                total_steps += 1

            authentic = info["authentic"]
            if final_action == "request_expert_review":
                expert_review += 1
            elif final_action == "decide_authentic" and authentic:
                correct += 1
            elif final_action == "decide_forged" and not authentic:
                correct += 1
            elif final_action == "decide_authentic" and not authentic:
                forged_as_authentic += 1

        return {
            "episodes": episodes,
            "accuracy_excluding_reviews": round(correct / max(1, episodes - expert_review), 4),
            "expert_review_rate": round(expert_review / episodes, 4),
            "forged_as_authentic_rate": round(forged_as_authentic / episodes, 4),
            "average_reward": round(total_reward / episodes, 4),
            "average_steps": round(total_steps / episodes, 2),
            "action_counts": action_counts,
        }

    def save(self, path: Path) -> None:
        payload = {
            "alpha": self.alpha,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "actions": ACTIONS,
            "q": {str(state): values for state, values in self.q.items()},
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "QLearningAppraiser":
        payload = json.loads(path.read_text(encoding="utf-8"))
        agent = cls(alpha=payload["alpha"], gamma=payload["gamma"], epsilon=payload["epsilon"])
        for state, values in payload["q"].items():
            agent.q[int(state)] = values
        return agent
