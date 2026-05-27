from __future__ import annotations

import argparse
import json
from pathlib import Path

from .environment import AppraisalEnv
from .q_learning import QLearningAppraiser


DEFAULT_OUT = Path(__file__).resolve().parent / "runs"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a simulated art appraiser with Q-learning.")
    parser.add_argument("--episodes", type=int, default=5000)
    parser.add_argument("--eval", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260527)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    env = AppraisalEnv(seed=args.seed)
    agent = QLearningAppraiser(seed=args.seed)
    rewards = []
    for episode in range(1, args.episodes + 1):
        rewards.append(agent.train_episode(env))
        if episode % max(1, args.episodes // 5) == 0:
            recent = sum(rewards[-max(1, args.episodes // 20) :]) / max(1, len(rewards[-max(1, args.episodes // 20) :]))
            print(f"episode {episode}/{args.episodes} recent_reward={recent:.3f}", flush=True)

    agent.epsilon = 0.0
    metrics = agent.evaluate(AppraisalEnv(seed=args.seed + 1), episodes=args.eval)
    args.output.mkdir(parents=True, exist_ok=True)
    model_path = args.output / "q_appraiser.json"
    metrics_path = args.output / "metrics.json"
    agent.save(model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"saved_model={model_path}")
    print(f"saved_metrics={metrics_path}")


if __name__ == "__main__":
    main()
