from __future__ import annotations

from pathlib import Path

from .environment import ACTIONS, AppraisalEnv
from .q_learning import QLearningAppraiser


MODEL = Path(__file__).resolve().parent / "runs" / "q_appraiser.json"


def main() -> None:
    if MODEL.exists():
        agent = QLearningAppraiser.load(MODEL)
        agent.epsilon = 0.0
    else:
        agent = QLearningAppraiser(seed=20260527)
        env_for_training = AppraisalEnv(seed=20260527)
        for _ in range(1500):
            agent.train_episode(env_for_training)
        agent.epsilon = 0.0

    env = AppraisalEnv(seed=42)
    state, info = env.reset()
    print("SIMULATED CASE")
    print(f"department: {info['profile']}")
    print(f"hidden_truth: {'authentic' if info['authentic'] else 'forged'}")
    print()

    done = False
    while not done:
        action_index = agent.choose_action(state, env.legal_actions(), explore=False)
        action = ACTIONS[action_index]
        state, reward, done, info = env.step(action_index)
        print(f"action: {action} reward={reward:.3f}")
        if action not in {"decide_authentic", "decide_forged", "request_expert_review"}:
            print(f"observed: {info['observed']}")

    print()
    print("APPRAISER REPORT")
    print(f"decision_path: {', '.join(info['actions'])}")
    print(f"evidence_score: {info['evidence_score']}")
    print(f"anomaly_score: {info['anomaly_score']}")
    print(f"inspection_cost: {info['cost']}")
    print(f"observed_evidence: {info['observed']}")
    print(f"hidden_anomalies_for_simulation_audit: {info['anomalies']}")


if __name__ == "__main__":
    main()
