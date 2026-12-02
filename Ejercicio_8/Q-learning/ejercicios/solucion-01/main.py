from typing import List
import matplotlib.pyplot as plt
from env_cliff import ACTIONS, CLIFF, COLS, CliffWalkingEnv, GOAL, ROWS, START
from q_learning import evaluate_greedy, train_q_learning

ARROWS = {
    "N": "↑",
    "E": "→",
    "S": "↓",
    "W": "←",
}


def verify_manual_transitions() -> None:
    env = CliffWalkingEnv()

    env.reset()
    s1, r1, d1 = env.step("N")
    assert (s1, r1, d1) == ((2, 0), -1.0, False), f"Fallo paso N desde S: {(s1, r1, d1)}"

    env.reset()
    s2, r2, d2 = env.step("E")
    assert (s2, r2, d2) == (START, -100.0, False), f"Fallo paso E desde S: {(s2, r2, d2)}"

    env.state = (2, 11)
    s3, r3, d3 = env.step("S")
    assert (s3, r3, d3) == (GOAL, -1.0, True), f"Fallo paso S desde (2,11): {(s3, r3, d3)}"


def print_policy_grid(q) -> None:
    print("\nPolítica greedy (ε = 0):")
    for r in range(ROWS):
        row_cells: List[str] = []
        for c in range(COLS):
            pos = (r, c)
            if pos == GOAL:
                row_cells.append(" G ")
            elif pos in CLIFF:
                row_cells.append(" C ")
            else:
                best_a = max(ACTIONS, key=lambda a: (q[pos][a], -ACTIONS.index(a)))
                row_cells.append(f" {ARROWS[best_a]} ")
        print("".join(row_cells))


def moving_average(values: List[float], window: int = 10) -> List[float]:
    avgs: List[float] = []
    for i in range(len(values)):
        start_idx = max(0, i - window + 1)
        chunk = values[start_idx : i + 1]
        avgs.append(sum(chunk) / len(chunk))
    return avgs


def main() -> None:
    verify_manual_transitions()

    alpha = 0.5
    gamma = 1.0
    epsilon = 0.1
    episodes = 500
    seed = 42

    env = CliffWalkingEnv()
    q_table, returns = train_q_learning(
        env=env,
        episodes=episodes,
        alpha=alpha,
        gamma=gamma,
        epsilon=epsilon,
        seed=seed,
        max_steps_per_episode=200,
    )

    path, actions_taken, greedy_return = evaluate_greedy(env, q_table)
    print(f"Semilla: {seed}")
    print(f"Acciones greedy desde S: {' -> '.join(actions_taken)}")
    print(f"Pasos: {len(actions_taken)} | Retorno greedy: {greedy_return}")
    print(f"Camino: {path}")
    print_policy_grid(q_table)

    smooth = moving_average(returns, window=10)
    plt.figure(figsize=(9, 4.5))
    plt.plot(range(1, episodes + 1), returns, alpha=0.35, label="Recompensa por episodio")
    plt.plot(range(1, episodes + 1), smooth, linewidth=2, label="Media móvil (10 episodios)")
    plt.axhline(-13, linestyle="--", linewidth=1.2, label="Retorno óptimo greedy (-13)")
    plt.xlabel("Episodio")
    plt.ylabel("Recompensa acumulada")
    plt.title(f"Q-learning en Cliff Walking (α={alpha}, γ={gamma}, ε={epsilon}, seed={seed})")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("curva_q_learning.png", dpi=150)
    print("\nGráfica guardada en curva_q_learning.png")


if __name__ == "__main__":
    main()