import random
from typing import Dict, List, Tuple
from env_cliff import ACTIONS, CliffWalkingEnv, GOAL, ROWS, COLS

State = Tuple[int, int]
QTable = Dict[State, Dict[str, float]]


def create_q_table(initial_value: float = 0.0) -> QTable:
    q: QTable = {}
    for r in range(ROWS):
        for c in range(COLS):
            state = (r, c)
            if state == GOAL:
                continue
            q[state] = {a: float(initial_value) for a in ACTIONS}
    return q


def argmax_action(q: QTable, state: State) -> str:
    # Desempate determinista respetando el orden de ACTIONS: N, E, S, W
    best_action = ACTIONS[0]
    best_val = q[state][best_action]
    for action in ACTIONS[1:]:
        val = q[state][action]
        if val > best_val:
            best_val = val
            best_action = action
    return best_action


def epsilon_greedy(
    q: QTable, state: State, epsilon: float, rng: random.Random
) -> str:
    if rng.random() < epsilon:
        return rng.choice(ACTIONS)
    return argmax_action(q, state)


def q_learning_update(
    q: QTable,
    state: State,
    action: str,
    reward: float,
    next_state: State,
    done: bool,
    alpha: float,
    gamma: float,
) -> None:
    max_next_q = 0.0 if done else max(q[next_state].values())
    td_target = reward + gamma * max_next_q
    q[state][action] += alpha * (td_target - q[state][action])


def train_q_learning(
    env: CliffWalkingEnv,
    episodes: int = 500,
    alpha: float = 0.5,
    gamma: float = 1.0,
    epsilon: float = 0.1,
    seed: int = 42,
    max_steps_per_episode: int = 200,
) -> Tuple[QTable, List[float]]:
    rng = random.Random(seed)
    q = create_q_table(initial_value=0.0)
    episode_returns: List[float] = []

    for _ in range(episodes):
        state = env.reset()
        total_reward = 0.0

        for _ in range(max_steps_per_episode):
            action = epsilon_greedy(q, state, epsilon, rng)
            next_state, reward, done = env.step(action)
            q_learning_update(q, state, action, reward, next_state, done, alpha, gamma)

            total_reward += reward
            state = next_state

            if done:
                break

        episode_returns.append(total_reward)

    return q, episode_returns


def evaluate_greedy(
    env: CliffWalkingEnv, q: QTable, max_steps: int = 200
) -> Tuple[List[State], List[str], float]:
    state = env.reset()
    path: List[State] = [state]
    actions_taken: List[str] = []
    total_return = 0.0

    for _ in range(max_steps):
        if state == GOAL:
            break
        action = argmax_action(q, state)
        next_state, reward, done = env.step(action)
        actions_taken.append(action)
        path.append(next_state)
        total_return += reward
        state = next_state
        if done:
            break

    return path, actions_taken, total_return