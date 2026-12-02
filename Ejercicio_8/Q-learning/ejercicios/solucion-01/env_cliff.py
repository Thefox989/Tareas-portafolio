from typing import Tuple

ROWS = 4
COLS = 12
START: Tuple[int, int] = (3, 0)
GOAL: Tuple[int, int] = (3, 11)
CLIFF = {(3, c) for c in range(1, 11)}

ACTIONS = ("N", "E", "S", "W")
DELTAS = {
    "N": (-1, 0),
    "E": (0, 1),
    "S": (1, 0),
    "W": (0, -1),
}


class CliffWalkingEnv:
    def __init__(self) -> None:
        self.state: Tuple[int, int] = START

    def reset(self) -> Tuple[int, int]:
        self.state = START
        return self.state

    def step(self, action: str) -> Tuple[Tuple[int, int], float, bool]:
        if action not in DELTAS:
            raise ValueError(f"Acción inválida: {action}")

        dr, dc = DELTAS[action]
        nr = min(max(self.state[0] + dr, 0), ROWS - 1)
        nc = min(max(self.state[1] + dc, 0), COLS - 1)
        candidate = (nr, nc)

        if candidate in CLIFF:
            self.state = START
            return self.state, -100.0, False

        self.state = candidate
        done = self.state == GOAL
        return self.state, -1.0, done