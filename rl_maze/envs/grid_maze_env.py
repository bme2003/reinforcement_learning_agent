import numpy as np
import gymnasium as gym
from gymnasium import spaces

# Directions: up, right, down, left
DIRS = [(-1, 0), (0, 1), (1, 0), (0, -1)]

def _in_bounds(r, c, n):
    return 0 <= r < n and 0 <= c < n

def _randomized_dfs_maze(n, rng):
    """Perfect maze (unique paths) via randomized DFS. 0=free, 1=wall."""
    grid = np.ones((n, n), dtype=np.int32)
    stack = [(0, 0)]
    grid[0, 0] = 0

    def neighbors(r, c):
        cand = [(r-2, c), (r+2, c), (r, c-2), (r, c+2)]
        rng.shuffle(cand)
        for nr, nc in cand:
            if 0 <= nr < n and 0 <= nc < n:
                yield nr, nc

    while stack:
        r, c = stack[-1]
        carved = False
        for nr, nc in neighbors(r, c):
            if grid[nr, nc] == 1:
                grid[(r+nr)//2, (c+nc)//2] = 0
                grid[nr, nc] = 0
                stack.append((nr, nc))
                carved = True
                break
        if not carved:
            stack.pop()

    grid[0, 0] = 0
    grid[n-1, n-1] = 0
    return grid

class GridMazeEnv(gym.Env):
    """
    Observation: (N x N) float32 grid normalized to [0,1]:
      0 free, 1 wall, 2 agent, 3 goal  -> divided by 3
    Action: Discrete(4) -> up, right, down, left

    Rewards:
      +1.0 on reaching goal
      -0.02 each step
      -0.10 for bumping a wall
      +0.01 * (delta Manhattan distance)  (closer = positive)
      +0.02 first time visiting a new cell (novelty bonus)

    Starts:
      - Agent starts at a random free cell
      - Goal is fixed at bottom-right (free)
    """
    metadata = {"render_modes": []}

    def __init__(self, size=7, seed=0, randomize_each_reset=True, max_steps=None):
        super().__init__()
        self.size = size if size % 2 == 1 else size + 1  # ensure odd
        self.rng = np.random.RandomState(seed)
        self.randomize_each_reset = randomize_each_reset
        self.max_steps = max_steps or (self.size * self.size * 3)

        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(self.size, self.size), dtype=np.float32
        )
        self.action_space = spaces.Discrete(4)

        self._build_maze()
        self._reset_episode()

    def _build_maze(self):
        self.maze = _randomized_dfs_maze(self.size, self.rng)

    def _random_free_cell(self):
        free = np.argwhere(self.maze == 0)
        r, c = free[self.rng.randint(len(free))]
        return [int(r), int(c)]

    def _reset_episode(self):
        # random agent start; fixed goal
        self.goal = [self.size - 1, self.size - 1]
        if self.maze[self.goal[0], self.goal[1]] == 1:
            # extremely rare, but make sure it's free
            self.maze[self.goal[0], self.goal[1]] = 0

        self.agent = self._random_free_cell()
        self.steps = 0
        self.prev_mdist = self._manhattan(self.agent, self.goal)

        # visitation counts for novelty bonus
        self.visits = np.zeros((self.size, self.size), dtype=np.int32)
        self.visits[self.agent[0], self.agent[1]] += 1

    @staticmethod
    def _manhattan(p, q):
        return abs(p[0] - q[0]) + abs(p[1] - q[1])

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.RandomState(seed)
        if self.randomize_each_reset:
            self._build_maze()
        self._reset_episode()
        return self._get_obs(), {}

    def step(self, action):
        self.steps += 1
        r, c = self.agent
        dr, dc = DIRS[int(action)]
        nr, nc = r + dr, c + dc

        reward = -0.02
        terminated = False
        truncated = False

        bumped = False
        if not _in_bounds(nr, nc, self.size) or self.maze[nr, nc] == 1:
            reward -= 0.10
            nr, nc = r, c
            bumped = True

        moved = (nr != r or nc != c)
        self.agent = [nr, nc]

        # shaping by progress to goal
        mdist = self._manhattan(self.agent, self.goal)
        delta = self.prev_mdist - mdist  # >0 if closer
        reward += 0.01 * delta
        self.prev_mdist = mdist

        # novelty bonus on first visit
        if moved and self.visits[nr, nc] == 0:
            reward += 0.02
        self.visits[nr, nc] += 1

        if self.agent == self.goal:
            reward += 1.0
            terminated = True

        if self.steps >= self.max_steps:
            truncated = True

        info = {"bumped": bumped, "goal_reached": terminated}
        return self._get_obs(), reward, terminated, truncated, info

    def _get_obs(self):
        grid = self.maze.astype(np.float32).copy()
        grid[self.agent[0], self.agent[1]] = 2.0
        grid[self.goal[0], self.goal[1]] = 3.0
        grid /= 3.0
        return grid

    def render(self):
        pass
