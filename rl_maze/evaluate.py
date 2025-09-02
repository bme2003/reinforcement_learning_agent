import argparse, random, numpy as np, torch
from rl_maze.envs.grid_maze_env import GridMazeEnv
from rl_maze.agents.dqn import DQNAgent

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--maze-size", type=int, default=7)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--load", type=str, required=True)
    p.add_argument("--device", type=str, default="cpu")
    args = p.parse_args()

    set_seed(args.seed)

    env = GridMazeEnv(size=args.maze_size, seed=args.seed, randomize_each_reset=True)
    agent = DQNAgent(obs_size=env.size, n_actions=env.action_space.n, device=args.device)
    agent.load(args.load)

    succ = 0
    for i in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + i)
        terminated = truncated = False
        goal = False
        while not (terminated or truncated):
            a = agent.act(obs, eps=0.0)  # greedy
            obs, r, terminated, truncated, info = env.step(a)
            if info.get("goal_reached", False):
                goal = True
        succ += (1 if goal else 0)

    print(f"Eval success rate over {args.episodes} episodes:", succ / float(args.episodes))

if __name__ == "__main__":
    main()
