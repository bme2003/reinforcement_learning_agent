import argparse, os, random
import numpy as np
import torch
from rl_maze.envs.grid_maze_env import GridMazeEnv
from rl_maze.agents.dqn import DQNAgent
from rl_maze.agents.replay_buffer import ReplayBuffer

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def evaluate_once(size, agent, episodes=20, seed=1234):
    env = GridMazeEnv(size=size, seed=seed, randomize_each_reset=True)
    succ = 0
    for i in range(episodes):
        obs, _ = env.reset(seed=seed+i)
        terminated = truncated = False
        goal = False
        while not (terminated or truncated):
            a = agent.act(obs, eps=0.0)
            obs, r, terminated, truncated, info = env.step(a)
            if info.get("goal_reached", False):
                goal = True
        succ += 1 if goal else 0
    return succ / float(episodes)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--maze-size", type=int, default=7)
    p.add_argument("--episodes", type=int, default=1200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--buffer-size", type=int, default=120000)
    p.add_argument("--warmup-steps", type=int, default=2000)
    p.add_argument("--eps-start", type=float, default=1.0)
    p.add_argument("--eps-end", type=float, default=0.10)     # keep more exploration
    p.add_argument("--eps-decay-episodes", type=int, default=600)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--target-update", type=int, default=1000)
    p.add_argument("--save-dir", type=str, default="runs/dqn")
    p.add_argument("--device", type=str, default="cpu")
    args = p.parse_args()

    set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)

    # Train on RANDOMIZED mazes from the start for generalization
    env = GridMazeEnv(size=args.maze_size, seed=args.seed, randomize_each_reset=True)
    obs, _ = env.reset(seed=args.seed)
    agent = DQNAgent(obs_size=env.size, n_actions=env.action_space.n, lr=args.lr,
                     gamma=args.gamma, device=args.device)
    buffer = ReplayBuffer(args.buffer_size, obs_shape=obs.shape)

    global_step = 0
    best_success = -1.0  # force at least one best.pt save

    def linear_eps(ep):
        t = min(max(ep, 0), args.eps_decay_episodes)
        frac = 1 - (t / float(args.eps_decay_episodes))
        return args.eps_end + (args.eps_start - args.eps_end) * frac

    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)  # new maze each ep
        terminated = truncated = False
        total_reward = 0.0
        goal_reached = False
        eps = linear_eps(ep)

        while not (terminated or truncated):
            a = agent.act(obs, eps=eps)
            next_obs, r, terminated, truncated, info = env.step(a)
            buffer.add(obs, a, r, next_obs, float(terminated or truncated))
            obs = next_obs
            total_reward += r
            global_step += 1
            if info.get("goal_reached", False):
                goal_reached = True

            if buffer.size >= args.warmup_steps:
                batch = buffer.sample(args.batch_size)
                _ = agent.update(batch)

            if global_step % args.target_update == 0:
                agent.update_target()

            if terminated or truncated:
                break

        success = 1.0 if goal_reached else 0.0

        if (ep + 1) % 20 == 0:
            eval_succ = evaluate_once(env.size, agent, episodes=20, seed=args.seed+1000)
            # Always save if better than previous (even tiny gains)
            if eval_succ > best_success:
                best_success = eval_succ
                agent.save(os.path.join(args.save_dir, "best.pt"))
            print(f"[Ep {ep+1}] return={total_reward:.2f} success={success:.0f} eval_success={eval_succ:.2f} eps={eps:.2f}")

    agent.save(os.path.join(args.save_dir, "final.pt"))
    print("Training complete. Best eval success:", best_success)

if __name__ == "__main__":
    main()
