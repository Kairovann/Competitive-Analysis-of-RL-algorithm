"""Train PPO, SAC or TD3 on the track environment with one shared evaluation.
    python python/train.py --algo sac --steps 100000 --seed 0
Run again with a larger --steps to continue from the last checkpoint.
Writes results/<algo>_<variant>_seed<S>/ : metrics.csv, model.zip, curve.png
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.noise import NormalActionNoise

from gym_wrapper import ArcadeEnv

ALGOS = {"ppo": PPO, "sac": SAC, "td3": TD3}
# one change from the baseline per variant
VARIANTS = {
    "baseline":    {"track_index": 3},
    "sharp":       {"track_index": 6},                        # Narrow serpentine
    "disturbance": {"track_index": 3, "disturbance": 3.0},    # random heading kicks
    "partial":     {"track_index": 3, "hide_speed": True},    # agent cannot see its speed
}
FIELDS = ["steps", "return", "success_rate", "lap_time_s"]


def evaluate(model, settings, episodes=10):
    """Same 10 seeded random starts for every algorithm. 60 environment steps = 1 s."""
    env = ArcadeEnv("track", random_start=True, **settings)
    returns, laps = [], []
    for seed in range(episodes):
        obs, _ = env.reset(seed=seed)
        total, steps, done = 0.0, 0, False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(action)
            total, steps, done = total + r, steps + 1, term or trunc
        returns.append(total)
        if info["success"]:
            laps.append(steps / 60)
    return [float(np.mean(returns)), len(laps) / episodes,
            float(np.mean(laps)) if laps else float("nan")]


class Checkpoint(BaseCallback):
    def __init__(self, out, settings, every=5_000):
        super().__init__()
        self.out, self.settings, self.every = out, settings, every
        self.next = every

    def _on_training_start(self):
        self.next = (self.num_timesteps // self.every + 1) * self.every

    def _on_step(self):
        if self.num_timesteps >= self.next:
            row = [self.num_timesteps] + evaluate(self.model, self.settings)
            with open(os.path.join(self.out, "metrics.csv"), "a", newline="") as f:
                csv.writer(f).writerow(row)
            print("steps %d  return %.1f  success %.0f%%  lap %.1f s" % (row[0], row[1], 100 * row[2], row[3]), flush=True)
            self.model.save(os.path.join(self.out, "model"))
            if hasattr(self.model, "save_replay_buffer"):
                self.model.save_replay_buffer(os.path.join(self.out, "replay.pkl"))
            self.next += self.every
        return True


def plot(out, title):
    with open(os.path.join(out, "metrics.csv")) as f:
        rows = list(csv.DictReader(f))
    x = [int(r["steps"]) for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, key in zip(axes, FIELDS[1:]):
        ax.plot(x, [float(r[key]) for r in rows])
        ax.set_title(key)
        ax.set_xlabel("environment steps")
        ax.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "curve.png"), dpi=150)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=ALGOS, required=True)
    p.add_argument("--steps", type=int, default=100_000, help="total steps to reach")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--variant", choices=VARIANTS, default="baseline")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()

    out = os.path.join("results", f"{a.algo}_{a.variant}_seed{a.seed}")
    os.makedirs(out, exist_ok=True)
    env = make_vec_env(ArcadeEnv, n_envs=8 if a.algo == "ppo" else 1, seed=a.seed,
                       env_kwargs={"game": "track", **VARIANTS[a.variant]})
    path = os.path.join(out, "model.zip")
    resume = os.path.exists(path)
    if resume:
        model = ALGOS[a.algo].load(path, env=env, device=a.device)
        buffer = os.path.join(out, "replay.pkl")
        if os.path.exists(buffer):
            model.load_replay_buffer(buffer)
    else:
        extra = {} if a.algo == "ppo" else {"buffer_size": 300_000}
        if a.algo == "td3":
            # TD3's policy is deterministic: without added noise it barely explores
            extra["action_noise"] = NormalActionNoise(np.zeros(2), 0.1 * np.ones(2))
        model = ALGOS[a.algo]("MlpPolicy", env, seed=a.seed, device=a.device, **extra)
        with open(os.path.join(out, "metrics.csv"), "w", newline="") as f:
            csv.writer(f).writerow(FIELDS)

    remaining = a.steps - model.num_timesteps
    if remaining > 0:
        model.learn(remaining, callback=Checkpoint(out, VARIANTS[a.variant]), reset_num_timesteps=not resume)
    plot(out, f"{a.algo.upper()}, {a.variant}, seed {a.seed}")


if __name__ == "__main__":
    main()
