"""Train PPO on the track environment.
    python python/train_ppo.py --steps 500000 --seed 0
Writes results/ppo_track<N>_seed<S>/ : config.json, monitor.csv, evaluations.npz,
best_model.zip, final_model.zip, curve.png
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env

from baselines import POLICIES
from gym_wrapper import ArcadeEnv


def baseline_return(track):
    env = ArcadeEnv("track", track_index=track)
    obs, _ = env.reset(seed=0)
    total, done = 0.0, False
    while not done:
        obs, r, term, trunc, _ = env.step(POLICIES["track"](obs))
        total, done = total + r, term or trunc
    return total


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=500_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--track", type=int, default=3)
    a = p.parse_args()

    out = os.path.join("results", f"ppo_track{a.track}_seed{a.seed}")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(vars(a) | {"algorithm": "PPO", "hyperparameters": "SB3 defaults", "n_envs": 8}, f, indent=2)

    kw = {"game": "track", "track_index": a.track}
    env = make_vec_env(ArcadeEnv, n_envs=8, seed=a.seed, env_kwargs=kw, monitor_dir=out)
    eval_env = make_vec_env(ArcadeEnv, n_envs=1, seed=1000 + a.seed, env_kwargs=kw)
    callback = EvalCallback(eval_env, best_model_save_path=out, log_path=out,
                            eval_freq=20_000 // 8, n_eval_episodes=1, deterministic=True)

    model = PPO("MlpPolicy", env, seed=a.seed, device="cpu", verbose=0)
    model.learn(a.steps, callback=callback)
    model.save(os.path.join(out, "final_model"))

    data = np.load(os.path.join(out, "evaluations.npz"))
    base = baseline_return(a.track)
    plt.figure(figsize=(8, 4.5))
    plt.plot(data["timesteps"], data["results"].mean(axis=1), label="PPO (deterministic eval)")
    plt.axhline(base, ls="--", color="gray", label=f"hand-coded controller ({base:.0f})")
    plt.xlabel("environment steps")
    plt.ylabel("episode return")
    plt.title(f"PPO, track {a.track}, seed {a.seed}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "curve.png"), dpi=150)
    for t, r, l in zip(data["timesteps"], data["results"], data["ep_lengths"]):
        print(t, round(float(r.mean()), 1), int(l.mean()))


if __name__ == "__main__":
    main()
