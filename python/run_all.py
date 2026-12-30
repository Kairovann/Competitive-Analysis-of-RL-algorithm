"""Run every algorithm x variant x seed, one after another.
    python python/run_all.py
Safe to stop with Ctrl+C and start again: finished runs are skipped quickly,
an interrupted run continues from its last checkpoint.
"""
import os
import subprocess
import sys

STEPS = {"td3": 60_000, "sac": 60_000, "ppo": 400_000}
VARIANTS = ["baseline", "sharp", "disturbance", "partial"]
SEEDS = range(5)

train = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train.py")
for seed in SEEDS:                 # seed first: each full pass is a complete comparison
    for variant in VARIANTS:
        for algo, steps in STEPS.items():
            name = f"{algo}_{variant}_seed{seed}"
            done = os.path.join("results", name, "done")
            if os.path.exists(done):
                continue
            print(f"\n=== {name}", flush=True)
            subprocess.run([sys.executable, train, "--algo", algo, "--variant", variant,
                            "--seed", str(seed), "--steps", str(steps)], check=True)
            open(done, "w").close()
            buffer = os.path.join("results", name, "replay.pkl")
            if os.path.exists(buffer):
                os.remove(buffer)  # large, only needed to resume
