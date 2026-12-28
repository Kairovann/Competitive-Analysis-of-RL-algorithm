<div align="center">

# Comparative Analysis of Reinforcement Learning Algorithms

### PPO, TD3 and SAC in a custom C++ physics environment

![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?style=for-the-badge&logo=cplusplus&logoColor=white)
![Python](https://img.shields.io/badge/Python-3-3776AB?style=for-the-badge&logo=python&logoColor=white)
![raylib](https://img.shields.io/badge/raylib-5.5-000000?style=for-the-badge)
![Gymnasium](https://img.shields.io/badge/Gymnasium-API-0081A5?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-In%20development-orange?style=for-the-badge)

[Overview](#overview) · [Environments](#environments) · [Quick start](#quick-start) · [Usage](#usage) · [Roadmap](#roadmap)

</div>

---

## Overview

Four 2D games written from scratch, each playable by a human and each available as a headless reinforcement learning environment. The goal is to compare **PPO**, **TD3** and **SAC** on:

- Convergence speed
- Training stability
- Sample efficiency

> **Status:** the games, environments, Python wrapper and hand-coded baselines are in place. PPO training on `track` is working; TD3, SAC and the comparative analysis are pending.

```mermaid
flowchart LR
    A[C++ headless environments] -->|pybind11| B[rlenv module]
    B --> C[Gymnasium wrapper]
    C --> D[PPO working<br/>TD3 and SAC planned]
    A -. same rules .- E[raylib arcade app]
```

## Environments

All actions are continuous in `[-1, 1]`. Observations are clipped to the same range. The timestep is fixed at 1/60 s.

| Environment | Observations | Actions | Task | Reward |
|---|---:|---:|---|---|
| `flappy` | 6 | 1 | Pass through pipes | +0.01 per step, +1 per pipe, -1 on death |
| `platformer` | 292 | 2 | Reach the flag | Progress, coins and stomps; -0.002 per step, -2 on death, +10 at flag |
| `traffic` | 14 | 2 | Dodge cars on 3 lanes | Distance travelled, -5 on crash |
| `track` | 3 + 2 × lookahead (default 11) | 2 | Complete a lap | Progress, off-track penalty, crash penalty, lap bonus |

The `track` environment includes **25 tracks**.

### Experiment controls (`track`)

| Parameter | Default | Effect |
|---|---:|---|
| `track_index` | 3 | Track selection, 0 to 24 |
| `lookahead` | 4 | Centreline points visible to the agent, 0 to 8 |
| `hide_speed` | `False` | Partial observation |
| `obs_noise` | 0.0 | Gaussian noise on observations |
| `friction_scale` | 1.0 | Friction multiplier |
| `drag_scale` | 1.0 | Drag multiplier |
| `disturbance` | 0.0 | Random heading kicks |
| `random_start` | `False` | Seeded random start position |

## Quick start

**Requirements:** CMake 3.14+, a C++17 compiler, Python 3, and raylib (or let CMake download it).

```bash
git clone https://github.com/Kairovann/Competitive-Analysis-of-RL-algorithm.git
cd Competitive-Analysis-of-RL-algorithm
pip install numpy gymnasium pybind11 stable-baselines3 matplotlib
```

Build the arcade app and the Python module:

```bash
cmake -S . -B build -DRAYLIB_FETCH=ON -DBUILD_PYTHON=ON \
      -Dpybind11_DIR=$(python -m pybind11 --cmakedir)
cmake --build build -j
```

Play:

```bash
cd build && ./Arcade
```

## Usage

Run from the `python/` directory:

```python
from gym_wrapper import ArcadeEnv

env = ArcadeEnv("track", track_index=3, lookahead=4)
obs, info = env.reset(seed=0)

for _ in range(1000):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()
```

If the module is not found, set `RLENV_PATH` to the folder containing `rlenv*.so`.

### Train PPO

```bash
python python/train_ppo.py --steps 600000 --seed 0
```

### Tests

```bash
python python/test_envs.py
```

Checks Gymnasium API compliance, determinism, baseline controllers on every environment, all 25 tracks, and the difficulty settings.

C++ smoke test and benchmark:

```bash
cmake --build build --target EnvBench && ./build/EnvBench
```

## Controls

| Game | Keys |
|---|---|
| Flappy Bird | `Space` / `Up` / click: flap |
| Platformer | `A` `D` / arrows: move. `Space` / `W` / `Up`: jump. `R`: restart |
| Track Racer | `Up` `Down`: throttle. `Left` `Right`: steer. Click: pick track. `R`: reset |
| Traffic Dodge | `A` `D` / arrows: change lane. `Up`: boost. `Down`: brake |

`Esc` returns to the menu.

## Project structure

```text
.
├── engine/          Track, agent and math (no raylib)
├── rl_interface/    Headless environments and pybind11 bindings
├── python/          Gymnasium wrapper, baselines, tests
├── games/           Arcade games and menu
├── render/          raylib drawing
├── assets/          Font
└── CMakeLists.txt
```

## Roadmap

- [x] Custom track engine
- [x] Four playable games
- [x] Headless environments with seeded resets
- [x] Gymnasium wrapper and baseline controllers
- [x] PPO training on `track`
- [ ] TD3 and SAC training
- [ ] Evaluation across environment variations
- [ ] Plots and comparative report

## Team

BTech CSE final year project, Royal Global University.

| Members | Guide |
|---|---|
| Neeraj Kumar Sharma<br/>Neelav Baishya<br/>Rajib Medhi | Mr. Nayan Jyoti Kalita |
