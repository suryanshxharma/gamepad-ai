# 🎮 Gamepad AI

> **Autonomous AI Game-Playing, Self-Improving Speedrunning & Automated Playtesting Framework.**

Gamepad AI is a framework designed to build, test, and benchmark autonomous AI game agents across retro emulators (NES, SNES) and modern game engines (Godot, Unity). It combines **Episodic Mistake-Learning & Adaptation**, **Continuous Evolutionary Speedrun Optimization**, **Warm-Started Reinforcement Learning (PPO)**, and **Live HUD Telemetry Recording**.

---

## 🌟 Key Capabilities

- **Self-Improving Mistake Adaptation (`interactive_learner.py`)**:
  - The bot can start with **zero prior knowledge** of enemy positions, pits, or obstacles.
  - When Mario encounters a hazard or dies, the engine analyzes the failure state ($X$, velocity, step), backtracks along the physics trajectory, systematically discovers jump takeoffs, and permanently registers the solution into memory (`replays/episodic_memory.json`).
  - **Dynamic Obstacle Re-Decision Loop**: If Mario gets blocked by an obstacle or staircase step, it automatically detects that velocity has stopped, resets the NES jump buffer, and chains adaptive vault leaps (`Right + A + B`) over each step to conquer obstacles dynamically.
- **Continuous Evolutionary Speedrunning (`evolutionary_optimizer.py` & `self_learner.py`)**:
  - Tests micro-mutations on jump windows to shave off frames and increase ground sprint acceleration.
  - Rejects bad mutations that cause deaths, and permanently saves records whenever a run beats the previous personal best.
  - Clears Super Mario Bros Level 1-1 in **1,177 frames (~19.62s)**.
- **Deep Reinforcement Learning Pipeline (`train_rl.py` & `watch_rl.py`)**:
  - Warm-starts PPO networks with expert demonstration data (`speedrun_demo.npz`) and fine-tunes with custom velocity rewards, anti-camping timeouts, and flagpole bonuses.
- **Live On-Screen GUI & High-Definition Telemetry HUD**:
  - Watch live runs directly on your desktop display (`--render`) in 60 FPS with real-time HUD telemetry ($X$-position, frame counter, time in seconds, and live neural decision status).

---

## 📂 Project Structure

```text
gamepad-ai/
├── gamepad_ai/
│   ├── agents/
│   │   ├── episodic_learner.py       # Mistake-memory adaptation & obstacle recovery
│   │   ├── interactive_learner.py    # Multi-episode live learning session runner
│   │   ├── evolutionary_optimizer.py # Speedrun genome mutation & record optimizer
│   │   ├── self_learner.py           # Autonomous multi-generation evolution runner
│   │   ├── speedrunner.py            # Calibrated deterministic B-Dash agent
│   │   ├── ppo_learner.py            # Warm-started PPO policy network
│   │   ├── train_rl.py               # PPO training pipeline
│   │   └── watch_rl.py               # Policy visualizer & evaluation
│   ├── envs/
│   │   └── mario_env.py              # Grayscale downsampling & 4-frame stacking env
│   ├── vision/
│   │   ├── recorder.py               # HUD telemetry overlay & live GUI screen
│   │   └── softlock_engine.py        # Visual QA softlock detector
│   └── cli.py                        # Unified CLI entrypoint
├── replays/
│   ├── episodic_memory.json          # Persistent learned hazard-solution memory
│   ├── speedrun_genome.json          # Persistent evolutionary speedrun genome
│   └── progression_history.json      # Milestone progression history log
├── tests/
│   └── test_agents.py                # Unit tests
├── pyproject.toml                    # Package manifest
└── README.md
```

---

## 🚀 Quick Start

### 1. Installation
Clone the repository and install dependencies in your virtual environment:

```bash
git clone https://github.com/suryanshxharma/gamepad-ai.git
cd gamepad-ai
pip install -e .
```

### 2. Run the Adaptive Mistake-Learning Agent (Live On Screen)
Watch the bot learn from scratch, adapt to hazards upon death, and overcome obstacles live on your desktop:

```bash
# Watch Mario learn live on your screen
python gamepad_ai/agents/interactive_learner.py --episodes 5 --render

# Or start fresh from zero memory to watch the full learning progression
python gamepad_ai/agents/interactive_learner.py --episodes 5 --render --scratch
```

### 3. Run the Evolutionary Speedrun Optimizer
Run multi-generation optimization runs that mutate jump timings to beat the world record:

```bash
python gamepad_ai/agents/self_learner.py --episodes 5 --render
```

### 4. Run the Baseline Speedrunner
Execute the verified physics speedrunner:

```bash
python -m gamepad_ai.cli speedrun -o replays/speedrun_tape.mp4
```

### 5. Train & Evaluate Warm-Started Reinforcement Learning (PPO)
```bash
# Warm-start from demonstration and fine-tune via RL
python -m gamepad_ai.cli train-rl --demo speedrun_demo.npz --epochs 20 --steps 15000

# Watch the trained RL agent play
python -m gamepad_ai.cli watch-rl --model mario_rl_speedrunner.zip --output replays/rl_run.mp4
```

---

## 📊 Performance Benchmarks (Super Mario Bros 1-1)

| Agent Mode | Time (Seconds) | Total Frames | Strategy |
| :--- | :--- | :--- | :--- |
| **Human Baseline** | ~67.8s | 4,068 | Mixed Walk & Jump |
| **Initial Benchmark** | 19.75s | 1,185 | Calibrated B-Dash Sprint |
| **Gamepad AI (Self-Learned & Adapted)** | **19.62s** | **1,177** | **Dynamic Re-Decision & Vaulting** |

---

## 📄 License
MIT License.
