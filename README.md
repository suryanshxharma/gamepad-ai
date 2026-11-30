# 🎮 Gamepad AI

> **Autonomous AI Game-Playing, Self-Improving Speedrunning & Automated Playtesting Framework.**

Gamepad AI is a framework designed to build, test, and benchmark autonomous AI game agents across retro emulators (NES, SNES) and modern game engines (Godot, Unity). It combines **Episodic Mistake-Learning & Adaptation**, **Continuous Multi-Strategy Speedrun Optimization**, **Warm-Started Reinforcement Learning (PPO)**, and **Live HUD Telemetry Recording**.

---

## 🌟 Key Capabilities

- **Self-Improving Mistake Adaptation (`interactive_learner.py`)**:
  - The bot can start with **zero prior knowledge** of enemy positions, pits, or obstacles.
  - When Mario encounters a hazard or dies, the engine captures the exact failure state ($X$, velocity, step), backtracks along the physics trajectory, systematically discovers jump takeoffs, and permanently registers the solution into memory (`replays/episodic_memory.json`).
  - **Dynamic Obstacle Re-Decision Loop**: If Mario gets blocked by an obstacle or staircase step, it automatically detects that velocity has stopped, resets the NES jump buffer, and chains adaptive vault leaps (`Right + A + B`) over each step to conquer obstacles dynamically.
- **Autonomous Multi-Strategy Speed Optimization**:
  - Once the level is mastered, the bot automatically transitions into **Speedrun Optimization Mode**.
  - Deploys 4 autonomous speed-improvement operators:
    1. **Airtime Pruning**: Deletes redundant mid-air hops so Mario stays on the ground sprinting at maximum speed ($3.0\text{ px/frame}$).
    2. **Jump Arc Tightening**: Trims flight durations to pull Mario back to ground acceleration earlier.
    3. **Late Takeoff Nudging**: Shifts jump takeoffs closer to obstacles to minimize airborne distance.
    4. **Low Flagpole Trigger**: Automatically targets the bottom base block of the flagpole to eliminate the 1.5s sliding animation delay.
  - **New Record**: Smashed the completion time down to **1,136 frames (18.933 seconds)**, matching world-class TAS/human speedrun standards!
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
│   │   ├── episodic_learner.py       # Mistake-memory adaptation & multi-strategy speed optimizer
│   │   ├── interactive_learner.py    # Multi-episode live learning & speedrun runner
│   │   ├── evolutionary_optimizer.py # Speedrun genome mutation engine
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
│   ├── episodic_memory.json          # Persistent learned hazard-solution & record memory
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

### 3. Run Autonomous Speed Optimization
Watch the bot continuously test micro-optimizations across runs to beat its own all-time record:

```bash
python gamepad_ai/agents/interactive_learner.py --episodes 10 --render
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
| **Initial Calibrated Run** | 19.75s | 1,185 | B-Dash Sprint |
| **Learned with Staircase Recovery** | 19.62s | 1,177 | Dynamic Re-Decision & Vaulting |
| **Pruned Airtime Hops** | 19.08s | 1,145 | Maximized Ground Sprint Acceleration |
| **Gamepad AI (Sub-19s Record)** | **18.93s** | **1,136** | **Low-Flagpole Base Grab + Flight Arc Tightening** |

---

## 📄 License
MIT License.
