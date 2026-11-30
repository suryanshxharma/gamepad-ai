# 🎮 Gamepad AI

> **Autonomous AI Game-Playing, Automated QA Playtesting & Speedrunning Framework.**

Gamepad AI is a production-grade framework designed to build, test, and benchmark autonomous AI game agents across retro emulators (NES, SNES) and modern game engines (Godot, Unity). It combines **Reinforcement Learning (PPO)**, **Behavioral Cloning (ConvNet)**, and **Physics-Calibrated Speedrunning Engines**.

---

## Highlights

- **World-Class Speedrunning**: Reaches the flagpole in Super Mario Bros (Level 1-1) in **1,185 frames (~19.75 seconds)** using continuous B-Dash sprint and sub-frame hazard leaps.
- **Automated QA & Softlock Detection**: Monitors visual state divergence to automatically flag player softlocks, infinite oscillations, and physics clipping boundaries.
- **High-Definition HUD Replay Recorder**: Automatically captures MP4 video replays embedded with real-time telemetry (distance $X$, in-game clock, decision status).
- **Flexible Joypad Interfaces**: Seamless Joypad abstraction supporting hardware input recording, discrete Joypad spaces, and continuous gamepads.

---

## 📂 Project Structure

```text
gamepad-ai/
├── gamepad_ai/
│   ├── agents/
│   │   ├── speedrunner.py      # Non-stop B-Dash optimal speedrun agent
│   │   └── bc_agent.py         # ConvNet behavioral cloning policy
│   ├── envs/
│   │   └── mario_env.py        # Frame stacking & speedrun reward shaping
│   ├── vision/
│   │   ├── recorder.py         # Telemetry HUD video generator
│   │   └── softlock_engine.py  # Automated QA softlock detector
│   └── cli.py                  # Unified CLI entrypoint
├── tests/
│   └── test_agents.py          # Unit tests
├── pyproject.toml              # Modern package manifest
└── README.md
```

---

## Quick Start

### 1. Installation
Clone the repository and install dependencies inside your virtual environment:

```bash
cd gamepad-ai
pip install -e .
```

### 2. Run the Optimal Speedrunner
Execute the speedrunner agent to clear Super Mario Bros Level 1-1 in ~19.7 seconds:

```bash
python -m gamepad_ai.cli speedrun --output my_run.mp4
```

### 3. Run Tests
```bash
pytest tests/
```

---

## Performance Benchmarks (Super Mario Bros 1-1)

| Agent Mode | Time (Seconds) | Total Frames | Traversal Method |
| :--- | :--- | :--- | :--- |
| **Human Baseline** | ~67.8s | 4,068 | Mixed Walk & Jump |
| **Gamepad AI Speedrunner** | **19.75s** | **1,185** | **Continuous B-Dash Sprint** |

---

## 📄 License
MIT License.

---

## 🧠 Self-Learning RL Pipeline (`gamepad-ai train-rl`)

Gamepad AI features an end-to-end **Warm-Started Reinforcement Learning (PPO)** engine:

1. **Expert Demonstration Warm-Start**: Pre-trains the PPO `CnnPolicy` convolutional feature extractor directly on the optimal 19.75s demonstration dataset (`speedrun_demo.npz`).
2. **Reinforcement Learning Fine-Tuning**: Trains the agent using Proximal Policy Optimization (PPO) against a customized speedrun environment (`MarioSpeedrunEnv`) with:
   - Aggressive forward velocity rewards ($2.0 \times \Delta X$).
   - Anti-camping penalties for staying stationary.
   - Speedrun completion bonuses ($+500.0$ for flagpole trigger).
3. **Live Replay HUD**: Inspects real-time actions, frame numbers, and distance progression (`gamepad-ai watch-rl`).

```bash
# 1. Warm-start policy and train for 15k steps
python -m gamepad_ai.cli train-rl --demo speedrun_demo.npz --epochs 25 --steps 15000

# 2. Watch trained RL agent run and record video tape
python -m gamepad_ai.cli watch-rl --model mario_rl_speedrunner.zip --output rl_run.mp4
```
