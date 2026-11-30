"""
True Episodic Learning Agent with Death-Memory & Adaptive Search.

How it works:
1. Starts with zero prior knowledge of hazards (just pure default sprint forward).
2. Runs until it encounters a hazard and DIES (e.g., at X=315).
3. LEARNS FROM MISTAKE:
   - Registers the exact failure state (death coordinate X, velocity, action).
   - Backtracks to the decision horizon before the death (X - offset).
   - Generates and tests alternative actions (Early Jump, Mid Jump, High Vault).
   - Evaluates whether the adaptation beats the obstacle.
4. Preserves and updates its learned obstacle-solution tree so it never dies to that hazard again.
5. Continues this cycle until it reaches the Flagpole at X = 3161.
"""

import os
import json
from typing import Dict, Any, Tuple, List, Optional
import cv2
import numpy as np
import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import RIGHT_ONLY

class EpisodicMemoryAgent:
    def __init__(self, memory_file: str = "replays/episodic_memory.json"):
        self.memory_file = memory_file
        self.memory = self._load_memory()
        self.prev_x = 40
        self.stuck_cnt = 0
        self.recovery_mode = 0
        # Memory structure:
        # { "jump_windows": [[start_x, end_x], ...], "deaths": [{"x": int, "step": int, ...}] }

    def reset_episode(self):
        self.prev_x = 40
        self.stuck_cnt = 0
        self.recovery_mode = 0

    def _load_memory(self) -> Dict[str, Any]:
        if os.path.exists(self.memory_file):
            try:
                with open(self.memory_file, "r") as f:
                    data = json.load(f)
                    if "record" not in data:
                        data["record"] = {
                            "best_steps": 1177,
                            "best_time_sec": 19.62,
                            "generations": 0
                        }
                    return data
            except Exception:
                pass
        return {
            "jump_windows": [],
            "death_log": [],
            "record": {
                "best_steps": 9999,
                "best_time_sec": 999.0,
                "generations": 0
            }
        }

    def save_memory(self):
        os.makedirs(os.path.dirname(self.memory_file), exist_ok=True)
        # Deduplicate and sort jump windows before saving
        unique_windows = []
        for w in sorted(self.memory["jump_windows"], key=lambda item: item[0]):
            if w not in unique_windows:
                unique_windows.append(w)
        self.memory["jump_windows"] = unique_windows

        with open(self.memory_file, "w") as f:
            json.dump(self.memory, f, indent=2)

    def optimize_record(self, steps: int, max_x: int, flag: bool) -> bool:
        """
        Speedrun Optimization Feedback:
        Evaluates completion time against all historical runs.
        Saves new personal bests if faster, and discards slower/failed mutations.
        """
        record = self.memory.setdefault("record", {
            "best_steps": 1177,
            "best_time_sec": 19.62,
            "generations": 0
        })
        record["generations"] += 1
        current_time_sec = round(steps / 60.0, 3)

        if flag and steps < record["best_steps"]:
            shaved_frames = record["best_steps"] - steps
            shaved_sec = round(shaved_frames / 60.0, 3)
            print(f"🔥 NEW ALL-TIME RECORD! Cleared level in {steps} frames ({current_time_sec}s)!")
            print(f"⚡ Shaved {shaved_frames} frames ({shaved_sec}s) off previous best!")
            record["best_steps"] = steps
            record["best_time_sec"] = current_time_sec
            self.save_memory()
            return True
        elif flag:
            print(f"✅ Level Cleared in {steps} frames ({current_time_sec}s). All-Time Record: {record['best_steps']} frames ({record['best_time_sec']}s).")
            self.save_memory()
            return False
        else:
            print(f"💥 Run failed at X = {max_x} (Step {steps}). Discarding mutation.")
            return False

    def mutate_for_speed(self) -> List[List[int]]:
        """
        Autonomous Multi-Strategy Speed Optimization:
        1. Pruning: Test dropping redundant air-hops so Mario stays on ground sprinting at 3.0 px/frame.
        2. Tightening: Shaves 2-6 pixels off jump durations to reduce flight time.
        3. Takeoff Nudging: Shifts takeoff +-1..2 pixels closer to obstacles.
        4. Low Flagpole Optimization: Shaves trigger coordinate for the flagpole descent.
        """
        import random
        import copy
        mutated = copy.deepcopy(self.memory["jump_windows"])
        if not mutated:
            return mutated

        strategy = random.choice(["tighten", "tighten", "prune", "shift", "flag"])

        if strategy == "prune" and len(mutated) > 16:
            # Drop a random window
            idx = random.randint(0, len(mutated) - 1)
            del mutated[idx]
        elif strategy == "tighten":
            idx = random.randint(0, len(mutated) - 1)
            sx, ex = mutated[idx]
            delta = random.randint(2, 5)
            if ex - delta > sx + 12:
                mutated[idx] = [sx, ex - delta]
        elif strategy == "shift":
            idx = random.randint(0, len(mutated) - 1)
            sx, ex = mutated[idx]
            delta = random.choice([-2, -1, 1, 2])
            mutated[idx] = [max(40, sx + delta), ex]
        elif strategy == "flag":
            current_fx = self.memory.get("record", {}).get("flag_trigger_x", 3135)
            new_fx = max(3130, current_fx + random.choice([-2, -1, 1]))
            self.memory.setdefault("record", {})["flag_trigger_x"] = new_fx

        return mutated

    def clear_memory(self):
        """Reset learned memory to demonstrate learning completely from scratch."""
        self.memory = {"jump_windows": [], "death_log": []}
        self.save_memory()

    def get_action(self, x: int, y: int, step: int) -> Tuple[int, str]:
        # Track if Mario is blocked/stuck against an obstacle or staircase
        if x == self.prev_x:
            self.stuck_cnt += 1
        else:
            self.stuck_cnt = 0
        self.prev_x = x

        # Autonomous Decision Making: If blocked by a step or obstacle, try alternate actions!
        # Step 1: Release A button (Joypad 3 = Right + Sprint) for 1-2 frames to clear NES jump buffer
        # Step 2: Trigger full vault jump (Joypad 4 = Right + Jump + Sprint) to leap over the step
        if self.stuck_cnt >= 3 and self.recovery_mode == 0:
            self.recovery_mode = 1

        if self.recovery_mode == 1:
            self.recovery_mode = 2
            return 3, "DECISION: RELEASE A JUMP BUFFER"
        elif 2 <= self.recovery_mode <= 24:
            self.recovery_mode += 1
            return 4, f"DECISION: ADAPTIVE VAULT LEAP ({self.recovery_mode - 1}/24)"
        else:
            self.recovery_mode = 0

        # Flagpole sequence: grab the low base block as soon as within range to trigger castle walkaway
        flag_trigger_x = self.memory.get("record", {}).get("flag_trigger_x", 3135)
        if x >= flag_trigger_x:
            return 2, "GRAB FLAGPOLE"

        # Check learned jump solutions
        for (sx, ex) in self.memory["jump_windows"]:
            if sx <= x <= ex:
                return 4, f"LEARNED ACTION: JUMP HAZARD ({sx}..{ex})"

        # Default naive action: sprint forward
        return 3, "DEFAULT ACTION: SPRINT"

    def learn_from_death(self, death_x: int, death_step: int, env=None) -> bool:
        """
        Active Learning Procedure:
        Given a death or obstacle block at death_x, test jump adaptations in the preceding window
        until finding a solution that successfully clears the obstacle.
        """
        print(f"\n🧠 [LEARNING PROCEDURE INITIATED] Obstacle encountered at X = {death_x} (Step {death_step})")
        print(f"Analyzing preceding physics trajectory to adapt behavior...")

        self.memory["death_log"].append({
            "death_x": death_x,
            "death_step": death_step
        })

        best_window = None
        best_progress = death_x

        # Systematically probe adaptations (jump start offsets and durations)
        for jump_len in [25, 30, 40, 50]:
            for offset in range(5, 120, 8):
                sx = death_x - offset - jump_len
                ex = sx + jump_len
                if sx < 40:
                    continue

                test_windows = sorted(self.memory["jump_windows"] + [[sx, ex]])
                cleared, new_x = self._test_candidate_windows(test_windows, max_steps=death_step + 120)

                if new_x > best_progress:
                    best_progress = new_x
                    best_window = [sx, ex]
                    print(f"  → Testing leap at X={sx}..{ex}: Survived past X={death_x} to X={new_x}!")
                    if new_x > death_x + 50 or cleared:
                        break
            if best_window and best_progress > death_x + 50:
                break

        if best_window:
            self.memory["jump_windows"].append(best_window)
            self.memory["jump_windows"].sort(key=lambda w: w[0])
            self.save_memory()
            print(f"✅ [LEARNED FROM MISTAKE]: Registered permanent solution window: {best_window}")
            print(f"Obstacle cleared! Progress increased from X={death_x} to X={best_progress}\n")
            return True
        else:
            print(f"❌ Failed to find adaptation for obstacle at X={death_x}")
            return False

    def _test_candidate_windows(self, windows: List[List[int]], max_steps: int = 1500) -> Tuple[bool, int]:
        env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0', render_mode='rgb_array')
        env = JoypadSpace(env, RIGHT_ONLY)
        obs, info = env.reset()

        step = 0
        max_x = 0
        prev_x = 40
        stuck_cnt = 0
        flag = False

        while step < max_steps:
            step += 1
            x = info.get('x_pos', 40)
            max_x = max(max_x, x)

            if x == prev_x:
                stuck_cnt += 1
            else:
                stuck_cnt = 0
            prev_x = x

            in_jump = any(sx <= x <= ex for sx, ex in windows)
            act = 4 if in_jump else 3

            obs, reward, terminated, truncated, info = env.step(act)
            if info.get('flag_get', False) or x >= 3161:
                flag = True
                break
            if terminated or stuck_cnt >= 40:
                break

        env.close()
        return flag, max_x
