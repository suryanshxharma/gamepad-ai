"""
Deterministic high-speed physics agent for Super Mario Bros Level 1-1.
Executes non-stop B-Dash sprint and sub-frame hazard vaults to clear the level in ~19.75s (1185 frames).
"""

from typing import List, Tuple, Optional
import cv2
import numpy as np

# Calibrated Jump Windows for Super Mario Bros Level 1-1
DEFAULT_SPEEDRUN_WINDOWS: List[Tuple[int, int]] = [
    (267, 292),    # Goomba 1 vault
    (389, 414),    # Pipe 1 vault
    (551, 576),    # Pipe 2 vault
    (710, 735),    # Pipe 3 vault
    (854, 879),    # Goomba 4 vault
    (1093, 1118),  # Chasm 1 sprint leap
    (1366, 1391),  # Chasm 2 sprint leap
    (1486, 1511),  # Pipe 5 vault
    (1636, 1661),  # Goomba 5 vault
    (1762, 1787),  # Goomba 6 vault
    (1918, 1943),  # Chasm 3 sprint leap
    (2005, 2025),  # Goomba group leap
    (2076, 2121),  # Ascending staircase hop 1
    (2167, 2187),  # Ascending staircase hop 2
    (2291, 2336),  # Pyramid 2 ascending hop 1
    (2339, 2364),  # Pyramid 2 ascending hop 2
    (2439, 2464),  # Pyramid 2 leap off
    (2568, 2588),  # Pre-flag staircase hop 1
    (2724, 2749),  # Pre-flag staircase hop 2
    (2816, 2841),  # Pre-flag staircase hop 3
    (2902, 2942),  # Final high staircase hop 1
    (2945, 2970),  # Final high staircase hop 2
]

class MarioSpeedrunner:
    def __init__(self, jump_windows: Optional[List[Tuple[int, int]]] = None):
        self.jump_windows = jump_windows or DEFAULT_SPEEDRUN_WINDOWS
        self.step = 0
        self.max_x = 0

    def reset(self):
        self.step = 0
        self.max_x = 0

    def get_action(self, x: int, y: int) -> Tuple[int, str]:
        """
        Determines the optimal joypad action (from RIGHT_ONLY) for current state.
        RIGHT_ONLY:
            0: NOOP
            1: Right
            2: Right + A (Jump)
            3: Right + B (Sprint)
            4: Right + A + B (Sprint Jump)
        """
        self.step += 1
        self.max_x = max(self.max_x, x)

        if self.step < 1090:
            in_jump = any(sx <= x <= ex for sx, ex in self.jump_windows)
            act = 4 if in_jump else 3
            status = "SPRINT JUMP" if in_jump else "B-DASH FULL SPRINT"
        elif 1090 <= self.step <= 1091:
            act = 3
            status = "BUFFER RELEASE A"
        elif 1092 <= self.step <= 1170:
            act = 4
            status = "MAX HIGH LEAP OFF STAIRCASE"
        elif 1171 <= self.step <= 1174:
            act = 1
            status = "TOUCHDOWN RESET A"
        else:
            act = 2
            status = "GRAB FLAGPOLE!"

        return act, status
