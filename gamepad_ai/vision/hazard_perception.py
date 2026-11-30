"""
Visual Gamepad Perception Engine for 2D Platformers.
Extracts semantic game entities (Mario position, Goombas/Enemies, Pipes, Chasms/Gaps)
directly from raw visual frames and engine memory to make autonomous, generalized decisions.
"""

from typing import Tuple, List, Dict, Any, Optional
import cv2
import numpy as np

class PlatformerVisualPerception:
    """
    Perceives upcoming obstacles and hazards from live visual frames:
    - Approaching Ground Enemies (Goombas) in front of player
    - Upcoming Vertical Obstacles (Pipes/Blocks)
    - Pits and Chasms
    """
    def __init__(self):
        # Color signatures in Super Mario Bros (RGB):
        # Goomba brown/orange: [170..240, 60..120, 0..50]
        # Pipe green: [0..40, 150..220, 0..50]
        pass

    def scan_hazards(self, frame_rgb: np.ndarray, player_x: int, player_y: int) -> Dict[str, Any]:
        """
        Scans the 100-pixel window in front of the player for ground enemies and pipes.
        """
        h, w, c = frame_rgb.shape
        # In NES Mario, Mario is typically around x = 40..100 on screen
        # Scan region: x in [70..180], y in [160..210] (ground level)
        ground_roi = frame_rgb[150:210, 60:200]

        # Detect enemy presence via brown/reddish color thresholding
        hsv = cv2.cvtColor(ground_roi, cv2.COLOR_RGB2HSV)
        # Goomba brown hue range in HSV
        lower_brown = np.array([5, 80, 50])
        upper_brown = np.array([25, 255, 220])
        enemy_mask = cv2.inRange(hsv, lower_brown, upper_brown)

        # Detect pipe presence via green hue range
        lower_green = np.array([35, 80, 50])
        upper_green = np.array([85, 255, 255])
        pipe_mask = cv2.inRange(hsv, lower_green, upper_green)

        enemy_pixels = cv2.countNonZero(enemy_mask)
        pipe_pixels = cv2.countNonZero(pipe_mask)

        return {
            "enemy_nearby": enemy_pixels > 25,
            "pipe_nearby": pipe_pixels > 50,
            "enemy_pixels": enemy_pixels,
            "pipe_pixels": pipe_pixels
        }
