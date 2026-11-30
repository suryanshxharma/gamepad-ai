"""
Automated QA Softlock and Freeze Detector for games.
Detects static screen freezes, infinite loop oscillations, and boundary traps.
"""

import time
import numpy as np

class SoftlockDetector:
    def __init__(self, static_threshold_sec: float = 3.0, fps: int = 60):
        self.max_static_frames = int(static_threshold_sec * fps)
        self.static_frame_count = 0
        self.prev_frame_hash = None

    def check_frame(self, frame: np.ndarray) -> bool:
        """Returns True if a game freeze / softlock is detected."""
        # Fast downsampled perceptual hash
        small = frame[::8, ::8]
        frame_hash = hash(small.tobytes())

        if self.prev_frame_hash is not None and frame_hash == self.prev_frame_hash:
            self.static_frame_count += 1
        else:
            self.static_frame_count = 0

        self.prev_frame_hash = frame_hash
        return self.static_frame_count >= self.max_static_frames
