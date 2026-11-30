"""
High-definition video replay recorder with HUD telemetry overlay.
"""

from typing import Tuple, Optional
import cv2
import numpy as np

class HUDVideoRecorder:
    def __init__(self, filename: str, resolution: Tuple[int, int] = (768, 720), fps: int = 60, render_screen: bool = False):
        self.filename = filename
        self.width, self.height = resolution
        self.fps = fps
        self.render_screen = render_screen
        self.window_name = "Gamepad AI - Live Neural Game Screen"
        self.writer = cv2.VideoWriter(
            filename,
            cv2.VideoWriter_fourcc(*'mp4v'),
            fps,
            (self.width, self.height)
        )

    def write_frame(
        self,
        raw_rgb: np.ndarray,
        step: int,
        x_pos: int,
        max_x: int,
        status: str,
        flag: bool = False
    ):
        resized = cv2.resize(raw_rgb, (self.width, self.height), interpolation=cv2.INTER_NEAREST)
        frame_bgr = cv2.cvtColor(resized, cv2.COLOR_RGB2BGR)

        time_sec = step / float(self.fps)
        hud_text = f"GAMEPAD-AI | X: {x_pos}/3161 | Time: {time_sec:.2f}s (Frame: {step}) | {status}"
        cv2.putText(frame_bgr, hud_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)

        if flag or max_x >= 3161:
            cv2.putText(
                frame_bgr,
                f"🏆 LEVEL CLEARED IN {time_sec:.2f}s! (WORLD CLASS)",
                (self.width // 2 - 320, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                3
            )

        self.writer.write(frame_bgr)

        if self.render_screen:
            cv2.imshow(self.window_name, frame_bgr)
            cv2.waitKey(1)

    def close(self):
        self.writer.release()
        if self.render_screen:
            cv2.destroyAllWindows()
