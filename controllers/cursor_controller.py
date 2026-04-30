"""
Cursor controller using pynput to move the mouse and simulate clicks.
Includes smoothing to prevent jittery cursor movement.
"""

from collections import deque
from pynput.mouse import Controller, Button
import config


class CursorController:
    """Moves the system cursor and performs clicks based on hand position."""

    def __init__(self, screen_width: int, screen_height: int):
        self._mouse = Controller()
        self._screen_w = screen_width
        self._screen_h = screen_height

        # Smoothing buffers
        self._x_buffer: deque = deque(maxlen=config.CURSOR_SMOOTHING)
        self._y_buffer: deque = deque(maxlen=config.CURSOR_SMOOTHING)

    def move_to(self, norm_x: float, norm_y: float):
        """
        Move cursor to a position based on normalised hand coordinates (0–1).
        Applies smoothing and edge margin remapping.

        Args:
            norm_x: Normalised x from hand landmark (0 = left, 1 = right)
            norm_y: Normalised y from hand landmark (0 = top, 1 = bottom)
        """
        # Remap from [margin, 1-margin] → [0, 1] for more reachable range
        m = config.CURSOR_SCREEN_MARGIN
        norm_x = max(0.0, min(1.0, (norm_x - m) / (1.0 - 2 * m)))
        norm_y = max(0.0, min(1.0, (norm_y - m) / (1.0 - 2 * m)))

        # Map to screen pixels
        px = int(norm_x * self._screen_w)
        py = int(norm_y * self._screen_h)

        # Add to smoothing buffer
        self._x_buffer.append(px)
        self._y_buffer.append(py)

        # Compute smoothed position (average)
        smooth_x = int(sum(self._x_buffer) / len(self._x_buffer))
        smooth_y = int(sum(self._y_buffer) / len(self._y_buffer))

        # Move cursor
        self._mouse.position = (smooth_x, smooth_y)

    def click(self):
        """Perform a left click at the current cursor position."""
        self._mouse.click(Button.left)

    def get_position(self):
        """Get current cursor position."""
        return self._mouse.position
