"""
Scroll controller using pynput to simulate mouse scroll events.
"""

from pynput.mouse import Controller


class ScrollController:
    """Simulates mouse scroll events."""

    def __init__(self):
        self._mouse = Controller()

    def scroll(self, delta_y: int):
        """
        Scroll vertically.
        Positive delta_y = scroll up, negative = scroll down.
        """
        if delta_y != 0:
            self._mouse.scroll(0, delta_y)
