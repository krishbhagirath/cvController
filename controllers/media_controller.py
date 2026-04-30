"""
Media controller using pynput to simulate media key presses.
"""

from pynput.keyboard import Controller, Key


class MediaController:
    """Simulates media key presses (play/pause, next, previous)."""

    def __init__(self):
        self._keyboard = Controller()

    def play_pause(self):
        """Toggle play / pause."""
        self._keyboard.press(Key.media_play_pause)
        self._keyboard.release(Key.media_play_pause)

    def next_track(self):
        """Skip to next track."""
        self._keyboard.press(Key.media_next)
        self._keyboard.release(Key.media_next)

    def previous_track(self):
        """Go to previous track."""
        self._keyboard.press(Key.media_previous)
        self._keyboard.release(Key.media_previous)

    def volume_up(self):
        """System volume up (via media key)."""
        self._keyboard.press(Key.media_volume_up)
        self._keyboard.release(Key.media_volume_up)

    def volume_down(self):
        """System volume down (via media key)."""
        self._keyboard.press(Key.media_volume_down)
        self._keyboard.release(Key.media_volume_down)

    def mute(self):
        """Toggle system mute (via media key)."""
        self._keyboard.press(Key.media_volume_mute)
        self._keyboard.release(Key.media_volume_mute)
