"""
Brightness controller using screen-brightness-control.
"""

import screen_brightness_control as sbc


class BrightnessController:
    """Controls screen brightness via WMI / DDC."""

    def get_brightness(self) -> int:
        """Get current brightness (0 – 100)."""
        try:
            val = sbc.get_brightness()
            # sbc.get_brightness() may return a list for multiple monitors
            if isinstance(val, list):
                return val[0]
            return val
        except Exception:
            return 50  # Fallback

    def set_brightness(self, level: int):
        """Set brightness to an absolute level (clamped to 0 – 100)."""
        level = max(0, min(100, int(level)))
        try:
            sbc.set_brightness(level)
        except Exception as e:
            print(f"[BrightnessController] Could not set brightness: {e}")

    def adjust_brightness(self, delta: int):
        """Increment / decrement brightness by delta."""
        current = self.get_brightness()
        self.set_brightness(current + delta)
