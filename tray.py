"""
System tray icon for the Gesture Controller.

Provides Start / Stop / Show Preview / Quit controls and sends
desktop notifications when gesture mode changes.
"""

import threading
from PIL import Image, ImageDraw
import pystray
from pystray import MenuItem as Item


class TrayIcon:
    """
    System tray icon with a context menu to control the gesture controller.
    """

    def __init__(self, on_start=None, on_stop=None, on_toggle_preview=None, on_quit=None):
        """
        Args:
            on_start:          Callback when "Start Tracking" is clicked.
            on_stop:           Callback when "Stop Tracking" is clicked.
            on_toggle_preview: Callback when "Toggle Camera Preview" is clicked.
            on_quit:           Callback when "Quit" is clicked.
        """
        self._on_start = on_start or (lambda: None)
        self._on_stop = on_stop or (lambda: None)
        self._on_toggle_preview = on_toggle_preview or (lambda: None)
        self._on_quit = on_quit or (lambda: None)

        self._tracking = False
        self._icon: pystray.Icon = None

    # ────────────────────────────────────────────────────────
    # Public API
    # ────────────────────────────────────────────────────────

    def run(self):
        """
        Run the tray icon (blocking). Call this on the main thread.
        """
        image = self._create_icon_image()
        menu = pystray.Menu(
            Item("✋ Start Tracking", self._handle_start,
                 visible=lambda item: not self._tracking),
            Item("⏹ Stop Tracking", self._handle_stop,
                 visible=lambda item: self._tracking),
            pystray.Menu.SEPARATOR,
            Item("📷 Toggle Camera Preview", self._handle_toggle_preview),
            pystray.Menu.SEPARATOR,
            Item("❌ Quit", self._handle_quit),
        )

        self._icon = pystray.Icon(
            name="GestureController",
            icon=image,
            title="Gesture Controller",
            menu=menu
        )

        self._icon.run()

    def run_detached(self):
        """Run the tray icon in a background thread."""
        t = threading.Thread(target=self.run, daemon=True)
        t.start()
        return t

    def stop(self):
        """Stop the tray icon."""
        if self._icon:
            self._icon.stop()

    def notify(self, message: str, title: str = "Gesture Controller"):
        """Send a desktop notification."""
        if self._icon:
            try:
                self._icon.notify(message, title)
            except Exception:
                pass

    # ────────────────────────────────────────────────────────
    # Internal handlers
    # ────────────────────────────────────────────────────────

    def _handle_start(self, icon, item):
        self._tracking = True
        self._on_start()
        self.notify("Hand tracking started ✋")

    def _handle_stop(self, icon, item):
        self._tracking = False
        self._on_stop()
        self.notify("Hand tracking stopped ⏹")

    def _handle_toggle_preview(self, icon, item):
        self._on_toggle_preview()

    def _handle_quit(self, icon, item):
        self._tracking = False
        self._on_quit()
        icon.stop()

    # ────────────────────────────────────────────────────────
    # Icon generation
    # ────────────────────────────────────────────────────────

    @staticmethod
    def _create_icon_image() -> Image.Image:
        """Generate a simple hand-icon image for the system tray."""
        size = 64
        img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)

        # Background circle
        draw.ellipse([4, 4, size - 4, size - 4], fill=(108, 99, 255, 230))

        # Simple palm shape
        cx, cy = size // 2, size // 2 + 4
        # Palm
        draw.rounded_rectangle(
            [cx - 10, cy - 4, cx + 10, cy + 14],
            radius=4, fill=(255, 255, 255, 220)
        )
        # Fingers
        finger_positions = [(-8, -4), (-3, -4), (2, -4), (7, -4)]
        for fx, fy in finger_positions:
            draw.rounded_rectangle(
                [cx + fx, cy + fy - 12, cx + fx + 4, cy + fy],
                radius=2, fill=(255, 255, 255, 220)
            )
        # Thumb
        draw.rounded_rectangle(
            [cx - 14, cy, cx - 9, cy + 10],
            radius=2, fill=(255, 255, 255, 220)
        )

        return img
