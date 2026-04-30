"""
Transparent, always-on-top overlay window using tkinter.

Shows the currently detected gesture and its associated value
(e.g., "🔊 Volume: 72%") then fades out after inactivity.
"""

import tkinter as tk
import threading
import time
import config


class Overlay:
    """
    A small translucent overlay that appears in a corner of the screen to show
    gesture feedback, then automatically fades away.
    """

    def __init__(self):
        self._root: tk.Tk = None
        self._label_gesture: tk.Label = None
        self._label_value: tk.Label = None
        self._canvas_bar: tk.Canvas = None
        self._thread: threading.Thread = None
        self._running = False
        self._last_update = 0.0
        self._visible = False
        self._lock = threading.Lock()

        # Pending update data (set from other threads)
        self._pending_text: str = ""
        self._pending_value: str = ""
        self._pending_bar: float = 0.0  # 0.0 – 1.0

    # ────────────────────────────────────────────────────────
    # Lifecycle
    # ────────────────────────────────────────────────────────

    def start(self):
        """Start the overlay in its own thread."""
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self):
        """Stop the overlay loop and destroy the window."""
        self._running = False
        if self._root:
            try:
                self._root.after(0, self._root.destroy)
            except Exception:
                pass

    # ────────────────────────────────────────────────────────
    # Public API (thread-safe)
    # ────────────────────────────────────────────────────────

    def show(self, gesture_text: str, value_text: str, bar_fraction: float = 0.0):
        """
        Update the overlay content and make it visible.
        Can be called from any thread.

        Args:
            gesture_text:  e.g. "🔊 Volume"
            value_text:    e.g. "72%"
            bar_fraction:  0.0 – 1.0, fills the progress bar
        """
        with self._lock:
            self._pending_text = gesture_text
            self._pending_value = value_text
            self._pending_bar = max(0.0, min(1.0, bar_fraction))
            self._last_update = time.time()

    # ────────────────────────────────────────────────────────
    # Internal
    # ────────────────────────────────────────────────────────

    def _run_loop(self):
        """Main loop for the overlay (runs in its own thread)."""
        self._root = tk.Tk()
        self._root.title("Gesture Overlay")
        self._root.overrideredirect(True)          # No title bar
        self._root.attributes("-topmost", True)    # Always on top
        self._root.attributes("-alpha", 0.0)       # Start invisible
        self._root.configure(bg=config.OVERLAY_BG_COLOR)

        # Click-through on Windows
        try:
            self._root.attributes("-transparentcolor", "")
            # WS_EX_TRANSPARENT + WS_EX_LAYERED
            import ctypes
            hwnd = ctypes.windll.user32.GetForegroundWindow()
        except Exception:
            pass

        # Position
        screen_w = self._root.winfo_screenwidth()
        screen_h = self._root.winfo_screenheight()
        x, y = self._calc_position(screen_w, screen_h)
        self._root.geometry(
            f"{config.OVERLAY_WIDTH}x{config.OVERLAY_HEIGHT}+{x}+{y}"
        )

        # ── Widgets ──
        frame = tk.Frame(
            self._root,
            bg=config.OVERLAY_BG_COLOR,
            padx=16, pady=10
        )
        frame.pack(fill="both", expand=True)

        self._label_gesture = tk.Label(
            frame,
            text="",
            font=(config.OVERLAY_FONT_FAMILY, config.OVERLAY_FONT_SIZE, "bold"),
            fg=config.OVERLAY_ACCENT_COLOR,
            bg=config.OVERLAY_BG_COLOR,
            anchor="w"
        )
        self._label_gesture.pack(fill="x")

        self._label_value = tk.Label(
            frame,
            text="",
            font=(config.OVERLAY_FONT_FAMILY, config.OVERLAY_FONT_SIZE - 1),
            fg=config.OVERLAY_TEXT_COLOR,
            bg=config.OVERLAY_BG_COLOR,
            anchor="w"
        )
        self._label_value.pack(fill="x")

        # Progress bar
        self._canvas_bar = tk.Canvas(
            frame,
            height=6,
            bg="#2a2a3e",
            highlightthickness=0,
            bd=0
        )
        self._canvas_bar.pack(fill="x", pady=(6, 0))

        # Periodic refresh
        self._root.after(50, self._tick)
        self._root.mainloop()

    def _tick(self):
        """Called every 50ms to check for pending updates / fade logic."""
        if not self._running:
            try:
                self._root.destroy()
            except Exception:
                pass
            return

        now = time.time()

        with self._lock:
            pending_text = self._pending_text
            pending_value = self._pending_value
            pending_bar = self._pending_bar
            last_update = self._last_update

        elapsed = now - last_update

        if last_update > 0 and elapsed < config.OVERLAY_TIMEOUT:
            # Show / update
            if not self._visible:
                self._root.attributes("-alpha", config.OVERLAY_OPACITY)
                self._visible = True

            self._label_gesture.config(text=pending_text)
            self._label_value.config(text=pending_value)

            # Draw bar
            self._canvas_bar.delete("all")
            bar_w = self._canvas_bar.winfo_width()
            fill_w = int(bar_w * pending_bar)
            if fill_w > 0:
                self._canvas_bar.create_rectangle(
                    0, 0, fill_w, 6,
                    fill=config.OVERLAY_ACCENT_COLOR,
                    outline=""
                )

        elif self._visible and elapsed >= config.OVERLAY_TIMEOUT:
            # Fade out
            self._root.attributes("-alpha", 0.0)
            self._visible = False

        self._root.after(50, self._tick)

    @staticmethod
    def _calc_position(screen_w: int, screen_h: int):
        """Calculate window x, y based on configured corner."""
        m = config.OVERLAY_MARGIN
        w = config.OVERLAY_WIDTH
        h = config.OVERLAY_HEIGHT
        pos = config.OVERLAY_POSITION.lower()

        if pos == "top-left":
            return m, m
        elif pos == "top-right":
            return screen_w - w - m, m
        elif pos == "bottom-left":
            return m, screen_h - h - m - 40  # 40 for taskbar
        else:  # bottom-right
            return screen_w - w - m, screen_h - h - m - 40
