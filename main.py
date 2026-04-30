"""
Hand Gesture Laptop Controller
===============================
Main entry point.  Runs the camera loop in a background thread, processes
hand landmarks through the gesture engine, dispatches actions to system
controllers, and shows feedback via the overlay + system tray.

Usage:
    python main.py              — normal mode (tray icon, no preview)
    python main.py --preview    — start with camera preview window open
"""

import sys
import cv2
import mediapipe as mp
import threading
import time
import argparse
import numpy as np

import config
from gesture_engine import GestureEngine
from gesture_events import GestureType
from overlay import Overlay
from tray import TrayIcon
from controllers.volume_controller import VolumeController
from controllers.brightness_controller import BrightnessController
from controllers.media_controller import MediaController
from controllers.scroll_controller import ScrollController
from controllers.cursor_controller import CursorController


# ── Adapter to make new Tasks API landmarks look like old landmarks ──
class LandmarkWrapper:
    """Wraps a list of NormalizedLandmark into something indexable like the old API."""
    def __init__(self, landmark_list):
        self.landmark = landmark_list


PREVIEW_WINDOW_NAME = "Gesture Controller - Preview (Q to close)"


class GestureController:
    """
    Orchestrator that connects the camera → MediaPipe → GestureEngine →
    system controllers pipeline.
    """

    def __init__(self, show_preview: bool = False):
        # ── State ──
        self._running = False
        self._tracking = False
        self._show_preview = show_preview
        self._camera_thread: threading.Thread = None

        # ── Components ──
        self._gesture_engine = GestureEngine()
        self._overlay = Overlay()

        # ── Controllers ──
        self._volume = VolumeController()
        self._brightness = BrightnessController()
        self._media = MediaController()
        self._scroll = ScrollController()

        # Get screen dimensions for cursor mapping
        import tkinter as _tk
        _root = _tk.Tk()
        screen_w = _root.winfo_screenwidth()
        screen_h = _root.winfo_screenheight()
        _root.destroy()
        self._cursor = CursorController(screen_w, screen_h)

        # ── Tray ──
        self._tray = TrayIcon(
            on_start=self.start_tracking,
            on_stop=self.stop_tracking,
            on_toggle_preview=self.toggle_preview,
            on_quit=self.quit
        )

    # ────────────────────────────────────────────────────────
    # Lifecycle
    # ────────────────────────────────────────────────────────

    def run(self):
        """Start everything and block on the tray icon loop."""
        print("[GestureController] Starting up...")

        # Start overlay
        self._overlay.start()

        # Auto-start tracking
        self.start_tracking()

        # Block on tray (main thread)
        self._tray.run()

    def quit(self):
        """Shut everything down."""
        print("[GestureController] Shutting down...")
        self._running = False
        self._tracking = False
        self._overlay.stop()
        time.sleep(0.3)

    # ────────────────────────────────────────────────────────
    # Tracking controls
    # ────────────────────────────────────────────────────────

    def start_tracking(self):
        """Start the camera + gesture processing loop."""
        if self._tracking:
            return
        self._tracking = True
        self._running = True
        self._camera_thread = threading.Thread(target=self._camera_loop, daemon=True)
        self._camera_thread.start()
        print("[GestureController] Tracking started")

    def stop_tracking(self):
        """Stop tracking (camera closes)."""
        self._tracking = False
        print("[GestureController] Tracking stopped")

    def toggle_preview(self):
        """Toggle the camera preview window."""
        self._show_preview = not self._show_preview
        if not self._show_preview:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        print(f"[GestureController] Preview {'ON' if self._show_preview else 'OFF'}")

    # ────────────────────────────────────────────────────────
    # Camera loop (runs in background thread)
    # ────────────────────────────────────────────────────────

    def _camera_loop(self):
        """Main camera capture and gesture processing loop."""
        cap = cv2.VideoCapture(config.CAMERA_INDEX)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, config.CAMERA_FPS)

        if not cap.isOpened():
            print("[ERROR] Could not open camera!")
            self._tray.notify("❌ Could not open camera!")
            self._tracking = False
            return

        # ── New MediaPipe Tasks API ──
        BaseOptions = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        RunningMode = mp.tasks.vision.RunningMode

        # Hand connections for drawing
        HandLandmarksConnections = mp.tasks.vision.HandLandmarksConnections

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
            running_mode=RunningMode.VIDEO,
            num_hands=config.MP_MAX_HANDS,
            min_hand_detection_confidence=config.MP_MIN_DETECTION_CONF,
            min_tracking_confidence=config.MP_MIN_TRACKING_CONF,
        )

        landmarker = HandLandmarker.create_from_options(options)

        # Create the preview window upfront so it's ready
        if self._show_preview:
            cv2.namedWindow(PREVIEW_WINDOW_NAME, cv2.WINDOW_AUTOSIZE)

        print("[Camera] Loop started")
        fps_time = time.time()
        frame_count = 0

        while self._running and self._tracking:
            ret, frame = cap.read()
            if not ret:
                continue

            # Flip horizontally for mirror effect
            frame = cv2.flip(frame, 1)

            # Convert BGR → RGB and create MediaPipe Image
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            # Get timestamp in ms
            timestamp_ms = int(time.time() * 1000)

            # Detect hand landmarks (synchronous in VIDEO mode)
            try:
                result = landmarker.detect_for_video(mp_image, timestamp_ms)
            except Exception:
                time.sleep(0.01)
                continue

            gesture_event = None

            if result.hand_landmarks:
                hand_lm_list = result.hand_landmarks[0]  # First hand

                # Wrap into adapter for gesture engine (expects .landmark indexable)
                wrapped = LandmarkWrapper(hand_lm_list)
                gesture_event = self._gesture_engine.process_landmarks(wrapped)

                # Draw landmarks on preview
                if self._show_preview:
                    self._draw_hand_landmarks(frame, hand_lm_list, HandLandmarksConnections)
            else:
                gesture_event = self._gesture_engine.process_landmarks(None)

            # Dispatch gesture to controllers
            if gesture_event and gesture_event.active:
                self._dispatch_gesture(gesture_event)

            # Show preview window
            if self._show_preview:
                # Draw gesture info on frame
                if gesture_event and gesture_event.gesture_type != GestureType.NONE:
                    self._draw_gesture_info(frame, gesture_event)

                # FPS counter
                frame_count += 1
                elapsed = time.time() - fps_time
                if elapsed >= 1.0:
                    fps = frame_count / elapsed
                    frame_count = 0
                    fps_time = time.time()
                else:
                    fps = frame_count / max(elapsed, 0.001)

                cv2.putText(frame, f"FPS: {fps:.0f}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                cv2.imshow(PREVIEW_WINDOW_NAME, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:  # Q or ESC
                    self._show_preview = False
                    cv2.destroyAllWindows()

                # Also check if window was closed with X button
                try:
                    if cv2.getWindowProperty(PREVIEW_WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                        self._show_preview = False
                except Exception:
                    self._show_preview = False
            else:
                # Small delay to avoid maxing CPU when no preview
                time.sleep(0.01)

        # Cleanup
        landmarker.close()
        cap.release()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        print("[Camera] Loop ended")

    # ────────────────────────────────────────────────────────
    # Gesture dispatch
    # ────────────────────────────────────────────────────────

    def _dispatch_gesture(self, event):
        """Route a gesture event to the appropriate system controller."""

        if event.gesture_type == GestureType.PINCH_DRAG:
            # Map x-delta to volume change
            delta = event.delta * config.VOLUME_SENSITIVITY
            self._volume.adjust_volume(delta)
            vol = self._volume.get_volume()
            self._overlay.show(
                event.label,
                f"{int(vol * 100)}%",
                vol
            )

        elif event.gesture_type == GestureType.ROTATION:
            # Map angle delta to brightness change
            delta = event.delta * config.ROTATION_SENSITIVITY
            if abs(delta) >= config.BRIGHTNESS_STEP:
                self._brightness.adjust_brightness(int(delta))
            bright = self._brightness.get_brightness()
            self._overlay.show(
                event.label,
                f"{bright}%",
                bright / 100.0
            )

        elif event.gesture_type == GestureType.FIST:
            self._media.play_pause()
            self._overlay.show(event.label, "Toggled", 0.5)

        elif event.gesture_type == GestureType.SWIPE_RIGHT:
            self._media.next_track()
            self._overlay.show(event.label, "→ Next", 1.0)

        elif event.gesture_type == GestureType.SWIPE_LEFT:
            self._media.previous_track()
            self._overlay.show(event.label, "← Previous", 0.0)

        elif event.gesture_type == GestureType.TWO_FINGER_SCROLL:
            # Map y-delta to scroll amount (invert because y increases downward)
            scroll_amount = int(-event.delta * config.SCROLL_SENSITIVITY * 100)
            if abs(scroll_amount) >= 1:
                self._scroll.scroll(scroll_amount)
            self._overlay.show(
                event.label,
                "↑ Up" if scroll_amount > 0 else "↓ Down",
                0.5
            )

        elif event.gesture_type == GestureType.POINTER:
            # Move cursor to where index finger is pointing
            self._cursor.move_to(event.extra_x, event.extra_y)
            # Don't show overlay for pointer — it would be distracting

        elif event.gesture_type == GestureType.POINTER_CLICK:
            # Move cursor then click
            self._cursor.move_to(event.extra_x, event.extra_y)
            self._cursor.click()
            self._overlay.show(event.label, "Clicked!", 0.5)

    # ────────────────────────────────────────────────────────
    # Preview drawing helpers
    # ────────────────────────────────────────────────────────

    @staticmethod
    def _draw_hand_landmarks(frame, landmarks, connections_module):
        """Draw hand landmarks and connections using pure OpenCV."""
        h, w = frame.shape[:2]
        coords = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

        # Draw connections
        for conn in connections_module.HAND_CONNECTIONS:
            pt1 = coords[conn.start]
            pt2 = coords[conn.end]
            cv2.line(frame, pt1, pt2, (144, 238, 144), 2, cv2.LINE_AA)

        # Draw landmark dots
        for i, (cx, cy) in enumerate(coords):
            # Highlight index tip (8), thumb tip (4), middle tip (12)
            if i == 8:
                color = (0, 0, 255)    # Red — index tip (cursor)
            elif i == 4:
                color = (255, 0, 0)    # Blue — thumb tip
            elif i == 12:
                color = (0, 255, 255)  # Yellow — middle tip (click target)
            else:
                color = (255, 255, 255)
            cv2.circle(frame, (cx, cy), 5, color, -1, cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), 5, (40, 40, 60), 1, cv2.LINE_AA)

    @staticmethod
    def _draw_gesture_info(frame, event):
        """Draw gesture info text on the preview frame."""
        h, w = frame.shape[:2]

        # Semi-transparent background bar
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h - 60), (w, h), (26, 26, 46), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Gesture label
        text = f"{event.label}"
        cv2.putText(frame, text, (15, h - 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (108, 99, 255), 2)

        # Confidence bar
        bar_x = 15
        bar_y = h - 18
        bar_w = int((w - 30) * event.confidence)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + 8),
                      (108, 99, 255), -1)
        cv2.rectangle(frame, (bar_x, bar_y), (w - 15, bar_y + 8),
                      (60, 60, 80), 1)


# ────────────────────────────────────────────────────────
# Entry point
# ────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Hand Gesture Laptop Controller")
    parser.add_argument("--preview", action="store_true",
                        help="Start with camera preview window open")
    args = parser.parse_args()

    controller = GestureController(show_preview=args.preview)
    controller.run()


if __name__ == "__main__":
    main()
