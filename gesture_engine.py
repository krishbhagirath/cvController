"""
Gesture recognition engine.

Takes MediaPipe hand landmarks and produces GestureEvents using a state
machine with smoothing, debouncing, and hysteresis.
"""

import math
import numpy as np
from collections import deque
from typing import Optional, List

import config
from gesture_events import GestureType, GestureEvent


# MediaPipe hand landmark indices
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

# Finger tip / pip pairs for finger-curl detection
FINGER_TIPS = [INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]
FINGER_PIPS = [INDEX_PIP, MIDDLE_PIP, RING_PIP, PINKY_PIP]


class GestureEngine:
    """Processes hand landmarks frame-by-frame and emits gesture events."""

    def __init__(self):
        # ── History buffers ──
        self._prev_landmarks = None
        self._x_history: deque = deque(maxlen=config.SMOOTHING_WINDOW)
        self._y_history: deque = deque(maxlen=config.SMOOTHING_WINDOW)

        # ── Pinch state ──
        self._pinch_active = False
        self._pinch_start_x: Optional[float] = None
        self._pinch_prev_x: Optional[float] = None

        # ── Rotation state ──
        self._rotation_active = False
        self._prev_angle: Optional[float] = None
        self._rotation_start_angle: Optional[float] = None

        # ── Fist state ──
        self._fist_frame_count = 0
        self._fist_cooldown = 0
        self._fist_triggered = False

        # ── Swipe state ──
        self._swipe_cooldown = 0
        self._swipe_x_positions: deque = deque(maxlen=10)

        # ── Two-finger scroll state ──
        self._scroll_active = False
        self._scroll_prev_y: Optional[float] = None

        # ── Pointer / cursor state ──
        self._pointer_click_cooldown = 0
        self._pointer_active_frames = 0      # How many recent frames we've been in pointer mode
        self._pointer_last_x: float = 0.5    # Last known good cursor x (normalised)
        self._pointer_last_y: float = 0.5    # Last known good cursor y (normalised)

    # ────────────────────────────────────────────────────────
    # Public API
    # ────────────────────────────────────────────────────────

    def process_landmarks(self, hand_landmarks) -> GestureEvent:
        """
        Process a single frame's hand landmarks and return the highest-priority
        gesture event detected.

        Args:
            hand_landmarks: A MediaPipe NormalizedLandmarkList (21 landmarks).

        Returns:
            A GestureEvent describing what was detected.
        """
        if hand_landmarks is None:
            self._reset_all()
            return GestureEvent()

        lm = hand_landmarks.landmark

        # Tick cooldowns
        if self._fist_cooldown > 0:
            self._fist_cooldown -= 1
        if self._swipe_cooldown > 0:
            self._swipe_cooldown -= 1
        if self._pointer_click_cooldown > 0:
            self._pointer_click_cooldown -= 1

        # ── Check gestures in priority order ──

        # 1. Two-finger scroll (highest priority so it doesn't conflict with pointer)
        scroll_event = self._check_two_finger_scroll(lm)
        if scroll_event and scroll_event.active:
            self._reset_pinch()
            self._reset_rotation()
            self._prev_landmarks = lm
            return scroll_event

        # 2. Pinch + drag (volume) — requires pinch ALREADY active or just starting
        #    Only activates when middle/ring/pinky are also curled (not pointing)
        pinch_event = self._check_pinch(lm)
        if pinch_event and pinch_event.active:
            self._reset_rotation()
            self._reset_scroll()
            self._prev_landmarks = lm
            return pinch_event

        # 3. Fist (play/pause)
        fist_event = self._check_fist(lm)
        if fist_event and fist_event.active:
            self._reset_pinch()
            self._reset_rotation()
            self._reset_scroll()
            self._prev_landmarks = lm
            return fist_event

        # 4. Swipe (next/prev track)
        swipe_event = self._check_swipe(lm)
        if swipe_event and swipe_event.active:
            self._reset_pinch()
            self._reset_rotation()
            self._reset_scroll()
            self._prev_landmarks = lm
            return swipe_event

        # 5. Rotation / knob (brightness)
        rotation_event = self._check_rotation(lm)
        if rotation_event and rotation_event.active:
            self._reset_pinch()
            self._reset_scroll()
            self._prev_landmarks = lm
            return rotation_event

        # 6. Pointer (cursor control) — lowest priority, acts as default when
        #    only index finger is up (or index + thumb for click)
        pointer_event = self._check_pointer(lm)
        if pointer_event and pointer_event.active:
            self._reset_pinch()
            self._reset_rotation()
            self._reset_scroll()
            self._prev_landmarks = lm
            return pointer_event

        # Nothing detected
        self._reset_pinch()
        self._reset_rotation()
        self._reset_scroll()
        self._prev_landmarks = lm
        return GestureEvent()

    # ────────────────────────────────────────────────────────
    # Pointer / Cursor Control
    # ────────────────────────────────────────────────────────

    def _check_pointer(self, lm) -> Optional[GestureEvent]:
        """
        Pointer mode: index finger is extended (others can be relaxed).
        Uses DISTANCE-BASED extension checks so it works at any hand angle.
        Click: tap thumb to MIDDLE finger tip. Index stays pointed for aiming.
        """
        # Distance-based extension check for index finger
        index_extended = self._is_finger_extended(lm, INDEX_MCP, INDEX_PIP, INDEX_TIP)

        if not index_extended:
            self._pointer_active_frames = 0
            return None

        # Check that at least ring and pinky are curled (middle may be relaxed)
        ring_curled = not self._is_finger_extended(lm, RING_MCP, RING_PIP, RING_TIP)
        pinky_curled = not self._is_finger_extended(lm, PINKY_MCP, PINKY_PIP, PINKY_TIP)

        if not (ring_curled and pinky_curled):
            # Too many fingers up — probably a different gesture (swipe, rotation, etc.)
            self._pointer_active_frames = 0
            return None

        # ── Pointer mode active ──
        self._pointer_active_frames += 1
        idx_tip = lm[INDEX_TIP]

        # Always track cursor position from index tip
        self._pointer_last_x = idx_tip.x
        self._pointer_last_y = idx_tip.y

        # ── Click detection: thumb tip touches middle finger tip ──
        thumb_tip = lm[THUMB_TIP]
        mid_tip = lm[MIDDLE_TIP]
        thumb_mid_dist = self._distance_2d(thumb_tip, mid_tip)

        if (self._pointer_click_cooldown <= 0
                and thumb_mid_dist < config.CURSOR_CLICK_THRESHOLD):
            self._pointer_click_cooldown = config.CURSOR_CLICK_COOLDOWN
            return GestureEvent(
                gesture_type=GestureType.POINTER_CLICK,
                active=True,
                confidence=1.0,
                label="🖱️ Click",
                extra_x=self._pointer_last_x,
                extra_y=self._pointer_last_y,
            )

        # Move cursor
        return GestureEvent(
            gesture_type=GestureType.POINTER,
            active=True,
            confidence=0.9,
            label="👆 Pointer",
            extra_x=idx_tip.x,
            extra_y=idx_tip.y,
        )

    # ────────────────────────────────────────────────────────
    # Pinch + Drag (Volume)
    # ────────────────────────────────────────────────────────

    def _check_pinch(self, lm) -> Optional[GestureEvent]:
        thumb = lm[THUMB_TIP]
        index = lm[INDEX_TIP]
        dist = self._distance_2d(thumb, index)

        # To distinguish pinch-drag (volume) from pointer-click:
        # Volume requires BOTH middle AND ring fingers extended.
        # Pointer is index-only. This makes the hand shapes very different:
        #   Pointer = ☝️ (index only)    Volume = 🤟 (index+middle+ring, then pinch)
        if not self._pinch_active:
            middle_up = lm[MIDDLE_TIP].y < lm[MIDDLE_PIP].y
            ring_up = lm[RING_TIP].y < lm[RING_PIP].y
            if not (middle_up and ring_up):
                return None

            if dist < config.PINCH_THRESHOLD:
                self._pinch_active = True
                mid_x = (thumb.x + index.x) / 2
                self._pinch_start_x = mid_x
                self._pinch_prev_x = mid_x
                return GestureEvent(
                    gesture_type=GestureType.PINCH_DRAG,
                    active=True,
                    delta=0.0,
                    confidence=1.0 - (dist / config.PINCH_THRESHOLD),
                    label="🔊 Volume"
                )
            return None
        else:
            # Pinch is active — check if released
            if dist > config.PINCH_RELEASE_THRESHOLD:
                self._reset_pinch()
                return None

            mid_x = (thumb.x + index.x) / 2
            delta_x = mid_x - self._pinch_prev_x
            self._pinch_prev_x = mid_x

            return GestureEvent(
                gesture_type=GestureType.PINCH_DRAG,
                active=True,
                value=mid_x - self._pinch_start_x,
                delta=delta_x,
                confidence=1.0 - (dist / config.PINCH_RELEASE_THRESHOLD),
                label="🔊 Volume"
            )

    # ────────────────────────────────────────────────────────
    # Rotation / Knob (Brightness)
    # ────────────────────────────────────────────────────────

    def _check_rotation(self, lm) -> Optional[GestureEvent]:
        # Only activate when all 4 fingers are extended (open palm)
        fingers_up = self._count_fingers_up(lm)
        if fingers_up < 4:
            self._reset_rotation()
            return None

        # Compute angle of wrist → middle_finger_mcp vector relative to vertical
        angle = self._wrist_to_mcp_angle(lm)

        if not self._rotation_active:
            # Activate rotation if the hand is tilted enough from neutral
            if abs(angle) > 15:  # degrees
                self._rotation_active = True
                self._rotation_start_angle = angle
                self._prev_angle = angle
                return GestureEvent(
                    gesture_type=GestureType.ROTATION,
                    active=True,
                    value=angle,
                    delta=0.0,
                    confidence=min(abs(angle) / 45.0, 1.0),
                    label="🔆 Brightness"
                )
            return None
        else:
            if self._prev_angle is None:
                self._prev_angle = angle

            delta = angle - self._prev_angle
            self._prev_angle = angle

            return GestureEvent(
                gesture_type=GestureType.ROTATION,
                active=True,
                value=angle,
                delta=delta,
                confidence=min(abs(angle) / 45.0, 1.0),
                label="🔆 Brightness"
            )

    # ────────────────────────────────────────────────────────
    # Fist (Play / Pause)
    # ────────────────────────────────────────────────────────

    def _check_fist(self, lm) -> Optional[GestureEvent]:
        if self._fist_cooldown > 0:
            return None

        is_fist = self._detect_fist(lm)

        if is_fist:
            self._fist_frame_count += 1
            if self._fist_frame_count >= config.FIST_FRAMES_REQUIRED and not self._fist_triggered:
                self._fist_triggered = True
                self._fist_cooldown = config.FIST_COOLDOWN_FRAMES
                return GestureEvent(
                    gesture_type=GestureType.FIST,
                    active=True,
                    value=1.0,
                    confidence=1.0,
                    label="⏯️ Play/Pause"
                )
            return GestureEvent(
                gesture_type=GestureType.FIST,
                active=False,  # Still accumulating
                value=self._fist_frame_count / config.FIST_FRAMES_REQUIRED,
                confidence=0.8,
                label="✊ Hold..."
            )
        else:
            self._fist_frame_count = 0
            self._fist_triggered = False
            return None

    # ────────────────────────────────────────────────────────
    # Swipe Left / Right (Next / Prev Track)
    # ────────────────────────────────────────────────────────

    def _check_swipe(self, lm) -> Optional[GestureEvent]:
        if self._swipe_cooldown > 0:
            return None

        # Swipe requires open hand (3+ fingers up)
        fingers_up = self._count_fingers_up(lm)
        if fingers_up < 3:
            self._swipe_x_positions.clear()
            return None

        palm_x = lm[WRIST].x
        self._swipe_x_positions.append(palm_x)

        if len(self._swipe_x_positions) >= config.SWIPE_MIN_FRAMES:
            positions = list(self._swipe_x_positions)
            # Average velocity over the window
            velocities = [positions[i+1] - positions[i] for i in range(len(positions)-1)]
            avg_velocity = sum(velocities) / len(velocities)

            if abs(avg_velocity) > config.SWIPE_VELOCITY_THRESHOLD:
                self._swipe_cooldown = config.SWIPE_COOLDOWN_FRAMES
                self._swipe_x_positions.clear()

                if avg_velocity > 0:
                    return GestureEvent(
                        gesture_type=GestureType.SWIPE_RIGHT,
                        active=True,
                        value=avg_velocity,
                        delta=avg_velocity,
                        confidence=min(abs(avg_velocity) / (config.SWIPE_VELOCITY_THRESHOLD * 2), 1.0),
                        label="⏭️ Next Track"
                    )
                else:
                    return GestureEvent(
                        gesture_type=GestureType.SWIPE_LEFT,
                        active=True,
                        value=avg_velocity,
                        delta=avg_velocity,
                        confidence=min(abs(avg_velocity) / (config.SWIPE_VELOCITY_THRESHOLD * 2), 1.0),
                        label="⏮️ Prev Track"
                    )

        return None

    # ────────────────────────────────────────────────────────
    # Two-Finger Scroll
    # ────────────────────────────────────────────────────────

    def _check_two_finger_scroll(self, lm) -> Optional[GestureEvent]:
        # Index and middle finger must be extended, ring and pinky curled
        index_up = lm[INDEX_TIP].y < lm[INDEX_PIP].y
        middle_up = lm[MIDDLE_TIP].y < lm[MIDDLE_PIP].y
        ring_down = lm[RING_TIP].y > lm[RING_PIP].y
        pinky_down = lm[PINKY_TIP].y > lm[PINKY_PIP].y

        if not (index_up and middle_up and ring_down and pinky_down):
            self._reset_scroll()
            return None

        # Check that index and middle tips are close together
        idx_tip = lm[INDEX_TIP]
        mid_tip = lm[MIDDLE_TIP]
        tip_dist = self._distance_2d(idx_tip, mid_tip)

        if tip_dist > config.SCROLL_FINGER_THRESHOLD:
            self._reset_scroll()
            return None

        avg_y = (idx_tip.y + mid_tip.y) / 2

        if not self._scroll_active:
            self._scroll_active = True
            self._scroll_prev_y = avg_y
            return GestureEvent(
                gesture_type=GestureType.TWO_FINGER_SCROLL,
                active=True,
                delta=0.0,
                confidence=0.9,
                label="📜 Scroll"
            )
        else:
            delta_y = avg_y - self._scroll_prev_y
            self._scroll_prev_y = avg_y

            # Apply dead zone to prevent jitter
            if abs(delta_y) < config.SCROLL_DEAD_ZONE:
                delta_y = 0.0

            return GestureEvent(
                gesture_type=GestureType.TWO_FINGER_SCROLL,
                active=True,
                value=avg_y,
                delta=delta_y,
                confidence=0.9,
                label="📜 Scroll"
            )

    # ────────────────────────────────────────────────────────
    # Helper Methods
    # ────────────────────────────────────────────────────────

    @staticmethod
    def _distance_2d(a, b) -> float:
        """Euclidean distance in normalised 2D space."""
        return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2)

    @staticmethod
    def _distance_3d(a, b) -> float:
        """Euclidean distance in normalised 3D space."""
        return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)

    @staticmethod
    def _is_finger_extended(lm, mcp_idx, pip_idx, tip_idx) -> bool:
        """
        Check if a finger is extended using distance ratios instead of y-comparisons.
        Works at any hand angle/orientation.
        The finger is extended if MCP→TIP distance is significantly larger than MCP→PIP.
        """
        mcp = lm[mcp_idx]
        pip = lm[pip_idx]
        tip = lm[tip_idx]

        mcp_to_tip = math.sqrt((tip.x - mcp.x)**2 + (tip.y - mcp.y)**2 + (tip.z - mcp.z)**2)
        mcp_to_pip = math.sqrt((pip.x - mcp.x)**2 + (pip.y - mcp.y)**2 + (pip.z - mcp.z)**2)

        if mcp_to_pip < 0.001:  # Avoid division by zero
            return False

        return (mcp_to_tip / mcp_to_pip) > config.CURSOR_FINGER_EXTEND_RATIO

    @staticmethod
    def _detect_fist(lm) -> bool:
        """Returns True if all 4 fingers (excl. thumb) are curled."""
        for tip_idx, pip_idx in zip(FINGER_TIPS, FINGER_PIPS):
            if lm[tip_idx].y < lm[pip_idx].y:  # Tip above PIP = extended
                return False
        # Also check thumb: tip should be below IP joint (curled inward)
        if lm[THUMB_TIP].x > lm[THUMB_IP].x:  # For right hand
            # Rough check — thumb tip closer to palm center than IP
            pass  # Thumb is tricky, skip strict check for now
        return True

    @staticmethod
    def _count_fingers_up(lm) -> int:
        """Count how many of the 4 fingers (excl. thumb) are extended."""
        count = 0
        for tip_idx, pip_idx in zip(FINGER_TIPS, FINGER_PIPS):
            if lm[tip_idx].y < lm[pip_idx].y:
                count += 1
        return count

    @staticmethod
    def _wrist_to_mcp_angle(lm) -> float:
        """
        Compute the angle (in degrees) of the vector from wrist to middle MCP
        relative to the vertical axis.  Positive = tilted right, negative = left.
        """
        dx = lm[MIDDLE_MCP].x - lm[WRIST].x
        dy = lm[MIDDLE_MCP].y - lm[WRIST].y
        # atan2 gives angle from positive x-axis; we want angle from vertical
        angle_rad = math.atan2(dx, -dy)  # -dy because y increases downward
        return math.degrees(angle_rad)

    # ── Reset helpers ──

    def _reset_pinch(self):
        self._pinch_active = False
        self._pinch_start_x = None
        self._pinch_prev_x = None

    def _reset_rotation(self):
        self._rotation_active = False
        self._prev_angle = None
        self._rotation_start_angle = None

    def _reset_scroll(self):
        self._scroll_active = False
        self._scroll_prev_y = None

    def _reset_all(self):
        self._reset_pinch()
        self._reset_rotation()
        self._reset_scroll()
        self._fist_frame_count = 0
        self._fist_triggered = False
        self._swipe_x_positions.clear()
        self._pointer_active_frames = 0
        self._prev_landmarks = None
