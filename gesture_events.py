"""
Data classes and enums for gesture events.
"""

from enum import Enum, auto
from dataclasses import dataclass, field
from typing import Optional


class GestureType(Enum):
    """Types of recognised hand gestures."""
    NONE = auto()
    POINTER = auto()          # Index finger pointing — moves cursor
    POINTER_CLICK = auto()    # Pointer + thumb pinch — click
    PINCH_DRAG = auto()       # Thumb + index pinched, dragging horizontally
    ROTATION = auto()         # Open palm rotating like a knob
    FIST = auto()             # All fingers curled into a fist
    SWIPE_LEFT = auto()       # Open hand swept left quickly
    SWIPE_RIGHT = auto()      # Open hand swept right quickly
    TWO_FINGER_SCROLL = auto() # Index + middle extended, dragging vertically


@dataclass
class GestureEvent:
    """Represents a single gesture detection result per frame."""
    gesture_type: GestureType = GestureType.NONE
    value: float = 0.0          # Absolute value (e.g., current angle, position)
    delta: float = 0.0          # Change since last frame
    confidence: float = 0.0     # How confident the detection is (0.0 – 1.0)
    active: bool = False        # Whether the gesture is currently active (vs just detected)
    label: str = ""             # Human-readable label for overlay display
    extra_x: float = 0.0       # Extra data: normalised x (used for cursor position)
    extra_y: float = 0.0       # Extra data: normalised y (used for cursor position)

    def __repr__(self):
        return (f"GestureEvent({self.gesture_type.name}, "
                f"val={self.value:.3f}, Δ={self.delta:.3f}, "
                f"conf={self.confidence:.2f}, active={self.active})")

