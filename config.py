"""
Centralized configuration for the Hand Gesture Controller.
All thresholds, sensitivities, and UI settings live here.
"""


# ── Camera ──────────────────────────────────────────────
CAMERA_INDEX = 0           # Which camera device to use (0 = default)
CAMERA_WIDTH = 640         # Capture width
CAMERA_HEIGHT = 480        # Capture height
CAMERA_FPS = 30            # Target FPS

# ── MediaPipe Hands ─────────────────────────────────────
MP_MAX_HANDS = 1           # Track at most 1 hand for performance
MP_MIN_DETECTION_CONF = 0.7
MP_MIN_TRACKING_CONF = 0.6

# ── Pinch Gesture (Volume) ──────────────────────────────
PINCH_THRESHOLD = 0.045    # Normalised distance between thumb tip & index tip
PINCH_RELEASE_THRESHOLD = 0.07  # Distance to consider pinch released (hysteresis)
VOLUME_SENSITIVITY = 1.0   # Volume change multiplier per unit of x-drag

# ── Rotation Gesture (Brightness) ───────────────────────
ROTATION_SENSITIVITY = 0.8     # Brightness change per degree of wrist rotation
ROTATION_ANGLE_MIN = -60       # Min detectable angle (degrees)
ROTATION_ANGLE_MAX = 60        # Max detectable angle (degrees)
BRIGHTNESS_STEP = 2            # Minimum brightness change to apply

# ── Fist Gesture (Play / Pause) ─────────────────────────
FIST_FRAMES_REQUIRED = 8       # Consecutive frames fist must be held
FIST_COOLDOWN_FRAMES = 30      # Frames to wait before allowing another fist trigger

# ── Swipe Gesture (Next / Prev Track) ───────────────────
SWIPE_VELOCITY_THRESHOLD = 0.15  # Minimum x-velocity (normalised) per frame
SWIPE_MIN_FRAMES = 3            # Minimum frames the swipe must span
SWIPE_COOLDOWN_FRAMES = 25      # Cooldown between swipe triggers

# ── Two-Finger Scroll ──────────────────────────────────
SCROLL_SENSITIVITY = 1.5       # Scroll amount multiplier per unit of y-drag (was 8.0)
SCROLL_FINGER_THRESHOLD = 0.06 # Max distance between index & middle tips for "two fingers"
SCROLL_DEAD_ZONE = 0.003       # Ignore y-delta smaller than this to prevent jitter

# ── Overlay UI ──────────────────────────────────────────
OVERLAY_POSITION = "bottom-right"  # "top-left", "top-right", "bottom-left", "bottom-right"
OVERLAY_WIDTH = 280
OVERLAY_HEIGHT = 90
OVERLAY_MARGIN = 30            # Pixels from screen edge
OVERLAY_TIMEOUT = 2.0          # Seconds before overlay fades out
OVERLAY_BG_COLOR = "#1a1a2e"
OVERLAY_TEXT_COLOR = "#e0e0e0"
OVERLAY_ACCENT_COLOR = "#6c63ff"
OVERLAY_FONT_FAMILY = "Segoe UI"
OVERLAY_FONT_SIZE = 13
OVERLAY_OPACITY = 0.92

# ── Cursor / Pointer Control ───────────────────────────
CURSOR_SMOOTHING = 5           # Number of frames to average for cursor position smoothing
CURSOR_CLICK_THRESHOLD = 0.05  # Thumb-to-middle-finger distance to trigger click
CURSOR_CLICK_COOLDOWN = 20     # Frames between clicks to prevent double-fire
CURSOR_SCREEN_MARGIN = 0.05    # Ignore this fraction of edges (hand can't reach corners)
CURSOR_FINGER_EXTEND_RATIO = 1.3  # MCP-to-tip / MCP-to-PIP ratio to count finger as extended

# ── General ─────────────────────────────────────────────
SMOOTHING_WINDOW = 5           # Number of frames to average for smoothing
