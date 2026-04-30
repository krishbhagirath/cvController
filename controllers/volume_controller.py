"""
Volume controller using pycaw (Windows Core Audio API).
"""

from pycaw.pycaw import AudioUtilities


class VolumeController:
    """Controls system master volume via the Windows Core Audio API."""

    def __init__(self):
        device = AudioUtilities.GetSpeakers()
        self._volume = device.EndpointVolume

    def get_volume(self) -> float:
        """Get current volume as a float 0.0 – 1.0."""
        return self._volume.GetMasterVolumeLevelScalar()

    def set_volume(self, level: float):
        """Set volume to an absolute level (clamped to 0.0 – 1.0)."""
        level = max(0.0, min(1.0, level))
        self._volume.SetMasterVolumeLevelScalar(level, None)

    def adjust_volume(self, delta: float):
        """Increment / decrement volume by delta (clamped)."""
        current = self.get_volume()
        self.set_volume(current + delta)

    def get_mute(self) -> bool:
        """Check if the system is muted."""
        return bool(self._volume.GetMute())

    def set_mute(self, mute: bool):
        """Mute or unmute the system."""
        self._volume.SetMute(int(mute), None)

    def toggle_mute(self):
        """Toggle mute state."""
        self.set_mute(not self.get_mute())
