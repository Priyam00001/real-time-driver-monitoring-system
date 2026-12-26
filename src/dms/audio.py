"""Zero-dependency, thread-safe automotive chime generator and audio alert controller."""

from __future__ import annotations

import math
import shutil
import struct
import subprocess
import sys
import threading
import wave
from pathlib import Path


def synthesize_alert_wav(output_path: Path, is_critical: bool = True) -> Path:
    """Synthesize a clean automotive dual-tone warning chime (no external audio assets needed)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sample_rate = 22050
    duration_sec = 0.85 if is_critical else 0.45
    num_samples = int(sample_rate * duration_sec)

    freq_a = 880.0 if is_critical else 587.33
    freq_b = 1174.66 if is_critical else 783.99

    frames = bytearray()
    for i in range(num_samples):
        t = i / sample_rate
        if is_critical:
            in_pulse = (t < 0.25) or (0.35 <= t < 0.65)
            freq = freq_a if t < 0.30 else freq_b
            env = 1.0 if in_pulse else 0.0
        else:
            freq = freq_a if t < 0.20 else freq_b
            env = math.exp(-4.5 * t)

        fade = min(1.0, i / 200.0, (num_samples - i) / 200.0)
        sample = 0.45 * env * fade * (
            0.7 * math.sin(2.0 * math.pi * freq * t)
            + 0.3 * math.sin(2.0 * math.pi * (freq * 1.5) * t)
        )
        frames.extend(struct.pack("<h", int(max(-1.0, min(1.0, sample)) * 32767)))

    with wave.open(str(output_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))

    return output_path


class AlertAudioController:
    """Manages looping critical alarms and single advisory chimes safely across threads."""

    def __init__(self, custom_critical_wav: Path | None = None, cache_dir: Path | None = None) -> None:
        self._lock = threading.Lock()
        self._muted = False
        self._critical_playing = False
        self._stop_event = threading.Event()
        self._posix_proc: subprocess.Popen | None = None
        self._posix_thread: threading.Thread | None = None

        asset_dir = cache_dir or Path("assets")
        self._crit_path = (
            custom_critical_wav
            if (custom_critical_wav and custom_critical_wav.exists())
            else synthesize_alert_wav(asset_dir / "generated_critical.wav", is_critical=True)
        )
        self._warn_path = synthesize_alert_wav(asset_dir / "generated_warning.wav", is_critical=False)

        self._backend: str = "none"
        self._winsound = None
        self._posix_cmd: list[str] | None = None

        if sys.platform == "win32":
            try:
                import winsound

                self._winsound = winsound
                self._backend = "winsound"
            except Exception:  # noqa: BLE001
                self._backend = "none"
        elif sys.platform == "darwin" and shutil.which("afplay"):
            self._posix_cmd = ["afplay"]
            self._backend = "posix"
        else:
            for tool in ("paplay", "aplay"):
                if shutil.which(tool):
                    self._posix_cmd = [tool]
                    self._backend = "posix"
                    break

    @property
    def muted(self) -> bool:
        with self._lock:
            return self._muted

    def set_muted(self, muted: bool) -> None:
        with self._lock:
            self._muted = bool(muted)
            if self._muted:
                self._stop_critical_locked()

    def set_critical_alarm(self, active: bool) -> None:
        """Start looping critical alarm immediately on True; stop immediately on False."""
        with self._lock:
            if self._backend == "none" or self._muted:
                self._stop_critical_locked()
                return

            if active and not self._critical_playing:
                self._critical_playing = True
                if self._backend == "winsound":
                    flags = (
                        self._winsound.SND_FILENAME
                        | self._winsound.SND_ASYNC
                        | self._winsound.SND_LOOP
                    )
                    self._winsound.PlaySound(str(self._crit_path), flags)
                elif self._backend == "posix":
                    self._stop_event.clear()
                    self._posix_thread = threading.Thread(target=self._posix_loop, daemon=True)
                    self._posix_thread.start()
            elif not active and self._critical_playing:
                self._stop_critical_locked()

    def play_warning_chime(self) -> None:
        """Play a non-looping early-fatigue advisory chime."""
        with self._lock:
            if self._backend == "none" or self._muted or self._critical_playing:
                return

            if self._backend == "winsound":
                flags = self._winsound.SND_FILENAME | self._winsound.SND_ASYNC
                self._winsound.PlaySound(str(self._warn_path), flags)
            elif self._backend == "posix" and self._posix_cmd:
                try:
                    subprocess.Popen(
                        [*self._posix_cmd, str(self._warn_path)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                except Exception:  # noqa: BLE001
                    pass

    def stop_all(self) -> None:
        with self._lock:
            self._stop_critical_locked()

    def _posix_loop(self) -> None:
        while not self._stop_event.is_set() and self._posix_cmd:
            try:
                proc = subprocess.Popen(
                    [*self._posix_cmd, str(self._crit_path)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                with self._lock:
                    self._posix_proc = proc
                while proc.poll() is None:
                    if self._stop_event.is_set():
                        proc.terminate()
                        break
                    self._stop_event.wait(0.05)
            except Exception:  # noqa: BLE001
                break

    def _stop_critical_locked(self) -> None:
        if self._backend == "winsound" and self._winsound is not None:
            try:
                self._winsound.PlaySound(None, self._winsound.SND_PURGE)
            except Exception:  # noqa: BLE001
                pass
        elif self._backend == "posix":
            self._stop_event.set()
            if self._posix_proc is not None and self._posix_proc.poll() is None:
                try:
                    self._posix_proc.terminate()
                except Exception:  # noqa: BLE001
                    pass
            self._posix_proc = None
        self._critical_playing = False
