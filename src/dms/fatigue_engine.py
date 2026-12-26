"""Predictive fatigue scoring and time-based safety state machine."""

from __future__ import annotations

from collections import deque

from dms.config import DMSConfig
from dms.metrics import ExponentialMovingAverage
from dms.models import (
    AlertEvent,
    DriverState,
    EventType,
    HeadPose,
    TelemetrySnapshot,
    VisionObservation,
)


class FatigueEngine:
    """Processes per-frame VisionObservations into predictive fatigue scores and safety states.

    Key engineering guarantees:
      1. Purely timestamp-driven (FPS-independent): 1.3s eye closure triggers identically at any FPS.
      2. Personalized via automatic 3-second baseline calibration (EAR + neutral head pose).
      3. Multi-signal fusion: combines geometric EAR/MAR with MediaPipe neural blendshapes.
      4. Predictive early warning: computes rolling 60s PERCLOS + 5-min yawn frequency + slow-blink penalties.
    """

    def __init__(self, config: DMSConfig | None = None) -> None:
        self.config = config or DMSConfig()
        self._ear_filter = ExponentialMovingAverage(alpha=self.config.ema_alpha)
        self._mar_filter = ExponentialMovingAverage(alpha=self.config.ema_alpha)
        self._pitch_filter = ExponentialMovingAverage(alpha=0.30)
        self._yaw_filter = ExponentialMovingAverage(alpha=0.30)

        self.reset()

    def reset(self, calibrate: bool = True) -> None:
        """Reset engine state for a fresh session or recalibration."""
        self._ear_filter.reset()
        self._mar_filter.reset()
        self._pitch_filter.reset()
        self._yaw_filter.reset()

        self._calibrating = calibrate
        self._calibration_start: float | None = None
        self._cal_ears: list[float] = []
        self._cal_pitches: list[float] = []
        self._cal_yaws: list[float] = []

        self._baseline_ear: float | None = None
        self._baseline_pitch: float = 0.0
        self._baseline_yaw: float = 0.0
        self._ear_threshold: float = self.config.default_ear_threshold
        self._sensitivity_offset: float = self.config.ear_sensitivity_offset

        # Timers & active flags
        self._session_start: float | None = None
        self._last_timestamp: float | None = None
        self._eye_closed_since: float | None = None
        self._yawn_since: float | None = None
        self._distracted_since: float | None = None
        self._nod_since: float | None = None
        self._head_up_since: float | None = None
        self._face_lost_since: float | None = None

        self._microsleep_logged = False
        self._distraction_logged = False
        self._nod_logged = False
        self._head_up_logged = False
        self._face_lost_logged = False
        self._last_yawn_logged_at: float = -1e9
        self._last_advisory_logged_at: float = -1e9

        # Rolling analytics buffers
        self._perclos_window: deque[tuple[float, float, bool]] = deque()
        self._blink_timestamps: deque[float] = deque()
        self._slow_blink_timestamps: deque[float] = deque()
        self._yawn_timestamps: deque[float] = deque()

        self._total_blinks: int = 0
        self._total_yawns: int = 0

    def trigger_recalibration(self) -> None:
        """Restart 3-second personalization without wiping cumulative session stats."""
        self._calibrating = True
        self._calibration_start = None
        self._cal_ears.clear()
        self._cal_pitches.clear()
        self._cal_yaws.clear()

    @property
    def effective_ear_threshold(self) -> float:
        base = self._ear_threshold
        return max(0.12, min(0.36, base + self._sensitivity_offset))

    def _prune_windows(self, now: float) -> None:
        perclos_cutoff = now - self.config.perclos_window_sec
        while self._perclos_window and self._perclos_window[0][0] < perclos_cutoff:
            self._perclos_window.popleft()

        blink_cutoff = now - 60.0
        while self._blink_timestamps and self._blink_timestamps[0] < blink_cutoff:
            self._blink_timestamps.popleft()
        while self._slow_blink_timestamps and self._slow_blink_timestamps[0] < blink_cutoff:
            self._slow_blink_timestamps.popleft()

        yawn_cutoff = now - self.config.yawn_window_sec
        while self._yawn_timestamps and self._yawn_timestamps[0] < yawn_cutoff:
            self._yawn_timestamps.popleft()

    def _compute_perclos(self) -> float:
        total_dt = sum(dt for _, dt, _ in self._perclos_window)
        if total_dt <= 1e-6:
            return 0.0
        closed_dt = sum(dt for _, dt, closed in self._perclos_window if closed)
        # Floor denominator to 15s during session warm-up so a single blink never spikes PERCLOS
        effective_window = max(15.0, total_dt)
        return round(100.0 * (closed_dt / effective_window), 1)

    def _compute_alertness_score(
        self,
        perclos_pct: float,
        recent_yawns: int,
        recent_slow_blinks: int,
        eye_closed_sec: float,
        nod_sec: float,
        head_up_sec: float,
        distraction_sec: float,
    ) -> float:
        """Compute bounded 0..100 predictive Driver Alertness Score."""
        score = 100.0

        # Chronic / predictive fatigue deductions
        if perclos_pct > 8.0:
            score -= min(45.0, (perclos_pct - 8.0) * 1.45)

        score -= min(28.0, recent_yawns * 9.5)
        score -= min(18.0, recent_slow_blinks * 4.5)

        # Acute deductions
        if eye_closed_sec > 0.4:
            score -= min(55.0, (eye_closed_sec - 0.4) * 38.0)
        if nod_sec > 0.4:
            score -= min(35.0, (nod_sec - 0.4) * 25.0)
        if head_up_sec > 0.5:
            score -= min(25.0, (head_up_sec - 0.5) * 15.0)
        if distraction_sec > 0.8:
            score -= min(25.0, (distraction_sec - 0.8) * 12.0)

        return round(max(0.0, min(100.0, score)), 1)

    def _is_eye_closed(self, ear_smoothed: float | None, blink_score: float | None) -> bool:
        """Fuse geometric EAR with neural blink blendshape without false downward-gaze spikes."""
        thr = self.effective_ear_threshold
        ear_closed = ear_smoothed is not None and ear_smoothed < thr
        if blink_score is None:
            return ear_closed

        # Primary rule: EAR crossed the personalized threshold + blendshape supports closure
        if ear_closed and blink_score >= 0.35:
            return True
        # Deep geometric closure even if blendshape lags
        if ear_smoothed is not None and ear_smoothed < (thr * 0.85):
            return True
        # High-confidence neural blink confirmation only when EAR is also meaningfully narrowed
        if blink_score >= self.config.blink_blendshape_threshold and (
            ear_smoothed is None or ear_smoothed < (thr + 0.04)
        ):
            return True
        return False

    def _is_yawning(self, mar_smoothed: float | None, jaw_open_score: float | None) -> bool:
        """Require confirmed wide mouth opening so normal speech does not count as yawning."""
        mar_open = mar_smoothed is not None and mar_smoothed >= self.config.yawn_mar_threshold
        if jaw_open_score is None:
            return mar_open

        # Strong confirmation from both signals, or unmistakable wide yawn on either signal
        if mar_open and jaw_open_score >= (self.config.yawn_blendshape_threshold * 0.85):
            return True
        if mar_smoothed is not None and mar_smoothed >= (self.config.yawn_mar_threshold + 0.12):
            return True
        if jaw_open_score >= 0.72 and (mar_smoothed is None or mar_smoothed >= 0.45):
            return True
        return False

    def update(self, obs: VisionObservation) -> TelemetrySnapshot:
        """Process a single observation and return updated telemetry and any triggered events."""
        now = float(obs.timestamp)
        if self._session_start is None:
            self._session_start = now

        dt = 0.033 if self._last_timestamp is None else max(0.0, min(0.5, now - self._last_timestamp))
        self._last_timestamp = now

        emitted: list[AlertEvent] = []

        # Case 1: Face not visible in frame
        if not obs.face_detected:
            if self._face_lost_since is None:
                self._face_lost_since = now
                self._face_lost_logged = False

            face_lost_sec = now - self._face_lost_since
            self._eye_closed_since = None
            self._yawn_since = None
            self._distracted_since = None
            self._nod_since = None
            self._head_up_since = None

            self._prune_windows(now)
            perclos_pct = self._compute_perclos()
            alertness = self._compute_alertness_score(
                perclos_pct=perclos_pct,
                recent_yawns=len(self._yawn_timestamps),
                recent_slow_blinks=len(self._slow_blink_timestamps),
                eye_closed_sec=0.0,
                nod_sec=0.0,
                head_up_sec=0.0,
                distraction_sec=face_lost_sec,
            )

            if face_lost_sec >= self.config.no_face_timeout_sec:
                state = DriverState.CRITICAL_ALERT
                msg = "Face Not Visible — Keep Eyes on Road"
                alarm = True
                warning = False
                if not self._face_lost_logged:
                    self._face_lost_logged = True
                    emitted.append(
                        AlertEvent(
                            timestamp=now,
                            event_type=EventType.FACE_LOST,
                            severity="CRITICAL",
                            duration_sec=round(face_lost_sec, 2),
                            alertness_score=alertness,
                            ear=None,
                            mar=None,
                            head_pitch=0.0,
                            head_yaw=0.0,
                            message=msg,
                        )
                    )
            else:
                state = DriverState.CALIBRATING if self._calibrating else DriverState.ALERT
                msg = "Position face in frame..." if self._calibrating else "Face momentarily occluded"
                alarm = False
                warning = False

            return TelemetrySnapshot(
                timestamp=now,
                state=state,
                status_message=msg,
                alertness_score=alertness,
                ear_smoothed=self._ear_filter.value,
                mar_smoothed=self._mar_filter.value,
                ear_threshold=round(self.effective_ear_threshold, 3),
                perclos_pct=perclos_pct,
                blink_count=self._total_blinks,
                blinks_per_min=float(len(self._blink_timestamps)),
                yawn_count=self._total_yawns,
                head_pose=HeadPose(),
                eye_closed_duration=0.0,
                distraction_duration=round(face_lost_sec, 2),
                calibration_progress=self._calibration_progress(now),
                is_alarm_active=alarm,
                is_warning_active=warning,
                face_detected=False,
                emitted_events=tuple(emitted),
            )

        self._face_lost_since = None
        self._face_lost_logged = False

        ear_s = self._ear_filter.update(obs.ear) if obs.ear is not None else self._ear_filter.value
        mar_s = self._mar_filter.update(obs.mar) if obs.mar is not None else self._mar_filter.value
        pitch_s = self._pitch_filter.update(obs.head_pose.pitch)
        yaw_s = self._yaw_filter.update(obs.head_pose.yaw)

        # Case 2: Auto-Calibration Phase
        if self._calibrating:
            if self._calibration_start is None:
                self._calibration_start = now

            elapsed = now - self._calibration_start
            # Wait briefly after Start click so head/eyes return from button to natural posture
            if (
                elapsed >= self.config.calibration_settle_sec
                and ear_s is not None
                and ear_s > 0.16
                and (obs.blink_score is None or obs.blink_score < 0.4)
            ):
                self._cal_ears.append(ear_s)
                self._cal_pitches.append(pitch_s)
                self._cal_yaws.append(yaw_s)

            progress = min(1.0, elapsed / max(0.5, self.config.calibration_duration_sec))

            if elapsed >= self.config.calibration_duration_sec:
                if self._cal_ears:
                    sorted_ears = sorted(self._cal_ears)
                    median_ear = sorted_ears[int(len(sorted_ears) * 0.6)]
                    self._baseline_ear = median_ear
                    self._ear_threshold = max(
                        0.16,
                        min(0.30, median_ear * self.config.ear_ratio_threshold),
                    )
                if self._cal_pitches:
                    self._baseline_pitch = sum(self._cal_pitches) / len(self._cal_pitches)
                if self._cal_yaws:
                    self._baseline_yaw = sum(self._cal_yaws) / len(self._cal_yaws)
                self._calibrating = False

            return TelemetrySnapshot(
                timestamp=now,
                state=DriverState.CALIBRATING,
                status_message=f"Calibrating baseline... Look straight ahead ({int(progress * 100)}%)",
                alertness_score=100.0,
                ear_smoothed=round(ear_s, 3) if ear_s is not None else None,
                mar_smoothed=round(mar_s, 3) if mar_s is not None else None,
                ear_threshold=round(self.effective_ear_threshold, 3),
                perclos_pct=0.0,
                blink_count=self._total_blinks,
                blinks_per_min=0.0,
                yawn_count=self._total_yawns,
                head_pose=HeadPose(pitch=round(pitch_s, 1), yaw=round(yaw_s, 1), roll=obs.head_pose.roll),
                eye_closed_duration=0.0,
                distraction_duration=0.0,
                calibration_progress=progress,
                is_alarm_active=False,
                is_warning_active=False,
                face_detected=True,
                emitted_events=(),
            )

        # Case 3: Active Monitoring
        rel_pitch = round(pitch_s - self._baseline_pitch, 1)
        rel_yaw = round(yaw_s - self._baseline_yaw, 1)
        rel_pose = HeadPose(pitch=rel_pitch, yaw=rel_yaw, roll=obs.head_pose.roll)

        eye_closed = self._is_eye_closed(ear_s, obs.blink_score)
        self._perclos_window.append((now, dt, eye_closed))

        eye_closed_sec = 0.0
        if eye_closed:
            if self._eye_closed_since is None:
                self._eye_closed_since = now
                self._microsleep_logged = False
            eye_closed_sec = now - self._eye_closed_since
        else:
            if self._eye_closed_since is not None:
                closed_dur = now - self._eye_closed_since
                if 0.07 <= closed_dur <= 1.25:
                    self._total_blinks += 1
                    self._blink_timestamps.append(now)
                    if closed_dur >= 0.45:
                        self._slow_blink_timestamps.append(now)
            self._eye_closed_since = None
            self._microsleep_logged = False

        # Yawn detection
        yawning = self._is_yawning(mar_s, obs.jaw_open_score)
        yawn_triggered = False
        yawn_dur = 0.0
        if yawning:
            if self._yawn_since is None:
                self._yawn_since = now
            yawn_dur = now - self._yawn_since
            if (
                yawn_dur >= self.config.yawn_min_duration_sec
                and (now - self._last_yawn_logged_at) >= self.config.yawn_cooldown_sec
            ):
                self._total_yawns += 1
                self._yawn_timestamps.append(now)
                self._last_yawn_logged_at = now
                yawn_triggered = True
        else:
            self._yawn_since = None

        # Head Pose: Sideways Distraction (Yaw), Nodding Down (+Pitch), Head Up > 60 deg (-Pitch)
        is_looking_away = abs(rel_yaw) >= self.config.head_yaw_limit_deg
        distraction_sec = 0.0
        if is_looking_away:
            if self._distracted_since is None:
                self._distracted_since = now
                self._distraction_logged = False
            distraction_sec = now - self._distracted_since
        else:
            self._distracted_since = None
            self._distraction_logged = False

        is_nodding = rel_pitch >= self.config.head_pitch_nod_deg
        nod_sec = 0.0
        if is_nodding:
            if self._nod_since is None:
                self._nod_since = now
                self._nod_logged = False
            nod_sec = now - self._nod_since
        else:
            self._nod_since = None
            self._nod_logged = False

        is_head_up_excessive = (-rel_pitch) > self.config.head_pitch_up_limit_deg
        head_up_sec = 0.0
        if is_head_up_excessive:
            if self._head_up_since is None:
                self._head_up_since = now
                self._head_up_logged = False
            head_up_sec = now - self._head_up_since
        else:
            self._head_up_since = None
            self._head_up_logged = False

        self._prune_windows(now)
        perclos_pct = self._compute_perclos()
        alertness = self._compute_alertness_score(
            perclos_pct=perclos_pct,
            recent_yawns=len(self._yawn_timestamps),
            recent_slow_blinks=len(self._slow_blink_timestamps),
            eye_closed_sec=eye_closed_sec,
            nod_sec=nod_sec,
            head_up_sec=head_up_sec,
            distraction_sec=distraction_sec,
        )

        if yawn_triggered:
            emitted.append(
                AlertEvent(
                    timestamp=now,
                    event_type=EventType.YAWN,
                    severity="WARNING",
                    duration_sec=round(yawn_dur, 2),
                    alertness_score=alertness,
                    ear=round(ear_s, 3) if ear_s is not None else None,
                    mar=round(mar_s, 3) if mar_s is not None else None,
                    head_pitch=rel_pitch,
                    head_yaw=rel_yaw,
                    message=f"Yawn detected (#{self._total_yawns})",
                )
            )

        state = DriverState.ALERT
        msg = "Status: Alert & Focused"
        alarm = False
        warning = False

        if eye_closed_sec >= self.config.microsleep_duration_sec:
            state = DriverState.CRITICAL_ALERT
            msg = "MICROSLEEP DETECTED — Take a Break Immediately!"
            alarm = True
            if not self._microsleep_logged:
                self._microsleep_logged = True
                emitted.append(
                    AlertEvent(
                        timestamp=now,
                        event_type=EventType.MICROSLEEP,
                        severity="CRITICAL",
                        duration_sec=round(eye_closed_sec, 2),
                        alertness_score=alertness,
                        ear=round(ear_s, 3) if ear_s is not None else None,
                        mar=round(mar_s, 3) if mar_s is not None else None,
                        head_pitch=rel_pitch,
                        head_yaw=rel_yaw,
                        message=msg,
                    )
                )
        elif nod_sec >= self.config.nod_duration_sec:
            state = DriverState.CRITICAL_ALERT
            msg = "HEAD NODDING DETECTED — Drowsiness Alert!"
            alarm = True
            if not self._nod_logged:
                self._nod_logged = True
                emitted.append(
                    AlertEvent(
                        timestamp=now,
                        event_type=EventType.HEAD_NOD,
                        severity="CRITICAL",
                        duration_sec=round(nod_sec, 2),
                        alertness_score=alertness,
                        ear=round(ear_s, 3) if ear_s is not None else None,
                        mar=round(mar_s, 3) if mar_s is not None else None,
                        head_pitch=rel_pitch,
                        head_yaw=rel_yaw,
                        message=msg,
                    )
                )
        elif head_up_sec >= self.config.head_up_duration_sec:
            state = DriverState.CRITICAL_ALERT
            msg = f"HEAD TILTED UP (>{int(self.config.head_pitch_up_limit_deg)}°) — Eyes on the Road!"
            alarm = True
            if not self._head_up_logged:
                self._head_up_logged = True
                emitted.append(
                    AlertEvent(
                        timestamp=now,
                        event_type=EventType.HEAD_UP,
                        severity="CRITICAL",
                        duration_sec=round(head_up_sec, 2),
                        alertness_score=alertness,
                        ear=round(ear_s, 3) if ear_s is not None else None,
                        mar=round(mar_s, 3) if mar_s is not None else None,
                        head_pitch=rel_pitch,
                        head_yaw=rel_yaw,
                        message=msg,
                    )
                )
        elif distraction_sec >= self.config.distraction_duration_sec:
            state = DriverState.CRITICAL_ALERT
            msg = "DISTRACTION — Look Straight Ahead!"
            alarm = True
            if not self._distraction_logged:
                self._distraction_logged = True
                emitted.append(
                    AlertEvent(
                        timestamp=now,
                        event_type=EventType.DISTRACTION,
                        severity="CRITICAL",
                        duration_sec=round(distraction_sec, 2),
                        alertness_score=alertness,
                        ear=round(ear_s, 3) if ear_s is not None else None,
                        mar=round(mar_s, 3) if mar_s is not None else None,
                        head_pitch=rel_pitch,
                        head_yaw=rel_yaw,
                        message=msg,
                    )
                )
        elif alertness <= self.config.critical_fatigue_score:
            state = DriverState.CRITICAL_ALERT
            msg = "SEVERE FATIGUE TREND — Pull Over Safely"
            alarm = True
            if (now - self._last_advisory_logged_at) >= 20.0:
                self._last_advisory_logged_at = now
                emitted.append(
                    AlertEvent(
                        timestamp=now,
                        event_type=EventType.FATIGUE_ADVISORY,
                        severity="CRITICAL",
                        duration_sec=0.0,
                        alertness_score=alertness,
                        ear=round(ear_s, 3) if ear_s is not None else None,
                        mar=round(mar_s, 3) if mar_s is not None else None,
                        head_pitch=rel_pitch,
                        head_yaw=rel_yaw,
                        message=msg,
                    )
                )
        elif alertness <= self.config.fatigue_warning_score or yawn_triggered:
            state = DriverState.FATIGUE_WARNING
            if yawn_triggered:
                msg = "Early Fatigue Sign: Frequent Yawning Detected"
            else:
                msg = "Early Fatigue Warning — Consider a Rest Stop"
            warning = True
            if (now - self._last_advisory_logged_at) >= 30.0 and not yawn_triggered:
                self._last_advisory_logged_at = now
                emitted.append(
                    AlertEvent(
                        timestamp=now,
                        event_type=EventType.FATIGUE_ADVISORY,
                        severity="WARNING",
                        duration_sec=0.0,
                        alertness_score=alertness,
                        ear=round(ear_s, 3) if ear_s is not None else None,
                        mar=round(mar_s, 3) if mar_s is not None else None,
                        head_pitch=rel_pitch,
                        head_yaw=rel_yaw,
                        message=msg,
                    )
                )

        elapsed_min = max(1.0 / 60.0, min(1.0, (now - self._session_start) / 60.0))
        blinks_per_min = round(len(self._blink_timestamps) / elapsed_min, 1)

        return TelemetrySnapshot(
            timestamp=now,
            state=state,
            status_message=msg,
            alertness_score=alertness,
            ear_smoothed=round(ear_s, 3) if ear_s is not None else None,
            mar_smoothed=round(mar_s, 3) if mar_s is not None else None,
            ear_threshold=round(self.effective_ear_threshold, 3),
            perclos_pct=perclos_pct,
            blink_count=self._total_blinks,
            blinks_per_min=blinks_per_min,
            yawn_count=self._total_yawns,
            head_pose=rel_pose,
            eye_closed_duration=round(eye_closed_sec, 2),
            distraction_duration=round(distraction_sec, 2),
            calibration_progress=1.0,
            is_alarm_active=alarm,
            is_warning_active=warning,
            face_detected=True,
            emitted_events=tuple(emitted),
        )

    def _calibration_progress(self, now: float) -> float:
        if not self._calibrating:
            return 1.0
        if self._calibration_start is None:
            return 0.0
        return min(1.0, (now - self._calibration_start) / max(0.5, self.config.calibration_duration_sec))
