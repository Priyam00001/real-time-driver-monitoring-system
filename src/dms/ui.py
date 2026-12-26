"""Modern desktop cockpit UI built with CustomTkinter."""

from __future__ import annotations

import threading
import time
import tkinter as tk
from collections import deque
from tkinter import messagebox

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image, ImageTk

from dms.audio import AlertAudioController
from dms.config import DMSConfig
from dms.fatigue_engine import FatigueEngine
from dms.models import DriverState, TelemetrySnapshot, VisionObservation
from dms.storage import TelemetryRepository
from dms.vision import FaceVisionPipeline

STATE_COLORS = {
    DriverState.IDLE: "#64748B",
    DriverState.CALIBRATING: "#0284C7",
    DriverState.ALERT: "#16A34A",
    DriverState.FATIGUE_WARNING: "#D97706",
    DriverState.CRITICAL_ALERT: "#DC2626",
}


class DMSApp(ctk.CTk):
    """Thread-safe Real-Time Driver Monitoring System desktop application."""

    def __init__(self, config: DMSConfig) -> None:
        super().__init__()
        self.config = config
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.title("Real-Time Driver Monitoring System")
        self.geometry("1280x780")
        self.minsize(1120, 700)
        self.configure(fg_color="#0F172A")

        self._repo = TelemetryRepository(config.db_path)
        self._audio = AlertAudioController(
            custom_critical_wav=config.custom_alert_sound,
            cache_dir=config.custom_alert_sound.parent,
        )
        self._engine = FatigueEngine(config)
        self._vision: FaceVisionPipeline | None = None

        self._state_lock = threading.Lock()
        self._running = False
        self._worker_thread: threading.Thread | None = None
        self._latest_frame: np.ndarray | None = None
        self._latest_snapshot: TelemetrySnapshot | None = None
        self._latest_fps: float = 0.0
        self._init_error: str | None = None
        self._ear_history: deque[float] = deque(maxlen=90)
        self._alertness_history: deque[float] = deque(maxlen=90)

        self._session_id: int | None = None
        self._session_start_mono: float = 0.0
        self._alertness_sum: float = 0.0
        self._alertness_samples: int = 0
        self._min_alertness: float = 100.0
        self._recent_events: deque[str] = deque(maxlen=10)
        self._video_imgtk: ImageTk.PhotoImage | None = None

        self._build_layout()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        threading.Thread(target=self._init_vision_async, daemon=True).start()
        self.after(33, self._ui_refresh_loop)

    def _init_vision_async(self) -> None:
        try:
            self._set_banner(DriverState.CALIBRATING, "Loading MediaPipe Face Landmarker model...")
            self._vision = FaceVisionPipeline(self.config.model_path)
            self._set_banner(DriverState.IDLE, "System Ready — Click 'Start Session' to begin monitoring")
            self.after(0, lambda: self._start_btn.configure(state="normal"))
        except Exception as exc:  # noqa: BLE001
            with self._state_lock:
                self._init_error = str(exc)
            self._set_banner(DriverState.CRITICAL_ALERT, f"Initialization error: {exc}")

    def _build_layout(self) -> None:
        # Uniform column group guarantees exact, rock-solid 60% / 40% split before & during recording
        self.grid_columnconfigure(0, weight=6, uniform="main_cols")
        self.grid_columnconfigure(1, weight=4, uniform="main_cols")
        self.grid_rowconfigure(1, weight=1)

        # Top header bar
        header = ctk.CTkFrame(self, fg_color="#1E293B", corner_radius=0, height=64)
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        header.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            header,
            text="Real-Time Driver Monitoring System",
            font=ctk.CTkFont(family="Segoe UI", size=22, weight="bold"),
            text_color="#F8FAFC",
        ).grid(row=0, column=0, padx=20, pady=14, sticky="w")

        self._status_pill = ctk.CTkLabel(
            header,
            text="INITIALIZING...",
            font=ctk.CTkFont(size=15, weight="bold"),
            fg_color="#334155",
            text_color="#F8FAFC",
            corner_radius=8,
            padx=16,
            pady=7,
        )
        self._status_pill.grid(row=0, column=1, padx=12, pady=12)

        self._fps_label = ctk.CTkLabel(
            header,
            text="FPS: --",
            font=ctk.CTkFont(family="Consolas", size=15, weight="bold"),
            text_color="#94A3B8",
        )
        self._fps_label.grid(row=0, column=2, padx=20, pady=14, sticky="e")

        # Left Pane: Geometry-Locked Camera Canvas + Controls
        left_panel = ctk.CTkFrame(self, fg_color="#1E293B", corner_radius=12)
        left_panel.grid(row=1, column=0, padx=(12, 6), pady=12, sticky="nsew")
        left_panel.grid_rowconfigure(0, weight=1)
        left_panel.grid_columnconfigure(0, weight=1)

        # Dedicated container with propagate disabled so rendering frames NEVER resizes the layout
        self._video_container = ctk.CTkFrame(left_panel, fg_color="#020617", corner_radius=8)
        self._video_container.grid(row=0, column=0, padx=8, pady=(8, 6), sticky="nsew")
        self._video_container.pack_propagate(False)
        self._video_container.grid_propagate(False)

        self._video_canvas = tk.Canvas(
            self._video_container,
            bg="#020617",
            highlightthickness=0,
            bd=0,
        )
        self._video_canvas.pack(fill="both", expand=True)
        self._canvas_image_id = self._video_canvas.create_image(0, 0, anchor="center")
        self._canvas_text_id = self._video_canvas.create_text(
            0,
            0,
            text="Camera preview starts when session begins",
            fill="#94A3B8",
            font=("Segoe UI", 16),
            anchor="center",
        )
        self._video_canvas.bind("<Configure>", self._on_canvas_resize)

        controls = ctk.CTkFrame(left_panel, fg_color="transparent")
        controls.grid(row=1, column=0, padx=10, pady=(4, 10), sticky="ew")

        self._start_btn = ctk.CTkButton(
            controls,
            text="Start Session",
            command=self._start_session,
            state="disabled",
            fg_color="#16A34A",
            hover_color="#15803D",
            font=ctk.CTkFont(size=16, weight="bold"),
            height=44,
        )
        self._start_btn.pack(side="left", padx=(0, 8), expand=True, fill="x")

        self._stop_btn = ctk.CTkButton(
            controls,
            text="End Session",
            command=self._stop_session,
            state="disabled",
            fg_color="#DC2626",
            hover_color="#B91C1C",
            font=ctk.CTkFont(size=16, weight="bold"),
            height=44,
        )
        self._stop_btn.pack(side="left", padx=4, expand=True, fill="x")

        self._recal_btn = ctk.CTkButton(
            controls,
            text="Recalibrate",
            command=self._recalibrate,
            state="disabled",
            fg_color="#334155",
            hover_color="#475569",
            font=ctk.CTkFont(size=15, weight="bold"),
            height=44,
        )
        self._recal_btn.pack(side="left", padx=4)

        self._mute_var = ctk.BooleanVar(value=False)
        self._mute_switch = ctk.CTkSwitch(
            controls,
            text="Mute",
            font=ctk.CTkFont(size=15, weight="bold"),
            variable=self._mute_var,
            command=self._toggle_mute,
        )
        self._mute_switch.pack(side="right", padx=(12, 4))

        # Right Pane: Alertness Bar, Metrics Grid, Live Telemetry Chart, Recent Safety Events
        right_panel = ctk.CTkFrame(self, fg_color="#1E293B", corner_radius=12)
        right_panel.grid(row=1, column=1, padx=(6, 12), pady=12, sticky="nsew")
        right_panel.grid_columnconfigure(0, weight=1)

        score_card = ctk.CTkFrame(right_panel, fg_color="#0F172A", corner_radius=10)
        score_card.grid(row=0, column=0, padx=12, pady=(12, 8), sticky="ew")
        score_card.grid_columnconfigure(0, weight=1)
        score_card.grid_columnconfigure(1, weight=0)

        ctk.CTkLabel(
            score_card,
            text="DRIVER ALERTNESS SCORE",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#94A3B8",
        ).grid(row=0, column=0, padx=(14, 8), pady=(10, 4), sticky="w")

        self._score_val = ctk.CTkLabel(
            score_card,
            text="100%",
            font=ctk.CTkFont(size=34, weight="bold"),
            text_color="#16A34A",
        )
        self._score_val.grid(row=0, column=1, rowspan=2, padx=(10, 16), pady=8, sticky="e")

        self._score_bar = ctk.CTkProgressBar(score_card, height=16, progress_color="#16A34A")
        self._score_bar.set(1.0)
        self._score_bar.grid(row=1, column=0, padx=(14, 10), pady=(2, 14), sticky="ew")

        metrics_grid = ctk.CTkFrame(right_panel, fg_color="transparent")
        metrics_grid.grid(row=1, column=0, padx=10, pady=4, sticky="ew")
        for col in range(3):
            metrics_grid.grid_columnconfigure(col, weight=1, uniform="metric_cols")

        self._m_ear = self._make_metric_card(metrics_grid, 0, 0, "EAR (Thr)", "--")
        self._m_perclos = self._make_metric_card(metrics_grid, 0, 1, "PERCLOS (60s)", "0.0%")
        self._m_pose = self._make_metric_card(metrics_grid, 0, 2, "HEAD P / Y", "0° / 0°")
        self._m_blinks = self._make_metric_card(metrics_grid, 1, 0, "BLINKS (/min)", "0 (0)")
        self._m_yawns = self._make_metric_card(metrics_grid, 1, 1, "YAWNS", "0")
        self._m_timer = self._make_metric_card(metrics_grid, 1, 2, "SESSION", "00:00")

        chart_frame = ctk.CTkFrame(right_panel, fg_color="#0F172A", corner_radius=10)
        chart_frame.grid(row=2, column=0, padx=12, pady=8, sticky="ew")
        ctk.CTkLabel(
            chart_frame,
            text="LIVE TELEMETRY  (Blue: EAR  |  Green: Alertness  |  Red: Threshold)",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#94A3B8",
        ).pack(anchor="w", padx=12, pady=(10, 4))

        self._chart_canvas = tk.Canvas(
            chart_frame,
            height=135,
            bg="#020617",
            highlightthickness=0,
        )
        self._chart_canvas.pack(fill="x", padx=12, pady=(2, 12))

        log_frame = ctk.CTkFrame(right_panel, fg_color="#0F172A", corner_radius=10)
        log_frame.grid(row=3, column=0, padx=12, pady=(4, 12), sticky="nsew")
        right_panel.grid_rowconfigure(3, weight=1)

        log_header = ctk.CTkFrame(log_frame, fg_color="transparent")
        log_header.pack(fill="x", padx=12, pady=(10, 4))
        ctk.CTkLabel(
            log_header,
            text="RECENT SAFETY EVENTS",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#94A3B8",
        ).pack(side="left")

        self._export_btn = ctk.CTkButton(
            log_header,
            text="Export CSV",
            width=106,
            height=30,
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color="#0284C7",
            hover_color="#0369A1",
            command=self._export_last_session,
        )
        self._export_btn.pack(side="right")

        self._log_box = ctk.CTkTextbox(
            log_frame,
            height=140,
            fg_color="#020617",
            text_color="#E2E8F0",
            font=ctk.CTkFont(family="Consolas", size=13),
            state="disabled",
        )
        self._log_box.pack(fill="both", expand=True, padx=12, pady=(4, 12))
        self._render_event_log()

    def _on_canvas_resize(self, event: tk.Event) -> None:
        cx = event.width // 2
        cy = event.height // 2
        self._video_canvas.coords(self._canvas_image_id, cx, cy)
        self._video_canvas.coords(self._canvas_text_id, cx, cy)

    def _make_metric_card(
        self, parent: ctk.CTkFrame, row: int, col: int, title: str, initial: str
    ) -> ctk.CTkLabel:
        card = ctk.CTkFrame(parent, fg_color="#0F172A", corner_radius=8)
        card.grid(row=row, column=col, padx=4, pady=4, sticky="nsew")
        ctk.CTkLabel(
            card, text=title, font=ctk.CTkFont(size=12, weight="bold"), text_color="#64748B"
        ).pack(anchor="w", padx=10, pady=(8, 2))
        val = ctk.CTkLabel(
            card,
            text=initial,
            font=ctk.CTkFont(family="Consolas", size=18, weight="bold"),
            text_color="#F8FAFC",
        )
        val.pack(anchor="w", padx=10, pady=(2, 10))
        return val

    def _set_banner(self, state: DriverState, text: str) -> None:
        color = STATE_COLORS.get(state, "#334155")
        self.after(0, lambda: self._status_pill.configure(text=text, fg_color=color))

    def _clear_camera_preview(self) -> None:
        """Reset camera canvas to blank idle state without shifting window layout."""
        with self._state_lock:
            self._latest_frame = None
            self._latest_snapshot = None
            self._latest_fps = 0.0
        self._video_imgtk = None
        self._video_canvas.itemconfig(self._canvas_image_id, image="")
        self._video_canvas.itemconfig(
            self._canvas_text_id,
            text="Camera preview starts when session begins",
        )
        self._fps_label.configure(text="FPS: --")
        self._chart_canvas.delete("all")

    def _start_session(self) -> None:
        if self._running or self._vision is None:
            return

        self._engine.reset(calibrate=True)
        self._ear_history.clear()
        self._alertness_history.clear()
        self._recent_events.clear()
        self._render_event_log()

        self._session_id = self._repo.start_session()
        self._session_start_mono = time.monotonic()
        self._alertness_sum = 0.0
        self._alertness_samples = 0
        self._min_alertness = 100.0

        self._running = True
        self._start_btn.configure(state="disabled")
        self._stop_btn.configure(state="normal")
        self._recal_btn.configure(state="normal")

        self._worker_thread = threading.Thread(target=self._capture_and_process_loop, daemon=True)
        self._worker_thread.start()

    def _stop_session(self) -> None:
        if not self._running:
            return
        self._running = False
        self._audio.stop_all()

        if self._worker_thread is not None:
            self._worker_thread.join(timeout=2.0)
            self._worker_thread = None

        if self._session_id is not None:
            duration = time.monotonic() - self._session_start_mono
            avg_alert = (
                self._alertness_sum / self._alertness_samples if self._alertness_samples else 100.0
            )
            snap = self._latest_snapshot
            self._repo.finish_session(
                session_id=self._session_id,
                duration_sec=duration,
                avg_alertness=avg_alert,
                min_alertness=self._min_alertness,
                total_blinks=snap.blink_count if snap else 0,
                total_yawns=snap.yawn_count if snap else 0,
            )

        self._clear_camera_preview()

        self._start_btn.configure(state="normal")
        self._stop_btn.configure(state="disabled")
        self._recal_btn.configure(state="disabled")
        self._set_banner(DriverState.IDLE, "Session Ended — Summary saved to SQLite")

    def _recalibrate(self) -> None:
        if self._running:
            self._engine.trigger_recalibration()

    def _toggle_mute(self) -> None:
        self._audio.set_muted(self._mute_var.get())

    def _capture_and_process_loop(self) -> None:
        cap = cv2.VideoCapture(self.config.camera_index)
        if not cap.isOpened():
            self._running = False
            self._set_banner(DriverState.CRITICAL_ALERT, "Camera error: Unable to open webcam")
            self.after(0, lambda: self._start_btn.configure(state="normal"))
            self.after(0, lambda: self._stop_btn.configure(state="disabled"))
            return

        fps_timer = time.monotonic()
        fps_frames = 0
        fps = 0.0

        try:
            while self._running:
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.02)
                    continue

                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]
                if w > self.config.frame_width:
                    scale = self.config.frame_width / float(w)
                    frame = cv2.resize(frame, (self.config.frame_width, int(h * scale)))

                now = time.monotonic()
                obs = self._vision.process_frame(frame, timestamp=now)
                snap = self._engine.update(obs)

                if snap.state != DriverState.CALIBRATING:
                    self._alertness_sum += snap.alertness_score
                    self._alertness_samples += 1
                    self._min_alertness = min(self._min_alertness, snap.alertness_score)

                for ev in snap.emitted_events:
                    if self._session_id is not None:
                        self._repo.log_event(self._session_id, ev)
                    stamp = time.strftime("%H:%M:%S")
                    self._recent_events.appendleft(
                        f"[{stamp}] {ev.severity:<8} | {ev.event_type.value}: {ev.message}"
                    )
                    if ev.severity == "WARNING":
                        self._audio.play_warning_chime()

                self._audio.set_critical_alarm(snap.is_alarm_active)

                annotated = self._draw_hud_overlay(frame, obs, snap)

                fps_frames += 1
                if now - fps_timer >= 0.5:
                    fps = fps_frames / (now - fps_timer)
                    fps_timer = now
                    fps_frames = 0

                with self._state_lock:
                    self._latest_frame = annotated
                    self._latest_snapshot = snap
                    self._latest_fps = fps
                    if snap.ear_smoothed is not None:
                        self._ear_history.append(snap.ear_smoothed)
                    self._alertness_history.append(snap.alertness_score)
        finally:
            cap.release()
            self._audio.stop_all()

    @staticmethod
    def _draw_hud_overlay(
        frame: np.ndarray, obs: VisionObservation, snap: TelemetrySnapshot
    ) -> np.ndarray:
        """Draw subtle, clean automotive HUD overlays."""
        out = frame.copy()
        h, w = out.shape[:2]

        eye_color = (60, 60, 235) if snap.eye_closed_duration > 0.35 else (74, 222, 128)
        if obs.left_eye_points:
            cv2.polylines(out, [np.array(obs.left_eye_points, dtype=np.int32)], True, eye_color, 1, cv2.LINE_AA)
        if obs.right_eye_points:
            cv2.polylines(out, [np.array(obs.right_eye_points, dtype=np.int32)], True, eye_color, 1, cv2.LINE_AA)
        if obs.mouth_points and (snap.mar_smoothed or 0.0) > 0.45:
            cv2.polylines(out, [np.array(obs.mouth_points[:4], dtype=np.int32)], False, (56, 189, 248), 1, cv2.LINE_AA)

        if snap.state == DriverState.CRITICAL_ALERT:
            cv2.rectangle(out, (0, 0), (w - 1, h - 1), (38, 38, 220), 6)
        elif snap.state == DriverState.FATIGUE_WARNING:
            cv2.rectangle(out, (0, 0), (w - 1, h - 1), (11, 158, 245), 4)

        return out

    def _ui_refresh_loop(self) -> None:
        with self._state_lock:
            frame = None if self._latest_frame is None else self._latest_frame.copy()
            snap = self._latest_snapshot
            fps = self._latest_fps
            ear_hist = list(self._ear_history)
            alert_hist = list(self._alertness_history)

        if frame is not None and self._running:
            canvas_w = self._video_canvas.winfo_width()
            canvas_h = self._video_canvas.winfo_height()
            if canvas_w > 20 and canvas_h > 20:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(rgb)
                scale = min((canvas_w - 4) / img.width, (canvas_h - 4) / img.height)
                new_w = max(1, int(img.width * scale))
                new_h = max(1, int(img.height * scale))
                img = img.resize((new_w, new_h), Image.Resampling.BILINEAR)

                self._video_imgtk = ImageTk.PhotoImage(image=img)
                self._video_canvas.itemconfig(self._canvas_text_id, text="")
                self._video_canvas.coords(self._canvas_image_id, canvas_w // 2, canvas_h // 2)
                self._video_canvas.itemconfig(self._canvas_image_id, image=self._video_imgtk)

        if snap is not None and self._running:
            self._fps_label.configure(text=f"FPS: {fps:.1f}")
            self._status_pill.configure(
                text=snap.status_message,
                fg_color=STATE_COLORS.get(snap.state, "#334155"),
            )

            score_color = (
                "#16A34A" if snap.alertness_score >= 70 else "#D97706" if snap.alertness_score >= 45 else "#DC2626"
            )
            self._score_val.configure(text=f"{int(round(snap.alertness_score))}%", text_color=score_color)
            self._score_bar.configure(progress_color=score_color)
            self._score_bar.set(snap.alertness_score / 100.0)

            ear_txt = f"{snap.ear_smoothed:.2f} ({snap.ear_threshold:.2f})" if snap.ear_smoothed is not None else "--"
            self._m_ear.configure(text=ear_txt)
            self._m_perclos.configure(text=f"{snap.perclos_pct:.1f}%")
            self._m_pose.configure(text=f"{snap.head_pose.pitch:+.0f}° / {snap.head_pose.yaw:+.0f}°")
            self._m_blinks.configure(text=f"{snap.blink_count} ({snap.blinks_per_min:.0f}/m)")
            self._m_yawns.configure(text=str(snap.yawn_count))

            elapsed = int(time.monotonic() - self._session_start_mono)
            self._m_timer.configure(text=f"{elapsed // 60:02d}:{elapsed % 60:02d}")

            self._draw_telemetry_chart(ear_hist, alert_hist, snap.ear_threshold)
            self._render_event_log()

        self.after(33, self._ui_refresh_loop)

    def _draw_telemetry_chart(self, ear_hist: list[float], alert_hist: list[float], ear_thr: float) -> None:
        c = self._chart_canvas
        c.delete("all")
        w = max(200, c.winfo_width())
        h = max(90, c.winfo_height())

        def _ear_y(val: float) -> float:
            norm = max(0.0, min(1.0, (val - 0.05) / 0.40))
            return h - 8 - norm * (h - 16)

        thr_y = _ear_y(ear_thr)
        c.create_line(0, thr_y, w, thr_y, fill="#EF4444", dash=(4, 4), width=1)

        if len(alert_hist) >= 2:
            step = w / max(1, len(alert_hist) - 1)
            pts = []
            for idx, val in enumerate(alert_hist):
                y = h - 8 - (val / 100.0) * (h - 16)
                pts.extend([idx * step, y])
            c.create_line(*pts, fill="#22C55E", width=2, smooth=True)

        if len(ear_hist) >= 2:
            step = w / max(1, len(ear_hist) - 1)
            pts = []
            for idx, val in enumerate(ear_hist):
                pts.extend([idx * step, _ear_y(val)])
            c.create_line(*pts, fill="#38BDF8", width=2, smooth=True)

    def _render_event_log(self) -> None:
        self._log_box.configure(state="normal")
        self._log_box.delete("1.0", "end")
        if self._recent_events:
            self._log_box.insert("1.0", "\n".join(self._recent_events))
        else:
            self._log_box.insert("1.0", "No safety incidents recorded in this session.")
        self._log_box.configure(state="disabled")

    def _export_last_session(self) -> None:
        target_id = self._session_id
        if target_id is None:
            recent = self._repo.get_recent_sessions(limit=1)
            if not recent:
                messagebox.showinfo("Export CSV", "No recorded sessions found yet.")
                return
            target_id = recent[0].session_id

        out_path = self._repo.export_session_csv(target_id, self.config.export_dir)
        messagebox.showinfo("Export Successful", f"Session #{target_id} exported to:\n{out_path}")

    def _on_close(self) -> None:
        self._stop_session()
        if self._vision is not None:
            self._vision.close()
        self._repo.close()
        self.destroy()
