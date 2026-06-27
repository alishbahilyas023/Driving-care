import os
import sys
import json
import time
import atexit
import sqlite3
import threading
import uuid
from collections import deque, Counter
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Voice Assistant — offline TTS using pyttsx3, runs in background threads
# so it NEVER blocks the camera / detection loop.
# ---------------------------------------------------------------------------

class VoiceAssistant:
    """Speaks predefined alert lines without blocking the main thread.

    Design rules:
      - Each speak() call spawns a daemon thread so the video loop is never paused.
      - A per-category cooldown prevents the same alert from spamming.
      - pyttsx3 engine is initialised inside the thread (required on Windows COM).
    """

    # Messages spoken for each event type
    MESSAGES = {
        "drowsy":   [
            "Warning! Drowsiness detected. Please stay alert.",
            "You appear to be falling asleep. Pull over if needed.",
            "Drowsiness alert! Please take a break.",
        ],
        "yawn":     [
            "You are yawning frequently. Consider taking a rest stop.",
            "Yawning detected. Stay focused on the road.",
        ],
        "angry":    ["You seem angry. Please stay calm for safe driving."],
        "sad":      ["You seem sad. Drive carefully and stay focused."],
        "fear":     ["You look anxious. Take a deep breath and focus on the road."],
        "disgust":  ["Stay calm and keep your attention on the road."],
        "surprise": ["Stay focused. Sudden surprises can be distracting."],
        "happy":    [],   # Happy mood — no alert needed
        "neutral":  [],   # Neutral mood — no alert needed
    }

    # Seconds that must pass before the same category fires again
    COOLDOWNS = {
        "drowsy":   12,
        "yawn":     20,
        "mood":     30,   # shared cooldown for all mood alerts
    }

    def __init__(self):
        self._last_spoke: dict[str, float] = {}   # category → timestamp
        self._msg_index:  dict[str, int]   = {}   # category → next message index
        self._lock = threading.Lock()

    # ── Public API ─────────────────────────────────────────────────────────

    def alert_drowsy(self):
        """Call when a new drowsy event starts."""
        self._trigger("drowsy")

    def alert_yawn(self):
        """Call when a new yawn event starts."""
        self._trigger("yawn")

    def alert_mood(self, mood: str):
        """Call when mood changes to something that warrants an alert."""
        mood_key = mood.lower()
        if mood_key not in self.MESSAGES or not self.MESSAGES[mood_key]:
            return   # no message defined for this mood
        with self._lock:
            if not self._cooldown_ok("mood"):
                return
            self._last_spoke["mood"] = time.time()
        # Speak using the mood-specific message
        msg = self.MESSAGES[mood_key][0]
        self._speak_bg(msg)

    # ── Internal helpers ───────────────────────────────────────────────────

    def _cooldown_ok(self, category: str) -> bool:
        """Return True if enough time has passed since the last alert (lock must be held)."""
        cooldown = self.COOLDOWNS.get(category, 15)
        last     = self._last_spoke.get(category, 0.0)
        return (time.time() - last) >= cooldown

    def _trigger(self, category: str):
        """Fire a voice alert for category if cooldown has passed."""
        with self._lock:
            if not self._cooldown_ok(category):
                return
            self._last_spoke[category] = time.time()
            messages = self.MESSAGES.get(category, [])
            if not messages:
                return
            idx = self._msg_index.get(category, 0) % len(messages)
            msg = messages[idx]
            self._msg_index[category] = idx + 1
        self._speak_bg(msg)

    @staticmethod
    def _speak_bg(text: str):
        """Spawn a daemon thread to speak `text` so the loop is never blocked."""
        def _run():
            try:
                import pyttsx3
                engine = pyttsx3.init()
                engine.setProperty("rate", 160)   # words-per-minute (150–180 is natural)
                engine.say(text)
                engine.runAndWait()
            except Exception as exc:
                print(f"[VoiceAssistant] TTS error: {exc}")
        threading.Thread(target=_run, daemon=True).start()

import cv2
import numpy as np
from flask import (
    Flask, Response, flash, jsonify, redirect,
    render_template, request, url_for, session, abort
)
from flask import send_from_directory

# ---------------------------------------------------------------------------
# Import existing backend components
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
BACKEND_DIR = BASE_DIR / "Driver_Drowsiness_Detector"
FACES_DIR = BASE_DIR / "faces"
FACES_DIR.mkdir(exist_ok=True)

sys.path.append(str(BACKEND_DIR))

import mediapipe as mp
import face_recognition

import config as backend_config                          # noqa: E402
from detectors.drowsiness import DrowsinessDetector      # noqa: E402
from detectors.face_embedder import FaceEmbedder         # noqa: E402
from detectors.face_mesh import (                        # noqa: E402
    FaceMeshDetector, calculate_ear, calculate_mar,
)
from detectors.mood import MoodDetector                  # noqa: E402
from detectors.driver_vectordb import DriverVectorDB     # noqa: E402


# ---------------------------------------------------------------------------
# Static-image face embedder — dlib ResNet-34 via face_recognition
# Used only for admin photo uploads (not the live video stream).
# Tries at multiple scales so small or low-res photos still work.
# ---------------------------------------------------------------------------

def _embed_static_image(img: np.ndarray):
    """Compute a 128-dim dlib face embedding from a still image (BGR).
    Returns np.float32 unit-vector or None if no face is detected."""
    if img is None:
        return None

    # Try original size first, then upscale for small / low-res photos
    for scale in [1.0, 1.5, 2.0]:
        h, w = img.shape[:2]
        work = img if scale == 1.0 else cv2.resize(img, (int(w * scale), int(h * scale)))
        rgb  = cv2.cvtColor(work, cv2.COLOR_BGR2RGB)

        locations = face_recognition.face_locations(rgb, model="hog")
        if not locations:
            continue

        encodings = face_recognition.face_encodings(rgb, locations)
        if encodings:
            emb  = np.array(encodings[0], dtype=np.float32)
            norm = float(np.linalg.norm(emb))
            if norm > 1e-6:
                emb = emb / norm
            return emb

    return None


# ---------------------------------------------------------------------------
# Database helpers (SQLite) — with automatic schema migration
# ---------------------------------------------------------------------------

DB_PATH = BASE_DIR / "portal.db"
DEBUG_LOG_PATH = BASE_DIR / ".cursor" / "debug.log"


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _migrate_db(conn):
    """Add columns that may be missing from older DB versions."""
    cur = conn.cursor()
    existing = {row[1] for row in cur.execute("PRAGMA table_info(drivers)")}
    if "active" not in existing:
        cur.execute("ALTER TABLE drivers ADD COLUMN active INTEGER DEFAULT 1")
    if "photo_path" not in existing:
        cur.execute("ALTER TABLE drivers ADD COLUMN photo_path TEXT")
    if "license_no" not in existing:
        cur.execute("ALTER TABLE drivers ADD COLUMN license_no TEXT")
    if "phone" not in existing:
        cur.execute("ALTER TABLE drivers ADD COLUMN phone TEXT")
    conn.commit()


def init_db():
    conn = get_db()
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS drivers (
            driver_id         INTEGER PRIMARY KEY AUTOINCREMENT,
            name              TEXT NOT NULL,
            license_no        TEXT,
            phone             TEXT,
            face_embedding    BLOB,
            registration_date TEXT NOT NULL,
            active            INTEGER DEFAULT 1,
            photo_path        TEXT
        );
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            session_id    INTEGER PRIMARY KEY AUTOINCREMENT,
            driver_id     INTEGER NOT NULL,
            start_time    TEXT NOT NULL,
            end_time      TEXT,
            total_alerts  INTEGER DEFAULT 0,
            average_score REAL DEFAULT 0,
            events        TEXT,
            FOREIGN KEY(driver_id) REFERENCES drivers(driver_id)
        );
    """)
    conn.commit()
    _migrate_db(conn)
    conn.close()


init_db()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _debug_log(run_id: str, hypothesis_id: str, location: str, message: str, data: dict):
    # #region agent log
    try:
        DEBUG_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "id": f"log_{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}",
            "timestamp": int(time.time() * 1000),
            "runId": run_id,
            "hypothesisId": hypothesis_id,
            "location": location,
            "message": message,
            "data": data,
        }
        with open(DEBUG_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload) + "\n")
    except Exception:
        pass
    # #endregion


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
    return float(np.dot(a, b) / denom)


def _embedding_from_image(img: np.ndarray, embedder: "FaceEmbedder"):
    """Extract face embedding from a single image frame."""
    return embedder.get_embedding(img)


def _parse_session(r) -> dict:
    try:
        st = datetime.fromisoformat(r["start_time"].replace("Z", "+00:00")).replace(tzinfo=None)
        et = datetime.fromisoformat(r["end_time"].replace("Z", "+00:00")).replace(tzinfo=None) if r["end_time"] else None
        dur = int((et - st).total_seconds()) if et else 0
    except Exception:
        dur = 0

    raw_events = r["events"] or "[]"
    evs = json.loads(raw_events) if isinstance(raw_events, str) else raw_events
    drowsy = sum(1 for e in evs if e.get("type") == "DROWSY")
    yawn   = sum(1 for e in evs if e.get("type") == "YAWN")

    return {
        "id":            r["session_id"],
        "start_time":    r["start_time"],
        "duration_secs": dur,
        "drive_score":   r["average_score"],
        "drowsy_events": drowsy,
        "yawn_events":   yawn,
        "mood_score":    0.0,
    }


def _driver_row_to_dict(r) -> dict:
    keys = r.keys()
    return {
        "id":                r["driver_id"],
        "hex_id":            f"DRV-{r['driver_id']:06X}",
        "name":              r["name"],
        "license_no":        r["license_no"] or "N/A",
        "phone":             r["phone"] or "N/A",
        "active":            bool(r["active"]) if "active" in keys else True,
        "photo_path":        r["photo_path"] if "photo_path" in keys else None,
        "registration_date": r["registration_date"],
    }


# ---------------------------------------------------------------------------
# Background monitoring thread — vector-DB identification
# ---------------------------------------------------------------------------

VECTORDB_PATH = str(BASE_DIR / "driver_vectordb")

class DriverMonitor:
    def __init__(self):
        self.cap = cv2.VideoCapture(0)
        self.cap.set(3, 640)
        self.cap.set(4, 480)
        self.monitor_window_name = "Driver Monitoring - Live"
        self.show_monitor_window = bool(getattr(backend_config, "SHOW_MONITOR_WINDOW", True))
        self._monitor_window_initialized = False

        if not self.cap.isOpened():
            print("[Monitor] WARNING: Webcam could not be opened. Live monitoring may not work.")
        self.capture_enabled = self.cap.isOpened()

        self.face_detector   = FaceMeshDetector()
        self.face_embedder   = FaceEmbedder()
        self.drowsiness_det  = DrowsinessDetector()
        self.mood_detector   = MoodDetector()

        # ── Vector DB ─────────────────────────────────────────────────────
        self.driver_vectordb = DriverVectorDB(db_path=VECTORDB_PATH)
        synced = self.driver_vectordb.sync_from_sqlite(str(DB_PATH))
        print(f"[VectorDB] Synced {synced} driver(s) from SQLite on startup.")

        self.latest_frame = None
        self.raw_frame    = None
        self.frame_lock   = threading.Lock()

        self.metrics = {
            "status":                 "Identifying...",
            "drowsy_status":          "Alert",
            "ear":                    0.0,
            "mar":                    0.0,
            "mood":                   "Unknown",
            "mood_conf":              0.0,
            "drowsy_seconds":         0.0,
            "fps":                    0,
            "similarity":             0.0,
            "identified_name":        "Unknown",
            "unknown_driver_detected": False,   # True when face seen but not in DB
        }
        self.metrics_lock = threading.Lock()

        self.events     = deque(maxlen=200)
        self.drowsy_cnt = 0
        self.yawn_cnt   = 0
        self.running    = True

        self.session_active      = False
        self.session_driver_id   = None
        self.session_driver_name = ""
        self.session_start_time  = None

        self.last_mood_time      = time.time()
        self.was_drowsy          = False
        self.was_yawning         = False
        self.last_mood_alerted   = ""    # track last mood so we don't repeat on same mood

        # ── Voice Assistant ───────────────────────────────────────────────
        self.voice = VoiceAssistant()

        # Re-identification timing
        self.last_reidentify_time = 0.0  # force immediate identification on start
        self._identify_lock       = threading.RLock()
        self._identifying         = False   # prevent concurrent bursts

        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    # ── Public API ─────────────────────────────────────────────────────────

    def start_session(self, driver_id: int, name: str, ref_embedding=None, similarity: float | None = None):
        """Start a monitoring session. ref_embedding is ignored (vector DB is used)."""
        if not self.capture_enabled:
            reopened = self._open_camera()
            if reopened:
                self.capture_enabled = True
            else:
                print("[Monitor] WARNING: Could not reopen webcam for session start.")

        with self._identify_lock:
            self.session_active      = True
            self.session_driver_id   = driver_id
            self.session_driver_name = name
            self.session_start_time  = datetime.now(timezone.utc)
            self.drowsy_cnt = 0
            self.yawn_cnt   = 0
            self.events.clear()
            self.last_reidentify_time = time.time()  # reset timer
        with self.metrics_lock:
            self.metrics["identified_name"] = name
            self.metrics["similarity"]      = float(similarity) if similarity is not None else 0.0

    def end_session(self) -> dict | None:
        if not self.session_active:
            return None
        self.session_active = False
        with self.metrics_lock:
            self.metrics["status"]          = "Idle"
            self.metrics["identified_name"] = "Unknown"
            self.metrics["similarity"]      = 0.0

        if not self.session_start_time:
            return None

        score = max(0.0, min(100.0, 100.0 - self.drowsy_cnt * 5.0 - self.yawn_cnt * 2.0))
        summary = {
            "driver_id":     self.session_driver_id,
            "start_time":    self.session_start_time,
            "end_time":      datetime.now(timezone.utc),
            "total_alerts":  len(self.events),
            "average_score": score,
            "events":        list(self.events),
        }
        self.session_driver_id  = None
        self.session_start_time = None
        return summary

    def get_frame(self):
        with self.frame_lock:
            return self.latest_frame.copy() if self.latest_frame is not None else None

    def get_metrics(self) -> dict:
        with self.metrics_lock:
            return dict(self.metrics)

    def embed_from_image_file(self, img_path: str) -> np.ndarray | None:
        """Compute embedding from a saved image file using static-image mode."""
        img = cv2.imread(img_path)
        return _embed_static_image(img)

    # ── Identification helpers ────────────────────────────────────────────

    def _identify_driver_burst(self, n_frames: int = None, strict: bool = False) -> tuple[int | None, str, float]:
        """
        Capture n_frames from the live webcam, embed each face, query the
        vector DB, then return the majority-vote winner.
        Returns (driver_id, name, best_similarity) or (None, 'Unknown', 0.0).
        """
        if n_frames is None:
            n_frames = getattr(backend_config, "IDENTIFICATION_FRAMES", 5)

        votes: list[tuple[int, str]] = []
        vote_sims: dict[tuple[int, str], list[float]] = {}

        collected = 0
        attempts  = 0
        max_attempts = n_frames * 6   # allow retries for missed frames

        while collected < n_frames and attempts < max_attempts:
            attempts += 1
            with self.frame_lock:
                frame = self.raw_frame.copy() if self.raw_frame is not None else None
            if frame is None:
                time.sleep(0.05)
                continue

            emb = self.face_embedder.get_embedding(frame)
            if emb is None:
                time.sleep(0.05)
                continue

            drv_id, name, sim = self.driver_vectordb.identify(
                emb,
                threshold=getattr(backend_config, "SIMILARITY_THRESHOLD", 0.55),
                margin=getattr(backend_config, "IDENTIFICATION_SIMILARITY_MARGIN", 0.04),
            )
            if drv_id is not None:
                key = (drv_id, name)
                votes.append(key)
                vote_sims.setdefault(key, []).append(sim)
            collected += 1
            time.sleep(0.08)   # small gap between frames

        if not votes:
            return None, "Unknown", 0.0

        # Majority vote
        counter = Counter(votes)
        (winner_id, winner_name), winner_votes = counter.most_common(1)[0]

        min_vote_ratio = float(getattr(backend_config, "IDENTIFICATION_MIN_VOTE_RATIO", 0.8))
        min_vote_ratio = max(0.0, min(1.0, min_vote_ratio))
        min_votes = max(1, int(np.ceil(collected * min_vote_ratio)))
        winner_sims = vote_sims.get((winner_id, winner_name), [])
        winner_avg_sim = float(np.mean(winner_sims)) if winner_sims else 0.0
        winner_min_sim = float(np.min(winner_sims)) if winner_sims else 0.0
        threshold = float(getattr(backend_config, "SIMILARITY_THRESHOLD", 0.75))
        burst_threshold = float(getattr(backend_config, "IDENTIFICATION_BURST_MIN_SIMILARITY", threshold))
        min_frame_threshold = float(getattr(backend_config, "IDENTIFICATION_MIN_FRAME_SIMILARITY", threshold))

        if strict:
            min_vote_ratio = max(
                min_vote_ratio,
                float(getattr(backend_config, "AUTO_START_MIN_VOTE_RATIO", min_vote_ratio)),
            )
            min_votes = max(min_votes, int(getattr(backend_config, "AUTO_START_MIN_MATCHED_FRAMES", min_votes)))
            burst_threshold = max(
                burst_threshold,
                float(getattr(backend_config, "AUTO_START_BURST_MIN_SIMILARITY", burst_threshold)),
            )
            min_frame_threshold = max(
                min_frame_threshold,
                float(getattr(backend_config, "AUTO_START_MIN_FRAME_SIMILARITY", min_frame_threshold)),
            )

            auto_start_threshold = float(getattr(backend_config, "AUTO_START_SIMILARITY_THRESHOLD", threshold))
            threshold = max(threshold, auto_start_threshold)

        if (
            winner_votes < min_votes
            or winner_avg_sim < threshold
            or winner_avg_sim < burst_threshold
            or winner_min_sim < min_frame_threshold
        ):
            if strict:
                print(
                    "[Monitor] Strict auto-start rejected "
                    f"(votes={winner_votes}/{min_votes}, avg={winner_avg_sim:.2f}, "
                    f"min={winner_min_sim:.2f}, th={threshold:.2f})"
                )
            return None, "Unknown", 0.0

        return winner_id, winner_name, winner_avg_sim

    def _play_unknown_alarm(self):
        """Play a distinct alarm when an unidentified person is at the wheel."""
        def _beep():
            try:
                import winsound
                freq    = getattr(backend_config, "UNKNOWN_ALARM_FREQUENCY", 1200)
                dur     = getattr(backend_config, "UNKNOWN_ALARM_DURATION",  300)
                repeats = getattr(backend_config, "UNKNOWN_ALARM_REPEATS",   4)
                for _ in range(repeats):
                    winsound.Beep(freq, dur)
                    time.sleep(0.1)
            except Exception:
                pass   # non-Windows or winsound unavailable
        threading.Thread(target=_beep, daemon=True).start()

    def _save_session_to_db(self, summary: dict) -> None:
        """Persist a completed session to SQLite (used by auto-management)."""
        if not summary:
            return
        try:
            conn = get_db()
            conn.execute(
                "INSERT INTO sessions "
                "(driver_id, start_time, end_time, total_alerts, average_score, events) "
                "VALUES (?,?,?,?,?,?)",
                (
                    summary["driver_id"],
                    summary["start_time"].isoformat(),
                    summary["end_time"].isoformat(),
                    summary["total_alerts"],
                    summary["average_score"],
                    json.dumps(summary["events"]),
                ),
            )
            conn.commit()
            conn.close()
            print(f"[Monitor] Session saved — driver_id={summary['driver_id']} "
                  f"score={summary['average_score']:.1f}")
        except Exception as exc:
            print(f"[Monitor] Failed to save session: {exc}")

    # ── Internal loop ──────────────────────────────────────────────────────

    def _loop(self):
        fps_ctr  = 0
        last_fps = time.time()
        re_id_interval = getattr(backend_config, "RE_IDENTIFICATION_INTERVAL", 150)

        while self.running:
            if not self.capture_enabled:
                time.sleep(0.1)
                continue

            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.05)
                continue

            frame = cv2.flip(frame, 1)
            with self.frame_lock:
                self.raw_frame = frame.copy()

            fps_ctr += 1
            now = time.time()

            # ── Periodic identification burst ──────────────────────────────
            should_identify = (
                not self._identifying
                and (now - self.last_reidentify_time) >= re_id_interval
            )
            if should_identify:
                self._identifying = True
                def _do_identify():
                    try:
                        # Use strict=True always: we require high confidence before
                        # auto-starting OR confirming identity on every burst.
                        drv_id, name, sim = self._identify_driver_burst(strict=True)
                        with self._identify_lock:
                            if drv_id is None:
                                # ── UNREGISTERED / UNRECOGNISED DRIVER ────────────
                                # Face is present but does not match any enrolled driver.
                                # Show a persistent error banner and sound the alarm.
                                # Do NOT end the current session (avoids nuisance on
                                # a single bad burst frame).
                                print("[Monitor] WARNING: Unregistered driver detected at the wheel!")
                                self._play_unknown_alarm()
                                with self.metrics_lock:
                                    self.metrics["identified_name"]         = "Unknown"
                                    self.metrics["similarity"]              = 0.0
                                    self.metrics["unknown_driver_detected"] = True
                                    if not self.session_active:
                                        self.metrics["status"] = "UNREGISTERED DRIVER"

                            elif not self.session_active:
                                # ── NO SESSION ACTIVE → auto-start for recognised driver
                                with self.metrics_lock:
                                    self.metrics["unknown_driver_detected"] = False
                                self.start_session(drv_id, name, similarity=sim)
                                print(f"[Monitor] Auto-started journey: {name} (id={drv_id}, sim={sim:.2f})")

                            elif drv_id == self.session_driver_id:
                                # ── SAME DRIVER CONFIRMED → continue journey
                                print(f"[Monitor] Re-identified same driver: {name} (sim={sim:.2f}) ✓")
                                with self.metrics_lock:
                                    self.metrics["similarity"]              = sim
                                    self.metrics["unknown_driver_detected"] = False

                            else:
                                # ── DIFFERENT REGISTERED DRIVER → swap sessions
                                print(f"[Monitor] Driver swap: {self.session_driver_name} → {name}")
                                with self.metrics_lock:
                                    self.metrics["unknown_driver_detected"] = False
                                summary = self.end_session()
                                self._save_session_to_db(summary)
                                self.start_session(drv_id, name, similarity=sim)
                                print(f"[Monitor] New journey started: {name} (id={drv_id}, sim={sim:.2f})")

                        self.last_reidentify_time = time.time()
                    finally:
                        self._identifying = False
                threading.Thread(target=_do_identify, daemon=True).start()

            # ── Face landmark detection ────────────────────────────────────
            lm = self.face_detector.detect(frame)
            if lm is not None:
                frame = self.face_detector.draw_landmarks(frame, lm)

                ear = (calculate_ear(lm["left_eye"]) + calculate_ear(lm["right_eye"])) / 2
                mar = calculate_mar(lm["upper_lip"], lm["lower_lip"])

                res = self.drowsiness_det.detect(ear, mar)
                self.drowsiness_det.update_alarm(res["is_drowsy"], now)

                if res["is_drowsy"] and not self.was_drowsy:
                    self._log("DROWSY", "Drowsiness detected")
                    self.drowsy_cnt += 1
                    self.voice.alert_drowsy()          # 🔊 speak drowsiness alert
                self.was_drowsy = res["is_drowsy"]

                if res["yawning"] and not self.was_yawning:
                    self._log("YAWN", "Yawning detected")
                    self.yawn_cnt += 1
                    self.voice.alert_yawn()            # 🔊 speak yawn alert
                self.was_yawning = res["yawning"]

                if now - self.last_mood_time >= backend_config.MOOD_INTERVAL_SECONDS:
                    crop = self.face_embedder.get_face_crop(frame)
                    if crop is not None:
                        mood, conf = self.mood_detector.detect(crop)
                        with self.metrics_lock:
                            self.metrics["mood"]      = mood
                            self.metrics["mood_conf"] = conf
                        # 🔊 Speak mood alert only when mood changes to an alertable one
                        if mood != self.last_mood_alerted:
                            self.voice.alert_mood(mood)
                            self.last_mood_alerted = mood
                    self.last_mood_time = now

                with self.metrics_lock:
                    self.metrics.update({
                        "status":        "Running" if self.session_active else "Identifying...",
                        "drowsy_status": "DROWSY" if res["is_drowsy"] else "Alert",
                        "ear":           res["ear"],
                        "mar":           res["mar"],
                        "drowsy_seconds":self.drowsiness_det.drowsy_seconds,
                    })

            if now - last_fps >= 1.0:
                with self.metrics_lock:
                    self.metrics["fps"] = fps_ctr
                fps_ctr  = 0
                last_fps = now

            combined = self._draw_panel(frame)
            with self.frame_lock:
                self.latest_frame = combined

            if self.show_monitor_window:
                try:
                    if not self._monitor_window_initialized:
                        cv2.namedWindow(self.monitor_window_name, cv2.WINDOW_NORMAL)
                        cv2.resizeWindow(self.monitor_window_name, 1100, 600)
                        self._monitor_window_initialized = True
                    cv2.imshow(self.monitor_window_name, combined)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        print("[Monitor] 'q' pressed — ending session and closing webcam window.")
                        if self.session_active:
                            summary = self.end_session()
                            self._save_session_to_db(summary)
                        self.capture_enabled = False
                        self._release_camera()
                        self._close_monitor_window()
                        with self.frame_lock:
                            self.raw_frame = None
                            self.latest_frame = None
                except cv2.error as exc:
                    print(f"[Monitor] WARNING: OpenCV window disabled ({exc}).")
                    self.show_monitor_window = False

    def _open_camera(self) -> bool:
        try:
            if self.cap is not None and self.cap.isOpened():
                return True
            self.cap = cv2.VideoCapture(0)
            self.cap.set(3, 640)
            self.cap.set(4, 480)
            return self.cap.isOpened()
        except Exception:
            return False

    def _release_camera(self):
        try:
            if self.cap is not None and self.cap.isOpened():
                self.cap.release()
        except Exception:
            pass

    def _close_monitor_window(self):
        if not self._monitor_window_initialized:
            return
        try:
            cv2.destroyWindow(self.monitor_window_name)
            cv2.waitKey(1)
        except BaseException:
            pass
        self._monitor_window_initialized = False

    def shutdown(self):
        self.running = False
        self.capture_enabled = False
        self._release_camera()
        self._close_monitor_window()

    def _draw_panel(self, frame: np.ndarray) -> np.ndarray:
        """Render a monitoring info panel beside the camera frame (like main.py)."""
        with self.metrics_lock:
            m = dict(self.metrics)

        h, w = frame.shape[:2]
        panel_w = 260
        panel = np.zeros((h, panel_w, 3), dtype=np.uint8)
        panel[:] = (22, 24, 35)          # dark navy background

        # ── helper ─────────────────────────────────────────────────────────
        def txt(img, text, y, color=(200, 200, 215), scale=0.52, thick=1):
            cv2.putText(img, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, color, thick, cv2.LINE_AA)

        # ── Title ──────────────────────────────────────────────────────────
        cv2.rectangle(panel, (0, 0), (panel_w, 36), (40, 42, 68), -1)
        txt(panel, "DRIVER MONITOR", 24, (99, 102, 241), 0.58, 2)

        y = 58
        lh = 30  # line height

        # ── Driver ─────────────────────────────────────────────────────────
        name = self.session_driver_name if self.session_active else "—"
        txt(panel, f"Driver: {name[:18]}", y, (100, 200, 255)); y += lh

        # ── Status ─────────────────────────────────────────────────────────
        is_drowsy   = m.get("drowsy_status") == "DROWSY"
        status_col  = (60, 80, 240) if is_drowsy else (50, 200, 120)
        status_text = "DROWSY" if is_drowsy else ("Active" if self.session_active else "Idle")
        txt(panel, f"Status: {status_text}", y, status_col); y += lh

        # ── EAR / MAR ──────────────────────────────────────────────────────
        txt(panel, f"EAR:  {m.get('ear', 0.0):.3f}", y, (80, 220, 140)); y += lh
        txt(panel, f"MAR:  {m.get('mar', 0.0):.3f}", y, (80, 220, 140)); y += lh

        # ── Drowsy time ────────────────────────────────────────────────────
        dsec = m.get("drowsy_seconds", 0.0)
        txt(panel, f"Drowsy: {dsec:.1f}s", y, (100, 140, 255)); y += lh

        # ── Mood ───────────────────────────────────────────────────────────
        mood      = m.get("mood", "Unknown")
        mood_conf = m.get("mood_conf", 0.0)
        txt(panel, f"Mood:  {mood}", y, (200, 130, 255)); y += lh
        txt(panel, f"Conf:  {mood_conf:.0%}", y, (180, 110, 230)); y += lh

        # ── Identified driver (vector DB) ──────────────────────────────────
        id_name = m.get("identified_name", "Unknown")
        id_col  = (60, 200, 100) if id_name != "Unknown" else (220, 80, 80)
        txt(panel, f"ID:    {id_name[:16]}", y, id_col); y += lh

        sim = m.get("similarity", 0.0)
        txt(panel, f"Sim:   {sim:.2f}", y,
            (60, 200, 100) if sim >= 0.55 else (220, 80, 80)); y += lh

        # ── FPS ────────────────────────────────────────────────────────────
        txt(panel, f"FPS:   {m.get('fps', 0)}", y, (160, 160, 180)); y += lh

        # ── Clock ──────────────────────────────────────────────────────────
        txt(panel, datetime.now().strftime("%H:%M:%S"), y, (140, 140, 160)); y += lh

        # ── Separator ──────────────────────────────────────────────────────
        cv2.line(panel, (10, y + 4), (panel_w - 10, y + 4), (50, 52, 80), 1); y += 16

        # ── Session alerts counter ──────────────────────────────────────────
        if self.session_active:
            txt(panel, f"Drowsy cnt:  {self.drowsy_cnt}", y, (240, 100, 100)); y += lh
            txt(panel, f"Yawn cnt:    {self.yawn_cnt}",  y, (240, 200, 80));  y += lh
            score = max(0.0, 100.0 - self.drowsy_cnt * 5 - self.yawn_cnt * 2)
            score_col = (80, 220, 140) if score >= 75 else (240, 180, 60) if score >= 50 else (220, 80, 80)
            txt(panel, f"Score:  {score:.0f}", y, score_col); y += lh

        # ── Combine frame + panel ──────────────────────────────────────────
        combined = np.hstack([frame, panel])

        # ── DROWSY alert banner (full-width red overlay on frame) ──────────
        if is_drowsy:
            overlay = combined.copy()
            bh = 44
            cv2.rectangle(overlay, (0, 0), (combined.shape[1], bh), (0, 0, 200), -1)
            cv2.addWeighted(overlay, 0.55, combined, 0.45, 0, combined)
            cv2.putText(combined, "⚠  DROWSINESS ALERT", (12, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)

        # ── FACE MISMATCH warning ──────────────────────────────────────────
        if m.get("face_mismatch"):
            cv2.putText(combined, "FACE MISMATCH DETECTED",
                        (12, combined.shape[0] - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (50, 80, 255), 2, cv2.LINE_AA)

        # ── UNREGISTERED DRIVER error banner ──────────────────────────────
        # Shown whenever an unregistered face is detected, regardless of
        # whether a session is currently active or not.
        if m.get("unknown_driver_detected", False):
            ov = combined.copy()
            # Bold red bar at the bottom
            cv2.rectangle(ov, (0, combined.shape[0] - 60), (combined.shape[1], combined.shape[0]),
                          (0, 0, 200), -1)
            cv2.addWeighted(ov, 0.72, combined, 0.28, 0, combined)
            cv2.putText(combined, "! UNREGISTERED DRIVER - ACCESS DENIED !",
                        (8, combined.shape[0] - 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(combined, "Please contact your fleet administrator",
                        (8, combined.shape[0] - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 180, 180), 1, cv2.LINE_AA)

        return combined

    def _log(self, ev_type: str, detail: str, extra: dict = None):
        e = {"timestamp": _now_iso(), "type": ev_type, "detail": detail}
        if extra:
            e.update(extra)
        self.events.append(e)



monitor = DriverMonitor()
atexit.register(monitor.shutdown)

# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------

app = Flask(__name__)
app.secret_key = "open-code-portal-secret"
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024


# ── Auth guard ─────────────────────────────────────────────────────────────

def admin_required(f):
    from functools import wraps
    @wraps(f)
    def decorated(*args, **kwargs):
        if not session.get("admin_logged_in"):
            return redirect(url_for("admin_login"))
        return f(*args, **kwargs)
    return decorated


# ── Video stream ───────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    # #region agent log
    _debug_log(
        run_id="initial-debug",
        hypothesis_id="H1",
        location="app.py:video_feed",
        message="Video feed endpoint requested",
        data={"session_active": monitor.session_active, "driver_id": monitor.session_driver_id},
    )
    # #endregion
    def gen():
        while True:
            frame = monitor.get_frame()
            if frame is None:
                time.sleep(0.05)
                continue
            ok, buf = cv2.imencode(".jpg", frame)
            if not ok:
                continue
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                   + buf.tobytes() + b"\r\n")
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/admin-static/faces/<int:driver_id>/<path:filename>")
def admin_static_faces(driver_id, filename):
    base = FACES_DIR / str(driver_id)
    return send_from_directory(base, filename)


# ── Driver zone ────────────────────────────────────────────────────────────

@app.route("/driver-login", methods=["GET", "POST"])
def driver_login():
    if request.method == "POST":
        raw = request.form.get("driver_id", "").strip()
        try:
            num_id = int(raw.split("-")[1], 16) if raw.upper().startswith("DRV-") else int(raw)
            conn = get_db()
            row  = conn.execute("SELECT * FROM drivers WHERE driver_id=?", (num_id,)).fetchone()
            conn.close()
            # Treat NULL active (old rows before migration) as active=True
            is_active = row["active"] if ("active" in row.keys() and row["active"] is not None) else 1
            if row and is_active:
                session["driver_id"]   = num_id
                session["driver_name"] = row["name"]
                return redirect(url_for("driver_home", driver_id=num_id))
        except Exception:
            pass
        flash("Driver ID not found or account inactive.", "error")
    return render_template("driver_login.html")


@app.route("/driver-logout")
def driver_logout():
    session.pop("driver_id", None)
    session.pop("driver_name", None)
    return redirect(url_for("driver_login"))


@app.route("/driver/<int:driver_id>")
def driver_home(driver_id):
    if session.get("driver_id") != driver_id:
        abort(403)
    conn = get_db()
    row  = conn.execute("SELECT * FROM drivers WHERE driver_id=?", (driver_id,)).fetchone()
    if not row:
        conn.close(); abort(404)

    ses_rows = conn.execute(
        "SELECT * FROM sessions WHERE driver_id=? ORDER BY start_time DESC LIMIT 10",
        (driver_id,)
    ).fetchall()
    conn.close()

    driver   = _driver_row_to_dict(row)
    sessions = [_parse_session(r) for r in ses_rows]

    total_drowsy = sum(s["drowsy_events"] for s in sessions)
    overall_stats = {
        "total_sessions": len(sessions),
        "total_hours":    sum(s["duration_secs"] for s in sessions) / 3600,
        "avg_score":      (sum(s["drive_score"] for s in sessions) / len(sessions)) if sessions else 100,
        "total_drowsy":   total_drowsy,
    }

    journey_active = monitor.session_active and monitor.session_driver_id == driver_id
    # #region agent log
    _debug_log(
        run_id="initial-debug",
        hypothesis_id="H4",
        location="app.py:driver_home",
        message="Driver home rendered",
        data={
            "driver_id": driver_id,
            "journey_active": journey_active,
            "session_active": monitor.session_active,
            "session_driver_id": monitor.session_driver_id,
        },
    )
    # #endregion
    current_stats  = None
    if journey_active:
        current_stats = {
            "drive_score":   max(0.0, 100.0 - monitor.drowsy_cnt*5 - monitor.yawn_cnt*2),
            "drowsy_events": monitor.drowsy_cnt,
            "yawn_events":   monitor.yawn_cnt,
        }

    return render_template(
        "driver_home.html",
        driver=driver,
        journey_active=journey_active,
        sessions=sessions,
        monthly={"rating": "GOOD"},
        overall_stats=overall_stats,
        current_stats=current_stats,
    )


@app.route("/driver/<int:driver_id>/start", methods=["POST"])
def start_journey(driver_id):
    # #region agent log
    _debug_log(
        run_id="initial-debug",
        hypothesis_id="H2",
        location="app.py:start_journey:entry",
        message="Start journey request received",
        data={"driver_id": driver_id, "session_driver_id": session.get("driver_id")},
    )
    # #endregion
    if session.get("driver_id") != driver_id:
        abort(403)
    conn = get_db()
    row  = conn.execute("SELECT * FROM drivers WHERE driver_id=?", (driver_id,)).fetchone()
    conn.close()
    if not row or not row["face_embedding"]:
        flash("Driver has no face embedding enrolled. Ask admin to re-enroll.", "error")
        return redirect(url_for("driver_home", driver_id=driver_id))

    monitor.start_session(driver_id, row["name"])
    # #region agent log
    _debug_log(
        run_id="initial-debug",
        hypothesis_id="H3",
        location="app.py:start_journey:started",
        message="Journey started in backend",
        data={
            "driver_id": driver_id,
            "monitor_session_active": monitor.session_active,
            "monitor_session_driver_id": monitor.session_driver_id,
        },
    )
    # #endregion
    flash("Journey started! Face monitoring is active.", "success")
    return redirect(url_for("driver_home", driver_id=driver_id))


@app.route("/driver/<int:driver_id>/end", methods=["POST"])
def end_journey(driver_id):
    summary = monitor.end_session()
    if summary:
        conn = get_db()
        conn.execute(
            "INSERT INTO sessions (driver_id, start_time, end_time, total_alerts, average_score, events) "
            "VALUES (?,?,?,?,?,?)",
            (
                summary["driver_id"],
                summary["start_time"].isoformat(),
                summary["end_time"].isoformat(),
                summary["total_alerts"],
                summary["average_score"],
                json.dumps(summary["events"]),
            ),
        )
        conn.commit()
        conn.close()
    flash("Journey ended and report saved.", "success")
    return redirect(url_for("driver_home", driver_id=driver_id))


@app.route("/driver/<int:driver_id>/report/<int:session_id>")
def session_report(driver_id, session_id):
    conn   = get_db()
    s_row  = conn.execute("SELECT * FROM sessions WHERE session_id=?", (session_id,)).fetchone()
    d_row  = conn.execute("SELECT * FROM drivers  WHERE driver_id=?",  (driver_id,)).fetchone()
    conn.close()
    if not s_row or not d_row:
        abort(404)

    # Compute duration
    try:
        st = datetime.fromisoformat(s_row["start_time"].replace("Z", "+00:00")).replace(tzinfo=None)
        et = datetime.fromisoformat(s_row["end_time"].replace("Z", "+00:00")).replace(tzinfo=None) if s_row["end_time"] else None
        dur = int((et - st).total_seconds()) if et else 0
    except Exception:
        dur = 0

    raw_evs = json.loads(s_row["events"] or "[]")
    drowsy_count = sum(1 for e in raw_evs if e.get("type") == "DROWSY")
    yawn_count   = sum(1 for e in raw_evs if e.get("type") == "YAWN")

    the_session = {
        "id":            s_row["session_id"],
        "start_time":    s_row["start_time"],
        "drive_score":   s_row["average_score"],
        "duration_secs": dur,
        "drowsy_events": drowsy_count,
        "yawn_events":   yawn_count,
        "mood_score":    0.0,
    }

    _icon  = {"DROWSY":"bi-exclamation-circle", "YAWN":"bi-emoji-dizzy",
               "FACE_MISMATCH":"bi-person-bounding-box"}
    _color = {"DROWSY":"ev-drowsy", "YAWN":"ev-yawn", "FACE_MISMATCH":"ev-mismatch"}

    formatted = [
        {
            "timestamp":  ev["timestamp"],
            "event_type": ev["type"],
            "color_class":_color.get(ev["type"], "ev-drowsy"),
            "icon":       _icon.get(ev["type"],  "bi-exclamation-circle"),
            "severity":   "HIGH",
            "detail":     ev.get("detail", ""),
        }
        for ev in raw_evs
    ]

    return render_template(
        "session_report.html",
        driver={"id": driver_id, "hex_id": f"DRV-{driver_id:06X}", "name": d_row["name"]},
        the_session=the_session,
        events=formatted,
    )


# ── Admin zone ─────────────────────────────────────────────────────────────

@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    if request.method == "POST":
        # Simple single-password check (set ADMIN_PASSWORD env var to override)
        pw = request.form.get("password", "")
        admin_pw = os.environ.get("ADMIN_PASSWORD", "admin")
        if request.form.get("username") == "admin" and pw == admin_pw:
            session["admin_logged_in"] = True
            return redirect(url_for("admin_dashboard"))
        flash("Invalid credentials.", "error")
    return render_template("admin_login.html")


@app.route("/admin/logout")
def admin_logout():
    session.pop("admin_logged_in", None)
    return redirect(url_for("admin_login"))


@app.route("/admin/")
@app.route("/admin")
@admin_required
def admin_dashboard():
    conn    = get_db()
    drivers = conn.execute("SELECT * FROM drivers").fetchall()
    conn.close()

    current_stats = None
    if monitor.session_active:
        current_stats = {
            "driver_name":   monitor.session_driver_name,
            "drive_score":   max(0.0, 100.0 - monitor.drowsy_cnt*5),
            "drowsy_events": monitor.drowsy_cnt,
            "yawn_events":   monitor.yawn_cnt,
        }

    return render_template(
        "admin_dashboard.html",
        total_drivers=len(drivers),
        active_session=monitor.session_active,
        current_stats=current_stats,
        current_time=datetime.now(),
        monthly=[],
    )


@app.route("/admin/drivers")
@admin_required
def admin_drivers():
    conn = get_db()
    rows = conn.execute("SELECT * FROM drivers ORDER BY registration_date DESC").fetchall()
    conn.close()

    drivers_list = []
    for r in rows:
        d = _driver_row_to_dict(r)
        d["stats"] = {"total_sessions": 0, "avg_score": 100.0}
        drivers_list.append(d)

    return render_template("admin_drivers.html", drivers=drivers_list)


@app.route("/admin/drivers/add", methods=["GET", "POST"])
@admin_required
def admin_add_driver():
    if request.method == "POST":
        name       = request.form.get("name", "").strip()
        license_no = request.form.get("license_no", "").strip()
        phone      = request.form.get("phone", "").strip()
        photo_file = request.files.get("photo")

        if not name:
            flash("Full name is required.", "error")
            return render_template("admin_add_driver.html")

        if not photo_file or photo_file.filename == "":
            flash("Please upload a photo of the driver.", "error")
            return render_template("admin_add_driver.html")

        # ── Save image ──────────────────────────────────────────────────────
        raw_bytes = photo_file.read()
        buf = np.frombuffer(raw_bytes, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            flash("Could not decode the uploaded image. Use JPG/PNG.", "error")
            return render_template("admin_add_driver.html")
        # Ensure minimum resolution for MediaPipe
        h, w = img.shape[:2]
        if max(h, w) < 320:
            scale = 320 / max(h, w)
            img = cv2.resize(img, (int(w * scale), int(h * scale)))

        # ── Compute embedding FIRST so we never insert a NULL embedding ─────
        embedding = _embed_static_image(img)
        if embedding is None:
            flash(
                "No face detected in the uploaded photo. Please use a clear, "
                "well-lit, frontal face photo (JPG/PNG, minimum 200x200 px).",
                "error",
            )
            return render_template("admin_add_driver.html")

        # ── Single atomic INSERT with embedding already computed ─────────────
        conn = get_db()
        conn.execute(
            "INSERT INTO drivers (name, license_no, phone, face_embedding, registration_date, active) "
            "VALUES (?,?,?,?,?,1)",
            (name, license_no or None, phone or None, embedding.tobytes(), _now_iso()),
        )
        conn.commit()
        driver_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        conn.close()

        # ── Save photo to faces/<driver_id>/ ────────────────────────────────
        driver_faces_dir = FACES_DIR / str(driver_id)
        driver_faces_dir.mkdir(parents=True, exist_ok=True)
        photo_path = driver_faces_dir / "profile.jpg"
        cv2.imwrite(str(photo_path), img)

        # Update photo_path in DB
        conn = get_db()
        conn.execute("UPDATE drivers SET photo_path=? WHERE driver_id=?", (str(photo_path), driver_id))
        conn.commit()
        conn.close()

        # ── Sync to vector DB ────────────────────────────────────────────────
        monitor.driver_vectordb.add_driver(driver_id, name, embedding)

        flash(f"Driver '{name}' enrolled! Login ID: {driver_id}", "success")
        return redirect(url_for("admin_driver_detail", driver_id=driver_id))

    return render_template("admin_add_driver.html")


@app.route("/admin/drivers/<int:driver_id>")
@admin_required
def admin_driver_detail(driver_id):
    conn = get_db()
    d_row = conn.execute("SELECT * FROM drivers WHERE driver_id=?", (driver_id,)).fetchone()
    if not d_row:
        conn.close(); abort(404)

    ses_rows = conn.execute(
        "SELECT * FROM sessions WHERE driver_id=? ORDER BY start_time DESC LIMIT 20",
        (driver_id,)
    ).fetchall()
    conn.close()

    driver   = _driver_row_to_dict(d_row)
    sessions = [_parse_session(r) for r in ses_rows]

    total_drowsy = sum(s["drowsy_events"] for s in sessions)
    stats = {
        "total_sessions": len(sessions),
        "total_hours":    sum(s["duration_secs"] for s in sessions) / 3600,
        "avg_score":      (sum(s["drive_score"] for s in sessions) / len(sessions)) if sessions else 100,
        "total_drowsy":   total_drowsy,
        "total_yawns":    sum(s["yawn_events"] for s in sessions),
    }

    # Collect enrolled face images
    folder_images = []
    d_faces = FACES_DIR / str(driver_id)
    if d_faces.exists():
        folder_images = [p.name for p in d_faces.iterdir()
                         if p.suffix.lower() in (".jpg", ".jpeg", ".png")]

    return render_template(
        "admin_driver_detail.html",
        driver=driver,
        stats=stats,
        sessions=sessions,
        monthly={"rating": "GOOD"},
        folder_images=folder_images,
    )


@app.route("/admin/drivers/<int:driver_id>/enroll", methods=["POST"])
@admin_required
def admin_enroll_driver(driver_id):
    """Re-enroll driver by uploading a new photo."""
    photo_file = request.files.get("photos")
    if not photo_file or photo_file.filename == "":
        flash("No photo uploaded.", "error")
        return redirect(url_for("admin_driver_detail", driver_id=driver_id))

    buf = np.frombuffer(photo_file.read(), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        flash("Could not decode image.", "error")
        return redirect(url_for("admin_driver_detail", driver_id=driver_id))

    driver_faces_dir = FACES_DIR / str(driver_id)
    driver_faces_dir.mkdir(parents=True, exist_ok=True)
    photo_path = driver_faces_dir / "profile.jpg"
    cv2.imwrite(str(photo_path), img)

    embedding = monitor.embed_from_image_file(str(photo_path))
    if embedding is None:
        flash("No face detected in uploaded photo. Try a clearer image.", "warning")
        return redirect(url_for("admin_driver_detail", driver_id=driver_id))

    conn = get_db()
    d_row = conn.execute("SELECT name FROM drivers WHERE driver_id=?", (driver_id,)).fetchone()
    conn.execute(
        "UPDATE drivers SET face_embedding=?, photo_path=? WHERE driver_id=?",
        (embedding.tobytes(), str(photo_path), driver_id),
    )
    conn.commit()
    conn.close()

    # ── Sync to vector DB ────────────────────────────────────────────────────
    if d_row:
        monitor.driver_vectordb.add_driver(driver_id, d_row["name"], embedding)

    flash("Face re-enrolled successfully from uploaded photo.", "success")
    return redirect(url_for("admin_driver_detail", driver_id=driver_id))


@app.route("/admin/drivers/<int:driver_id>/toggle-active", methods=["POST"])
@admin_required
def admin_toggle_driver_active(driver_id):
    conn = get_db()
    conn.execute(
        "UPDATE drivers SET active = CASE WHEN active=1 THEN 0 ELSE 1 END WHERE driver_id=?",
        (driver_id,),
    )
    conn.commit()
    conn.close()
    flash("Driver status updated.", "success")
    return redirect(url_for("admin_driver_detail", driver_id=driver_id))


@app.route("/admin/drivers/<int:driver_id>/delete", methods=["POST"])
@admin_required
def admin_delete_driver(driver_id):
    # ── Remove from vector DB first ──────────────────────────────────────────
    monitor.driver_vectordb.remove_driver(driver_id)

    conn = get_db()
    conn.execute("DELETE FROM drivers WHERE driver_id=?", (driver_id,))
    conn.commit()
    conn.close()
    flash("Driver permanently deleted.", "success")
    return redirect(url_for("admin_drivers"))


@app.route("/admin/drivers/<int:driver_id>/reload-folder", methods=["POST"])
@admin_required
def admin_reload_folder(driver_id):
    """Re-compute embedding from saved photo on disk."""
    photo_path = FACES_DIR / str(driver_id) / "profile.jpg"
    if not photo_path.exists():
        flash("No profile photo found on disk. Please enroll a photo first.", "warning")
        return redirect(url_for("admin_driver_detail", driver_id=driver_id))

    embedding = monitor.embed_from_image_file(str(photo_path))
    if embedding is None:
        flash("No face detected in saved photo.", "warning")
        return redirect(url_for("admin_driver_detail", driver_id=driver_id))

    conn = get_db()
    d_row = conn.execute("SELECT name FROM drivers WHERE driver_id=?", (driver_id,)).fetchone()
    conn.execute(
        "UPDATE drivers SET face_embedding=? WHERE driver_id=?",
        (embedding.tobytes(), driver_id),
    )
    conn.commit()
    conn.close()

    # ── Sync to vector DB ────────────────────────────────────────────────────
    if d_row:
        monitor.driver_vectordb.add_driver(driver_id, d_row["name"], embedding)

    flash("Face embedding recomputed from saved photo.", "success")
    return redirect(url_for("admin_driver_detail", driver_id=driver_id))


@app.route("/admin/reports")
@admin_required
def admin_reports():
    now   = datetime.now()
    year  = int(request.args.get("year",  now.year))
    month = int(request.args.get("month", now.month))
    return render_template("admin_reports.html", monthly=[], year=year, month=month,
                           months=range(1, 13))


@app.route("/admin/reports/generate", methods=["POST"])
@admin_required
def admin_generate_report():
    now   = datetime.now()
    year  = int(request.form.get("year",  now.year))
    month = int(request.form.get("month", now.month))

    # Build date range for the selected month
    import calendar
    month_start = f"{year}-{month:02d}-01"
    last_day    = calendar.monthrange(year, month)[1]
    month_end   = f"{year}-{month:02d}-{last_day:02d}T23:59:59"

    conn = get_db()
    drivers = conn.execute("SELECT * FROM drivers WHERE active=1").fetchall()

    monthly = []
    for drv in drivers:
        rows = conn.execute(
            "SELECT * FROM sessions WHERE driver_id=? AND start_time>=? AND start_time<=?",
            (drv["driver_id"], month_start, month_end)
        ).fetchall()

        if not rows:
            continue

        total_drowsy = 0
        total_yawns  = 0
        total_secs   = 0
        scores       = []

        for r in rows:
            evs = json.loads(r["events"] or "[]")
            total_drowsy += sum(1 for e in evs if e.get("type") == "DROWSY")
            total_yawns  += sum(1 for e in evs if e.get("type") == "YAWN")
            if r["average_score"] is not None:
                scores.append(r["average_score"])
            try:
                st = datetime.fromisoformat(r["start_time"].replace("Z", "+00:00")).replace(tzinfo=None)
                et = datetime.fromisoformat(r["end_time"].replace("Z", "+00:00")).replace(tzinfo=None) if r["end_time"] else None
                if et:
                    total_secs += int((et - st).total_seconds())
            except Exception:
                pass

        avg_score = sum(scores) / len(scores) if scores else 100.0
        if avg_score >= 90:
            rating = "Excellent"
        elif avg_score >= 75:
            rating = "Good"
        elif avg_score >= 60:
            rating = "Average"
        elif avg_score >= 45:
            rating = "Poor"
        else:
            rating = "Critical"

        monthly.append({
            "driver_id":     drv["driver_id"],
            "driver_name":   drv["name"],
            "session_count": len(rows),
            "total_hours":   total_secs / 3600,
            "avg_score":     avg_score,
            "total_drowsy":  total_drowsy,
            "total_yawns":   total_yawns,
            "rating":        rating,
        })

    conn.close()
    monthly.sort(key=lambda x: x["avg_score"])

    flash(f"Report generated: {len(monthly)} driver(s) found for {year}/{month:02d}.", "success")
    return render_template("admin_reports.html", monthly=monthly, year=year, month=month,
                           months=range(1, 13))


@app.route("/admin/reports/export-pdf")
@admin_required
def admin_export_pdf():
    import calendar
    now   = datetime.now()
    year  = int(request.args.get("year",  now.year))
    month = int(request.args.get("month", now.month))

    month_start = f"{year}-{month:02d}-01"
    last_day    = calendar.monthrange(year, month)[1]
    month_end   = f"{year}-{month:02d}-{last_day:02d}T23:59:59"

    conn = get_db()
    drivers = conn.execute("SELECT * FROM drivers").fetchall()

    monthly = []
    for drv in drivers:
        rows = conn.execute(
            "SELECT * FROM sessions WHERE driver_id=? AND start_time>=? AND start_time<=?",
            (drv["driver_id"], month_start, month_end)
        ).fetchall()
        if not rows:
            continue

        total_drowsy = 0
        total_yawns  = 0
        total_secs   = 0
        scores       = []
        for r in rows:
            evs = json.loads(r["events"] or "[]")
            total_drowsy += sum(1 for e in evs if e.get("type") == "DROWSY")
            total_yawns  += sum(1 for e in evs if e.get("type") == "YAWN")
            if r["average_score"] is not None:
                scores.append(r["average_score"])
            try:
                st = datetime.fromisoformat(r["start_time"].replace("Z", "+00:00")).replace(tzinfo=None)
                et = datetime.fromisoformat(r["end_time"].replace("Z", "+00:00")).replace(tzinfo=None) if r["end_time"] else None
                if et:
                    total_secs += int((et - st).total_seconds())
            except Exception:
                pass

        avg_score = sum(scores) / len(scores) if scores else 100.0
        if avg_score >= 90:   rating = "Excellent"
        elif avg_score >= 75: rating = "Good"
        elif avg_score >= 60: rating = "Average"
        elif avg_score >= 45: rating = "Poor"
        else:                 rating = "Critical"

        monthly.append({
            "driver_name":   drv["name"],
            "session_count": len(rows),
            "total_hours":   round(total_secs / 3600, 1),
            "avg_score":     round(avg_score, 1),
            "total_drowsy":  total_drowsy,
            "total_yawns":   total_yawns,
            "rating":        rating,
        })
    conn.close()
    monthly.sort(key=lambda x: x["avg_score"])

    month_name = ["January","February","March","April","May","June",
                  "July","August","September","October","November","December"][month-1]

    def score_color(s):
        if s >= 90:   return "#34d399"
        elif s >= 75: return "#38bdf8"
        elif s >= 60: return "#fbbf24"
        else:         return "#f87171"

    rows_html = ""
    for m in monthly:
        color = score_color(m["avg_score"])
        rows_html += f"""
        <tr>
          <td>{m['driver_name']}</td>
          <td>{m['session_count']}</td>
          <td>{m['total_hours']:.1f}h</td>
          <td style="color:{color};font-weight:700">{m['avg_score']:.1f}</td>
          <td style="color:#f87171">{m['total_drowsy']}</td>
          <td style="color:#fbbf24">{m['total_yawns']}</td>
          <td><span style="background:{'#059669' if m['rating']=='Excellent' else '#0284c7' if m['rating']=='Good' else '#d97706' if m['rating']=='Average' else '#dc2626'};color:#fff;padding:3px 10px;border-radius:99px;font-size:.8rem">{m['rating']}</span></td>
        </tr>"""

    if not rows_html:
        rows_html = "<tr><td colspan='7' style='text-align:center;color:#8b8fa8;padding:2rem'>No session data for this period.</td></tr>"

    html = f"""<!DOCTYPE html>
<html><head><meta charset="UTF-8">
<title>Fleet Report — {month_name} {year}</title>
<style>
  body{{font-family:'Segoe UI',sans-serif;background:#0f1117;color:#e2e4f0;margin:0;padding:2rem}}
  h1{{color:#6366f1;font-size:1.8rem;margin-bottom:.25rem}}
  p{{color:#8b8fa8;margin-top:0}}
  table{{width:100%;border-collapse:collapse;margin-top:1.5rem;background:#1a1d27;border-radius:12px;overflow:hidden}}
  th{{background:#12141f;color:#8b8fa8;font-size:.75rem;text-transform:uppercase;letter-spacing:.05em;padding:.75rem 1rem;text-align:left;border-bottom:1px solid #2d3048}}
  td{{padding:.75rem 1rem;border-bottom:1px solid #2d3048;color:#e2e4f0}}
  tr:last-child td{{border-bottom:none}}
  .footer{{margin-top:2rem;font-size:.8rem;color:#8b8fa8;text-align:center}}
</style></head><body>
<h1>🚗 Fleet Performance Report</h1>
<p>{month_name} {year} &nbsp;·&nbsp; Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>
<table>
  <thead><tr><th>Driver</th><th>Sessions</th><th>Total Hours</th><th>Avg Score</th><th>Drowsy Events</th><th>Yawns</th><th>Rating</th></tr></thead>
  <tbody>{rows_html}</tbody>
</table>
<div class="footer">Driver Monitoring Portal — Project OpenCode</div>
</body></html>"""

    from flask import make_response
    resp = make_response(html)
    resp.headers["Content-Type"] = "text/html; charset=utf-8"
    resp.headers["Content-Disposition"] = f'attachment; filename="fleet_report_{year}_{month:02d}.html"'
    return resp


# ── API ────────────────────────────────────────────────────────────────────

@app.route("/api/live-status")
def api_live():
    m = monitor.get_metrics()
    return jsonify({
        "engine_state": "RUNNING",
        "fps":          m["fps"],
        "driver_id":    monitor.session_driver_id,
        "driver_confidence": m["similarity"],
        "fatigue": {
            "state": m["drowsy_status"],
            "ear":   m["ear"],
            "mar":   m["mar"],
        },
        "mood": {
            "dominant":   m["mood"],
            "confidence": m["mood_conf"],
        },
        "session": {
            "active":        monitor.session_active,
            "driver_name":   monitor.session_driver_name,
            "drowsy_events": monitor.drowsy_cnt,
            "yawn_events":   monitor.yawn_cnt,
            "drive_score":   max(0.0, 100.0 - monitor.drowsy_cnt*5.0),
        } if monitor.session_active else None,
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
