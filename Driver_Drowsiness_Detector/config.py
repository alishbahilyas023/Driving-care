import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "..", "Models")

DROWSINESS_MODEL_PATH = os.path.join(MODEL_DIR, "Drowsiness_Classifier.pth")
MOOD_MODEL_PATH = os.path.join(MODEL_DIR, "Mood_Classifier.keras")

EAR_THRESHOLD = 0.22
MAR_THRESHOLD = 0.35

DROWSINESS_SKIP_FRAMES = 0
DROWSINESS_ALARM_SECONDS = 3
MOOD_INTERVAL_SECONDS = 15
MOOD_FRAMES_TO_AVERAGE = 5

MAR_WEIGHT = 0.6
EAR_WEIGHT = 0.4

ALARM_FREQUENCY = 800
ALARM_DURATION = 500

USER_IDENTIFICATION_INTERVAL = 120
USER_DB_PATH = "user_db"
SIMILARITY_THRESHOLD = 0.82   # dlib strict same-person threshold
REGISTRATION_FRAMES = 10

# ── Vector-DB driver identification ────────────────────────────────────────
DRIVER_VECTORDB_PATH   = os.path.join(BASE_DIR, "..", "driver_vectordb")
IDENTIFICATION_FRAMES  = 5      # frames collected for majority-vote burst
RE_IDENTIFICATION_INTERVAL = 150  # seconds between periodic re-identification bursts
IDENTIFICATION_MIN_VOTE_RATIO        = 0.6    # 3 of 5 frames must agree
IDENTIFICATION_SIMILARITY_MARGIN     = 0.08   # top-1 vs top-2 gap (wider for 128-d)
IDENTIFICATION_BURST_MIN_SIMILARITY  = 0.85   # avg similarity across burst votes
IDENTIFICATION_MIN_FRAME_SIMILARITY  = 0.82   # per-frame similarity floor
AUTO_START_SIMILARITY_THRESHOLD      = 0.88   # avg must clear this to auto-start
AUTO_START_BURST_MIN_SIMILARITY      = 0.85   # burst avg floor for auto-start
AUTO_START_MIN_FRAME_SIMILARITY      = 0.82   # per-frame floor for auto-start
AUTO_START_MIN_VOTE_RATIO            = 0.6    # 3 of 5 frames for auto-start
AUTO_START_MIN_MATCHED_FRAMES        = 3      # minimum matched frames

# ── Unknown-driver alarm ──────────────────────────────────────────────────
UNKNOWN_ALARM_FREQUENCY = 1200  # Hz – higher pitch than drowsiness alarm
UNKNOWN_ALARM_DURATION  = 300   # ms per beep
UNKNOWN_ALARM_REPEATS   = 4     # number of beeps
