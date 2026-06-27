"""
face_embedder.py  —  dlib ResNet-34 identity embedder
------------------------------------------------------
Identity embeddings are now produced by the face_recognition library
(dlib's ResNet-34 model, trained on 3 M images, 99.38 % LFW accuracy).

Each face becomes a 128-dimensional unit-normalised float32 vector that
is stored in ChromaDB and compared via cosine similarity.

The get_face_crop() method still uses MediaPipe Face Mesh because it is
fast, landmark-accurate, and only used by the lightweight MoodDetector
(it does NOT need to run the heavy ResNet model for that task).
"""

import cv2
import numpy as np
import face_recognition
import mediapipe as mp


class FaceEmbedder:
    """
    Produces face identity embeddings using dlib's ResNet-34 model.
    Drop-in replacement for the old MediaPipe landmark embedder —
    the embedding shape and dtype (np.float32) are compatible with
    the existing ChromaDB / cosine-similarity pipeline.
    """

    def __init__(self):
        # MediaPipe is kept exclusively for get_face_crop() which the
        # MoodDetector calls. It is NOT used for identity embeddings.
        self._mp_face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=False,       # faster; iris detail not needed
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    # ── Identity embedding (dlib ResNet-34) ───────────────────────────────

    def get_embedding(self, frame: np.ndarray) -> np.ndarray | None:
        """
        Compute a 128-dim unit-vector embedding from a live BGR frame.
        Returns np.float32 array or None if no face is detected.

        Uses HOG face detection (CPU-friendly, ~30 ms/frame).
        """
        if frame is None:
            return None

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # HOG is fast on CPU; "cnn" is more accurate but GPU-preferred
        locations = face_recognition.face_locations(rgb, model="hog")
        if not locations:
            return None

        encodings = face_recognition.face_encodings(rgb, locations)
        if not encodings:
            return None

        emb = np.array(encodings[0], dtype=np.float32)

        # L2-normalise so ChromaDB cosine similarity is numerically correct
        norm = float(np.linalg.norm(emb))
        if norm > 1e-6:
            emb = emb / norm

        return emb

    # ── Face crop for MoodDetector (MediaPipe, fast) ──────────────────────

    def get_face_crop(self, frame: np.ndarray, margin: float = 0.2) -> np.ndarray | None:
        """
        Return a 224×224 BGR crop of the face, used by MoodDetector.
        MediaPipe gives precise landmark-based bounding boxes quickly.
        """
        if frame is None:
            return None

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._mp_face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return None

        landmarks = results.multi_face_landmarks[0].landmark
        h, w = frame.shape[:2]

        points = np.array(
            [[lm.x * w, lm.y * h] for lm in landmarks], dtype=np.float32
        )

        x_min = int(points[:, 0].min())
        x_max = int(points[:, 0].max())
        y_min = int(points[:, 1].min())
        y_max = int(points[:, 1].max())

        width  = x_max - x_min
        height = y_max - y_min

        x_min = max(0, int(x_min - width  * margin))
        y_min = max(0, int(y_min - height * margin))
        x_max = min(w,  int(x_max + width  * margin))
        y_max = min(h,  int(y_max + height * margin))

        face = frame[y_min:y_max, x_min:x_max]
        if face.size == 0:
            return None

        return cv2.resize(face, (224, 224))
