import cv2
import mediapipe as mp
import numpy as np


class FaceMeshDetector:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.LEFT_EYE = [33, 160, 158, 133, 153, 144]
        self.RIGHT_EYE = [362, 385, 387, 263, 373, 380]
        self.UPPER_LIP = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375]
        self.LOWER_LIP = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 314]

    def detect(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return None

        landmarks = results.multi_face_landmarks[0].landmark
        h, w = frame.shape[:2]

        points = np.array([[lm.x * w, lm.y * h] for lm in landmarks], dtype=np.float32)

        left_eye = points[self.LEFT_EYE]
        right_eye = points[self.RIGHT_EYE]
        upper_lip = points[self.UPPER_LIP]
        lower_lip = points[self.LOWER_LIP]

        return {
            'landmarks': points,
            'left_eye': left_eye,
            'right_eye': right_eye,
            'upper_lip': upper_lip,
            'lower_lip': lower_lip,
            'all_landmarks': landmarks
        }

    def draw_landmarks(self, frame, landmarks_data):
        if landmarks_data is None:
            return frame

        points = landmarks_data['landmarks'].astype(int)

        for point in points:
            cv2.circle(frame, tuple(point), 1, (0, 255, 0), -1)

        return frame


def calculate_ear(eye_points):
    def euclidean(p1, p2):
        return np.linalg.norm(p1 - p2)

    vertical1 = euclidean(eye_points[1], eye_points[5])
    vertical2 = euclidean(eye_points[2], eye_points[4])
    horizontal = euclidean(eye_points[0], eye_points[3])

    ear = (vertical1 + vertical2) / (2.0 * horizontal)
    return ear


def calculate_mar(upper_lip, lower_lip):
    def euclidean(p1, p2):
        return np.linalg.norm(p1 - p2)

    upper_center = np.mean(upper_lip, axis=0)
    lower_center = np.mean(lower_lip, axis=0)
    
    vertical = euclidean(upper_center, lower_center)
    
    left_corner = upper_lip[0]
    right_corner = upper_lip[-1]
    horizontal = euclidean(left_corner, right_corner)
    
    mar = vertical / (horizontal + 1e-6)
    return mar
