import cv2
import numpy as np
import tensorflow as tf
import config

MOOD_LABELS = ['Angry', 'Happy', 'Sad', 'Neutral']
BIAS_CORRECTION = {'Sad': 0.6, 'Happy': 1.3, 'Angry': 0.8, 'Neutral': 1.1}


class MoodDetector:
    def __init__(self):
        self.model = tf.keras.models.load_model(config.MOOD_MODEL_PATH)
        self.frames_buffer = []
        self.last_mood = "Unknown"
        self.last_confidence = 0.0

    def preprocess(self, face_crop):
        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (48, 48))
        normalized = resized / 255.0
        tensor = np.expand_dims(np.expand_dims(normalized, axis=0), axis=-1)
        return tensor

    def detect(self, face_crop):
        self.frames_buffer.append(face_crop)

        if len(self.frames_buffer) < config.MOOD_FRAMES_TO_AVERAGE:
            return self.last_mood, self.last_confidence

        faces = self.frames_buffer[-config.MOOD_FRAMES_TO_AVERAGE:]
        self.frames_buffer = []

        predictions = []
        for face in faces:
            try:
                processed = self.preprocess(face)
                pred = self.model.predict(processed, verbose=0)
                predictions.append(pred[0])
            except:
                continue

        if not predictions:
            return self.last_mood, self.last_confidence

        avg_pred = np.mean(predictions, axis=0)
        
        corrected_pred = np.zeros_like(avg_pred)
        for i, label in enumerate(MOOD_LABELS):
            corrected_pred[i] = avg_pred[i] * BIAS_CORRECTION.get(label, 1.0)
        
        corrected_pred = corrected_pred / corrected_pred.sum()
        
        mood_idx = np.argmax(corrected_pred)
        confidence = corrected_pred[mood_idx]

        self.last_mood = MOOD_LABELS[mood_idx]
        self.last_confidence = float(confidence)

        return self.last_mood, self.last_confidence
