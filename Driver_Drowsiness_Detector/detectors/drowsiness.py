import cv2
import numpy as np
from .face_mesh import calculate_ear, calculate_mar
import config


class DrowsinessDetector:
    def __init__(self):
        self.ear_threshold = config.EAR_THRESHOLD
        self.mar_threshold = config.MAR_THRESHOLD
        
        self.ear_history = []
        self.mar_history = []
        self.history_size = 20
        
        self.drowsy_seconds = 0
        self.last_check_time = None
        self.is_alarm_active = False

    def detect(self, ear, mar):
        self.ear_history.append(ear)
        self.mar_history.append(mar)
        
        if len(self.ear_history) > self.history_size:
            self.ear_history.pop(0)
        if len(self.mar_history) > self.history_size:
            self.mar_history.pop(0)
        
        avg_ear = np.mean(self.ear_history)
        avg_mar = np.mean(self.mar_history)
        
        eye_closed = avg_ear < self.ear_threshold
        yawning = avg_mar > self.mar_threshold
        
        drowsiness_score = 0.0
        
        if eye_closed:
            drowsiness_score += 0.6
        
        if yawning:
            drowsiness_score += 0.4
        
        is_drowsy = drowsiness_score > 0.4
        
        return {
            'is_drowsy': is_drowsy,
            'score': drowsiness_score,
            'ear': avg_ear,
            'mar': avg_mar,
            'eye_closed': eye_closed,
            'yawning': yawning
        }

    def update_alarm(self, is_drowsy, current_time):
        if self.last_check_time is None:
            self.last_check_time = current_time
            return False
        
        time_diff = current_time - self.last_check_time
        
        if is_drowsy:
            self.drowsy_seconds += time_diff
            if self.drowsy_seconds >= config.DROWSINESS_ALARM_SECONDS:
                self.is_alarm_active = True
        else:
            self.drowsy_seconds = max(0, self.drowsy_seconds - time_diff * 2)
            if self.drowsy_seconds < 1.0:
                self.is_alarm_active = False
        
        self.last_check_time = current_time
        return self.is_alarm_active

    def reset(self):
        self.drowsy_seconds = 0
        self.last_check_time = None
        self.is_alarm_active = False
