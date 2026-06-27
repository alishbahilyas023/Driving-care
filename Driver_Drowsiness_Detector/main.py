import cv2
import time
import numpy as np
from datetime import datetime

import config
from detectors.face_mesh import FaceMeshDetector, calculate_ear, calculate_mar
from detectors.drowsiness import DrowsinessDetector
from detectors.mood import MoodDetector
from detectors.face_embedder import FaceEmbedder
from detectors.user_db import UserDatabase
from utils.alarm import Alarm


def get_face_crop(frame, landmarks, margin=0.3):
    if landmarks is None:
        return None

    points = landmarks['landmarks']

    x_min = int(points[:, 0].min())
    x_max = int(points[:, 0].max())
    y_min = int(points[:, 1].min())
    y_max = int(points[:, 1].max())

    width = x_max - x_min
    height = y_max - y_min

    x_min = max(0, int(x_min - width * margin))
    y_min = max(0, int(y_min - height * margin))
    x_max = min(frame.shape[1], int(x_max + width * margin))
    y_max = min(frame.shape[0], int(y_max + height * margin))

    face = frame[y_min:y_max, x_min:x_max]

    if face.size == 0:
        return None

    return cv2.resize(face, (224, 224))


def draw_info_panel(frame, info, drowsy_seconds):
    h, w = frame.shape[:2]
    panel_width = 300
    panel = np.ones((h, panel_width, 3), dtype=np.uint8) * 30

    y_offset = 30
    line_height = 35

    cv2.putText(panel, "DRIVER MONITOR", (50, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    y_offset += line_height + 10

    cv2.putText(panel, f"User: {info.get('user_name', 'Unknown')}", (20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 200, 255), 1)
    y_offset += line_height

    cv2.putText(panel, f"Status: {info.get('drowsy_status', 'N/A')}", (20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, info.get('status_color', (200, 200, 200)), 1)
    y_offset += line_height

    cv2.putText(panel, f"Drowsy Time: {drowsy_seconds:.1f}s", (20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 100, 100), 1)
    y_offset += line_height

    cv2.putText(panel, f"Eye Closed: {info.get('eye_closed', False)}", (20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
    y_offset += line_height

    cv2.putText(panel, f"Yawning: {info.get('yawning', False)}", (20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
    y_offset += line_height

    cv2.putText(panel, f"EAR: {info.get('ear', 0):.3f}", (20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
    y_offset += line_height

    cv2.putText(panel, f"MAR: {info.get('mar', 0):.3f}", (20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
    y_offset += line_height

    cv2.putText(panel, f"Mood: {info.get('mood', 'Unknown')}", (20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 100, 100), 1)
    y_offset += line_height

    cv2.putText(panel, f"Confidence: {info.get('mood_conf', 0):.1%}", (20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 100, 100), 1)
    y_offset += line_height + 10

    cv2.putText(panel, f"Time: {datetime.now().strftime('%H:%M:%S')}", (20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    combined = np.hstack([frame, panel])
    return combined


def enroll_user(face_embedder, user_db, cap, num_frames=10):
    print("\n=== User Enrollment ===")
    print("Looking for face... Stay still for a moment.")
    
    embeddings = []
    collected = 0
    
    while collected < num_frames:
        ret, frame = cap.read()
        if not ret:
            continue
        
        embedding = face_embedder.get_embedding(frame)
        if embedding is not None:
            embeddings.append(embedding)
            collected += 1
            cv2.putText(frame, f"Enrolling... {collected}/{num_frames}", (50, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "No face detected", (50, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        cv2.imshow("Enrollment", frame)
        cv2.waitKey(1)
        time.sleep(0.1)
    
    cv2.destroyWindow("Enrollment")
    
    avg_embedding = np.mean(embeddings, axis=0)
    
    print("Enter your name: ", end="")
    name = input().strip()
    if not name:
        name = f"User_{int(time.time())}"
    
    result = user_db.add_user(name, avg_embedding)
    print(result)
    
    return name


def main():
    cap = cv2.VideoCapture(0)
    cap.set(3, 640)
    cap.set(4, 480)

    face_detector = FaceMeshDetector()
    face_embedder = FaceEmbedder()
    user_db = UserDatabase(db_path=config.USER_DB_PATH)
    drowsiness_detector = DrowsinessDetector()
    mood_detector = MoodDetector()
    alarm = Alarm()

    frame_count = 0
    last_mood_time = time.time()
    last_user_check_time = time.time()
    fps = 0
    last_fps_time = time.time()

    existing_users = user_db.list_users()
    
    if existing_users:
        print(f"Found {len(existing_users)} registered user(s): {existing_users}")
    else:
        print("No registered users found.")
        enroll = input("Would you like to enroll now? (y/n): ").strip().lower()
        if enroll == 'y':
            enroll_user(face_embedder, user_db, cap, config.REGISTRATION_FRAMES)

    info = {
        'drowsy_status': 'Alert',
        'status_color': (0, 255, 0),
        'ear': 0.0,
        'mar': 0.0,
        'mood': 'Unknown',
        'mood_conf': 0.0,
        'eye_closed': False,
        'yawning': False,
        'user_name': 'Unknown'
    }

    current_drowsy_seconds = 0.0

    print("Starting Driver Drowsiness Detection...")
    print("Press 'q' to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        frame_count += 1
        current_time = time.time()

        landmarks_data = face_detector.detect(frame)

        if landmarks_data is not None:
            frame = face_detector.draw_landmarks(frame, landmarks_data)

            ear = (calculate_ear(landmarks_data['left_eye']) +
                   calculate_ear(landmarks_data['right_eye'])) / 2
            mar = calculate_mar(landmarks_data['upper_lip'], landmarks_data['lower_lip'])

            face_crop = get_face_crop(frame, landmarks_data)

            drowsy_result = drowsiness_detector.detect(ear, mar)

            info['ear'] = drowsy_result['ear']
            info['mar'] = drowsy_result['mar']
            info['eye_closed'] = drowsy_result['eye_closed']
            info['yawning'] = drowsy_result['yawning']

            should_alarm = drowsiness_detector.update_alarm(drowsy_result['is_drowsy'], current_time)

            current_drowsy_seconds = drowsiness_detector.drowsy_seconds

            if drowsy_result['is_drowsy']:
                info['drowsy_status'] = 'DROWSY'
                info['status_color'] = (0, 0, 255)
            else:
                info['drowsy_status'] = 'Alert'
                info['status_color'] = (0, 255, 0)

            if should_alarm and not alarm.is_playing:
                alarm.play_alarm()

            if current_time - last_mood_time >= config.MOOD_INTERVAL_SECONDS:
                mood, conf = mood_detector.detect(face_crop)
                info['mood'] = mood
                info['mood_conf'] = conf
                last_mood_time = current_time

            if current_time - last_user_check_time >= config.USER_IDENTIFICATION_INTERVAL:
                embedding = face_embedder.get_embedding(frame)
                if embedding is not None:
                    user_name, similarity = user_db.identify_user(embedding)
                    info['user_name'] = user_name
                    print(f"User identified: {user_name} (similarity: {similarity:.2f})")
                last_user_check_time = current_time

        if current_time - last_fps_time >= 1.0:
            fps = frame_count
            frame_count = 0
            last_fps_time = current_time

        cv2.putText(frame, f"FPS: {fps}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        combined_frame = draw_info_panel(frame, info, current_drowsy_seconds)

        cv2.imshow("Driver Drowsiness Detection", combined_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            enroll_user(face_embedder, user_db, cap, config.REGISTRATION_FRAMES)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
