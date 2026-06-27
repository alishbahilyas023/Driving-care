# Driver Monitoring System

This project is a comprehensive Python web application built using Flask to monitor driver drowsiness, mood, and identity in real time using computer vision and deep learning techniques. 

## Prerequisites
- Python 3.10+ (Tested on Python 3.12)
- Webcam (For real-time detection)

## Dependencies
All required libraries and their associated versions are listed in `requirements.txt`. Installing these ensures the project runs on any other machine without dependency conflict issues.

## Setup Instructions
1. Download or transfer the `Project OpenCode` repository to your environment.
2. Open a terminal or command prompt and change the current working directory to the project folder:
   ```bash
   cd "path/to/Project OpenCode"
   ```
3. Initialize a virtual environment (Optional but Recommended):
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On Linux/MacOS:
   source venv/bin/activate
   ```
4. Install the required packages precisely:
   ```bash
   pip install -r requirements.txt
   ```

## Running the Application
To start the live server and underlying camera monitoring tool, run the main file:

```bash
python app.py
```

Once the application initializes, open a modern web browser and navigate to:
**http://localhost:5000**

From here:
- **Admin Setup**: Administrators can enroll drivers using still photos which create their embedding vector (via MediaPipe).
- **Driver Portal**: During the journey, the active background processes will capture live frames, validating their ID, and processing mesh landmarks (EAR, MAR) to track micro-sleep events alongside a TensorFlow mood detection model.

## Project Structure
- `app.py`: Controls Flask API, route structure, and background thread `DriverMonitor`.
- `Driver_Drowsiness_Detector/`: Contains individual modules (e.g. `drowsiness.py`, `mood.py`, `face_embedder.py` and `user_db.py`).
- `portal.db`: SQLite schema tracking journeys dynamically.
- `faces/`, `static/`, `templates/`: Assets and routing templates for the UI interface.
