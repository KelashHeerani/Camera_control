"""
Configuration module for Face Attendance System.
Centralizes all tunable parameters for easy adjustment.
"""

import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).resolve().parent
DATABASE_DIR = BASE_DIR / "database"
REGISTERED_FACES_DIR = BASE_DIR / "registered_faces"
ATTENDANCE_LOGS_DIR = BASE_DIR / "attendance_logs"

# Ensure directories exist
DATABASE_DIR.mkdir(exist_ok=True)
REGISTERED_FACES_DIR.mkdir(exist_ok=True)
ATTENDANCE_LOGS_DIR.mkdir(exist_ok=True)

# Database
DB_PATH = DATABASE_DIR / "attendance.db"

# AI Model Configuration
MODEL_NAME = "ArcFace"  # 512-dimensional embeddings
DETECTOR_BACKEND = "retinaface"  # Options: retinaface, mtcnn, opencv, ssd
EMBEDDING_DIM = 512

# Recognition threshold (cosine similarity)
# Higher = stricter (fewer false positives, more false negatives)
# Typical range: 0.4 - 0.6 for ArcFace
SIMILARITY_THRESHOLD = 0.5

# Registration settings
MIN_IMAGES_PER_PERSON = 15
MAX_IMAGES_PER_PERSON = 20
CAPTURE_INTERVAL_MS = 300  # Milliseconds between captures
MIN_FACE_SIZE = (80, 80)  # Minimum face region size
BLUR_THRESHOLD = 100  # Laplacian variance - lower = blurrier

# Anti-spoof (blink detection)
ENABLE_ANTI_SPOOF = True
BLINK_EAR_THRESHOLD = 0.2  # Eye Aspect Ratio - below = closed
BLINK_EAR_CONSEC_FRAMES = 2  # Frames eye must be closed
BLINK_REQUIRED_COUNT = 1  # Minimum blinks to pass liveness
BLINK_DETECTION_FRAMES = 150  # Max frames to wait for blink

# Session settings (duplicate prevention)
SESSION_COOLDOWN_SECONDS = 300  # 5 minutes - same person won't be marked twice

# Flask
FLASK_HOST = "0.0.0.0"
FLASK_PORT = 5000
FLASK_DEBUG = True

# Camera access on phones requires HTTPS (secure context).
# Default is enabled so the network link works with getUserMedia().
FLASK_USE_HTTPS = os.getenv("FLASK_USE_HTTPS", "1").lower() in ("1", "true", "yes", "on")

# Office geofence (used to decide if user is on-site).
# IBA Boys Hostel No 15 coordinates from provided Google Maps link.
OFFICE_LAT = float(os.getenv("OFFICE_LAT", "27.7107959"))
OFFICE_LNG = float(os.getenv("OFFICE_LNG", "68.838428"))
# Radius in meters within which the user is considered "at office".
OFFICE_RADIUS_METERS = float(os.getenv("OFFICE_RADIUS_METERS", "100"))

# Admin login (change in production)
ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "kelash")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "12345")
SECRET_KEY = os.getenv("SECRET_KEY", "face-attendance-secret-change-in-production")
