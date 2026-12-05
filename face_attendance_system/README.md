# AI-Based Deep Face Recognition Attendance System

A highly accurate AI-powered attendance system using **ArcFace** deep learning for face recognition, with admin panel, anti-spoof protection, and SQLite storage.

## Features

- **Deep Face Recognition**: ArcFace model (512-dim embeddings) via DeepFace
- **Face Detection**: RetinaFace (configurable: MTCNN, OpenCV, SSD)
- **Similarity Metric**: Cosine similarity with tunable threshold
- **Anti-Spoof**: Blink detection (Eye Aspect Ratio) to reject photos/screens
- **Admin Registration**: Capture 15–20 images, average embeddings, store in DB
- **Attendance Logging**: Timestamps, session cooldown, duplicate prevention
- **Web Interface**: Flask backend with modern responsive UI

## Requirements

- Python 3.10 or 3.11
- Webcam
- ~2GB disk for models (downloaded on first run)

## Installation

**Use a virtual environment (required):**

```bash
cd face_attendance_system
python -m venv venv
source venv/bin/activate   # Linux/macOS
# or: venv\Scripts\activate   # Windows

pip install -r requirements.txt
```

## Usage

### Option 1: Web Interface (Recommended)

```bash
python app.py
```

Open http://localhost:5000 in your browser.

- **Recognition**: Real-time face recognition from webcam
- **Register User**: Capture multiple images and register new users
- **Users**: View and delete registered users
- **Attendance Logs**: View attendance history

### Option 2: CLI

**Register a new person:**
```bash
python admin_register.py
# Enter name when prompted
```

**Run real-time recognition:**
```bash
python recognize.py
```

## Configuration

Edit `config.py` to tune:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `SIMILARITY_THRESHOLD` | 0.5 | Higher = stricter matching |
| `MIN_IMAGES_PER_PERSON` | 15 | Min images for registration |
| `MAX_IMAGES_PER_PERSON` | 20 | Max images to capture |
| `ENABLE_ANTI_SPOOF` | True | Blink-based liveness check |
| `SESSION_COOLDOWN_SECONDS` | 300 | Same person won't be marked twice within 5 min |
| `DETECTOR_BACKEND` | retinaface | Options: retinaface, mtcnn, opencv, ssd |

## Project Structure

```
face_attendance_system/
├── database/
│   ├── attendance.db      # SQLite DB (created on first run)
│   └── db.py
├── registered_faces/
├── attendance_logs/
├── templates/
│   └── index.html
├── admin_register.py
├── recognize.py
├── app.py
├── utils.py
├── config.py
└── requirements.txt
```

## Database Schema

**users**: `id`, `name`, `user_id`, `embedding` (BLOB), `created_at`  
**attendance**: `id`, `user_id`, `name`, `timestamp`

Designed for future migration to MySQL/PostgreSQL.

## Accuracy Tips

- Use consistent lighting during registration
- Capture 15–20 varied angles/expressions
- Tune `SIMILARITY_THRESHOLD` (0.4–0.6 typical for ArcFace)
- Use RetinaFace or MTCNN for better detection

## Future Upgrade Ready

- Cloud database support
- Face mask recognition
- Multi-face recognition
- REST API
- Role-based admin login

## License

MIT
