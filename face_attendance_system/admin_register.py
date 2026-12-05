"""
Admin Registration Module for Face Attendance System.
Captures 15-20 images per person, generates averaged ArcFace embedding, stores in DB.
"""

import cv2
import re
import sys
from pathlib import Path
from datetime import datetime

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    MIN_IMAGES_PER_PERSON,
    MAX_IMAGES_PER_PERSON,
    CAPTURE_INTERVAL_MS,
    MIN_FACE_SIZE,
    BLUR_THRESHOLD,
    MODEL_NAME,
    DETECTOR_BACKEND,
)
from database import register_user, user_exists
from utils import (
    get_embedding,
    average_embeddings,
    validate_face_for_registration,
)


def sanitize_user_id(name: str) -> str:
    """Convert name to valid user_id (alphanumeric + underscore)."""
    return re.sub(r"[^a-zA-Z0-9_]", "_", name.strip()).lower() or "user"


def register_new_person(
    name: str,
    camera_index: int = 0,
) -> tuple[bool, str]:
    """
    Register a new person via webcam.
    Captures MIN_IMAGES_PER_PERSON to MAX_IMAGES_PER_PERSON images,
    validates each, generates embeddings, averages them, stores in DB.
    Returns (success, message).
    """
    user_id = sanitize_user_id(name)
    if user_exists(user_id):
        return False, f"User ID '{user_id}' already registered. Use a different name."

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        return False, "Could not open webcam."

    embeddings = []
    last_capture_time = 0
    capture_count = 0
    status_msg = "Position face in frame. Capturing..."

    try:
        while len(embeddings) < MAX_IMAGES_PER_PERSON:
            ret, frame = cap.read()
            if not ret:
                break

            current_time = cv2.getTickCount()
            elapsed_ms = (current_time - last_capture_time) * 1000 / cv2.getTickFrequency()

            # Validate and capture at interval
            if elapsed_ms >= CAPTURE_INTERVAL_MS or last_capture_time == 0:
                is_valid, msg = validate_face_for_registration(
                    frame,
                    min_face_size=MIN_FACE_SIZE,
                    blur_threshold=BLUR_THRESHOLD,
                )
                if is_valid:
                    emb = get_embedding(
                        frame,
                        model_name=MODEL_NAME,
                        detector_backend=DETECTOR_BACKEND,
                    )
                    if emb is not None:
                        embeddings.append(emb)
                        capture_count += 1
                        status_msg = f"Captured {capture_count}/{MAX_IMAGES_PER_PERSON}"
                        if capture_count >= MIN_IMAGES_PER_PERSON:
                            status_msg += " - Press Q to finish early"
                    else:
                        status_msg = "Could not extract embedding - retry"
                else:
                    status_msg = msg
                last_capture_time = current_time

            # Display
            display = frame.copy()
            cv2.putText(
                display,
                status_msg,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                display,
                f"Images: {len(embeddings)}/{MAX_IMAGES_PER_PERSON}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )
            cv2.imshow("Registration - Press Q to quit", display)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                if len(embeddings) >= MIN_IMAGES_PER_PERSON:
                    break
                status_msg = f"Need at least {MIN_IMAGES_PER_PERSON} images"

    finally:
        cap.release()
        cv2.destroyAllWindows()

    if len(embeddings) < MIN_IMAGES_PER_PERSON:
        return False, f"Need at least {MIN_IMAGES_PER_PERSON} valid images. Got {len(embeddings)}."

    # Average embeddings and store
    avg_embedding = average_embeddings(embeddings)
    success = register_user(name=name.strip(), user_id=user_id, embedding=avg_embedding)

    if success:
        return True, f"Successfully registered '{name}' (ID: {user_id}) with {len(embeddings)} images."
    return False, "Registration failed (duplicate or DB error)."


def run_cli_registration():
    """CLI entry point for registration."""
    print("=== Face Registration ===")
    name = input("Enter full name: ").strip()
    if not name:
        print("Name cannot be empty.")
        return
    success, msg = register_new_person(name)
    print(msg)


if __name__ == "__main__":
    run_cli_registration()
