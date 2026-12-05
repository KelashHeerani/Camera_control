"""
Recognition Module for Face Attendance System.
Real-time face recognition with cosine similarity, anti-spoof, session cooldown.
"""

import cv2
from datetime import datetime, timedelta
from typing import Optional, Tuple

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    MODEL_NAME,
    DETECTOR_BACKEND,
    SIMILARITY_THRESHOLD,
    SESSION_COOLDOWN_SECONDS,
    ENABLE_ANTI_SPOOF,
    BLINK_EAR_THRESHOLD,
    BLINK_EAR_CONSEC_FRAMES,
    BLINK_REQUIRED_COUNT,
    BLINK_DETECTION_FRAMES,
)
from database import get_all_users, log_attendance, get_last_attendance
from utils import (
    get_embedding,
    cosine_similarity,
    BlinkLivenessChecker,
)


class RecognitionEngine:
    """
    Handles real-time face recognition with optional anti-spoof.
    """

    def __init__(self):
        self._users: list[Tuple[str, str, any]] = []  # (user_id, name, embedding)
        self._marked_this_session: set[str] = set()
        self._threshold = SIMILARITY_THRESHOLD
        self._cooldown_seconds = SESSION_COOLDOWN_SECONDS
        self._reload_users()

    def _reload_users(self) -> None:
        """Load all registered users from database."""
        self._users = get_all_users()

    def _can_mark_attendance(self, user_id: str) -> bool:
        """Check if user can be marked (not in cooldown)."""
        if user_id in self._marked_this_session:
            return False
        last = get_last_attendance(user_id)
        if last is None:
            return True
        cutoff = datetime.now() - timedelta(seconds=self._cooldown_seconds)
        return last < cutoff

    def recognize(
        self,
        frame,
        run_anti_spoof: bool = ENABLE_ANTI_SPOOF,
        blink_checker: Optional[BlinkLivenessChecker] = None,
        verifying_user_id: Optional[str] = None,
    ) -> Tuple[str, str, bool, Optional[str]]:
        """
        Recognize face in frame.
        Returns (display_text, user_id_or_empty, attendance_marked, new_verifying_user_id).
        display_text: "Present: [Name]" or "INVALID" or "Blink to verify..."
        """
        # Get embedding first
        embedding = get_embedding(
            frame,
            model_name=MODEL_NAME,
            detector_backend=DETECTOR_BACKEND,
        )
        if embedding is None:
            return "No face detected", "", False, None

        # Compare with all users
        best_match = None
        best_similarity = 0.0

        for uid, nm, stored_emb in self._users:
            sim = cosine_similarity(embedding, stored_emb)
            if sim > best_similarity:
                best_similarity = sim
                best_match = (uid, nm)

        if best_match is None or best_similarity < self._threshold:
            return "INVALID", "", False, None

        user_id, name = best_match

        # Anti-spoof: require blink before marking (only when we have a match)
        if run_anti_spoof and blink_checker is not None and self._can_mark_attendance(user_id):
            # Only run blink check for this matched user
            if verifying_user_id != user_id:
                blink_checker.reset()
                new_verifying = user_id
            else:
                new_verifying = user_id

            passed, _ = blink_checker.process_frame(frame)
            if passed:
                log_attendance(user_id, name)
                self._marked_this_session.add(user_id)
                return f"Present: {name}", user_id, True, None
            if blink_checker.expired:
                return "INVALID - Liveness check failed", "", False, None
            return "Blink to verify you're real...", user_id, False, new_verifying

        # No anti-spoof or already marked this session
        if self._can_mark_attendance(user_id):
            log_attendance(user_id, name)
            self._marked_this_session.add(user_id)
            return f"Present: {name}", user_id, True, None

        return f"Present: {name}", user_id, False, None

    def reload(self) -> None:
        """Reload users from database (e.g. after new registration)."""
        self._reload_users()


def run_realtime_recognition(camera_index: int = 0) -> None:
    """
    Run real-time recognition from webcam.
    Displays "Present: [Name]" or "INVALID".
    """
    engine = RecognitionEngine()
    cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        print("Could not open webcam.")
        return

    blink_checker = BlinkLivenessChecker(
        ear_threshold=BLINK_EAR_THRESHOLD,
        consec_frames=BLINK_EAR_CONSEC_FRAMES,
        required_blinks=BLINK_REQUIRED_COUNT,
        max_frames=BLINK_DETECTION_FRAMES,
    ) if ENABLE_ANTI_SPOOF else None

    # For anti-spoof: we need to detect a face first, then run blink check
    # Simplified: run blink check when we have a potential match
    pending_embedding = None
    pending_frame = None

    verifying_user_id = None
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            display_text, _, _, new_verifying = engine.recognize(
                frame,
                run_anti_spoof=ENABLE_ANTI_SPOOF,
                blink_checker=blink_checker,
                verifying_user_id=verifying_user_id,
            )
            if new_verifying is not None:
                verifying_user_id = new_verifying
            elif "Present" in display_text and "Blink" not in display_text:
                verifying_user_id = None  # Reset after successful mark

            # Draw result
            color = (0, 255, 0) if "Present" in display_text else (0, 0, 255)
            cv2.putText(
                frame,
                display_text,
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                color,
                2,
            )
            cv2.imshow("Face Recognition - Press Q to quit", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_realtime_recognition()
