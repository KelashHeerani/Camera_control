"""
Utility functions for Face Attendance System.
Handles embeddings, anti-spoof (blink detection), face validation.
"""

import cv2
import numpy as np
from typing import Optional, Tuple, List
from deepface import DeepFace

# Lazy imports for optional dependencies
_mediapipe_face_mesh = None


def _get_face_mesh():
    """Lazy load MediaPipe Face Mesh for blink detection."""
    global _mediapipe_face_mesh
    if _mediapipe_face_mesh is None:
        import mediapipe as mp
        _mediapipe_face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    return _mediapipe_face_mesh


def get_embedding(
    image: np.ndarray,
    model_name: str = "ArcFace",
    detector_backend: str = "retinaface",
) -> Optional[np.ndarray]:
    """
    Generate 512-dim ArcFace embedding from face image.
    Uses full facial analysis - no manual feature comparison.
    Returns None if no face detected.
    """
    try:
        result = DeepFace.represent(
            image,
            model_name=model_name,
            detector_backend=detector_backend,
            enforce_detection=True,
            align=True,
        )
        if result and len(result) > 0:
            embedding = np.array(result[0]["embedding"], dtype=np.float32)
            return embedding
    except Exception:
        pass
    return None


def get_multiple_embeddings(
    image: np.ndarray,
    model_name: str = "ArcFace",
    detector_backend: str = "retinaface",
) -> List[Tuple[np.ndarray, dict]]:
    """
    Detect multiple faces and generate embeddings for each.
    Returns list of (embedding, facial_area_dict) tuples.
    facial_area_dict contains: x, y, w, h (bounding box).
    """
    try:
        result = DeepFace.represent(
            image,
            model_name=model_name,
            detector_backend=detector_backend,
            enforce_detection=False,  # Allow multiple faces
            align=True,
        )
        if result and len(result) > 0:
            embeddings = []
            for face_data in result:
                embedding = np.array(face_data["embedding"], dtype=np.float32)
                facial_area = face_data.get("facial_area", {})
                embeddings.append((embedding, facial_area))
            return embeddings
    except Exception:
        pass
    return []


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    a_norm = np.linalg.norm(a)
    b_norm = np.linalg.norm(b)
    if a_norm == 0 or b_norm == 0:
        return 0.0
    return float(np.dot(a, b) / (a_norm * b_norm))


def average_embeddings(embeddings: List[np.ndarray]) -> np.ndarray:
    """Average multiple embeddings into single identity vector."""
    if not embeddings:
        raise ValueError("No embeddings to average")
    stacked = np.stack(embeddings)
    return np.mean(stacked, axis=0).astype(np.float32)


def is_blurry(image: np.ndarray, threshold: float = 100.0) -> bool:
    """
    Check if image is blurry using Laplacian variance.
    Lower variance = blurrier. Returns True if blurry.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    return laplacian_var < threshold


def detect_face_region(image: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """
    Detect face bounding box using OpenCV Haar (fast) or DeepFace.
    Returns (x, y, w, h) or None.
    """
    try:
        result = DeepFace.extract_faces(
            image,
            detector_backend="opencv",  # Fast for quick check
            enforce_detection=True,
            align=False,
        )
        if result and len(result) > 0 and "facial_area" in result[0]:
            fa = result[0]["facial_area"]
            return (fa["x"], fa["y"], fa["w"], fa["h"])
    except Exception:
        pass
    return None


def validate_face_for_registration(
    image: np.ndarray,
    min_face_size: Tuple[int, int] = (80, 80),
    blur_threshold: float = 100.0,
) -> Tuple[bool, str]:
    """
    Validate image for registration: face present, not blurry, adequate size.
    Returns (is_valid, message).
    """
    face_region = detect_face_region(image)
    if face_region is None:
        return False, "No face detected"

    x, y, w, h = face_region
    if w < min_face_size[0] or h < min_face_size[1]:
        return False, "Face too small - move closer"

    if is_blurry(image, blur_threshold):
        return False, "Image too blurry - hold still"

    return True, "OK"


def calculate_face_quality_score(image: np.ndarray, face_region: Optional[Tuple[int, int, int, int]] = None) -> dict:
    """
    Calculate comprehensive face quality score.
    Returns dict with scores and overall quality (0-100).
    """
    if face_region is None:
        face_region = detect_face_region(image)
        if face_region is None:
            return {"overall": 0, "brightness": 0, "blur": 0, "size": 0, "orientation": 0}
    
    x, y, w, h = face_region
    face_roi = image[y:y+h, x:x+w]
    
    # Brightness score (0-100)
    gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY) if len(face_roi.shape) == 3 else face_roi
    mean_brightness = np.mean(gray)
    brightness_score = min(100, max(0, (mean_brightness / 128.0) * 100))
    if mean_brightness < 50:
        brightness_score *= 0.5  # Penalize dark images
    if mean_brightness > 200:
        brightness_score *= 0.8  # Slight penalty for overexposed
    
    # Blur score (0-100)
    blur_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    blur_score = min(100, (blur_var / 500.0) * 100)
    
    # Size score (0-100)
    img_area = image.shape[0] * image.shape[1]
    face_area = w * h
    face_ratio = face_area / img_area
    size_score = min(100, (face_ratio / 0.3) * 100)  # Optimal ~30% of image
    
    # Orientation score (simplified - would need landmarks for accurate tilt detection)
    # For now, assume good orientation if face is reasonably centered
    center_x, center_y = x + w//2, y + h//2
    img_center_x, img_center_y = image.shape[1]//2, image.shape[0]//2
    offset_x = abs(center_x - img_center_x) / img_center_x
    offset_y = abs(center_y - img_center_y) / img_center_y
    orientation_score = max(0, 100 - (offset_x + offset_y) * 50)
    
    # Overall weighted score
    overall = (brightness_score * 0.3 + blur_score * 0.4 + size_score * 0.2 + orientation_score * 0.1)
    
    return {
        "overall": round(overall, 1),
        "brightness": round(brightness_score, 1),
        "blur": round(blur_score, 1),
        "size": round(size_score, 1),
        "orientation": round(orientation_score, 1),
    }


def check_face_orientation(image: np.ndarray, face_region: Optional[Tuple[int, int, int, int]] = None) -> Tuple[bool, str]:
    """
    Check if face orientation is acceptable (not too tilted/sideways).
    Returns (is_valid, message).
    """
    if face_region is None:
        face_region = detect_face_region(image)
        if face_region is None:
            return False, "No face detected"
    
    x, y, w, h = face_region
    
    # Simple check: face should be roughly square-ish (not too wide/narrow)
    aspect_ratio = w / h if h > 0 else 0
    if aspect_ratio < 0.6 or aspect_ratio > 1.4:
        return False, "Face angle too extreme - face camera directly"
    
    # Check if face is reasonably centered
    img_center_x = image.shape[1] // 2
    face_center_x = x + w // 2
    offset_ratio = abs(face_center_x - img_center_x) / img_center_x
    
    if offset_ratio > 0.4:
        return False, "Face too far from center - position face properly"
    
    return True, "OK"


def eye_aspect_ratio(landmarks, eye_indices: List[int]) -> float:
    """
    Compute Eye Aspect Ratio (EAR) for blink detection.
    EAR drops when eye closes.
    """
    # Vertical distances
    v1 = np.array([
        landmarks[eye_indices[1]][0] - landmarks[eye_indices[5]][0],
        landmarks[eye_indices[1]][1] - landmarks[eye_indices[5]][1],
    ])
    v2 = np.array([
        landmarks[eye_indices[2]][0] - landmarks[eye_indices[4]][0],
        landmarks[eye_indices[2]][1] - landmarks[eye_indices[4]][1],
    ])
    # Horizontal distance
    h = np.array([
        landmarks[eye_indices[0]][0] - landmarks[eye_indices[3]][0],
        landmarks[eye_indices[0]][1] - landmarks[eye_indices[3]][1],
    ])
    ear = (np.linalg.norm(v1) + np.linalg.norm(v2)) / (2.0 * np.linalg.norm(h) + 1e-6)
    return ear


# MediaPipe face mesh indices for EAR: p1,p2,p3,p4,p5,p6
# EAR = (||p2-p6|| + ||p3-p5||) / (2*||p1-p4||)
LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]   # p1-p6
RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]


def check_blink_liveness(
    frame: np.ndarray,
    ear_threshold: float = 0.2,
    consec_frames: int = 2,
    required_blinks: int = 1,
    max_frames: int = 150,
) -> Tuple[bool, str]:
    """
    Anti-spoof: Require user to blink to prove liveness.
    Returns (passed, message).
    """
    face_mesh = _get_face_mesh()
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(frame_rgb)

    if not results.multi_face_landmarks:
        return False, "No face detected"

    landmarks = results.multi_face_landmarks[0]
    h, w = frame.shape[:2]
    points = []
    for lm in landmarks.landmark:
        points.append([lm.x * w, lm.y * h])

    left_ear = eye_aspect_ratio(points, LEFT_EYE_INDICES)
    right_ear = eye_aspect_ratio(points, RIGHT_EYE_INDICES)
    ear = (left_ear + right_ear) / 2.0

    # State tracking would be done by caller over multiple frames
    # This function processes single frame - caller maintains state
    return ear < ear_threshold, "blink_check"


class BlinkLivenessChecker:
    """
    Stateful blink-based liveness checker.
    Process frames one-by-one; call process_frame() and check passed when done.
    """

    def __init__(
        self,
        ear_threshold: float = 0.2,
        consec_frames: int = 2,
        required_blinks: int = 1,
        max_frames: int = 150,
    ):
        self.ear_threshold = ear_threshold
        self.consec_frames = consec_frames
        self.required_blinks = required_blinks
        self.max_frames = max_frames
        self.blink_count = 0
        self.closed_frames = 0
        self.frame_count = 0
        self._face_mesh = _get_face_mesh()

    def process_frame(self, frame: np.ndarray) -> Tuple[bool, float]:
        """
        Process one frame. Returns (passed, current_ear).
        passed=True when required blinks detected.
        """
        self.frame_count += 1
        if self.frame_count > self.max_frames:
            return False, 0.0

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._face_mesh.process(frame_rgb)
        ear = 0.0

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0]
            h, w = frame.shape[:2]
            points = [[lm.x * w, lm.y * h] for lm in landmarks.landmark]

            left_ear = eye_aspect_ratio(points, LEFT_EYE_INDICES)
            right_ear = eye_aspect_ratio(points, RIGHT_EYE_INDICES)
            ear = (left_ear + right_ear) / 2.0

            if ear < self.ear_threshold:
                self.closed_frames += 1
                if self.closed_frames >= self.consec_frames:
                    self.blink_count += 1
                    self.closed_frames = 0
                    if self.blink_count >= self.required_blinks:
                        return True, ear
            else:
                self.closed_frames = 0

        return False, ear

    @property
    def passed(self) -> bool:
        return self.blink_count >= self.required_blinks

    @property
    def expired(self) -> bool:
        return self.frame_count >= self.max_frames and not self.passed

    def reset(self) -> None:
        """Reset state for new verification attempt."""
        self.blink_count = 0
        self.closed_frames = 0
        self.frame_count = 0
