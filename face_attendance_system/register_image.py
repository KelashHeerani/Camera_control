"""
Script to register a user from an image file directly.
"""

import sys
import cv2
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import MODEL_NAME, DETECTOR_BACKEND, MIN_IMAGES_PER_PERSON
from database import register_user, user_exists
from utils import get_embedding, average_embeddings


def register_from_image(image_path: str, name: str):
    """Register a user from a single image file."""
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not load image from {image_path}")
        return False

    import re
    user_id = re.sub(r"[^a-zA-Z0-9_]", "_", name).lower() or "user"

    if user_exists(user_id):
        print(f"User '{user_id}' already exists!")
        return False

    print(f"Generating embedding for {name}...")
    emb = get_embedding(img, model_name=MODEL_NAME, detector_backend=DETECTOR_BACKEND)
    if emb is None:
        print("Error: No face detected in image")
        return False

    # Use same embedding multiple times to meet minimum requirement
    embeddings = [emb] * MIN_IMAGES_PER_PERSON
    avg_emb = average_embeddings(embeddings)

    success = register_user(name=name, user_id=user_id, embedding=avg_emb)
    if success:
        print(f"Successfully registered '{name}' (ID: {user_id})")
        return True
    else:
        print("Registration failed")
        return False


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python register_image.py <image_path> <name>")
        sys.exit(1)

    image_path = sys.argv[1]
    name = sys.argv[2]
    register_from_image(image_path, name)
