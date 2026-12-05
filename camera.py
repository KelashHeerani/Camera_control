import cv2
import numpy as np
import time
import os
import uuid
import mediapipe as mp

# Mediapipe setup
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.8)

# Create directory to store captured photos and videos
PHOTO_DIR = "photos"
VIDEO_DIR = "videos"
os.makedirs(PHOTO_DIR, exist_ok=True)
os.makedirs(VIDEO_DIR, exist_ok=True)

# Initialize video writer variables
video_writer = None
recording = False
gesture_time = 0
gesture_count = 0
last_gesture = None

# Function to detect hand landmarks
def detect_hand(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)
    if result.multi_hand_landmarks:
        return result.multi_hand_landmarks[0]
    return None

# Function to recognize closed hand (fist)
def is_closed(hand_landmarks):
    fingers = []
    tips_ids = [8, 12, 16, 20]
    for tip in tips_ids:
        fingers.append(hand_landmarks.landmark[tip].y > hand_landmarks.landmark[tip - 2].y)
    return all(fingers)

# Function to recognize pointing gesture (index finger up)
def is_pointing(hand_landmarks):
    return (hand_landmarks.landmark[8].y < hand_landmarks.landmark[6].y and  # index finger up
            hand_landmarks.landmark[12].y > hand_landmarks.landmark[10].y and  # middle down
            hand_landmarks.landmark[16].y > hand_landmarks.landmark[14].y and  # ring down
            hand_landmarks.landmark[20].y > hand_landmarks.landmark[18].y)     # pinky down

# Function to detect pinch distance (for zoom)
def pinch_zoom_scale(hand_landmarks):
    thumb_tip = hand_landmarks.landmark[4]
    index_tip = hand_landmarks.landmark[8]
    return np.linalg.norm(np.array([thumb_tip.x, thumb_tip.y]) - np.array([index_tip.x, index_tip.y]))

# Main application
cap = cv2.VideoCapture(0)
mode = "photo"
zoom_scale = 1.0
last_zoom = 1.0
pinch_threshold = 0.03

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    hand_landmarks = detect_hand(frame)
    h, w, _ = frame.shape
    display_frame = frame.copy()

    # Draw top menu
    cv2.rectangle(display_frame, (0, 0), (w // 2, 40), (0, 0, 255) if mode == "photo" else (200, 200, 200), -1)
    cv2.rectangle(display_frame, (w // 2, 0), (w, 40), (0, 0, 255) if mode == "video" else (200, 200, 200), -1)
    cv2.putText(display_frame, "Photo", (50, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(display_frame, "Video", (w // 2 + 50, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    if hand_landmarks:
        mp_drawing.draw_landmarks(display_frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # Calculate gesture
        cx = int(hand_landmarks.landmark[8].x * w)
        cy = int(hand_landmarks.landmark[8].y * h)

        if is_pointing(hand_landmarks):
            if cy < 40:
                if cx < w // 2:
                    mode = "photo"
                else:
                    mode = "video"

        # Handle photo capture
        if mode == "photo" and is_closed(hand_landmarks):
            filename = os.path.join(PHOTO_DIR, f"{uuid.uuid4()}.jpg")
            cv2.imwrite(filename, frame)
            cv2.putText(display_frame, "Photo Captured", (50, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            time.sleep(1)  # pause to avoid multiple captures

        # Handle zoom (photo only)
        scale = pinch_zoom_scale(hand_landmarks)
        if abs(scale - last_zoom) > pinch_threshold:
            zoom_scale = min(max(0.5, zoom_scale + (scale - last_zoom)), 2.0)
        last_zoom = scale

        if zoom_scale != 1.0:
            center_x, center_y = cx, cy
            zoom_w = int(w / zoom_scale)
            zoom_h = int(h / zoom_scale)
            x1 = max(0, center_x - zoom_w // 2)
            y1 = max(0, center_y - zoom_h // 2)
            x2 = min(w, center_x + zoom_w // 2)
            y2 = min(h, center_y + zoom_h // 2)
            zoomed_frame = frame[y1:y2, x1:x2]
            zoomed_frame = cv2.resize(zoomed_frame, (w, h))
            display_frame = zoomed_frame

        # Handle video start/stop
        if mode == "video" and is_closed(hand_landmarks):
            current_time = time.time()
            if last_gesture != "closed":
                gesture_count += 1
                gesture_time = current_time
            last_gesture = "closed"

            if gesture_count >= 2 and current_time - gesture_time < 2:
                if recording:
                    recording = False
                    video_writer.release()
                else:
                    recording = True
                    filename = os.path.join(VIDEO_DIR, f"{uuid.uuid4()}.avi")
                    fourcc = cv2.VideoWriter_fourcc(*'XVID')
                    video_writer = cv2.VideoWriter(filename, fourcc, 20.0, (w, h))
                gesture_count = 0
                time.sleep(1)

        elif mode == "video":
            last_gesture = "open"

        if recording and mode == "video":
            video_writer.write(frame)
            cv2.putText(display_frame, "Recording...", (50, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Hand Gesture Camera", display_frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
if video_writer:
    video_writer.release()
cv2.destroyAllWindows()

