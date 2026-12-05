"""
Flask Web Application for Face Attendance System.
Provides admin registration, real-time recognition, and attendance logs.
"""

import base64
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from flask import Flask, render_template, request, jsonify, redirect, url_for, session
from flask_cors import CORS
import cv2
import numpy as np
from functools import wraps

from config import (
    FLASK_HOST,
    FLASK_PORT,
    FLASK_DEBUG,
    FLASK_USE_HTTPS,
    MIN_IMAGES_PER_PERSON,
    MAX_IMAGES_PER_PERSON,
    SIMILARITY_THRESHOLD,
    ENABLE_ANTI_SPOOF,
    OFFICE_LAT,
    OFFICE_LNG,
    OFFICE_RADIUS_METERS,
    ADMIN_USERNAME,
    ADMIN_PASSWORD,
    SECRET_KEY,
)
from database import (
    get_all_users,
    get_attendance_logs,
    register_user,
    user_exists,
    delete_user,
    update_user,
    get_user_attendance_history,
    get_attendance_stats,
    create_session,
    end_session,
    get_active_session,
    check_in_user,
    check_out_user,
    mark_absent_for_session,
    get_user_attendance_percentage,
    log_admin_activity,
    get_admin_logs,
    add_to_blacklist,
    check_blacklist,
    has_checked_in_session,
)
from utils import (
    get_embedding,
    get_multiple_embeddings,
    average_embeddings,
    validate_face_for_registration,
    cosine_similarity,
    BlinkLivenessChecker,
    calculate_face_quality_score,
    check_face_orientation,
)
from config import (
    MODEL_NAME,
    DETECTOR_BACKEND,
    SESSION_COOLDOWN_SECONDS,
    BLINK_EAR_THRESHOLD,
    BLINK_EAR_CONSEC_FRAMES,
    BLINK_REQUIRED_COUNT,
    BLINK_DETECTION_FRAMES,
    MIN_FACE_SIZE,
    BLUR_THRESHOLD,
)
from datetime import datetime, timedelta
import math

app = Flask(__name__)
app.secret_key = SECRET_KEY
CORS(app, supports_credentials=True)

# In-memory state for recognition (session-based). Per-session: marked, blink_checker, last_embedding (anti-photo), recent_matches (multi-frame).
_recognition_state = {"sessions": {}}


def require_admin(f):
    """Decorator: require admin session for API routes."""
    @wraps(f)
    def wrapped(*args, **kwargs):
        if not session.get("admin"):
            return jsonify({"error": "Unauthorized", "message": "Admin login required"}), 401
        return f(*args, **kwargs)
    return wrapped


def _haversine_meters(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
) -> float:
    """Return distance between two lat/lon points in meters."""
    r = 6371000.0  # Earth radius in meters
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(
        dlambda / 2
    ) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return r * c


def _decode_image(data: str) -> np.ndarray:
    """Decode base64 image to numpy array (BGR)."""
    if "," in data:
        data = data.split(",")[1]
    img_bytes = base64.b64decode(data)
    nparr = np.frombuffer(img_bytes, np.uint8)
    return cv2.imdecode(nparr, cv2.IMREAD_COLOR)


@app.route("/")
def index():
    """Landing: User or Admin."""
    return render_template("index.html")


@app.route("/user")
def user_page():
    """User attendance: face scan only."""
    return render_template("user.html")


@app.route("/admin")
def admin_page():
    """Admin dashboard (requires login)."""
    if not session.get("admin"):
        return redirect(url_for("admin_login"))
    return render_template("admin.html")


@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    """Admin login page and form handler."""
    if request.method == "POST":
        # Accept both JSON (API) and form (HTML submit). Do not call get_json() when Content-Type is not JSON (causes 415).
        ct = (request.content_type or "").lower()
        data = request.get_json(silent=True) if "application/json" in ct else request.form
        un = (data.get("username") or "").strip()
        pw = data.get("password") or ""
        if un == ADMIN_USERNAME and pw == ADMIN_PASSWORD:
            session["admin"] = True
            if request.is_json:
                return jsonify({"success": True, "redirect": url_for("admin_page")})
            return redirect(url_for("admin_page"))
        if request.is_json:
            return jsonify({"success": False, "message": "Invalid username or password"}), 401
        return render_template("admin_login.html", error="Invalid username or password")
    return render_template("admin_login.html")


@app.route("/api/auth/me", methods=["GET"])
def api_auth_me():
    """Return current auth status (for admin frontend)."""
    if session.get("admin"):
        return jsonify({"admin": True})
    return jsonify({"admin": False}), 401


@app.route("/api/auth/logout", methods=["POST"])
def api_auth_logout():
    """Clear admin session."""
    session.pop("admin", None)
    return jsonify({"success": True})


@app.route("/api/users", methods=["GET"])
@require_admin
def api_users():
    """List all registered users."""
    users = get_all_users()
    return jsonify([
        {"user_id": uid, "name": nm}
        for uid, nm, _ in users
    ])


@app.route("/api/attendance", methods=["GET"])
@require_admin
def api_attendance():
    """Get attendance logs with optional filters."""
    limit = request.args.get("limit", 100, type=int)
    user_id = request.args.get("user_id") or None
    date_from = request.args.get("date_from") or None
    date_to = request.args.get("date_to") or None
    logs = get_attendance_logs(limit=limit, user_id=user_id, date_from=date_from, date_to=date_to)
    for log in logs:
        if isinstance(log.get("timestamp"), datetime):
            log["timestamp"] = log["timestamp"].isoformat()
    return jsonify(logs)


@app.route("/api/register/validate", methods=["POST"])
@require_admin
def api_register_validate():
    """Validate a single frame for registration (face, blur, size)."""
    data = request.get_json()
    if not data or "image" not in data:
        return jsonify({"valid": False, "message": "No image provided"}), 400
    try:
        img = _decode_image(data["image"])
        valid, msg = validate_face_for_registration(
            img,
            min_face_size=MIN_FACE_SIZE,
            blur_threshold=BLUR_THRESHOLD,
        )
        return jsonify({"valid": valid, "message": msg})
    except Exception as e:
        return jsonify({"valid": False, "message": str(e)}), 500


@app.route("/api/register", methods=["POST"])
@require_admin
def api_register():
    """Register new user with multiple images."""
    data = request.get_json()
    if not data or "name" not in data or "images" not in data:
        return jsonify({"success": False, "message": "Name and images required"}), 400

    name = data["name"].strip()
    images_b64 = data["images"]

    if len(images_b64) < MIN_IMAGES_PER_PERSON:
        return jsonify({
            "success": False,
            "message": f"Need at least {MIN_IMAGES_PER_PERSON} valid images. Got {len(images_b64)}."
        }), 400

    import re
    user_id = re.sub(r"[^a-zA-Z0-9_]", "_", name).lower() or "user"

    if user_exists(user_id):
        return jsonify({"success": False, "message": f"User '{user_id}' already registered"}), 400

    embeddings = []
    for b64 in images_b64:
        try:
            img = _decode_image(b64)
            emb = get_embedding(img, model_name=MODEL_NAME, detector_backend=DETECTOR_BACKEND)
            if emb is not None:
                embeddings.append(emb)
        except Exception:
            continue

    if len(embeddings) < MIN_IMAGES_PER_PERSON:
        return jsonify({
            "success": False,
            "message": f"Could not extract embeddings from enough images. Got {len(embeddings)}."
        }), 400

    avg_emb = average_embeddings(embeddings)
    success = register_user(name=name, user_id=user_id, embedding=avg_emb)

    if success:
        admin_user = session.get("admin", "unknown")
        log_admin_activity(admin_user, "register_user", "user", user_id, f"Name: {name}")
        return jsonify({"success": True, "message": f"Registered '{name}'", "user_id": user_id})
    return jsonify({"success": False, "message": "Registration failed"}), 500


@app.route("/api/recognize", methods=["POST"])
def api_recognize():
    """Recognize face from image. Returns match or INVALID. Uses session-based check-in/out."""
    try:
        data = request.get_json()
        if not data or "image" not in data:
            return jsonify({"status": "error", "message": "No image provided"}), 400

        # Check for active session
        active_session = get_active_session()
        if not active_session:
            return jsonify({
                "status": "error",
                "message": "No active session. Please start a session first.",
            }), 400

        # Location is required to give attendance.
        location = data.get("location") or {}
        lat = location.get("lat")
        lng = location.get("lng")
        if lat is None or lng is None:
            return (
                jsonify(
                    {
                        "status": "error",
                        "message": "Location permission required to mark attendance.",
                    }
                ),
                400,
            )
        
        device_id = data.get("device_id", "web")

        session_id = data.get("session_id", "default")
        if session_id not in _recognition_state.get("sessions", {}):
            blink_checker = None
            if ENABLE_ANTI_SPOOF:
                try:
                    blink_checker = BlinkLivenessChecker(
                        ear_threshold=BLINK_EAR_THRESHOLD,
                        consec_frames=BLINK_EAR_CONSEC_FRAMES,
                        required_blinks=BLINK_REQUIRED_COUNT,
                        max_frames=BLINK_DETECTION_FRAMES,
                    )
                except Exception as e:
                    # Some mediapipe builds (notably on newer Python versions) may not include
                    # the legacy `mp.solutions` API. In that case, disable anti-spoof instead
                    # of failing recognition entirely.
                    print(f"[warn] Anti-spoof disabled (blink checker init failed): {e}")

            _recognition_state.setdefault("sessions", {})[session_id] = {
                "marked": set(),
                "blink_checker": blink_checker,
                "verifying_user_id": None,
                "last_embedding": None,
                "recent_matches": [],  # For multi-frame analysis: [(user_id, similarity, timestamp), ...]
            }

        session = _recognition_state["sessions"][session_id]
        state = session

        try:
            img = _decode_image(data["image"])
        except Exception as e:
            return jsonify({"status": "error", "message": f"Image decode error: {str(e)}"}), 400

        # Face quality check
        quality = calculate_face_quality_score(img)
        if quality["overall"] < 50:
            return jsonify({
                "status": "error",
                "display": f"Poor image quality ({quality['overall']:.0f}%). Ensure good lighting and clear face.",
            })
        
        # Face orientation check
        orient_ok, orient_msg = check_face_orientation(img)
        if not orient_ok:
            return jsonify({"status": "error", "display": orient_msg})

        # Multi-face detection: get all faces in frame
        face_embeddings = get_multiple_embeddings(img, model_name=MODEL_NAME, detector_backend=DETECTOR_BACKEND)
        if not face_embeddings:
            return jsonify({"status": "no_face", "display": "No face detected"})
        
        # Check blacklist for each detected face
        for embedding, _ in face_embeddings:
            blacklist_match = check_blacklist(embedding)
            if blacklist_match:
                return jsonify({
                    "status": "error",
                    "display": f"BLACKLISTED: {blacklist_match['name']} detected. Access denied.",
                })

        users = get_all_users()
        if not users:
            return jsonify({"status": "error", "display": "No users registered"})

        # Process each detected face
        recognized_faces = []
        now_ts = datetime.now().timestamp()
        
        for embedding, facial_area in face_embeddings:
            best_match = None
            best_sim = 0.0
            
            for uid, name, stored_emb in users:
                sim = cosine_similarity(embedding, stored_emb)
                if sim > best_sim:
                    best_sim = sim
                    best_match = (uid, name)
            
            if best_match and best_sim >= SIMILARITY_THRESHOLD:
                user_id, name = best_match
                recognized_faces.append({
                    "user_id": user_id,
                    "name": name,
                    "similarity": round(best_sim * 100, 1),  # Confidence score as percentage
                    "facial_area": facial_area,
                })
        
        # Import database functions once
        from database import get_last_attendance, log_attendance, has_attendance_today
        
        session_id = active_session["session_id"]
        
        # If multiple faces detected, return multi-face response
        if len(recognized_faces) > 1:
            # For multi-face, we'll mark attendance for each (if not already marked today)
            results = []
            for face_info in recognized_faces:
                uid = face_info["user_id"]
                nm = face_info["name"]
                sim_pct = face_info["similarity"]
                
                already_today = has_attendance_today(uid)
                
                if not already_today and uid not in state["marked"]:
                    # Mark attendance for this person
                    at_office = False
                    try:
                        distance_m = _haversine_meters(
                            float(lat), float(lng), float(OFFICE_LAT), float(OFFICE_LNG)
                        )
                        effective_radius = float(OFFICE_RADIUS_METERS)
                        if "accuracy" in (data.get("location") or {}):
                            try:
                                acc = float((data.get("location") or {}).get("accuracy", 0))
                                if acc > 0:
                                    effective_radius += acc
                            except:
                                pass
                        at_office = distance_m <= effective_radius
                    except:
                        pass
                    
                    log_attendance(uid, nm, at_office=at_office, latitude=float(lat), longitude=float(lng))
                    state["marked"].add(uid)
                
                results.append({
                    "user_id": uid,
                    "name": nm,
                    "similarity": sim_pct,
                    "already_today": already_today,
                })
            
            return jsonify({
                "status": "multi_face",
                "display": f"Detected {len(recognized_faces)} person(s)",
                "faces": results,
            })
        
        # Single face processing (original logic)
        if not recognized_faces:
            return jsonify({"status": "invalid", "display": "INVALID"})
        
        face_info = recognized_faces[0]
        user_id = face_info["user_id"]
        name = face_info["name"]
        best_sim = face_info["similarity"] / 100.0  # Convert back to 0-1 range
        embedding = face_embeddings[0][0]  # Get embedding for single face

        # Multi-frame analysis: require consistent matches over 2-3 seconds (reduce false positives)
        recent_matches = state.get("recent_matches", [])
        now_ts = datetime.now().timestamp()
        # Keep only matches from last 3 seconds
        recent_matches = [(uid, sim, ts) for uid, sim, ts in recent_matches if now_ts - ts < 3.0]
        recent_matches.append((user_id, best_sim, now_ts))
        state["recent_matches"] = recent_matches
        
        # Require at least 3 consistent matches (same user_id) with similarity > threshold
        same_user_matches = [m for m in recent_matches if m[0] == user_id and m[1] >= SIMILARITY_THRESHOLD]
        if len(same_user_matches) < 3:
            avg_sim = sum(m[1] for m in same_user_matches) / len(same_user_matches) if same_user_matches else best_sim
            return jsonify({
                "status": "verifying",
                "display": f"Verifying {name}... ({len(same_user_matches)}/3)",
                "user_id": user_id,
                "name": name,
                "similarity": round(avg_sim * 100, 1),
            })
        
        # Anti-photo: require two frames with variation (reject static photo).
        last_emb = state.get("last_embedding")
        if last_emb is not None:
            sim_same = cosine_similarity(embedding, last_emb)
            if sim_same > 0.997:
                return jsonify({
                    "status": "invalid",
                    "display": "Use a live face. Move your head slightly and try again.",
                })
        else:
            # First frame: ask for second frame before marking (so we can verify variation).
            state["last_embedding"] = embedding.copy()
            return jsonify({
                "status": "liveness_wait",
                "display": "Look at the camera again to confirm.",
            })
        state["last_embedding"] = embedding.copy()
        
        # Calculate average similarity from recent matches
        avg_similarity = sum(m[1] for m in same_user_matches) / len(same_user_matches)
        confidence_pct = round(avg_similarity * 100, 1)

        # Check if already checked in for this session
        existing_attendance_id = has_checked_in_session(user_id, session_id)
        if existing_attendance_id:
            return jsonify({
                "status": "present",
                "display": f"Already checked in: {name} ({confidence_pct}%)",
                "user_id": user_id,
                "name": name,
                "similarity": confidence_pct,
                "attendance_marked": False,
                "already_checked_in": True,
            })

        can_mark = user_id not in state["marked"]

        # Geofence: check if user is at office coordinates.
        # We also factor in reported GPS accuracy so that if the
        # device accuracy is poor, a slightly larger effective
        # radius is allowed.
        at_office = False
        distance_m = None
        try:
            accuracy = None
            loc_obj = data.get("location") or {}
            if "accuracy" in loc_obj and loc_obj["accuracy"] is not None:
                try:
                    accuracy = float(loc_obj["accuracy"])
                except (TypeError, ValueError):
                    accuracy = None

            distance_m = _haversine_meters(
                float(lat), float(lng), float(OFFICE_LAT), float(OFFICE_LNG)
            )
            effective_radius = float(OFFICE_RADIUS_METERS)
            if accuracy is not None and accuracy > 0:
                effective_radius += accuracy
            at_office = distance_m <= effective_radius
        except Exception:
            at_office = False

        # Anti-spoof
        if ENABLE_ANTI_SPOOF and state["blink_checker"] and can_mark:
            if state["verifying_user_id"] != user_id:
                state["blink_checker"].reset()
                state["verifying_user_id"] = user_id

            passed, _ = state["blink_checker"].process_frame(img)
            if passed:
                attendance_id = check_in_user(
                    user_id=user_id,
                    name=name,
                    session_id=session_id,
                    confidence_score=avg_similarity,
                    at_office=at_office,
                    latitude=float(lat),
                    longitude=float(lng),
                    device_id=device_id,
                )
                # Face aging adaptation
                try:
                    users = get_all_users()
                    for uid, nm, stored_emb in users:
                        if uid == user_id:
                            updated_emb = stored_emb * 0.95 + embedding * 0.05
                            update_user(user_id, embedding=updated_emb)
                            break
                except Exception:
                    pass
                state["marked"].add(user_id)
                state["verifying_user_id"] = None
                state["recent_matches"] = []
                return jsonify({
                    "status": "present",
                    "display": f"Checked in: {name} ({confidence_pct}%)" + (" (at office)" if at_office else " (off-site)"),
                    "user_id": user_id,
                    "name": name,
                    "similarity": confidence_pct,
                    "attendance_marked": True,
                    "at_office": at_office,
                    "distance_m": distance_m,
                    "attendance_id": attendance_id,
                })
            if state["blink_checker"].expired:
                state["verifying_user_id"] = None
                return jsonify({"status": "invalid", "display": "INVALID - Liveness check failed"})
            return jsonify({
                "status": "blink_required",
                "display": "Blink to verify you're real...",
                "user_id": user_id,
            })

        if can_mark:
            attendance_id = check_in_user(
                user_id=user_id,
                name=name,
                session_id=session_id,
                confidence_score=avg_similarity,
                at_office=at_office,
                latitude=float(lat),
                longitude=float(lng),
                device_id=device_id,
            )
            # Face aging adaptation
            try:
                users = get_all_users()
                for uid, nm, stored_emb in users:
                    if uid == user_id:
                        updated_emb = stored_emb * 0.95 + embedding * 0.05
                        update_user(user_id, embedding=updated_emb)
                        break
            except Exception:
                pass
            state["marked"].add(user_id)
            state["recent_matches"] = []
            return jsonify({
                "status": "present",
                "display": f"Checked in: {name} ({confidence_pct}%)" + (" (at office)" if at_office else " (off-site)"),
                "user_id": user_id,
                "name": name,
                "similarity": confidence_pct,
                "attendance_marked": True,
                "at_office": at_office,
                "distance_m": distance_m,
                "attendance_id": attendance_id,
            })

        return jsonify({
            "status": "present",
            "display": f"Present: {name} ({confidence_pct}%)",
            "user_id": user_id,
            "name": name,
            "similarity": confidence_pct,
            "attendance_marked": False,
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"status": "error", "message": f"Server error: {str(e)}"}), 500


@app.route("/api/users/<user_id>", methods=["DELETE"])
@require_admin
def api_delete_user(user_id):
    """Delete a registered user."""
    if delete_user(user_id):
        admin_user = session.get("admin", "unknown")
        log_admin_activity(admin_user, "delete_user", "user", user_id)
        return jsonify({"success": True, "message": f"Deleted {user_id}"})
    return jsonify({"success": False, "message": "User not found"}), 404


@app.route("/api/users/<user_id>", methods=["PUT"])
@require_admin
def api_update_user(user_id):
    """Update user name and/or re-register with new images."""
    data = request.get_json()
    if not data:
        return jsonify({"success": False, "message": "No data provided"}), 400
    
    name = data.get("name")
    images = data.get("images", [])
    
    if not user_exists(user_id):
        return jsonify({"success": False, "message": "User not found"}), 404
    
    updates = {}
    if name:
        updates["name"] = name.strip()
    
    if images and len(images) >= MIN_IMAGES_PER_PERSON:
        embeddings = []
        for b64 in images:
            try:
                img = _decode_image(b64)
                emb = get_embedding(img, model_name=MODEL_NAME, detector_backend=DETECTOR_BACKEND)
                if emb is not None:
                    embeddings.append(emb)
            except Exception:
                continue
        
        if len(embeddings) >= MIN_IMAGES_PER_PERSON:
            avg_emb = average_embeddings(embeddings)
            updates["embedding"] = avg_emb
    
    if not updates:
        return jsonify({"success": False, "message": "No updates provided"}), 400
    
    success = update_user(
        user_id,
        name=updates.get("name"),
        embedding=updates.get("embedding"),
    )
    
    if success:
        return jsonify({"success": True, "message": f"Updated {user_id}"})
    return jsonify({"success": False, "message": "Update failed"}), 500


@app.route("/api/users/<user_id>/attendance", methods=["GET"])
@require_admin
def api_user_attendance_history(user_id):
    """Get attendance history for a specific user."""
    limit = request.args.get("limit", 100, type=int)
    logs = get_user_attendance_history(user_id, limit=limit)
    for log in logs:
        if isinstance(log.get("timestamp"), datetime):
            log["timestamp"] = log["timestamp"].isoformat()
    return jsonify(logs)


@app.route("/api/analytics", methods=["GET"])
@require_admin
def api_analytics():
    """Get attendance analytics: total users, present/absent today, percentage."""
    stats = get_attendance_stats()
    return jsonify(stats)


@app.route("/api/sessions", methods=["POST"])
@require_admin
def api_create_session():
    """Create a new attendance session."""
    data = request.get_json()
    class_name = data.get("class_name", "").strip()
    instructor = data.get("instructor", "").strip() or None
    
    if not class_name:
        return jsonify({"success": False, "message": "Class name required"}), 400
    
    # End any existing active session first
    active = get_active_session()
    if active:
        end_session(active["session_id"])
        mark_absent_for_session(active["session_id"])
    
    session_id = create_session(class_name, instructor)
    admin_user = session.get("admin", "unknown")
    log_admin_activity(admin_user, "create_session", "session", str(session_id), f"Class: {class_name}")
    
    return jsonify({"success": True, "session_id": session_id, "message": f"Session '{class_name}' started"})


@app.route("/api/sessions/active", methods=["GET"])
def api_get_active_session():
    """Get the currently active session."""
    active = get_active_session()
    if active:
        if isinstance(active.get("start_time"), datetime):
            active["start_time"] = active["start_time"].isoformat()
        return jsonify({"success": True, "session": active})
    return jsonify({"success": False, "message": "No active session"})


@app.route("/api/sessions/<int:session_id>/end", methods=["POST"])
@require_admin
def api_end_session(session_id):
    """End an active session and mark absentees."""
    success = end_session(session_id)
    if success:
        mark_absent_for_session(session_id)
        admin_user = session.get("admin", "unknown")
        log_admin_activity(admin_user, "end_session", "session", str(session_id))
        return jsonify({"success": True, "message": "Session ended"})
    return jsonify({"success": False, "message": "Session not found or already ended"}), 404


@app.route("/api/users/<user_id>/percentage", methods=["GET"])
@require_admin
def api_user_attendance_percentage(user_id):
    """Get attendance percentage for a specific user."""
    stats = get_user_attendance_percentage(user_id)
    return jsonify(stats)


@app.route("/api/attendance/<int:attendance_id>/checkout", methods=["POST"])
def api_checkout(attendance_id):
    """Check out a user (update check-out time)."""
    success = check_out_user(attendance_id)
    if success:
        return jsonify({"success": True, "message": "Checked out"})
    return jsonify({"success": False, "message": "Attendance record not found"}), 404


@app.route("/api/attendance/export", methods=["GET"])
@require_admin
def api_export_csv():
    """Export attendance logs as CSV and save to attendance_logs folder."""
    import csv
    from config import ATTENDANCE_LOGS_DIR
    
    logs = get_attendance_logs(limit=10000)
    
    # Generate filename with timestamp
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"attendance_logs_{timestamp_str}.csv"
    filepath = ATTENDANCE_LOGS_DIR / filename
    
    # Write to file
    with open(filepath, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["id", "user_id", "name", "timestamp", "at_office", "latitude", "longitude"])
        for log in logs:
            ts = log.get("timestamp")
            if isinstance(ts, datetime):
                ts = ts.isoformat()
            writer.writerow([
                log.get("id"),
                log.get("user_id"),
                log.get("name"),
                ts,
                "Yes" if log.get("at_office") else "No",
                log.get("latitude") or "",
                log.get("longitude") or "",
            ])
    
    # Also return as download
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["id", "user_id", "name", "timestamp", "at_office", "latitude", "longitude"])
    for log in logs:
        ts = log.get("timestamp")
        if isinstance(ts, datetime):
            ts = ts.isoformat()
        writer.writerow([
            log.get("id"),
            log.get("user_id"),
            log.get("name"),
            ts,
            "Yes" if log.get("at_office") else "No",
            log.get("latitude") or "",
            log.get("longitude") or "",
        ])
    
    from flask import Response
    return Response(output.getvalue(), mimetype="text/csv", headers={
        "Content-Disposition": f"attachment; filename={filename}"
    })


@app.route("/api/config", methods=["GET"])
@require_admin
def api_config():
    """Get config for frontend."""
    return jsonify({
        "min_images": MIN_IMAGES_PER_PERSON,
        "max_images": MAX_IMAGES_PER_PERSON,
        "anti_spoof_enabled": ENABLE_ANTI_SPOOF,
    })


@app.route("/api/network-url", methods=["GET"])
def api_network_url():
    """Get network URL for mobile access."""
    local_ip = get_local_ip()
    scheme = "https" if FLASK_USE_HTTPS else "http"
    return jsonify({
        "url": f"{scheme}://{local_ip}:{FLASK_PORT}",
        "scheme": scheme,
        "ip": local_ip,
        "port": FLASK_PORT,
    })


def get_local_ip():
    """Get local IP address for network access."""
    import socket
    try:
        # Connect to a remote address to determine local IP
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "localhost"


def main():
    local_ip = get_local_ip()
    scheme = "https" if FLASK_USE_HTTPS else "http"
    print("\n" + "="*60)
    print("Face Attendance System is running!")
    print("="*60)
    print(f"Local access:  {scheme}://localhost:{FLASK_PORT}")
    print(f"Network access: {scheme}://{local_ip}:{FLASK_PORT}")
    print(f"\n📱 Open this link on your phone: {scheme}://{local_ip}:{FLASK_PORT}")
    if FLASK_USE_HTTPS:
        print("Note: your browser may warn about the dev certificate; proceed to continue.")
    print("="*60 + "\n")
    ssl_context = "adhoc" if FLASK_USE_HTTPS else None
    app.run(
        host=FLASK_HOST,
        port=FLASK_PORT,
        debug=FLASK_DEBUG,
        ssl_context=ssl_context,
        use_reloader=False,
    )


if __name__ == "__main__":
    main()
