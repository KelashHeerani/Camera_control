"""
Database module for Face Attendance System.
Uses SQLite with design ready for future MySQL/PostgreSQL migration.
"""

import sqlite3
import json
import sys
import numpy as np
from pathlib import Path
from datetime import datetime, date
from typing import Optional, List, Tuple, Any
from contextlib import contextmanager

# Add parent to path for config import
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import DB_PATH

# Import cosine_similarity from utils
try:
    from utils import cosine_similarity
except ImportError:
    # Fallback if utils not available
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        a_norm = np.linalg.norm(a)
        b_norm = np.linalg.norm(b)
        if a_norm == 0 or b_norm == 0:
            return 0.0
        return np.dot(a, b) / (a_norm * b_norm)


def get_connection() -> sqlite3.Connection:
    """Get database connection. Creates DB file if not exists."""
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row  # Return rows as dict-like objects
    return conn


@contextmanager
def db_session():
    """Context manager for database transactions."""
    conn = get_connection()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_database() -> None:
    """Initialize database tables if they don't exist."""
    with db_session() as conn:
        cursor = conn.cursor()

        # Users table: stores registered face embeddings
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                user_id TEXT NOT NULL UNIQUE,
                embedding BLOB NOT NULL,
                class TEXT,
                roll_number TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Sessions table: stores class sessions
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                session_id INTEGER PRIMARY KEY AUTOINCREMENT,
                class_name TEXT NOT NULL,
                instructor TEXT,
                start_time TIMESTAMP NOT NULL,
                end_time TIMESTAMP,
                is_active INTEGER DEFAULT 1,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Attendance table: enhanced with sessions, check-in/out, status
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                session_id INTEGER,
                check_in TIMESTAMP,
                check_out TIMESTAMP,
                duration_minutes INTEGER,
                status TEXT DEFAULT 'Present',
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                at_office INTEGER DEFAULT 0,
                latitude REAL,
                longitude REAL,
                confidence_score REAL,
                device_id TEXT,
                FOREIGN KEY (user_id) REFERENCES users(user_id),
                FOREIGN KEY (session_id) REFERENCES sessions(session_id)
            )
        """)

        # Admin activity logs
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS admin_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                admin_user TEXT NOT NULL,
                action TEXT NOT NULL,
                target_type TEXT,
                target_id TEXT,
                details TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Face blacklist
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS blacklist (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                user_id TEXT UNIQUE,
                embedding BLOB,
                reason TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Backwards-compatible migration: add new columns if they don't exist
        migrations = [
            ("ALTER TABLE users ADD COLUMN class TEXT",),
            ("ALTER TABLE users ADD COLUMN roll_number TEXT",),
            ("ALTER TABLE attendance ADD COLUMN at_office INTEGER DEFAULT 0",),
            ("ALTER TABLE attendance ADD COLUMN latitude REAL",),
            ("ALTER TABLE attendance ADD COLUMN longitude REAL",),
            ("ALTER TABLE attendance ADD COLUMN session_id INTEGER",),
            ("ALTER TABLE attendance ADD COLUMN check_in TIMESTAMP",),
            ("ALTER TABLE attendance ADD COLUMN check_out TIMESTAMP",),
            ("ALTER TABLE attendance ADD COLUMN duration_minutes INTEGER",),
            ("ALTER TABLE attendance ADD COLUMN status TEXT DEFAULT 'Present'",),
            ("ALTER TABLE attendance ADD COLUMN confidence_score REAL",),
            ("ALTER TABLE attendance ADD COLUMN device_id TEXT",),
        ]
        for migration in migrations:
            try:
                cursor.execute(migration[0])
            except sqlite3.OperationalError:
                pass  # Column already exists

        # Indexes for faster lookups
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_attendance_user_timestamp "
            "ON attendance(user_id, timestamp)"
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_users_user_id ON users(user_id)"
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_attendance_session ON attendance(session_id)"
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_sessions_active ON sessions(is_active)"
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_admin_logs_timestamp ON admin_logs(timestamp)"
        )


def _serialize_embedding(embedding: np.ndarray) -> bytes:
    """Serialize numpy embedding to bytes for storage."""
    return embedding.astype(np.float32).tobytes()


def _deserialize_embedding(blob: bytes) -> np.ndarray:
    """Deserialize bytes back to numpy embedding."""
    return np.frombuffer(blob, dtype=np.float32)


def register_user(name: str, user_id: str, embedding: np.ndarray) -> bool:
    """
    Register a new user with averaged embedding.
    Returns False if user_id already exists (duplicate prevention).
    """
    try:
        with db_session() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO users (name, user_id, embedding) VALUES (?, ?, ?)",
                (name, user_id, _serialize_embedding(embedding))
            )
        return True
    except sqlite3.IntegrityError:
        return False  # Duplicate user_id


def user_exists(user_id: str) -> bool:
    """Check if user_id is already registered."""
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT 1 FROM users WHERE user_id = ?", (user_id,))
        return cursor.fetchone() is not None


def get_all_users() -> List[Tuple[str, str, np.ndarray]]:
    """
    Retrieve all registered users with embeddings.
    Returns list of (user_id, name, embedding) tuples.
    """
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT user_id, name, embedding FROM users")
        rows = cursor.fetchall()
        return [
            (row["user_id"], row["name"], _deserialize_embedding(row["embedding"]))
            for row in rows
        ]


def log_attendance(
    user_id: str,
    name: str,
    at_office: bool = False,
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
) -> int:
    """
    Log attendance for a user.
    Returns the inserted row id.
    """
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO attendance (user_id, name, at_office, latitude, longitude) "
            "VALUES (?, ?, ?, ?, ?)",
            (user_id, name, int(bool(at_office)), latitude, longitude),
        )
        return cursor.lastrowid


def get_last_attendance(user_id: str) -> Optional[datetime]:
    """
    Get timestamp of last attendance for user.
    Used for session cooldown (duplicate prevention).
    """
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT timestamp FROM attendance WHERE user_id = ? "
            "ORDER BY timestamp DESC LIMIT 1",
            (user_id,)
        )
        row = cursor.fetchone()
        if row:
            ts = row["timestamp"]
            if isinstance(ts, str):
                try:
                    return datetime.fromisoformat(ts.replace("Z", "+00:00"))
                except ValueError:
                    return None
            return ts
        return None


def has_attendance_today(user_id: str) -> bool:
    """
    Check if the user already has an attendance entry for today.
    Used to show 'already present today' instead of marking again.
    """
    today_str = date.today().isoformat()
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT 1 FROM attendance "
            "WHERE user_id = ? AND date(timestamp) = ? "
            "LIMIT 1",
            (user_id, today_str),
        )
        return cursor.fetchone() is not None


def has_checked_in_session(user_id: str, session_id: int) -> Optional[int]:
    """
    Check if user already checked in for this session.
    Returns attendance_id if checked in, None otherwise.
    """
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id FROM attendance WHERE user_id = ? AND session_id = ? AND check_in IS NOT NULL LIMIT 1",
            (user_id, session_id)
        )
        row = cursor.fetchone()
        return row["id"] if row else None


def get_attendance_logs(
    limit: int = 100,
    user_id: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None
) -> List[dict]:
    """
    Retrieve attendance logs with optional filters.
    Returns list of dicts with id, user_id, name, timestamp, at_office, latitude, longitude.
    """
    with db_session() as conn:
        cursor = conn.cursor()
        query = (
            "SELECT id, user_id, name, timestamp, at_office, latitude, longitude "
            "FROM attendance WHERE 1=1"
        )
        params: List[Any] = []

        if user_id:
            query += " AND user_id = ?"
            params.append(user_id)
        if date_from:
            query += " AND date(timestamp) >= ?"
            params.append(date_from)
        if date_to:
            query += " AND date(timestamp) <= ?"
            params.append(date_to)

        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)

        cursor.execute(query, params)
        return [dict(row) for row in cursor.fetchall()]


def delete_user(user_id: str) -> bool:
    """Delete a user from the database. Returns True if deleted."""
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM users WHERE user_id = ?", (user_id,))
        return cursor.rowcount > 0


def update_user(user_id: str, name: Optional[str] = None, embedding: Optional[np.ndarray] = None) -> bool:
    """Update user name and/or embedding. Returns True if updated."""
    with db_session() as conn:
        cursor = conn.cursor()
        updates = []
        params = []
        if name is not None:
            updates.append("name = ?")
            params.append(name)
        if embedding is not None:
            updates.append("embedding = ?")
            params.append(_serialize_embedding(embedding))
        if not updates:
            return False
        params.append(user_id)
        cursor.execute(
            f"UPDATE users SET {', '.join(updates)} WHERE user_id = ?",
            params
        )
        return cursor.rowcount > 0


def get_user_attendance_history(user_id: str, limit: int = 100) -> List[dict]:
    """Get attendance history for a specific user."""
    return get_attendance_logs(limit=limit, user_id=user_id)


def get_attendance_stats() -> dict:
    """Get attendance statistics: total users, present today, absent today, percentage."""
    today_str = date.today().isoformat()
    with db_session() as conn:
        cursor = conn.cursor()
        # Total registered users
        cursor.execute("SELECT COUNT(*) FROM users")
        total_users = cursor.fetchone()[0]
        
        # Present today (distinct users)
        cursor.execute(
            "SELECT COUNT(DISTINCT user_id) FROM attendance WHERE date(timestamp) = ?",
            (today_str,)
        )
        present_today = cursor.fetchone()[0]
        
        absent_today = max(0, total_users - present_today)
        percentage = (present_today / total_users * 100) if total_users > 0 else 0.0
        
        return {
            "total_users": total_users,
            "present_today": present_today,
            "absent_today": absent_today,
            "attendance_percentage": round(percentage, 1),
        }


def create_session(class_name: str, instructor: str = None) -> int:
    """Create a new attendance session. Returns session_id."""
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO sessions (class_name, instructor, start_time, is_active) VALUES (?, ?, ?, 1)",
            (class_name, instructor, datetime.now())
        )
        return cursor.lastrowid


def end_session(session_id: int) -> bool:
    """End an active session. Returns True if successful."""
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "UPDATE sessions SET end_time = ?, is_active = 0 WHERE session_id = ? AND is_active = 1",
            (datetime.now(), session_id)
        )
        return cursor.rowcount > 0


def get_active_session() -> Optional[dict]:
    """Get the currently active session, if any."""
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT session_id, class_name, instructor, start_time FROM sessions WHERE is_active = 1 ORDER BY start_time DESC LIMIT 1"
        )
        row = cursor.fetchone()
        if row:
            return {
                "session_id": row["session_id"],
                "class_name": row["class_name"],
                "instructor": row["instructor"],
                "start_time": row["start_time"],
            }
        return None


def check_in_user(
    user_id: str,
    name: str,
    session_id: Optional[int] = None,
    confidence_score: Optional[float] = None,
    at_office: bool = False,
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
    device_id: Optional[str] = None,
) -> int:
    """
    Check in a user (mark attendance with check-in time).
    Returns attendance_id.
    """
    check_in_time = datetime.now()
    
    # Determine if late (if session exists and started more than 10 mins ago)
    status = "Present"
    if session_id:
        with db_session() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT start_time FROM sessions WHERE session_id = ?",
                (session_id,)
            )
            row = cursor.fetchone()
            if row:
                start_time = row["start_time"]
                if isinstance(start_time, str):
                    start_time = datetime.fromisoformat(start_time.replace("Z", "+00:00"))
                diff_minutes = (check_in_time - start_time).total_seconds() / 60
                if diff_minutes > 10:
                    status = "Late"
    
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """INSERT INTO attendance 
               (user_id, name, session_id, check_in, status, confidence_score, 
                at_office, latitude, longitude, device_id) 
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (user_id, name, session_id, check_in_time, status, confidence_score,
             int(bool(at_office)), latitude, longitude, device_id)
        )
        return cursor.lastrowid


def check_out_user(attendance_id: int) -> bool:
    """Check out a user (update check-out time and duration)."""
    check_out_time = datetime.now()
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT check_in FROM attendance WHERE id = ?",
            (attendance_id,)
        )
        row = cursor.fetchone()
        if not row or not row["check_in"]:
            return False
        
        check_in = row["check_in"]
        if isinstance(check_in, str):
            check_in = datetime.fromisoformat(check_in.replace("Z", "+00:00"))
        
        duration_minutes = int((check_out_time - check_in).total_seconds() / 60)
        
        cursor.execute(
            "UPDATE attendance SET check_out = ?, duration_minutes = ? WHERE id = ?",
            (check_out_time, duration_minutes, attendance_id)
        )
        return cursor.rowcount > 0


def mark_absent_for_session(session_id: int):
    """Mark all users who didn't check in as Absent for this session."""
    with db_session() as conn:
        cursor = conn.cursor()
        # Get all registered users
        cursor.execute("SELECT user_id, name FROM users")
        all_users = cursor.fetchall()
        
        # Get users who checked in for this session
        cursor.execute(
            "SELECT DISTINCT user_id FROM attendance WHERE session_id = ?",
            (session_id,)
        )
        present_user_ids = {row["user_id"] for row in cursor.fetchall()}
        
        # Mark absent for users not present
        for user_row in all_users:
            if user_row["user_id"] not in present_user_ids:
                cursor.execute(
                    """INSERT INTO attendance 
                       (user_id, name, session_id, status, check_in) 
                       VALUES (?, ?, ?, 'Absent', ?)""",
                    (user_row["user_id"], user_row["name"], session_id, datetime.now())
                )


def get_user_attendance_percentage(user_id: str) -> dict:
    """Calculate attendance percentage for a user."""
    with db_session() as conn:
        cursor = conn.cursor()
        # Total sessions
        cursor.execute("SELECT COUNT(DISTINCT session_id) FROM attendance WHERE session_id IS NOT NULL")
        total_sessions = cursor.fetchone()[0] or 0
        
        # Present sessions (Present or Late status)
        cursor.execute(
            """SELECT COUNT(DISTINCT session_id) FROM attendance 
               WHERE user_id = ? AND session_id IS NOT NULL AND status IN ('Present', 'Late')""",
            (user_id,)
        )
        present_sessions = cursor.fetchone()[0] or 0
        
        percentage = (present_sessions / total_sessions * 100) if total_sessions > 0 else 0.0
        
        return {
            "user_id": user_id,
            "total_sessions": total_sessions,
            "present_sessions": present_sessions,
            "absent_sessions": total_sessions - present_sessions,
            "attendance_percentage": round(percentage, 1),
        }


def log_admin_activity(admin_user: str, action: str, target_type: str = None, target_id: str = None, details: str = None):
    """Log admin activity for audit trail."""
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """INSERT INTO admin_logs (admin_user, action, target_type, target_id, details) 
               VALUES (?, ?, ?, ?, ?)""",
            (admin_user, action, target_type, target_id, details)
        )


def get_admin_logs(limit: int = 100) -> List[dict]:
    """Get admin activity logs."""
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM admin_logs ORDER BY timestamp DESC LIMIT ?",
            (limit,)
        )
        return [dict(row) for row in cursor.fetchall()]


def add_to_blacklist(name: str, user_id: str = None, embedding: Optional[np.ndarray] = None, reason: str = None) -> bool:
    """Add a face to blacklist."""
    try:
        with db_session() as conn:
            cursor = conn.cursor()
            emb_blob = _serialize_embedding(embedding) if embedding is not None else None
            cursor.execute(
                "INSERT INTO blacklist (name, user_id, embedding, reason) VALUES (?, ?, ?, ?)",
                (name, user_id, emb_blob, reason)
            )
        return True
    except sqlite3.IntegrityError:
        return False


def check_blacklist(embedding: np.ndarray, threshold: float = 0.5) -> Optional[dict]:
    """Check if embedding matches any blacklisted face."""
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT id, name, user_id, embedding, reason FROM blacklist WHERE embedding IS NOT NULL")
        for row in cursor.fetchall():
            blacklist_emb = _deserialize_embedding(row["embedding"])
            sim = cosine_similarity(embedding, blacklist_emb)
            if sim >= threshold:
                return {
                    "id": row["id"],
                    "name": row["name"],
                    "user_id": row["user_id"],
                    "reason": row["reason"],
                    "similarity": sim,
                }
        return None


# Initialize on import
init_database()
