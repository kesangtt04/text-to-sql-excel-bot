"""Auth models - User stored in SQLite auth.db."""

import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).parent.parent
AUTH_DB = BASE_DIR / "memory" / "auth.db"


def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(AUTH_DB), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_auth_db() -> None:
    """Create the auth tables if they don't exist."""
    AUTH_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = _get_conn()
    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL,
                is_active INTEGER DEFAULT 1
            )
        """)
        conn.commit()
    finally:
        conn.close()


def create_user(username: str, password_hash: str) -> dict[str, Any] | None:
    """Create a new user. Returns None if username already exists."""
    init_auth_db()
    conn = _get_conn()
    try:
        # Check duplicate
        existing = conn.execute(
            "SELECT id FROM users WHERE username = ?", (username,)
        ).fetchone()
        if existing:
            return None

        user_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        conn.execute(
            "INSERT INTO users (id, username, password_hash, created_at, is_active) VALUES (?, ?, ?, ?, 1)",
            (user_id, username, password_hash, now),
        )
        conn.commit()
        return {"id": user_id, "username": username, "created_at": now}
    finally:
        conn.close()


def get_user_by_username(username: str) -> dict[str, Any] | None:
    """Get user by username, returns dict without password_hash."""
    init_auth_db()
    conn = _get_conn()
    try:
        row = conn.execute(
            "SELECT id, username, password_hash, created_at, is_active FROM users WHERE username = ? AND is_active = 1",
            (username,),
        ).fetchone()
        if not row:
            return None
        return dict(row)
    finally:
        conn.close()


def get_user_by_id(user_id: str) -> dict[str, Any] | None:
    """Get user by id, returns dict without password_hash."""
    init_auth_db()
    conn = _get_conn()
    try:
        row = conn.execute(
            "SELECT id, username, created_at, is_active FROM users WHERE id = ? AND is_active = 1",
            (user_id,),
        ).fetchone()
        if not row:
            return None
        return dict(row)
    finally:
        conn.close()


def update_user_password(username: str, new_password_hash: str) -> bool:
    """Update user's password hash."""
    init_auth_db()
    conn = _get_conn()
    try:
        result = conn.execute(
            "UPDATE users SET password_hash = ? WHERE username = ? AND is_active = 1",
            (new_password_hash, username),
        )
        conn.commit()
        return result.rowcount > 0
    finally:
        conn.close()


def delete_user(username: str) -> bool:
    """Soft delete user by setting is_active = 0."""
    init_auth_db()
    conn = _get_conn()
    try:
        result = conn.execute(
            "UPDATE users SET is_active = 0 WHERE username = ?",
            (username,),
        )
        conn.commit()
        return result.rowcount > 0
    finally:
        conn.close()


def create_default_admin() -> None:
    """Create default admin user if not exists. Call once at startup."""
    from app.auth_service import hash_password

    init_auth_db()
    conn = _get_conn()
    try:
        existing = conn.execute(
            "SELECT id FROM users WHERE username = ?", ("admin",)
        ).fetchone()
        if not existing:
            user_id = str(uuid.uuid4())
            now = datetime.now(timezone.utc).isoformat()
            password_hash = hash_password("123456")
            conn.execute(
                "INSERT INTO users (id, username, password_hash, created_at, is_active) VALUES (?, ?, ?, ?, 1)",
                (user_id, "admin", password_hash, now),
            )
            conn.commit()
            print("[AUTH] Default admin user created (admin/123456)")
    finally:
        conn.close()
