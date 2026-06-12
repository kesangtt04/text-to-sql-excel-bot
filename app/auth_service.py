"""Auth service - JWT tokens and password verification."""

import os
import logging
from datetime import datetime, timedelta, timezone, UTC
from typing import Any

from dotenv import load_dotenv
from passlib.context import CryptContext

from app.auth_models import create_user, get_user_by_username, get_user_by_id

load_dotenv()

logger = logging.getLogger(__name__)

# ─── Password hashing ────────────────────────────────────────────────────────────
pwd_ctx = CryptContext(schemes=["bcrypt"], deprecated="auto")


def hash_password(password: str) -> str:
    """Hash a plain-text password using bcrypt."""
    return pwd_ctx.hash(password)


def verify_password(plain: str, hashed: str) -> bool:
    """Verify a plain-text password against a bcrypt hash."""
    try:
        return pwd_ctx.verify(plain, hashed)
    except Exception:
        return False


# ─── JWT helpers ────────────────────────────────────────────────────────────────
JWT_SECRET = os.getenv("JWT_SECRET", os.getenv("SECRET_KEY", "CHANGE_ME_IN_PRODUCTION"))
JWT_ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "1440"))  # 24h default


def create_access_token(user_id: str, username: str) -> str:
    """Create a JWT access token."""
    from jose import jwt

    expires = datetime.now(UTC) + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    payload = {
        "sub": user_id,
        "username": username,
        "exp": expires,
        "iat": datetime.now(UTC),
        "type": "access",
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def decode_token(token: str) -> dict[str, Any] | None:
    """Decode and validate a JWT token. Returns payload or None."""
    from jose import jwt, ExpiredSignatureError, JWTError

    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        if payload.get("type") != "access":
            return None
        return payload
    except (ExpiredSignatureError, JWTError) as e:
        logger.warning(f"JWT decode error: {e}")
        return None


# ─── Auth service ──────────────────────────────────────────────────────────────
def authenticate(username: str, password: str) -> dict[str, Any] | None:
    """Authenticate user. Returns {token, user} or None."""
    user = get_user_by_username(username)
    if not user:
        return None
    if not verify_password(password, user["password_hash"]):
        return None
    token = create_access_token(user["id"], user["username"])
    # Return user without password_hash
    safe_user = {k: v for k, v in user.items() if k != "password_hash"}
    return {"token": token, "user": safe_user}


def register_user(username: str, password: str) -> dict[str, Any] | None:
    """Register a new user. Returns {token, user} or None if username exists."""
    if len(password) < 4:
        raise ValueError("Password must be at least 4 characters.")
    user_hash = hash_password(password)
    user = create_user(username, user_hash)
    if not user:
        return None
    token = create_access_token(user["id"], user["username"])
    safe_user = {k: v for k, v in user.items() if k != "password_hash"}
    return {"token": token, "user": safe_user}


def get_current_user(token: str) -> dict[str, Any] | None:
    """Validate token and return user dict (no password_hash)."""
    payload = decode_token(token)
    if not payload:
        return None
    user_id = payload.get("sub")
    if not user_id:
        return None
    user = get_user_by_id(user_id)
    if not user:
        return None
    return {k: v for k, v in user.items() if k != "password_hash"}
