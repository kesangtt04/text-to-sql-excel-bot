"""Auth API endpoints."""

from fastapi import APIRouter, HTTPException, Response, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.auth_models import get_user_by_username
from app.auth_service import authenticate, get_current_user, register_user

router = APIRouter(prefix="/auth", tags=["auth"])

# ─── Request/Response models ─────────────────────────────────────────
class LoginRequest(BaseModel):
    username: str
    password: str


class RegisterRequest(BaseModel):
    username: str
    password: str


# ─── Helpers ───────────────────────────────────────────────────────────────────
import os

IS_PRODUCTION = os.getenv("ENVIRONMENT", "").lower() in ("production", "prod", "1", "true")


def _token_from_cookie(request: Request) -> str | None:
    """Extract token from HttpOnly cookie."""
    raw = request.cookies.get("access_token")
    if not raw:
        return None
    # Cookie format: access_token=<token>
    return raw.strip()


def _build_cookie(token: str, secure: bool = False) -> dict:
    return {
        "key": "access_token",
        "value": token,
        "httponly": True,
        "samesite": "lax",
        "secure": secure,
        "max_age": 86400,  # 24h
        "path": "/",
    }


# ─── Endpoints ────────────────────────────────────────────────────
@router.post("/login")
async def login(request: LoginRequest, response: Response):
    """Login with username + password. Sets HttpOnly cookie."""
    if not request.username or not request.password:
        raise HTTPException(status_code=400, detail="Username and password required.")

    result = authenticate(request.username, request.password)
    if not result:
        raise HTTPException(status_code=401, detail="Sai tai khoan hoac mat khau.")

    token = result["token"]
    user = result["user"]
    response = JSONResponse(
        status_code=200,
        content={"success": True, "user": user},
    )
    response.set_cookie(**_build_cookie(token, secure=IS_PRODUCTION))
    return response


@router.post("/register")
async def register(request: RegisterRequest):
    """Register new user (only if admin already exists, or if no users exist yet)."""
    # Allow registration only when there are no users yet (first-time setup)
    from app.auth_models import init_auth_db, get_user_by_username

    init_auth_db()
    existing = get_user_by_username(request.username)
    if existing:
        raise HTTPException(status_code=409, detail="Username da ton tai.")

    # Check if admin exists — if yes, registration is disabled via API
    from app.auth_models import _get_conn
    conn = _get_conn()
    count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    conn.close()
    if count > 0:
        raise HTTPException(
            status_code=403,
            detail="Khong the dang ky qua API. Vui long lien he quan tri vien."
        )

    result = register_user(request.username, request.password)
    if not result:
        raise HTTPException(status_code=409, detail="Username da ton tai.")
    return {"success": True, "user": result["user"]}


@router.post("/logout")
async def logout(response: Response):
    """Clear the auth cookie."""
    response = JSONResponse({"success": True, "message": "Da dang xuat."})
    response.delete_cookie("access_token", path="/")
    return response


@router.get("/me")
async def me(request: Request):
    """Return current logged-in user."""
    token = _token_from_cookie(request)
    if not token:
        raise HTTPException(status_code=401, detail="Chua dang nhap.")

    user = get_current_user(token)
    if not user:
        raise HTTPException(status_code=401, detail="Token khong hop le hoac da het han.")

    return {"success": True, "user": user}


@router.get("/status")
async def auth_status(request: Request):
    """Return auth status (for frontend check)."""
    token = _token_from_cookie(request)
    if not token:
        return {"authenticated": False}
    user = get_current_user(token)
    if not user:
        return {"authenticated": False}
    return {"authenticated": True, "user": user}
