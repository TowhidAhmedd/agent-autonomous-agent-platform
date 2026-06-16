"""
Authentication API endpoints.
Handles user registration, login, and API key management.
"""
from datetime import timedelta

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api.schemas import (
    UserRegisterRequest, UserLoginRequest, TokenResponse, UserResponse
)
from backend.core.security import (
    create_access_token, get_password_hash, verify_password,
    get_current_user, TokenData, create_api_key
)
from backend.core.config import settings
from backend.core.logging import get_logger
from backend.database.session import get_db
from backend.database.repositories import UserRepository

logger = get_logger(__name__)
router = APIRouter(prefix="/api/auth", tags=["Authentication"])


@router.post("/register", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
async def register(
    request: UserRegisterRequest,
    db: AsyncSession = Depends(get_db),
):
    """Register a new user account."""
    repo = UserRepository(db)

    # Check uniqueness
    if await repo.get_by_username(request.username):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Username already taken",
        )
    if await repo.get_by_email(request.email):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Email already registered",
        )

    user = await repo.create(
        username=request.username,
        email=request.email,
        hashed_password=get_password_hash(request.password),
        api_key=create_api_key(),
    )
    logger.info("user_registered", user_id=user.id, username=user.username)
    return user


@router.post("/login", response_model=TokenResponse)
async def login(
    request: UserLoginRequest,
    db: AsyncSession = Depends(get_db),
):
    """Authenticate and receive a JWT access token."""
    repo = UserRepository(db)
    user = await repo.get_by_username(request.username)

    if not user or not verify_password(request.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account is disabled",
        )

    token_data = {
        "sub": user.id,
        "username": user.username,
        "email": user.email,
    }
    token = create_access_token(token_data)
    logger.info("user_logged_in", user_id=user.id)

    return TokenResponse(
        access_token=token,
        token_type="bearer",
        user_id=user.id,
        username=user.username,
        expires_in=settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
    )


@router.get("/me", response_model=UserResponse)
async def get_me(
    current_user: TokenData = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Get current authenticated user details."""
    repo = UserRepository(db)
    user = await repo.get_by_id(current_user.user_id)
    if not user:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")
    return user


@router.post("/api-key/rotate", response_model=UserResponse)
async def rotate_api_key(
    current_user: TokenData = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Generate a new API key for the current user."""
    repo = UserRepository(db)
    user = await repo.update(current_user.user_id, api_key=create_api_key())
    logger.info("api_key_rotated", user_id=current_user.user_id)
    return user
