"""
Main FastAPI application module.

This module sets up the FastAPI application with all necessary middleware,
routers, and configuration for the audio transcription service with Stripe integration.
"""

from fastapi import Depends, FastAPI, Request
from slowapi import Limiter

from app.core.config import settings
from app.core.middleware import setup_all_middleware
from app.core.dependencies import get_current_user
from app.routers import auth, transcribe, stripe, billing

# Create FastAPI application instance
app = FastAPI(
    title=settings.API_TITLE,
    description=settings.API_DESCRIPTION,
    version=settings.API_VERSION,
    contact={
        "name": settings.CONTACT_NAME,
        "email": settings.CONTACT_EMAIL,
    },
)

# Setup all middleware
limiter: Limiter = setup_all_middleware(app)


@app.get("/", tags=["health"])
@limiter.limit(settings.RATE_LIMIT)
def read_root(request: Request) -> dict[str, str]:
    """
    Root endpoint returning welcome message.

    Args:
        request: FastAPI request object (required for rate limiting)

    Returns:
        Welcome message dictionary
    """
    return {"message": "Welcome to the FastAPI application!"}


# Include routers
app.include_router(auth.router)
app.include_router(transcribe.router, dependencies=[Depends(get_current_user)])
app.include_router(billing.router, dependencies=[Depends(get_current_user)])
app.include_router(stripe.router)

