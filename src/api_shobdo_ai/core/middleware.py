"""
Middleware configuration for the FastAPI application.
"""

from app.core.config import settings
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address
from starlette.responses import JSONResponse


def setup_cors_middleware(app: FastAPI) -> None:
    """
    Configure CORS middleware for the FastAPI application.

    Args:
        app: FastAPI application instance
    """
    app.add_middleware(
        CORSMiddleware,
        allow_origins=(
            settings.CORS_ALLOW_ORIGINS.split(",")
            if settings.CORS_ALLOW_ORIGINS != "*"
            else ["*"]
        ),
        allow_credentials=settings.CORS_ALLOW_CREDENTIALS,
        allow_methods=(
            settings.CORS_ALLOW_METHODS.split(",")
            if settings.CORS_ALLOW_METHODS != "*"
            else ["*"]
        ),
        allow_headers=(
            settings.CORS_ALLOW_HEADERS.split(",")
            if settings.CORS_ALLOW_HEADERS != "*"
            else ["*"]
        ),
    )


def setup_rate_limiting(app: FastAPI) -> Limiter:
    """
    Configure rate limiting middleware for the FastAPI application.

    Args:
        app: FastAPI application instance

    Returns:
        Limiter instance for use in route decorators
    """
    limiter = Limiter(key_func=get_remote_address)
    app.state.limiter = limiter

    app.add_exception_handler(
        RateLimitExceeded,
        lambda request, exc: JSONResponse(
            status_code=429,
            content={"detail": "Rate limit exceeded", "retry_after": exc.retry_after},
        ),
    )

    app.add_middleware(SlowAPIMiddleware)
    return limiter


def setup_trusted_host_middleware(app: FastAPI) -> None:
    """
    Configure trusted host middleware for the FastAPI application.

    Args:
        app: FastAPI application instance
    """
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=["*"],  # Configure this based on your deployment needs
    )


def setup_global_exception_handler(app: FastAPI) -> None:
    """
    Configure global exception handler for the FastAPI application.

    Args:
        app: FastAPI application instance
    """

    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        """
        Global exception handler for unhandled exceptions.

        Args:
            request: The request that caused the exception
            exc: The exception that was raised

        Returns:
            JSON response with error details
        """
        # Log the exception here if needed
        return JSONResponse(
            status_code=500, content={"detail": "Internal server error"}
        )


def setup_all_middleware(app: FastAPI) -> Limiter:
    """
    Setup all middleware for the FastAPI application.

    Args:
        app: FastAPI application instance

    Returns:
        Limiter instance for use in route decorators
    """
    setup_cors_middleware(app)
    limiter = setup_rate_limiting(app)
    setup_trusted_host_middleware(app)
    setup_global_exception_handler(app)

    return limiter
