"""
Custom exception classes for the FastAPI application.
"""

from typing import Any, Dict, Optional


class BaseAPIException(Exception):
    """
    Base exception class for API-related errors.
    """

    def __init__(
        self,
        message: str,
        status_code: int = 500,
        details: Optional[Dict[str, Any]] = None,
    ):
        self.message = message
        self.status_code = status_code
        self.details = details or {}
        super().__init__(self.message)


class AuthenticationError(BaseAPIException):
    """
    Exception raised for authentication-related errors.
    """

    def __init__(
        self,
        message: str = "Authentication failed",
        details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(message, status_code=401, details=details)


class AuthorizationError(BaseAPIException):
    """
    Exception raised for authorization-related errors.
    """

    def __init__(
        self, message: str = "Access denied", details: Optional[Dict[str, Any]] = None
    ):
        super().__init__(message, status_code=403, details=details)


class ValidationError(BaseAPIException):
    """
    Exception raised for validation errors.
    """

    def __init__(
        self,
        message: str = "Validation failed",
        details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(message, status_code=422, details=details)


class NotFoundError(BaseAPIException):
    """
    Exception raised when a resource is not found.
    """

    def __init__(
        self,
        message: str = "Resource not found",
        details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(message, status_code=404, details=details)


class TranscriptionError(BaseAPIException):
    """
    Exception raised for transcription service errors.
    """

    def __init__(
        self,
        message: str = "Transcription failed",
        details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(message, status_code=500, details=details)


class StripeError(BaseAPIException):
    """
    Exception raised for Stripe-related errors.
    """

    def __init__(
        self,
        message: str = "Payment processing failed",
        details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(message, status_code=500, details=details)


class ConfigurationError(BaseAPIException):
    """
    Exception raised for configuration-related errors.
    """

    def __init__(
        self,
        message: str = "Configuration error",
        details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(message, status_code=500, details=details)
