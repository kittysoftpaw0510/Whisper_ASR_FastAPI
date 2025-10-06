"""
Audio transcription router for Whisper model endpoints.

This module provides endpoints for audio transcription using Whisper models
with support for different model sizes and languages.
"""

import logging
from typing import Optional, Dict, Any
from fastapi import APIRouter, UploadFile, HTTPException, Depends
from fastapi import status as http_status
from sqlalchemy.orm import Session

from app.services.transcription_service import TranscriptionService
from app.services.usage_tracking_service import UsageTrackingService
from app.utils.database import database_init
from app.core.dependencies import get_current_user
from app.database.models.models import User

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/whisper", tags=["whisper"])

# Services
transcription_service = TranscriptionService()
usage_service = UsageTrackingService()

# Config
TIME_ESTIMATE_BY_ACTUAL_DURATION = True

@router.get("/status")
async def status() -> Dict[str, Any]:
    """
    Check API health, loaded models, and batching info.

    Returns:
        Dictionary containing status information and transcription service details
    """
    return {
        "status": "ok",
        **transcription_service.get_status(),
    }

@router.post("/transcribe")
async def transcribe(
    file: UploadFile,
    model_size: str = "tiny",
    language: Optional[str] = None,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(database_init.get_db)
) -> Dict[str, Any]:
    """
    Transcribe audio file using Whisper model with usage tracking.

    Args:
        file: Audio file to transcribe (supported formats: wav, mp3, m4a, etc.)
        model_size: Whisper model size to use (tiny, small, medium, large, large-v2)
        language: Optional language code for transcription (e.g., 'en', 'es', 'fr')
        current_user: Current authenticated user
        db: Database session

    Returns:
        Dictionary containing transcription result with success status, text, and usage info

    Raises:
        HTTPException: If transcription fails, model_size is invalid, or insufficient credits
    """
    # Get file info for usage tracking
    file_content = await file.read()
    file_size_bytes = len(file_content)

    # Estimate duration for cost calculation
    if (TIME_ESTIMATE_BY_ACTUAL_DURATION):
        estimated_duration_minutes = usage_service.estimate_duration_actual(file_content)
    else :
        estimated_duration_minutes = usage_service.estimate_duration_from_file_size(file_size_bytes)

    # Check if user has sufficient credits
    required_credits = usage_service.calculate_cost(model_size, estimated_duration_minutes)
    if not usage_service.check_sufficient_credits(db, current_user.id, required_credits):
        current_balance = usage_service.get_user_balance(db, current_user.id)
        raise HTTPException(
            status_code=402,  # Payment Required
            detail=f"Insufficient credits. Required: {required_credits:.2f}, Available: {current_balance:.2f}"
        )

    # Reset file pointer for transcription service
    await file.seek(0)

    # Perform transcription (preserving original logic)
    result = await transcription_service.transcribe(file, model_size, language)

    if not result.get("success", False):
        code = http_status.HTTP_500_INTERNAL_SERVER_ERROR
        raise HTTPException(
            status_code=code,
            detail=result.get("error") or "Transcription failed"
        )

    # Record usage after successful transcription
    try:
        usage_record = usage_service.record_usage(
            db=db,
            user_id=current_user.id,
            model_size=model_size,
            duration_minutes=estimated_duration_minutes,
            file_name=file.filename,
            file_size_bytes=file_size_bytes,
            duration_seconds=None  # Could be extracted from audio if needed
        )

        # Add usage info to response
        result["usage"] = {
            "credits_used": usage_record.cost,
            "duration_minutes": usage_record.amount,
            "remaining_balance": usage_service.get_user_balance(db, current_user.id)
        }

    except ValueError as e:
        # This shouldn't happen since we checked credits above, but just in case
        raise HTTPException(
            status_code=402,
            detail=str(e)
        )
    except Exception as e:
        # Log the error but don't fail the transcription
        logger.error(f"Failed to record usage for user {current_user.id}: {e}")
        result["usage"] = {
            "error": "Failed to record usage",
            "credits_used": required_credits,
            "duration_minutes": estimated_duration_minutes
        }

    return result


@router.get("/usage")
async def get_usage_info(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(database_init.get_db)
) -> Dict[str, Any]:
    """
    Get user's usage information and credit balance.

    Args:
        current_user: Current authenticated user
        db: Database session

    Returns:
        Dictionary containing usage summary and credit balance
    """
    balance = usage_service.get_user_balance(db, current_user.id)
    usage_summary = usage_service.get_usage_summary(db, current_user.id)

    return {
        "user_id": current_user.id,
        "username": current_user.username,
        "credit_balance": balance,
        "usage_summary": {
            "total_minutes": usage_summary.total_minutes,
            "total_cost": usage_summary.total_cost,
            "total_files": usage_summary.total_files,
            "current_month_minutes": usage_summary.current_month_minutes,
            "current_month_cost": usage_summary.current_month_cost
        },
        "pricing": usage_service.PRICING
    }