"""
Billing and usage tracking router for user account management.
"""

from typing import Any, Dict, List, Optional

from app.core.dependencies import get_current_user
from app.database.models.models import User
from app.database.schemas.schemas import (
    BillingHistory,
    Transaction,
    UsageRecord,
    UsageSummary,
    UserWithBalance,
)
from app.services.billing_service import BillingService
from app.services.usage_tracking_service import UsageTrackingService
from app.utils.database import database_init
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

router = APIRouter(prefix="/billing", tags=["billing"])

# Initialize services
billing_service = BillingService()
usage_service = UsageTrackingService()


@router.get("/balance")
async def get_credit_balance(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(database_init.get_db),
) -> Dict[str, Any]:
    """
    Get user's current credit balance.

    Args:
        current_user: Current authenticated user
        db: Database session

    Returns:
        Dictionary containing credit balance information
    """
    balance = usage_service.get_user_balance(db, current_user.id)

    return {
        "user_id": current_user.id,
        "username": current_user.username,
        "credit_balance": balance,
        "balance_usd": billing_service.calculate_usd_from_credits(balance),
    }


@router.get("/usage/summary")
async def get_usage_summary(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(database_init.get_db),
) -> UsageSummary:
    """
    Get user's usage summary.

    Args:
        current_user: Current authenticated user
        db: Database session

    Returns:
        UsageSummary object with usage statistics
    """
    return usage_service.get_usage_summary(db, current_user.id)


@router.get("/usage/records")
async def get_usage_records(
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(database_init.get_db),
) -> Dict[str, Any]:
    """
    Get user's usage records with pagination.

    Args:
        limit: Maximum number of records to return
        offset: Number of records to skip
        current_user: Current authenticated user
        db: Database session

    Returns:
        Dictionary containing usage records and pagination info
    """
    from app.database.models.models import UsageRecord
    from app.database.schemas.schemas import UsageRecord as UsageRecordSchema
    from sqlalchemy import desc

    # Get total count
    total = db.query(UsageRecord).filter(UsageRecord.user_id == current_user.id).count()

    # Get records with pagination
    records = (
        db.query(UsageRecord)
        .filter(UsageRecord.user_id == current_user.id)
        .order_by(desc(UsageRecord.created_at))
        .offset(offset)
        .limit(limit)
        .all()
    )

    # Convert to Pydantic schemas
    record_schemas = [UsageRecordSchema.from_orm(r) for r in records]

    return {
        "records": record_schemas,
        "total": total,
        "limit": limit,
        "offset": offset,
        "has_more": offset + limit < total,
    }


@router.get("/history")
async def get_billing_history(
    days: int = Query(30, ge=1, le=365),
    limit: int = Query(50, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(database_init.get_db),
) -> BillingHistory:
    """
    Get user's billing history.

    Args:
        days: Number of days to look back
        limit: Maximum number of records to return
        current_user: Current authenticated user
        db: Database session

    Returns:
        BillingHistory object with transactions and usage records
    """
    return billing_service.get_billing_history(db, current_user.id, limit, days)


@router.get("/transactions")
async def get_transactions(
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(database_init.get_db),
) -> Dict[str, Any]:
    """
    Get user's transaction history with pagination.

    Args:
        limit: Maximum number of transactions to return
        offset: Number of transactions to skip
        current_user: Current authenticated user
        db: Database session

    Returns:
        Dictionary containing transactions and pagination info
    """
    from app.database.models.models import Transaction
    from app.database.schemas.schemas import Transaction as TransactionSchema
    from sqlalchemy import desc

    # Get total count
    total = db.query(Transaction).filter(Transaction.user_id == current_user.id).count()

    # Get transactions with pagination
    transactions = (
        db.query(Transaction)
        .filter(Transaction.user_id == current_user.id)
        .order_by(desc(Transaction.created_at))
        .offset(offset)
        .limit(limit)
        .all()
    )

    # Convert to Pydantic schemas
    transaction_schemas = [TransactionSchema.from_orm(t) for t in transactions]

    return {
        "transactions": transaction_schemas,
        "total": total,
        "limit": limit,
        "offset": offset,
        "has_more": offset + limit < total,
    }


@router.get("/stats/monthly")
async def get_monthly_stats(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(database_init.get_db),
) -> Dict[str, Any]:
    """
    Get monthly usage statistics for the current user.

    Args:
        current_user: Current authenticated user
        db: Database session

    Returns:
        Dictionary containing monthly usage statistics
    """
    return billing_service.get_monthly_usage_stats(db, current_user.id)


@router.get("/pricing")
async def get_pricing_info() -> Dict[str, Any]:
    """
    Get current pricing information.

    Returns:
        Dictionary containing pricing information
    """
    return {
        "pricing_per_minute": usage_service.PRICING,
        "credit_to_usd": usage_service.CREDIT_TO_USD,
        "description": {
            "tiny": "Fastest, least accurate model",
            "small": "Good balance of speed and accuracy",
            "medium": "Better accuracy, moderate speed",
            "large": "High accuracy, slower processing",
            "large-v2": "Highest accuracy, slowest processing",
        },
    }


@router.post("/credits/estimate")
async def estimate_transcription_cost(
    file_size_mb: float,
    model_size: str = "medium",
    current_user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    """
    Estimate transcription cost for a given file size and model.

    Args:
        file_size_mb: File size in megabytes
        model_size: Whisper model size
        current_user: Current authenticated user

    Returns:
        Dictionary containing cost estimation
    """
    if model_size not in usage_service.PRICING:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid model size. Available: {list(usage_service.PRICING.keys())}",
        )

    # Convert MB to bytes for estimation
    file_size_bytes = int(file_size_mb * 1024 * 1024)
    estimated_duration_minutes = usage_service.estimate_duration_from_file_size(
        file_size_bytes
    )
    estimated_cost = usage_service.calculate_cost(
        model_size, estimated_duration_minutes
    )

    return {
        "file_size_mb": file_size_mb,
        "model_size": model_size,
        "estimated_duration_minutes": estimated_duration_minutes,
        "estimated_cost_credits": estimated_cost,
        "estimated_cost_usd": billing_service.calculate_usd_from_credits(
            estimated_cost
        ),
        "rate_per_minute": usage_service.PRICING[model_size],
    }
