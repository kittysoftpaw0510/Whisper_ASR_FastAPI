"""
Usage tracking service for monitoring API usage and managing billing credits.
"""

import json
import logging
import io
from typing import Optional, Dict, Any
from datetime import datetime, timedelta
from sqlalchemy.orm import Session
from sqlalchemy import func

from app.database.models.models import (
    User, CreditBalance, UsageRecord, Transaction, 
    TransactionType, UsageType
)
from app.database.schemas.schemas import (
    UsageRecordCreate, TransactionCreate, UsageSummary
)

logger = logging.getLogger(__name__)


class UsageTrackingService:
    """Service for tracking API usage and managing billing credits."""
    
    # Pricing configuration (credits per minute)
    PRICING = {
        "tiny": 0.1,      # 0.1 credits per minute
        "small": 0.2,     # 0.2 credits per minute  
        "medium": 0.5,    # 0.5 credits per minute
        "large": 1.0,     # 1.0 credits per minute
        "large-v2": 1.2,  # 1.2 credits per minute
    }
    
    # Credit to USD conversion (1 credit = $0.01)
    CREDIT_TO_USD = 0.01
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def get_or_create_credit_balance(self, db: Session, user_id: int) -> CreditBalance:
        """
        Get or create credit balance for a user.
        
        Args:
            db: Database session
            user_id: User ID
            
        Returns:
            CreditBalance object
        """
        balance = db.query(CreditBalance).filter(CreditBalance.user_id == user_id).first()
        if not balance:
            balance = CreditBalance(user_id=user_id, balance=0.0)
            db.add(balance)
            db.commit()
            db.refresh(balance)
        return balance
    
    def check_sufficient_credits(self, db: Session, user_id: int, required_credits: float) -> bool:
        """
        Check if user has sufficient credits for the operation.
        
        Args:
            db: Database session
            user_id: User ID
            required_credits: Required credits amount
            
        Returns:
            True if user has sufficient credits, False otherwise
        """
        balance = self.get_or_create_credit_balance(db, user_id)
        return balance.balance >= required_credits
    
    def calculate_cost(self, model_size: str, duration_minutes: float) -> float:
        """
        Calculate cost in credits for transcription.
        
        Args:
            model_size: Whisper model size
            duration_minutes: Audio duration in minutes
            
        Returns:
            Cost in credits
        """
        rate = self.PRICING.get(model_size, self.PRICING["medium"])
        return duration_minutes * rate
    
    def estimate_duration_from_file_size(self, file_size_bytes: int) -> float:
        """
        Estimate audio duration from file size (rough approximation).
        
        Args:
            file_size_bytes: File size in bytes
            
        Returns:
            Estimated duration in minutes
        """
        # Rough estimation: 1MB ≈ 1 minute of audio (varies by quality)
        mb_size = file_size_bytes / (1024 * 1024)
        return max(0.1, mb_size)  # Minimum 0.1 minutes
    
    def estimate_duration_actual(self, audio_data: bytes) -> float:
        """
        Estimate audio duration from actual audio data.
        
        Args:
            audio_data: Audio data in bytes
            
        Returns:
            Estimated duration in minutes
        """
        from pedalboard.io import AudioFile
        with AudioFile(io.BytesIO(audio_data)) as f:
            duration_seconds = f.frames / f.samplerate
            duration_minutes = duration_seconds / 60.0
            return max(0.1, duration_minutes)  # Minimum 0.1 minutes
    
    def record_usage(
        self, 
        db: Session, 
        user_id: int, 
        model_size: str,
        duration_minutes: float,
        file_name: Optional[str] = None,
        file_size_bytes: Optional[int] = None,
        duration_seconds: Optional[float] = None
    ) -> UsageRecord:
        """
        Record usage and deduct credits.
        
        Args:
            db: Database session
            user_id: User ID
            model_size: Whisper model size used
            duration_minutes: Audio duration in minutes
            file_name: Original file name
            file_size_bytes: File size in bytes
            duration_seconds: Actual audio duration in seconds
            
        Returns:
            Created UsageRecord
            
        Raises:
            ValueError: If insufficient credits
        """
        cost = self.calculate_cost(model_size, duration_minutes)
        
        # Check sufficient credits
        if not self.check_sufficient_credits(db, user_id, cost):
            raise ValueError(f"Insufficient credits. Required: {cost:.2f}")
        
        # Deduct credits
        balance = self.get_or_create_credit_balance(db, user_id)
        balance.balance -= cost
        
        # Record usage
        usage_record = UsageRecord(
            user_id=user_id,
            usage_type=UsageType.TRANSCRIPTION,
            amount=duration_minutes,
            cost=cost,
            model_size=model_size,
            file_name=file_name,
            file_size_bytes=file_size_bytes,
            duration_seconds=duration_seconds
        )
        db.add(usage_record)
        
        # Record transaction
        transaction = Transaction(
            user_id=user_id,
            transaction_type=TransactionType.USAGE_DEDUCTION,
            amount=-cost,  # Negative for deduction
            description=f"Transcription using {model_size} model ({duration_minutes:.2f} minutes)",
            transaction_metadata=json.dumps({  # Changed from 'metadata'
                "model_size": model_size,
                "duration_minutes": duration_minutes,
                "file_name": file_name
            })
        )
        db.add(transaction)
        
        db.commit()
        db.refresh(usage_record)
        
        self.logger.info(
            f"Recorded usage for user {user_id}: {duration_minutes:.2f} minutes, "
            f"cost: {cost:.2f} credits, remaining balance: {balance.balance:.2f}"
        )
        
        return usage_record
    
    def add_credits(
        self, 
        db: Session, 
        user_id: int, 
        credits: float, 
        cost_usd: Optional[float] = None,
        stripe_payment_intent_id: Optional[str] = None,
        description: Optional[str] = None
    ) -> Transaction:
        """
        Add credits to user's balance.
        
        Args:
            db: Database session
            user_id: User ID
            credits: Credits to add
            cost_usd: USD cost of the credits
            stripe_payment_intent_id: Stripe payment intent ID
            description: Transaction description
            
        Returns:
            Created Transaction record
        """
        balance = self.get_or_create_credit_balance(db, user_id)
        balance.balance += credits
        
        transaction = Transaction(
            user_id=user_id,
            transaction_type=TransactionType.CREDIT_PURCHASE,
            amount=credits,
            cost_usd=cost_usd,
            stripe_payment_intent_id=stripe_payment_intent_id,
            description=description or f"Credit purchase: {credits:.2f} credits"
        )
        db.add(transaction)
        
        db.commit()
        db.refresh(transaction)
        
        self.logger.info(
            f"Added {credits:.2f} credits to user {user_id}, "
            f"new balance: {balance.balance:.2f}"
        )
        
        return transaction
    
    def get_user_balance(self, db: Session, user_id: int) -> float:
        """
        Get user's current credit balance.
        
        Args:
            db: Database session
            user_id: User ID
            
        Returns:
            Current credit balance
        """
        balance = self.get_or_create_credit_balance(db, user_id)
        return balance.balance
    
    def get_usage_summary(self, db: Session, user_id: int) -> UsageSummary:
        """
        Get usage summary for a user.
        
        Args:
            db: Database session
            user_id: User ID
            
        Returns:
            UsageSummary object
        """
        # Total usage
        total_usage = db.query(
            func.sum(UsageRecord.amount).label('total_minutes'),
            func.sum(UsageRecord.cost).label('total_cost'),
            func.count(UsageRecord.id).label('total_files')
        ).filter(UsageRecord.user_id == user_id).first()
        
        # Current month usage
        current_month_start = datetime.now().replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        current_month_usage = db.query(
            func.sum(UsageRecord.amount).label('month_minutes'),
            func.sum(UsageRecord.cost).label('month_cost')
        ).filter(
            UsageRecord.user_id == user_id,
            UsageRecord.created_at >= current_month_start
        ).first()
        
        return UsageSummary(
            total_minutes=total_usage.total_minutes or 0.0,
            total_cost=total_usage.total_cost or 0.0,
            total_files=total_usage.total_files or 0,
            current_month_minutes=current_month_usage.month_minutes or 0.0,
            current_month_cost=current_month_usage.month_cost or 0.0
        )

