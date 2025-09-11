"""
Billing service for managing credits, transactions, and Stripe integration.
"""

import json
import logging
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from app.database.models.models import (
    CreditBalance,
    Transaction,
    TransactionType,
    UsageRecord,
    UsageType,
    User,
)
from app.database.schemas.schemas import (
    BillingHistory,
)
from app.database.schemas.schemas import Transaction as TransactionSchema
from app.database.schemas.schemas import (
    UserWithBalance,
)
from app.services.usage_tracking_service import UsageTrackingService
from sqlalchemy import desc, func
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)


class BillingService:
    """Service for managing billing, credits, and transaction history."""

    def __init__(self):
        self.usage_service = UsageTrackingService()
        self.logger = logging.getLogger(__name__)

    def get_user_with_balance(
        self, db: Session, user_id: int
    ) -> Optional[UserWithBalance]:
        """
        Get user with their credit balance.

        Args:
            db: Database session
            user_id: User ID

        Returns:
            UserWithBalance object or None if user not found
        """
        user = db.query(User).filter(User.id == user_id).first()
        if not user:
            return None

        balance = self.usage_service.get_or_create_credit_balance(db, user_id)

        # Convert to Pydantic models
        user_dict = {
            "id": user.id,
            "username": user.username,
            "email": user.email,
            "stripe_customer_id": user.stripe_customer_id,
            "is_active": user.is_active,
            "created_at": user.created_at,
            "updated_at": user.updated_at,
            "credit_balance": {
                "id": balance.id,
                "user_id": balance.user_id,
                "balance": balance.balance,
                "last_updated": balance.last_updated,
            },
        }

        return UserWithBalance(**user_dict)

    def get_billing_history(
        self, db: Session, user_id: int, limit: int = 50, days: int = 30
    ) -> BillingHistory:
        """
        Get billing history for a user.

        Args:
            db: Database session
            user_id: User ID
            limit: Maximum number of records to return
            days: Number of days to look back

        Returns:
            BillingHistory object
        """
        cutoff_date = datetime.now() - timedelta(days=days)

        # Get transactions
        transactions = (
            db.query(Transaction)
            .filter(
                Transaction.user_id == user_id, Transaction.created_at >= cutoff_date
            )
            .order_by(desc(Transaction.created_at))
            .limit(limit)
            .all()
        )

        # Get usage records
        usage_records = (
            db.query(UsageRecord)
            .filter(
                UsageRecord.user_id == user_id, UsageRecord.created_at >= cutoff_date
            )
            .order_by(desc(UsageRecord.created_at))
            .limit(limit)
            .all()
        )

        # Calculate totals
        total_spent = (
            db.query(func.sum(Transaction.cost_usd))
            .filter(
                Transaction.user_id == user_id,
                Transaction.transaction_type == TransactionType.CREDIT_PURCHASE,
                Transaction.cost_usd.isnot(None),
            )
            .scalar()
            or 0.0
        )

        total_credits_purchased = (
            db.query(func.sum(Transaction.amount))
            .filter(
                Transaction.user_id == user_id,
                Transaction.transaction_type == TransactionType.CREDIT_PURCHASE,
            )
            .scalar()
            or 0.0
        )

        total_usage_cost = (
            db.query(func.sum(UsageRecord.cost))
            .filter(UsageRecord.user_id == user_id)
            .scalar()
            or 0.0
        )

        return BillingHistory(
            transactions=[TransactionSchema.from_orm(t) for t in transactions],
            usage_records=usage_records,
            total_spent=total_spent,
            total_credits_purchased=total_credits_purchased,
            total_usage_cost=total_usage_cost,
        )

    def calculate_credits_from_usd(self, usd_amount: float) -> float:
        """
        Calculate credits from USD amount.

        Args:
            usd_amount: USD amount

        Returns:
            Credits amount
        """
        return usd_amount / self.usage_service.CREDIT_TO_USD

    def calculate_usd_from_credits(self, credits: float) -> float:
        """
        Calculate USD amount from credits.

        Args:
            credits: Credits amount

        Returns:
            USD amount
        """
        return credits * self.usage_service.CREDIT_TO_USD

    def process_stripe_payment(
        self,
        db: Session,
        user_id: int,
        amount_usd: float,
        stripe_payment_intent_id: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Transaction:
        """
        Process a successful Stripe payment and add credits.

        Args:
            db: Database session
            user_id: User ID
            amount_usd: Payment amount in USD
            stripe_payment_intent_id: Stripe payment intent ID
            metadata: Additional metadata

        Returns:
            Created Transaction record
        """
        credits = self.calculate_credits_from_usd(amount_usd)

        transaction = self.usage_service.add_credits(
            db=db,
            user_id=user_id,
            credits=credits,
            cost_usd=amount_usd,
            stripe_payment_intent_id=stripe_payment_intent_id,
            description=f"Credit purchase via Stripe: ${amount_usd:.2f} = {credits:.2f} credits",
        )

        if metadata:
            transaction.transaction_metadata = json.dumps(metadata)
            db.commit()

        self.logger.info(
            f"Processed Stripe payment for user {user_id}: "
            f"${amount_usd:.2f} = {credits:.2f} credits"
        )

        return transaction

    def get_low_balance_users(self, db: Session, threshold: float = 5.0) -> List[User]:
        """
        Get users with low credit balance.

        Args:
            db: Database session
            threshold: Credit balance threshold

        Returns:
            List of users with low balance
        """
        return (
            db.query(User)
            .join(CreditBalance)
            .filter(CreditBalance.balance <= threshold, User.is_active == True)
            .all()
        )

    def get_monthly_usage_stats(
        self, db: Session, user_id: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Get monthly usage statistics.

        Args:
            db: Database session
            user_id: Optional user ID for user-specific stats

        Returns:
            Dictionary with usage statistics
        """
        current_month_start = datetime.now().replace(
            day=1, hour=0, minute=0, second=0, microsecond=0
        )

        query = db.query(
            func.sum(UsageRecord.amount).label("total_minutes"),
            func.sum(UsageRecord.cost).label("total_cost"),
            func.count(UsageRecord.id).label("total_requests"),
            func.count(func.distinct(UsageRecord.user_id)).label("unique_users"),
        ).filter(UsageRecord.created_at >= current_month_start)

        if user_id:
            query = query.filter(UsageRecord.user_id == user_id)

        result = query.first()

        # Get model usage breakdown
        model_usage = db.query(
            UsageRecord.model_size,
            func.sum(UsageRecord.amount).label("minutes"),
            func.count(UsageRecord.id).label("requests"),
        ).filter(UsageRecord.created_at >= current_month_start)

        if user_id:
            model_usage = model_usage.filter(UsageRecord.user_id == user_id)

        model_usage = model_usage.group_by(UsageRecord.model_size).all()

        return {
            "total_minutes": result.total_minutes or 0.0,
            "total_cost": result.total_cost or 0.0,
            "total_requests": result.total_requests or 0,
            "unique_users": result.unique_users or 0 if not user_id else 1,
            "model_breakdown": [
                {
                    "model_size": usage.model_size,
                    "minutes": usage.minutes,
                    "requests": usage.requests,
                }
                for usage in model_usage
            ],
        }

    def refund_transaction(
        self,
        db: Session,
        user_id: int,
        original_transaction_id: int,
        refund_amount: float,
        reason: str,
    ) -> Transaction:
        """
        Process a refund transaction.

        Args:
            db: Database session
            user_id: User ID
            original_transaction_id: Original transaction ID
            refund_amount: Refund amount in credits
            reason: Refund reason

        Returns:
            Created refund Transaction record
        """
        # Add credits back to user's balance
        balance = self.usage_service.get_or_create_credit_balance(db, user_id)
        balance.balance += refund_amount

        # Create refund transaction
        transaction = Transaction(
            user_id=user_id,
            transaction_type=TransactionType.REFUND,
            amount=refund_amount,
            description=f"Refund: {reason}",
            metadata=json.dumps(
                {"original_transaction_id": original_transaction_id, "reason": reason}
            ),
        )
        db.add(transaction)

        db.commit()
        db.refresh(transaction)

        self.logger.info(
            f"Processed refund for user {user_id}: {refund_amount:.2f} credits, "
            f"reason: {reason}"
        )

        return transaction
