import json
from datetime import datetime
from enum import Enum
from typing import List, Optional, Union

from pydantic import BaseModel, EmailStr, field_validator


class TransactionType(str, Enum):
    CREDIT_PURCHASE = "credit_purchase"
    USAGE_DEDUCTION = "usage_deduction"
    REFUND = "refund"
    BONUS = "bonus"


class UsageType(str, Enum):
    TRANSCRIPTION = "transcription"


# Authentication schemas
class Token(BaseModel):
    access_token: str
    token_type: str


class TokenData(BaseModel):
    username: Union[str, None] = None


# User schemas
class UserCreate(BaseModel):
    username: str
    password: str
    email: Optional[EmailStr] = None


class UserUpdate(BaseModel):
    email: Optional[EmailStr] = None
    is_active: Optional[bool] = None


class User(BaseModel):
    id: int
    username: str
    email: Optional[str] = None
    stripe_customer_id: Optional[str] = None
    is_active: bool
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


# Credit Balance schemas
class CreditBalanceCreate(BaseModel):
    user_id: int
    balance: float = 0.0


class CreditBalance(BaseModel):
    id: int
    user_id: int
    balance: float
    last_updated: datetime

    class Config:
        from_attributes = True


# Usage Record schemas
class UsageRecordCreate(BaseModel):
    user_id: int
    usage_type: UsageType
    amount: float
    cost: float
    model_size: Optional[str] = None
    file_name: Optional[str] = None
    file_size_bytes: Optional[int] = None
    duration_seconds: Optional[float] = None


class UsageRecord(BaseModel):
    id: int
    user_id: int
    usage_type: UsageType
    amount: float  # Minutes of audio transcribed
    cost: float
    model_size: Optional[str] = None
    file_name: Optional[str] = None
    file_size_bytes: Optional[int] = None
    duration_seconds: Optional[float] = None
    created_at: datetime

    class Config:
        from_attributes = True


# Transaction schemas
class TransactionCreate(BaseModel):
    user_id: int
    transaction_type: TransactionType
    amount: float
    cost_usd: Optional[float] = None
    stripe_payment_intent_id: Optional[str] = None
    stripe_invoice_id: Optional[str] = None
    description: Optional[str] = None
    transaction_metadata: Optional[str] = None


class Transaction(BaseModel):
    id: int
    user_id: int
    transaction_type: TransactionType
    amount: float
    cost_usd: Optional[float] = None
    stripe_payment_intent_id: Optional[str] = None
    stripe_invoice_id: Optional[str] = None
    description: Optional[str] = None
    transaction_metadata: Optional[dict] = None
    created_at: datetime

    class Config:
        from_attributes = True

    @field_validator("transaction_metadata", mode="before")
    @classmethod
    def parse_transaction_metadata(cls, v):
        """Parse JSON string to dict if needed."""
        if v is None:
            return v
        if isinstance(v, str):
            try:
                return json.loads(v)
            except (json.JSONDecodeError, ValueError):
                # If it's not valid JSON, return None or the original string
                return None
        return v


# Usage and billing summary schemas
class UsageSummary(BaseModel):
    total_minutes: float
    total_cost: float
    total_files: int
    current_month_minutes: float
    current_month_cost: float

    class Config:
        from_attributes = True


class UserWithBalance(BaseModel):
    id: int
    username: str
    email: Optional[str] = None
    credit_balance: float
    is_active: bool
    created_at: datetime

    class Config:
        from_attributes = True


class BillingHistory(BaseModel):
    transactions: List[Transaction]
    usage_records: List[UsageRecord]
    total_spent: float
    total_credits_purchased: float
    total_usage_cost: float

    class Config:
        from_attributes = True
