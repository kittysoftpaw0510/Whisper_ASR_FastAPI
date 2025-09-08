from pydantic import BaseModel, EmailStr
from typing import Union, Optional, List
from datetime import datetime
from enum import Enum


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
        orm_mode = True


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
        orm_mode = True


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
    amount: float
    cost: float
    model_size: Optional[str] = None
    file_name: Optional[str] = None
    file_size_bytes: Optional[int] = None
    duration_seconds: Optional[float] = None
    created_at: datetime

    class Config:
        orm_mode = True


# Transaction schemas
class TransactionCreate(BaseModel):
    user_id: int
    transaction_type: TransactionType
    amount: float
    cost_usd: Optional[float] = None
    stripe_payment_intent_id: Optional[str] = None
    stripe_invoice_id: Optional[str] = None
    description: Optional[str] = None
    metadata: Optional[str] = None


class Transaction(BaseModel):
    id: int
    user_id: int
    transaction_type: TransactionType
    amount: float
    cost_usd: Optional[float] = None
    stripe_payment_intent_id: Optional[str] = None
    stripe_invoice_id: Optional[str] = None
    description: Optional[str] = None
    metadata: Optional[str] = None
    created_at: datetime

    class Config:
        orm_mode = True


# Usage and billing summary schemas
class UsageSummary(BaseModel):
    total_minutes: float
    total_cost: float
    total_files: int
    current_month_minutes: float
    current_month_cost: float


class UserWithBalance(User):
    credit_balance: Optional[CreditBalance] = None


class BillingHistory(BaseModel):
    transactions: List[Transaction]
    usage_records: List[UsageRecord]
    total_spent: float
    total_credits_purchased: float
    total_usage_cost: float
