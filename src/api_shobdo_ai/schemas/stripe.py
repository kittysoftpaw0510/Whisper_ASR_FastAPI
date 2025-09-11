from typing import Optional

from pydantic import BaseModel, EmailStr, Field, validator

from ..core.config import settings


class CreatePaymentLinkRequest(BaseModel):
    userid: str = Field(..., description="Your internal user id")
    useremail: EmailStr = Field(..., description="User's email")
    amount: Optional[float] = Field(
        None, description="Amount in major currency units (e.g., 12.34 for USD)"
    )
    custom_amount: bool = Field(
        False,
        description=(
            "If true, payer can enter an amount. If false, uses 'amount' or default_amount."
        ),
    )
    default_amount: float = Field(
        10.0,
        description="Default amount (major units) used when 'amount' is not provided",
    )
    currency: str = Field(
        settings.PAYMENT_CURRENCY, description="ISO currency code (e.g., 'usd')"
    )
    success_url: str = Field("https://example.com/success")
    cancel_url: str = Field("https://example.com/cancel")
    min_amount: Optional[float] = Field(
        1.0, description="Minimum when custom_amount=True"
    )
    max_amount: Optional[float] = Field(
        10000.0, description="Maximum when custom_amount=True"
    )

    @validator("currency")
    def _lower(cls, v: str) -> str:  # noqa: N805
        return v.lower()

    @validator("amount", "default_amount", "min_amount", "max_amount")
    def _positive(cls, v):  # noqa: N805
        if v is None:
            return v
        if v <= 0:
            raise ValueError("amount values must be positive")
        return v


class CreatePaymentLinkResponse(BaseModel):
    url: str
    checkout_session_id: str
