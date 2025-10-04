import logging
from typing import Optional, Dict, Any
from sqlalchemy.orm import Session

import stripe

from app.config.config import settings
from app.utils.conversions import dollars_to_cents, compute_credits
from app.database.models.models import User

logger = logging.getLogger(__name__)


# Configure Stripe
if not settings.STRIPE_SECRET_KEY:
    logger.warning("STRIPE_SECRET_KEY is not set. Stripe calls will fail.")
stripe.api_key = settings.STRIPE_SECRET_KEY


async def persist_checkout_metadata(*, checkout_session_id: str, userid: str, useremail: str) -> None:
    """Persist mapping so you can reconcile webhooks later.
    Replace with your DB/ORM layer. This placeholder logs only.
    """
    logger.info(
        "Persisting checkout metadata: session=%s userid=%s email=%s",
        checkout_session_id, userid, useremail,
    )


async def increment_user_credit(*, userid: str, amount_major: float) -> None:
    """Increment user's credit balance by x, derived from amount."""
    x = compute_credits(amount_major)
    logger.info("Incrementing credit: userid=%s +%s (from amount=%s)", userid, x, amount_major)
    # TODO: Update your database here


def create_or_get_stripe_customer(user: User) -> str:
    """
    Create or get Stripe customer for a user.

    Args:
        user: User object

    Returns:
        Stripe customer ID
    """
    if user.stripe_customer_id:
        try:
            # Verify customer exists
            stripe.Customer.retrieve(user.stripe_customer_id)
            return user.stripe_customer_id
        except stripe.error.InvalidRequestError:
            # Customer doesn't exist, create new one
            pass

    # Create new customer
    customer = stripe.Customer.create(
        email=user.email or f"{user.username}@example.com",
        name=user.username,
        metadata={
            "user_id": str(user.id),
            "username": user.username
        }
    )

    return customer.id


def create_metered_billing_subscription(
    customer_id: str,
    price_id: str,
    metadata: Optional[Dict[str, str]] = None
) -> stripe.Subscription:
    """
    Create a metered billing subscription for usage-based pricing.

    Args:
        customer_id: Stripe customer ID
        price_id: Stripe price ID for metered billing
        metadata: Additional metadata

    Returns:
        Stripe subscription object
    """
    subscription = stripe.Subscription.create(
        customer=customer_id,
        items=[{
            'price': price_id,
        }],
        payment_behavior='default_incomplete',
        payment_settings={'save_default_payment_method': 'on_subscription'},
        expand=['latest_invoice.payment_intent'],
        metadata=metadata or {}
    )

    return subscription


def report_usage_to_stripe(
    subscription_item_id: str,
    quantity: int,
    timestamp: Optional[int] = None,
    action: str = "increment"
) -> stripe.UsageRecord:
    """
    Report usage to Stripe for metered billing.

    Args:
        subscription_item_id: Stripe subscription item ID
        quantity: Usage quantity (e.g., minutes of transcription)
        timestamp: Unix timestamp (defaults to now)
        action: "increment" or "set"

    Returns:
        Stripe usage record
    """
    usage_record = stripe.SubscriptionItem.create_usage_record(
        subscription_item_id,
        quantity=quantity,
        timestamp=timestamp,
        action=action
    )

    return usage_record


def create_metered_price(
    product_id: str,
    currency: str = "usd",
    unit_amount: int = 100,  # $1.00 per unit
    billing_scheme: str = "per_unit",
    usage_type: str = "metered"
) -> stripe.Price:
    """
    Create a metered price for usage-based billing.

    Args:
        product_id: Stripe product ID
        currency: Currency code
        unit_amount: Price per unit in cents
        billing_scheme: "per_unit" or "tiered"
        usage_type: "metered" or "licensed"

    Returns:
        Stripe price object
    """
    price = stripe.Price.create(
        product=product_id,
        currency=currency,
        unit_amount=unit_amount,
        recurring={
            "interval": "month",
            "usage_type": usage_type,
            "aggregate_usage": "sum"
        },
        billing_scheme=billing_scheme
    )

    return price

def create_custom_amount_price(*, currency: str, product_name: str, min_cents: int, max_cents: int) -> stripe.Price:
    product = stripe.Product.create(name=product_name)
    price = stripe.Price.create(
        currency=currency,
        product=product.id,
        custom_unit_amount={"enabled": True, "minimum": min_cents, "maximum": max_cents},
    )
    return price


def create_checkout_session(*,
                            userid: str,
                            useremail: str,
                            currency: str,
                            custom_amount: bool,
                            amount_major: Optional[float],
                            default_amount: float,
                            success_url: str,
                            cancel_url: str,
                            min_amount: Optional[float],
                            max_amount: Optional[float],
                            ) -> stripe.checkout.Session:
    line_items = []
    payment_intent_data = {"metadata": {"userid": userid, "useremail": useremail}}


    if custom_amount:
        min_cents = dollars_to_cents(min_amount or 1.0)
        max_cents = dollars_to_cents(max_amount or 10000.0)
        price = create_custom_amount_price(
            currency=currency,
            product_name="One-time Custom Amount",
            min_cents=min_cents,
            max_cents=max_cents,
        )
        line_items.append({"price": price.id, "quantity": 1})
    else:
        fixed_amount_major = amount_major if (amount_major and not custom_amount) else default_amount
        line_items.append({
            "price_data": {
                "currency": currency,
                "product_data": {"name": "One-time Payment"},
                "unit_amount": dollars_to_cents(fixed_amount_major),
            },
            "quantity": 1,
        })


    session = stripe.checkout.Session.create(
        mode="payment",
        line_items=line_items,
        success_url=success_url + "?session_id={CHECKOUT_SESSION_ID}",
        cancel_url=cancel_url,
        metadata={"userid": userid, "useremail": useremail},
        payment_intent_data=payment_intent_data,
    )
    return session

def extract_invoice_metadata_and_amount(invoice: dict) -> tuple[Optional[str], Optional[str], float]:
    amount_paid_cents = invoice.get("amount_paid") or 0
    amount_paid_major = amount_paid_cents / 100.0
    meta = invoice.get("metadata") or {}
    meta_userid = meta.get("userid")
    meta_useremail = meta.get("useremail") or invoice.get("customer_email")

    # Pull metadata from PaymentIntent as a fallback
    pi_id = invoice.get("payment_intent")
    if pi_id and (not meta_userid or not meta_useremail):
        try:
            pi = stripe.PaymentIntent.retrieve(pi_id)
            pi_meta = getattr(pi, 'metadata', {}) or {}
            meta_userid = meta_userid or pi_meta.get("userid")
            meta_useremail = meta_useremail or pi_meta.get("useremail")
        except Exception: # pragma: no cover - best-effort
            logger.debug("Failed to fetch PaymentIntent %s for metadata", pi_id)

    return meta_userid, meta_useremail, amount_paid_major


