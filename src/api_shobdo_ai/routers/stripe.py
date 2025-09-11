"""
Stripe payment processing router.

This module provides endpoints for Stripe payment integration including
payment intent creation and webhook handling for the transcription service.
"""

import logging
from typing import Any, Dict, Optional

import stripe
from app.core.config import settings
from app.database.models.models import User
from app.schemas.stripe import CreatePaymentLinkRequest, CreatePaymentLinkResponse
from app.services.billing_service import BillingService
from app.services.stripe_service import (
    create_checkout_session,
    extract_invoice_metadata_and_amount,
    increment_user_credit,
    persist_checkout_metadata,
)
from app.utils.database import database_init
from fastapi import APIRouter, Depends, Header, HTTPException, Request
from sqlalchemy.orm import Session

router = APIRouter(prefix="/stripe", tags=["payments"])
logger = logging.getLogger(__name__)

# Initialize billing service
billing_service = BillingService()


@router.post("/v1/payment_intent", response_model=CreatePaymentLinkResponse)
async def create_one_time_payment_link(
    body: CreatePaymentLinkRequest,
) -> CreatePaymentLinkResponse:
    """
    Create a one-time payment link for user credit purchase.

    Args:
        body: Payment link creation request containing user info and payment details

    Returns:
        Payment link response with checkout URL and session ID

    Raises:
        HTTPException: If Stripe is not configured or payment creation fails
    """
    if not settings.STRIPE_SECRET_KEY:
        raise HTTPException(
            status_code=500, detail="Stripe is not configured on the server"
        )

    try:
        session = create_checkout_session(
            userid=body.userid,
            useremail=str(body.useremail),
            currency=body.currency,
            custom_amount=body.custom_amount,
            amount_major=body.amount,
            default_amount=body.default_amount,
            success_url=body.success_url,
            cancel_url=body.cancel_url,
            min_amount=body.min_amount,
            max_amount=body.max_amount,
        )

        await persist_checkout_metadata(
            checkout_session_id=session.id,
            userid=body.userid,
            useremail=str(body.useremail),
        )

        return CreatePaymentLinkResponse(
            url=session.url, checkout_session_id=session.id
        )

    except stripe.error.StripeError as e:
        logger.exception(
            "Stripe error creating checkout session: %s",
            getattr(e, "user_message", str(e)),
        )
        raise HTTPException(status_code=502, detail=getattr(e, "user_message", str(e)))
    except Exception:
        logger.exception("Unexpected error creating checkout session")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.post("/webhook/stripe")
async def stripe_webhook(
    request: Request,
    stripe_signature: Optional[str] = Header(None, alias="Stripe-Signature"),
) -> Dict[str, bool]:
    """
    Handle Stripe webhook events for payment processing.

    Args:
        request: FastAPI request object containing webhook payload
        stripe_signature: Stripe signature header for webhook verification

    Returns:
        Dictionary indicating webhook was received

    Raises:
        HTTPException: If webhook secret not configured, payload invalid, or processing fails
    """
    if not settings.STRIPE_WEBHOOK_SECRET:
        raise HTTPException(status_code=500, detail="Webhook secret not configured")

    payload = await request.body()

    try:
        event = stripe.Webhook.construct_event(
            payload=payload,
            sig_header=stripe_signature,
            secret=settings.STRIPE_WEBHOOK_SECRET,
        )
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid payload")
    except stripe.error.SignatureVerificationError:
        raise HTTPException(status_code=400, detail="Invalid signature")

    try:
        event_type: str = event["type"]
        obj: Dict[str, Any] = event["data"]["object"]

        if event_type == "invoice.paid":
            await handle_invoice_paid(obj)
            return {"received": True}
        elif event_type == "payment_intent.succeeded":
            await handle_payment_intent_succeeded(obj)
            return {"received": True}
        elif event_type in ("invoice.payment_failed", "invoice.failed"):
            await handle_payment_failed(obj, event_type)
            return {"received": True}
        elif event_type == "customer.subscription.created":
            await handle_subscription_created(obj)
            return {"received": True}
        elif event_type == "customer.subscription.updated":
            await handle_subscription_updated(obj)
            return {"received": True}

        # Ignore other event types
        logger.info(f"Ignoring webhook event type: {event_type}")
        return {"received": True}

    except Exception:
        logger.exception("Error handling Stripe webhook")
        raise HTTPException(status_code=500, detail="Webhook handling error")


async def handle_invoice_paid(invoice: Dict[str, Any]) -> None:
    """Handle invoice.paid webhook event."""
    try:
        userid, useremail, amount_paid_major = extract_invoice_metadata_and_amount(
            invoice
        )
        if userid:
            # Use the existing increment_user_credit function for backward compatibility
            await increment_user_credit(userid=userid, amount_major=amount_paid_major)
            logger.info(
                f"Processed invoice payment for user {userid}: ${amount_paid_major:.2f}"
            )
    except Exception as e:
        logger.error(f"Error handling invoice.paid: {e}")


async def handle_payment_intent_succeeded(payment_intent: Dict[str, Any]) -> None:
    """Handle payment_intent.succeeded webhook event."""
    try:
        amount_cents = payment_intent.get("amount", 0)
        amount_usd = amount_cents / 100.0
        metadata = payment_intent.get("metadata", {})
        userid = metadata.get("userid")

        if userid:
            # Create database session
            from app.utils.database.database_init import SessionLocal

            db = SessionLocal()
            try:
                # Process payment and add credits
                billing_service.process_stripe_payment(
                    db=db,
                    user_id=int(userid),
                    amount_usd=amount_usd,
                    stripe_payment_intent_id=payment_intent["id"],
                    metadata={metadata},
                )
                logger.info(
                    f"Processed payment intent for user {userid}: ${amount_usd:.2f}"
                )
            finally:
                db.close()
    except Exception as e:
        logger.error(f"Error handling payment_intent.succeeded: {e}")


async def handle_payment_failed(obj: Dict[str, Any], event_type: str) -> None:
    """Handle payment failure events."""
    try:
        metadata = obj.get("metadata", {})
        userid = metadata.get("userid")
        amount = obj.get("amount_due", 0) / 100.0

        logger.warning(
            f"Payment failed for user {userid}: {event_type}, amount: ${amount:.2f}"
        )

        # TODO: Implement notification system to alert user of payment failure
        # TODO: Consider implementing retry logic or account suspension

    except Exception as e:
        logger.error(f"Error handling payment failure: {e}")


async def handle_subscription_created(subscription: Dict[str, Any]) -> None:
    """Handle customer.subscription.created webhook event."""
    try:
        customer_id = subscription.get("customer")
        metadata = subscription.get("metadata", {})
        userid = metadata.get("userid")

        logger.info(f"Subscription created for customer {customer_id}, user {userid}")

        # TODO: Update user's subscription status in database
        # TODO: Send welcome email or notification

    except Exception as e:
        logger.error(f"Error handling subscription.created: {e}")


async def handle_subscription_updated(subscription: Dict[str, Any]) -> None:
    """Handle customer.subscription.updated webhook event."""
    try:
        customer_id = subscription.get("customer")
        status = subscription.get("status")
        metadata = subscription.get("metadata", {})
        userid = metadata.get("userid")

        logger.info(
            f"Subscription updated for customer {customer_id}, user {userid}, status: {status}"
        )

        # TODO: Update user's subscription status in database
        # TODO: Handle status changes (active, canceled, past_due, etc.)

    except Exception as e:
        logger.error(f"Error handling subscription.updated: {e}")
