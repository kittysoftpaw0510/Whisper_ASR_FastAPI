"""
Database migration script for billing and usage tracking tables.
"""

import logging
from sqlalchemy.orm import Session
from app.utils.database.database_init import engine, SessionLocal
from app.database.models.models import Base, User, CreditBalance
from app.utils.security import pwd_context

logger = logging.getLogger(__name__)


def create_billing_tables():
    """Create all billing-related tables."""
    try:
        # Create all tables defined in models
        Base.metadata.create_all(bind=engine, checkfirst=True)
        logger.info("Successfully created billing tables")
        return True
    except Exception as e:
        logger.error(f"Error creating billing tables: {e}")
        return False


def migrate_existing_users():
    """Create credit balance records for existing users."""
    db = SessionLocal()
    try:
        # Get all users without credit balance
        users_without_balance = db.query(User).outerjoin(CreditBalance).filter(
            CreditBalance.user_id.is_(None)
        ).all()
        
        created_count = 0
        for user in users_without_balance:
            # Create credit balance with 10 free credits for existing users
            credit_balance = CreditBalance(
                user_id=user.id,
                balance=10.0  # Give 10 free credits to existing users
            )
            db.add(credit_balance)
            created_count += 1
        
        db.commit()
        logger.info(f"Created credit balance for {created_count} existing users")
        return created_count
        
    except Exception as e:
        db.rollback()
        logger.error(f"Error migrating existing users: {e}")
        return 0
    finally:
        db.close()


def add_email_to_existing_users():
    """Add email field to existing users if not present."""
    db = SessionLocal()
    try:
        # Update users without email
        users_without_email = db.query(User).filter(User.email.is_(None)).all()
        
        updated_count = 0
        for user in users_without_email:
            # Set a default email based on username
            user.email = f"{user.username}@example.com"
            updated_count += 1
        
        db.commit()
        logger.info(f"Added email to {updated_count} existing users")
        return updated_count
        
    except Exception as e:
        db.rollback()
        logger.error(f"Error adding email to existing users: {e}")
        return 0
    finally:
        db.close()


def run_migration():
    """Run the complete migration process."""
    logger.info("Starting billing system migration...")
    
    # Step 1: Create tables
    if not create_billing_tables():
        logger.error("Failed to create billing tables")
        return False
    
    # Step 2: Add email to existing users
    email_count = add_email_to_existing_users()
    logger.info(f"Updated {email_count} users with email addresses")
    
    # Step 3: Create credit balances for existing users
    balance_count = migrate_existing_users()
    logger.info(f"Created credit balances for {balance_count} users")
    
    logger.info("Billing system migration completed successfully!")
    return True


if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Run migration
    success = run_migration()
    if success:
        print("✅ Migration completed successfully!")
    else:
        print("❌ Migration failed!")
        exit(1)
