import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.orm import Session

from app.utils.database.database_base import Base
from app.utils.security import pwd_context
from app.database.models import models

from dotenv import load_dotenv

load_dotenv()

# Decide which database URL to use
USE_DOCKER = os.getenv("USE_DOCKER", "false").lower() == "true"
SQLALCHEMY_DATABASE_URL = (
    os.getenv("SQLALCHEMY_DATABASE_URL_DOCKER")
    if USE_DOCKER
    else os.getenv("SQLALCHEMY_DATABASE_URL_LOCAL")
)

engine = create_engine(
    SQLALCHEMY_DATABASE_URL,
    pool_pre_ping=True,
    pool_recycle=300,
    pool_size=5,
    max_overflow=10,
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    except Exception as e:
        db.rollback()
        raise
    finally:
        db.close()

def create_tables():
    # Create tables if they do not exist
    Base.metadata.create_all(bind=engine, checkfirst=True)


def insert_default_user(db: Session):
    if not db.query(models.User).first():
        hashed_password = pwd_context.hash("testpassword")
        default_user = models.User(
            username='testuser', 
            hashed_password=hashed_password,
            email='testuser@example.com'  # Add required email field
        )
        db.add(default_user)
        db.commit()
        db.refresh(default_user)
        print("[INFO]: Default user created.")
        return default_user
    
    print("[INFO]: Guess default user already exists. Because the table was created already.")
    return None


def init_db():
    # Check table is exist and if not, create new table automatically.
    create_tables()

    db = SessionLocal()
    try:
        # Insert default user
        insert_default_user(db)
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()

if __name__ == "main":
    init_db()

