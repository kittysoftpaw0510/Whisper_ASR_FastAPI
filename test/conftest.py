"""
Pytest configuration and shared fixtures for Shobdo.ai tests
"""
import pytest
import asyncio
import tempfile
import os
from typing import Generator, AsyncGenerator
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.main import app
from app.utils.database.database_base import Base, get_db


@pytest.fixture(scope="session")
def event_loop():
    """Create an instance of the default event loop for the test session."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(scope="session")
def test_db():
    """Create a test database."""
    # Use in-memory SQLite for testing
    engine = create_engine("sqlite:///:memory:", echo=False)
    Base.metadata.create_all(bind=engine)
    
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    
    def override_get_db():
        try:
            db = TestingSessionLocal()
            yield db
        finally:
            db.close()
    
    app.dependency_overrides[get_db] = override_get_db
    yield engine
    app.dependency_overrides.clear()


@pytest.fixture
def client(test_db) -> Generator[TestClient, None, None]:
    """Create a test client."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def test_user_credentials():
    """Test user credentials."""
    return {
        "username": "testuser",
        "password": "testpassword",
        "email": "test@example.com"
    }


@pytest.fixture
def auth_headers(client: TestClient, test_user_credentials):
    """Get authentication headers for test requests."""
    # Register user
    client.post("/auth/register", json=test_user_credentials)
    
    # Login and get token
    response = client.post(
        "/auth/token",
        data={
            "username": test_user_credentials["username"],
            "password": test_user_credentials["password"]
        }
    )
    token = response.json()["access_token"]
    
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def sample_audio_file():
    """Create a temporary audio file for testing."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        # Create a minimal WAV file (silence)
        wav_header = b'RIFF\x24\x08\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x44\xac\x00\x00\x88X\x01\x00\x02\x00\x10\x00data\x00\x08\x00\x00'
        silence = b'\x00' * 2048  # 2KB of silence
        f.write(wav_header + silence)
        f.flush()
        
        yield f.name
        
    # Cleanup
    try:
        os.unlink(f.name)
    except FileNotFoundError:
        pass


@pytest.fixture
def api_config():
    """API configuration for tests."""
    return {
        "base_url": "http://localhost:3751",
        "timeout": 30,
        "max_retries": 3
    }