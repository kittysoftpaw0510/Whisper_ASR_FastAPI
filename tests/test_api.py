import pytest
from fastapi import status

def test_auth_token(client):
    """Test authentication token endpoint"""
    response = client.post(
        "/auth/token",
        json={"username": "testuser", "password": "testpassword"}
    )
    assert response.status_code == status.HTTP_200_OK
    assert "access_token" in response.json()
    assert "token_type" in response.json()

def test_whisper_status_unauthorized(client):
    """Test status endpoint without authentication"""
    response = client.get("/whisper/status")
    assert response.status_code == status.HTTP_401_UNAUTHORIZED

def test_whisper_status_authorized(client):
    """Test status endpoint with authentication"""
    # First get token
    auth_response = client.post(
        "/auth/token",
        json={"username": "testuser", "password": "testpassword"}
    )
    token = auth_response.json()["access_token"]
    
    # Then test status endpoint
    response = client.get(
        "/whisper/status",
        headers={"Authorization": f"Bearer {token}"}
    )
    assert response.status_code == status.HTTP_200_OK
