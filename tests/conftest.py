import os
import pytest
from fastapi.testclient import TestClient
from api_shobdo_ai.main import app

@pytest.fixture
def client():
    """Create a test client for the FastAPI app"""
    return TestClient(app)

@pytest.fixture
def test_audio_file():
    """Path to a test audio file"""
    return os.path.join(os.path.dirname(__file__), "data", "sample_sentence.wav")

@pytest.fixture
def test_audio_files():
    """List of test audio files"""
    test_dir = os.path.join(os.path.dirname(__file__), "data")
    return [
        os.path.join(test_dir, f) 
        for f in ["sample_sentence.wav", "dhaka_start.wav", "kachhi.mp3"]
    ]
