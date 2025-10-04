"""
Integration tests for API endpoints

Tests the full API workflow including authentication, transcription, and billing.
"""

import pytest
import requests
import tempfile
import os
from pathlib import Path


class TestAPIEndpoints:
    """Test full API endpoint functionality"""
    
    @pytest.fixture(autouse=True)
    def setup(self):
        """Setup test configuration"""
        self.base_url = os.getenv("TEST_BASE_URL", "http://localhost:8000")
        self.username = os.getenv("TEST_USERNAME", "testuser")
        self.password = os.getenv("TEST_PASSWORD", "testpassword")
        self.token = None
        
        # Skip tests if no test credentials provided
        if not all([self.username, self.password]):
            pytest.skip("Test credentials not provided")
    
    def test_health_check(self):
        """Test API health check endpoint"""
        response = requests.get(f"{self.base_url}/")
        assert response.status_code == 200
    
    def test_authentication_flow(self):
        """Test complete authentication flow"""
        # Test login
        response = requests.post(
            f"{self.base_url}/auth/token",
            data={"username": self.username, "password": self.password},
            headers={"Content-Type": "application/x-www-form-urlencoded"}
        )
        
        assert response.status_code == 200
        data = response.json()
        assert "access_token" in data
        assert "token_type" in data
        assert data["token_type"] == "bearer"
        
        self.token = data["access_token"]
    
    def test_status_endpoint(self):
        """Test status endpoint"""
        if not self.token:
            self.test_authentication_flow()
        
        headers = {"Authorization": f"Bearer {self.token}"}
        response = requests.get(f"{self.base_url}/whisper/status", headers=headers)
        
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "available_models" in data
        assert isinstance(data["available_models"], list)
    
    def test_balance_endpoint(self):
        """Test balance endpoint"""
        if not self.token:
            self.test_authentication_flow()
        
        headers = {"Authorization": f"Bearer {self.token}"}
        response = requests.get(f"{self.base_url}/billing/balance", headers=headers)
        
        assert response.status_code == 200
        data = response.json()
        assert "balance" in data
        assert isinstance(data["balance"], (int, float))
    
    def test_transcription_endpoint(self):
        """Test transcription endpoint with sample audio"""
        if not self.token:
            self.test_authentication_flow()
        
        # Create a minimal WAV file for testing
        audio_data = self._create_test_audio()
        
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            temp_file.write(audio_data)
            temp_file_path = temp_file.name
        
        try:
            headers = {"Authorization": f"Bearer {self.token}"}
            
            with open(temp_file_path, 'rb') as audio_file:
                files = {'file': audio_file}
                data = {
                    'model': 'tiny',  # Use fastest model for testing
                    'language': 'auto'
                }
                
                response = requests.post(
                    f"{self.base_url}/whisper/transcribe",
                    files=files,
                    data=data,
                    headers=headers,
                    timeout=60
                )
            
            # Should succeed or fail gracefully
            if response.status_code == 200:
                result = response.json()
                assert "text" in result
                assert "language" in result
                assert "duration" in result
            else:
                # If it fails, it should be a known error
                assert response.status_code in [400, 402, 413, 415, 422]
                
        finally:
            os.unlink(temp_file_path)
    
    def test_invalid_authentication(self):
        """Test authentication with invalid credentials"""
        response = requests.post(
            f"{self.base_url}/auth/token",
            data={"username": "invalid", "password": "invalid"},
            headers={"Content-Type": "application/x-www-form-urlencoded"}
        )
        
        assert response.status_code == 401
    
    def test_unauthorized_access(self):
        """Test accessing protected endpoints without token"""
        # Test status endpoint without auth
        response = requests.get(f"{self.base_url}/whisper/status")
        assert response.status_code == 401
        
        # Test balance endpoint without auth
        response = requests.get(f"{self.base_url}/billing/balance")
        assert response.status_code == 401
        
        # Test transcription endpoint without auth
        response = requests.post(f"{self.base_url}/whisper/transcribe")
        assert response.status_code == 401
    
    def test_invalid_token(self):
        """Test accessing endpoints with invalid token"""
        headers = {"Authorization": "Bearer invalid_token"}
        
        response = requests.get(f"{self.base_url}/whisper/status", headers=headers)
        assert response.status_code == 401
    
    def test_file_upload_validation(self):
        """Test file upload validation"""
        if not self.token:
            self.test_authentication_flow()
        
        headers = {"Authorization": f"Bearer {self.token}"}
        
        # Test with no file
        response = requests.post(
            f"{self.base_url}/whisper/transcribe",
            data={'model': 'tiny'},
            headers=headers
        )
        assert response.status_code == 422
        
        # Test with invalid file type
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as temp_file:
            temp_file.write(b"This is not an audio file")
            temp_file_path = temp_file.name
        
        try:
            with open(temp_file_path, 'rb') as text_file:
                files = {'file': text_file}
                data = {'model': 'tiny'}
                
                response = requests.post(
                    f"{self.base_url}/whisper/transcribe",
                    files=files,
                    data=data,
                    headers=headers
                )
            
            assert response.status_code in [400, 415, 422]
        finally:
            os.unlink(temp_file_path)
    
    def test_model_validation(self):
        """Test model parameter validation"""
        if not self.token:
            self.test_authentication_flow()
        
        headers = {"Authorization": f"Bearer {self.token}"}
        audio_data = self._create_test_audio()
        
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            temp_file.write(audio_data)
            temp_file_path = temp_file.name
        
        try:
            with open(temp_file_path, 'rb') as audio_file:
                files = {'file': audio_file}
                data = {'model': 'invalid_model'}
                
                response = requests.post(
                    f"{self.base_url}/whisper/transcribe",
                    files=files,
                    data=data,
                    headers=headers
                )
            
            assert response.status_code in [400, 422]
        finally:
            os.unlink(temp_file_path)
    
    def _create_test_audio(self):
        """Create minimal WAV file for testing"""
        # Minimal WAV header (44 bytes) + some audio data
        wav_header = (
            b'RIFF'
            b'\x24\x08\x00\x00'  # File size - 8
            b'WAVE'
            b'fmt '
            b'\x10\x00\x00\x00'  # Subchunk1Size
            b'\x01\x00'          # AudioFormat (PCM)
            b'\x01\x00'          # NumChannels (mono)
            b'\x44\xAC\x00\x00'  # SampleRate (44100)
            b'\x88\x58\x01\x00'  # ByteRate
            b'\x02\x00'          # BlockAlign
            b'\x10\x00'          # BitsPerSample
            b'data'
            b'\x00\x08\x00\x00'  # Subchunk2Size
        )
        
        # Add some silence (2048 bytes of zeros for ~0.02 seconds at 44.1kHz)
        audio_data = b'\x00' * 2048
        
        return wav_header + audio_data


class TestAPIWorkflow:
    """Test complete API workflow scenarios"""
    
    @pytest.fixture(autouse=True)
    def setup(self):
        """Setup test configuration"""
        self.base_url = os.getenv("TEST_BASE_URL", "http://localhost:8000")
        self.username = os.getenv("TEST_USERNAME", "testuser")
        self.password = os.getenv("TEST_PASSWORD", "testpassword")
        
        if not all([self.username, self.password]):
            pytest.skip("Test credentials not provided")
    
    def test_complete_workflow(self):
        """Test complete transcription workflow"""
        # Step 1: Authenticate
        auth_response = requests.post(
            f"{self.base_url}/auth/token",
            data={"username": self.username, "password": self.password},
            headers={"Content-Type": "application/x-www-form-urlencoded"}
        )
        assert auth_response.status_code == 200
        token = auth_response.json()["access_token"]
        
        headers = {"Authorization": f"Bearer {token}"}
        
        # Step 2: Check status
        status_response = requests.get(f"{self.base_url}/whisper/status", headers=headers)
        assert status_response.status_code == 200
        
        # Step 3: Check balance
        balance_response = requests.get(f"{self.base_url}/billing/balance", headers=headers)
        assert balance_response.status_code == 200
        initial_balance = balance_response.json()["balance"]
        
        # Step 4: Transcribe (if we have credits)
        if initial_balance > 0:
            audio_data = self._create_test_audio()
            
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
                temp_file.write(audio_data)
                temp_file_path = temp_file.name
            
            try:
                with open(temp_file_path, 'rb') as audio_file:
                    files = {'file': audio_file}
                    data = {'model': 'tiny', 'language': 'auto'}
                    
                    transcribe_response = requests.post(
                        f"{self.base_url}/whisper/transcribe",
                        files=files,
                        data=data,
                        headers=headers,
                        timeout=60
                    )
                
                # Should either succeed or fail gracefully
                assert transcribe_response.status_code in [200, 400, 402, 413, 415, 422]
                
                # Step 5: Check balance again (should be reduced if successful)
                if transcribe_response.status_code == 200:
                    final_balance_response = requests.get(f"{self.base_url}/billing/balance", headers=headers)
                    assert final_balance_response.status_code == 200
                    final_balance = final_balance_response.json()["balance"]
                    assert final_balance <= initial_balance
                    
            finally:
                os.unlink(temp_file_path)
    
    def _create_test_audio(self):
        """Create minimal WAV file for testing"""
        # Same as above
        wav_header = (
            b'RIFF'
            b'\x24\x08\x00\x00'
            b'WAVE'
            b'fmt '
            b'\x10\x00\x00\x00'
            b'\x01\x00'
            b'\x01\x00'
            b'\x44\xAC\x00\x00'
            b'\x88\x58\x01\x00'
            b'\x02\x00'
            b'\x10\x00'
            b'data'
            b'\x00\x08\x00\x00'
        )
        
        audio_data = b'\x00' * 2048
        return wav_header + audio_data


if __name__ == "__main__":
    pytest.main([__file__])
