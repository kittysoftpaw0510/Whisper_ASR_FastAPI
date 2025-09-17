#!/usr/bin/env python3
"""
Synchronous Test Client for Shobdo.ai API

Simple client for basic testing scenarios and sequential operations.

Usage:
    # Set environment variables
    export TEST_BASE_URL="https://api.shobdo.ai:3751"
    export TEST_USERNAME="your_username"
    export TEST_PASSWORD="your_password"

    # Run the client
    python sync_client.py
"""

import requests
import os
import sys
import time
import json
from typing import Dict, Any, List, Optional
from pathlib import Path

class SyncShobdoClient:
    """Synchronous client for testing Shobdo.ai API"""

    def __init__(self, base_url: str = None):
        self.base_url = (base_url or os.getenv("TEST_BASE_URL", "https://api.shobdo.ai:3751")).rstrip('/')
        self.token: Optional[str] = None
        self.session = requests.Session()
        self.session.timeout = 30
    
    def authenticate(self, username: str, password: str) -> str:
        """Get authentication token"""
        response = self.session.post(
            f"{self.base_url}/auth/token",
            data={"username": username, "password": password},
            headers={"Content-Type": "application/x-www-form-urlencoded"}
        )
        response.raise_for_status()
        
        data = response.json()
        self.token = data["access_token"]
        self.session.headers.update({"Authorization": f"Bearer {self.token}"})
        
        print(f"✅ Authenticated: {self.token[:20]}...")
        return self.token
    
    def transcribe_file(self, file_path: str, model_size: str = "medium", 
                       language: str = "en") -> Dict[str, Any]:
        """Transcribe a single audio file"""
        if not self.token:
            raise ValueError("Not authenticated. Call authenticate() first.")
        
        with open(file_path, 'rb') as f:
            files = {'file': (os.path.basename(file_path), f, 'audio/wav')}
            data = {'model_size': model_size, 'language': language}
            
            response = self.session.post(
                f"{self.base_url}/whisper/transcribe",
                files=files,
                data=data
            )
            response.raise_for_status()
            
            result = response.json()
            print(f"📝 Transcribed [{file_path}]: {str(result)[:100]}...")
            return result
    
    def get_status(self) -> Dict[str, Any]:
        """Get API status"""
        if not self.token:
            raise ValueError("Not authenticated. Call authenticate() first.")
        
        response = self.session.get(f"{self.base_url}/whisper/status")
        response.raise_for_status()
        
        status = response.json()
        print(f"📊 Status: {status}")
        return status
    
    def get_balance(self) -> Dict[str, Any]:
        """Get credit balance"""
        if not self.token:
            raise ValueError("Not authenticated. Call authenticate() first.")
        
        response = self.session.get(f"{self.base_url}/billing/balance")
        response.raise_for_status()
        
        balance = response.json()
        print(f"💰 Balance: {balance}")
        return balance


def run_basic_test():
    """Run basic functionality test"""
    # Configuration
    USERNAME = "testuser"
    PASSWORD = "testpassword"
    
    client = SyncShobdoClient()
    
    try:
        # Test authentication
        print("🔐 Testing authentication...")
        client.authenticate(USERNAME, PASSWORD)
        
        # Test status
        print("📊 Testing status endpoint...")
        client.get_status()
        
        # Test balance
        print("💰 Testing balance endpoint...")
        client.get_balance()
        
        # Test transcription if audio file exists
        test_file = "../test.wav"
        if os.path.exists(test_file):
            print(f"🎵 Testing transcription with {test_file}...")
            client.transcribe_file(test_file, model_size="small", language="en")
        else:
            print(f"⚠️ Test audio file {test_file} not found, skipping transcription test")
        
        print("✅ All tests passed!")
        
    except Exception as e:
        print(f"❌ Test failed: {e}")


if __name__ == "__main__":
    run_basic_test()