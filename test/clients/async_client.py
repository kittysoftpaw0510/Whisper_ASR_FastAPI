#!/usr/bin/env python3
"""
Async Test Client for Shobdo.ai API

High-performance async client for testing concurrent API usage.

Usage:
    # Set environment variables
    export TEST_BASE_URL="https://api.shobdo.ai:3751"
    export TEST_USERNAME="your_username"
    export TEST_PASSWORD="your_password"

    # Run the client
    python async_client.py
"""

import asyncio
import aiohttp
import aiofiles
import os
import sys
import time
import json
from typing import List, Dict, Any, Optional
from pathlib import Path

class AsyncShobdoClient:
    """Async client for testing Shobdo.ai API"""

    def __init__(self, base_url: str = None):
        self.base_url = (base_url or os.getenv("TEST_BASE_URL", "https://api.shobdo.ai:3751")).rstrip('/')
        self.token: Optional[str] = None
        self.session: Optional[aiohttp.ClientSession] = None
    
    async def authenticate(self, username: str, password: str) -> str:
        """Get authentication token"""
        async with aiohttp.ClientSession() as session:
            payload = {"username": username, "password": password}
            async with session.post(
                f"{self.base_url}/auth/token",
                data=payload,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            ) as resp:
                data = await resp.json()
                self.token = data["access_token"]
                print(f"✅ Token acquired: {self.token[:20]}...")
                return self.token
    
    async def transcribe_file(self, session: aiohttp.ClientSession, 
                            file_path: str, model_size: str = "large-v2", 
                            language: str = "bn") -> Dict[str, Any]:
        """Transcribe a single audio file"""
        if not self.token:
            raise ValueError("Not authenticated. Call authenticate() first.")
        
        headers = {"Authorization": f"Bearer {self.token}"}
        
        with open(file_path, "rb") as f:
            data = aiohttp.FormData()
            data.add_field("file", f, filename=os.path.basename(file_path), 
                          content_type="audio/wav")
            
            url = f"{self.base_url}/whisper/transcribe?model_size={model_size}&language={language}"
            
            async with session.post(url, headers=headers, data=data) as resp:
                result = await resp.json()
                print(f"📝 Transcribed [{file_path}]: {str(result)[:100]}...")
                return result
    
    async def get_status(self, session: aiohttp.ClientSession) -> Dict[str, Any]:
        """Get API status"""
        if not self.token:
            raise ValueError("Not authenticated. Call authenticate() first.")
        
        headers = {"Authorization": f"Bearer {self.token}"}
        async with session.get(f"{self.base_url}/whisper/status", headers=headers) as resp:
            status = await resp.json()
            print(f"📊 Status: {status}")
            return status
    
    async def transcribe_multiple(self, file_paths: List[str], 
                                model_size: str = "large-v2", 
                                language: str = "bn") -> List[Dict[str, Any]]:
        """Transcribe multiple files concurrently"""
        async with aiohttp.ClientSession() as session:
            tasks = [
                self.transcribe_file(session, file_path, model_size, language)
                for file_path in file_paths
            ]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            # Check for exceptions
            for i, result in enumerate(results):
                if isinstance(result, Exception):
                    print(f"❌ Error transcribing {file_paths[i]}: {result}")
            
            return [r for r in results if not isinstance(r, Exception)]


async def run_load_test():
    """Run a load test with multiple files"""
    # Configuration
    USERNAME = "testuser"
    PASSWORD = "testpassword"
    MODEL_SIZE = "large-v2"
    
    # Test files (ensure these exist)
    audio_files = [
        "../test.wav",
        "../test2.wav",
    ] * 10  # Duplicate for load testing
    
    # Filter existing files
    existing_files = [f for f in audio_files if os.path.exists(f)]
    if not existing_files:
        print("❌ No test audio files found. Please add test.wav and test2.wav")
        return
    
    print(f"🚀 Starting load test with {len(existing_files)} files")
    
    client = AsyncShobdoClient()
    
    try:
        # Authenticate
        await client.authenticate(USERNAME, PASSWORD)
        
        # Run transcriptions
        start_time = asyncio.get_event_loop().time()
        results = await client.transcribe_multiple(existing_files, MODEL_SIZE)
        end_time = asyncio.get_event_loop().time()
        
        # Results
        print(f"✅ Completed {len(results)} transcriptions in {end_time - start_time:.2f}s")
        print(f"📊 Average time per file: {(end_time - start_time) / len(results):.2f}s")
        
        # Get final status
        async with aiohttp.ClientSession() as session:
            await client.get_status(session)
            
    except Exception as e:
        print(f"❌ Load test failed: {e}")


if __name__ == "__main__":
    asyncio.run(run_load_test())