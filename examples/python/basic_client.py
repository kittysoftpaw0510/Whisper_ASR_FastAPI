#!/usr/bin/env python3
"""
Basic Shobdo.ai API Client Example

Simple example showing authentication and transcription.
Perfect for getting started with the API.

Requirements:
    pip install requests

Usage:
    # Set environment variables
    export SHOBDO_USERNAME="your_username"
    export SHOBDO_PASSWORD="your_password"

    # Run the example
    python basic_client.py path/to/audio.wav
"""
import requests
import os
import sys
from pathlib import Path

def main():
    # Configuration from environment variables
    BASE_URL = os.getenv("SHOBDO_BASE_URL", "https://api.shobdo.ai:3751")
    USERNAME = os.getenv("SHOBDO_USERNAME")
    PASSWORD = os.getenv("SHOBDO_PASSWORD")

    # Get audio file from command line argument
    if len(sys.argv) < 2:
        print("Usage: python basic_client.py <audio_file>")
        print("Example: python basic_client.py ../data/sample_audio.wav")
        sys.exit(1)

    AUDIO_FILE = sys.argv[1]

    # Validate inputs
    if not USERNAME or not PASSWORD:
        print("❌ Please set SHOBDO_USERNAME and SHOBDO_PASSWORD environment variables")
        sys.exit(1)

    if not Path(AUDIO_FILE).exists():
        print(f"❌ Audio file not found: {AUDIO_FILE}")
        sys.exit(1)

    print("🎤 Shobdo.ai Basic Client Example")
    print("=" * 40)
    print(f"Base URL: {BASE_URL}")
    print(f"Audio file: {AUDIO_FILE}")

    # Step 1: Login
    print("\n1. Authenticating...")
    try:
        response = requests.post(
            f"{BASE_URL}/auth/token",
            data={"username": USERNAME, "password": PASSWORD},
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=10
        )

        if response.status_code != 200:
            print(f"❌ Authentication failed: {response.text}")
            sys.exit(1)

    except requests.exceptions.RequestException as e:
        print(f"❌ Connection error: {e}")
        sys.exit(1)

    token = response.json()["access_token"]
    print("✅ Authenticated successfully!")

    # Step 2: Check status
    print("\n2. Checking API status...")
    headers = {"Authorization": f"Bearer {token}"}

    try:
        response = requests.get(f"{BASE_URL}/whisper/status", headers=headers, timeout=10)

        if response.status_code == 200:
            status = response.json()
            print(f"✅ API Status: {status.get('status', 'Unknown')}")
            print(f"   Available models: {', '.join(status.get('available_models', []))}")
        else:
            print(f"⚠️  Status check failed: {response.text}")

    except requests.exceptions.RequestException as e:
        print(f"⚠️  Status check error: {e}")

    # Step 3: Check credit balance
    print("\n3. Checking credit balance...")
    try:
        response = requests.get(f"{BASE_URL}/billing/balance", headers=headers, timeout=10)

        if response.status_code == 200:
            balance = response.json()
            print(f"✅ Credit balance: {balance.get('balance', 'Unknown')} credits")
        else:
            print(f"⚠️  Balance check failed: {response.text}")

    except requests.exceptions.RequestException as e:
        print(f"⚠️  Balance check error: {e}")

    # Step 4: Transcribe audio
    print(f"\n4. Transcribing audio file: {AUDIO_FILE}")

    try:
        with open(AUDIO_FILE, 'rb') as audio_file:
            files = {'file': audio_file}
            data = {
                'model': 'medium',  # You can change this to other available models
                'language': 'auto'  # Auto-detect language
            }

            response = requests.post(
                f"{BASE_URL}/whisper/transcribe",
                files=files,
                data=data,
                headers=headers,
                timeout=60  # Longer timeout for transcription
            )

        if response.status_code == 200:
            result = response.json()
            print("✅ Transcription completed!")
            print(f"   Text: {result.get('text', 'No text returned')}")
            print(f"   Language: {result.get('language', 'Unknown')}")
            print(f"   Duration: {result.get('duration', 'Unknown')} seconds")

            # Save result to file
            output_file = f"{Path(AUDIO_FILE).stem}_transcription.txt"
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(result.get('text', ''))
            print(f"   Saved to: {output_file}")

        else:
            print(f"❌ Transcription failed: {response.text}")

    except FileNotFoundError:
        print(f"❌ Audio file not found: {AUDIO_FILE}")
    except requests.exceptions.RequestException as e:
        print(f"❌ Transcription error: {e}")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")

    print("\n🎉 Example completed!")


if __name__ == "__main__":
    main()
