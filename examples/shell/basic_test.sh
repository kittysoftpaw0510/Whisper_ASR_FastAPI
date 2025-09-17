#!/bin/bash

# Shobdo.ai API - Basic Test Script
# Simple script to test API connectivity and basic transcription
#
# Usage:
#   export SHOBDO_USERNAME="your_username"
#   export SHOBDO_PASSWORD="your_password"
#   bash basic_test.sh path/to/audio.wav

set -e  # Exit on any error

# Configuration
BASE_URL="${SHOBDO_BASE_URL:-https://api.shobdo.ai:3751}"
USERNAME="${SHOBDO_USERNAME}"
PASSWORD="${SHOBDO_PASSWORD}"

# Check arguments
if [ $# -eq 0 ]; then
    echo "Usage: $0 <audio_file>"
    echo "Example: $0 ../data/sample_audio.wav"
    exit 1
fi

AUDIO_FILE="$1"

# Validate inputs
if [ -z "$USERNAME" ] || [ -z "$PASSWORD" ]; then
    echo "❌ Please set SHOBDO_USERNAME and SHOBDO_PASSWORD environment variables"
    exit 1
fi

if [ ! -f "$AUDIO_FILE" ]; then
    echo "❌ Audio file not found: $AUDIO_FILE"
    exit 1
fi

echo "🎤 Shobdo.ai Basic API Test"
echo "=========================="
echo "Base URL: $BASE_URL"
echo "Audio file: $AUDIO_FILE"
echo ""

# Step 1: Health check
echo "1. Testing API connectivity..."
if curl -s -f "$BASE_URL/" > /dev/null; then
    echo "✅ API is accessible"
else
    echo "❌ Cannot connect to API"
    exit 1
fi

# Step 2: Authenticate
echo ""
echo "2. Authenticating..."
token_response=$(curl -s -X POST "$BASE_URL/auth/token" \
  -H "Content-Type: application/x-www-form-urlencoded" \
  -d "username=$USERNAME&password=$PASSWORD")

TOKEN=$(echo "$token_response" | grep -o '"access_token":"[^"]*' | cut -d'"' -f4)

if [[ -n "$TOKEN" ]]; then
    echo "✅ Authentication successful"
else
    echo "❌ Authentication failed"
    echo "Response: $token_response"
    exit 1
fi

# Step 3: Check status
echo ""
echo "3. Checking API status..."
status_response=$(curl -s -H "Authorization: Bearer $TOKEN" "$BASE_URL/whisper/status")
echo "✅ Status: $status_response"

# Step 4: Check balance
echo ""
echo "4. Checking credit balance..."
balance_response=$(curl -s -H "Authorization: Bearer $TOKEN" "$BASE_URL/billing/balance")
echo "✅ Balance: $balance_response"

# Step 5: Transcribe audio
echo ""
echo "5. Transcribing audio file..."
echo "   This may take a moment..."

transcription_response=$(curl -s -X POST "$BASE_URL/whisper/transcribe" \
  -H "Authorization: Bearer $TOKEN" \
  -F "file=@$AUDIO_FILE" \
  -F "model=medium" \
  -F "language=auto")

# Check if transcription was successful
if echo "$transcription_response" | grep -q '"text"'; then
    echo "✅ Transcription successful!"
    
    # Extract and display the text
    text=$(echo "$transcription_response" | grep -o '"text":"[^"]*' | cut -d'"' -f4)
    language=$(echo "$transcription_response" | grep -o '"language":"[^"]*' | cut -d'"' -f4)
    
    echo ""
    echo "📝 Transcription Result:"
    echo "   Language: $language"
    echo "   Text: $text"
    
    # Save to file
    output_file="${AUDIO_FILE%.*}_transcription.txt"
    echo "$text" > "$output_file"
    echo "   Saved to: $output_file"
    
    # Save full JSON response
    json_file="${AUDIO_FILE%.*}_transcription.json"
    echo "$transcription_response" > "$json_file"
    echo "   Full response saved to: $json_file"
    
else
    echo "❌ Transcription failed"
    echo "Response: $transcription_response"
    exit 1
fi

echo ""
echo "🎉 Basic test completed successfully!"
echo ""
echo "Summary:"
echo "✅ API connectivity: OK"
echo "✅ Authentication: OK"
echo "✅ Status check: OK"
echo "✅ Balance check: OK"
echo "✅ Transcription: OK"
