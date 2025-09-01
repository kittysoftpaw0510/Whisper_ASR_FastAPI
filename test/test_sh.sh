#!/bin/bash
set -e  # stop on first error

# -------------------------
# Configuration
# -------------------------
BASE_URL="http://174.91.231.60:40185"
USERNAME="testuser"
PASSWORD="testpassword"
MODEL_SIZE="large-v2"

AUDIO_FILES=(
  "../test.wav"
  "../test2.wav"
  "../test.wav"
  "../test2.wav"
)

# -------------------------
# 1️⃣ Get auth token
# -------------------------
echo "[INFO] Requesting token..."
RESP=$(curl -s -X POST "$BASE_URL/auth/token" \
  -H "Content-Type: application/x-www-form-urlencoded" \
  -d "username=$USERNAME&password=$PASSWORD")

TOKEN=$(echo "$RESP" | jq -r '.access_token')

if [ "$TOKEN" == "null" ] || [ -z "$TOKEN" ]; then
  echo "[ERROR] Failed to get token"
  exit 1
fi

echo "[INFO] Got token: $TOKEN"

# -------------------------
# 2️⃣ Transcribe files
# -------------------------
for FILE in "${AUDIO_FILES[@]}"; do
  echo "[INFO] Transcribing $FILE ..."
  RESPONSE=$(curl -s -X POST "$BASE_URL/whisper/transcribe?model_size=$MODEL_SIZE&language=bn" \
    -H "Authorization: Bearer $TOKEN" \
    -F "file=@$FILE;type=audio/wav")

  echo "[RESULT] $FILE => $RESPONSE"
done

# -------------------------
# 3️⃣ Check status
# -------------------------
echo "[INFO] Checking status..."
STATUS=$(curl -s -X GET "$BASE_URL/whisper/status" \
  -H "Authorization: Bearer $TOKEN")
echo "[STATUS] $STATUS"
