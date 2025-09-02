# -------------------------
# Configuration
# -------------------------
$BASE_URL = "http://174.91.231.60:40185"
$USERNAME = "testuser"
$PASSWORD = "testpassword"
$MODEL_SIZE = "large-v2"

$AUDIO_FILES = @(
  "../test.wav",
  "../test2.wav",
  "../test.wav",
  "../test2.wav"
)

# -------------------------
# 1️⃣ Get auth token
# -------------------------
Write-Host "[INFO] Requesting token..."
$resp = curl.exe -s -X POST "$BASE_URL/auth/token" `
  -H "Content-Type: application/x-www-form-urlencoded" `
  -d "username=$USERNAME&password=$PASSWORD"

$TOKEN = ($resp | ConvertFrom-Json).access_token

if (-not $TOKEN) {
    Write-Host "[ERROR] Failed to get token"
    exit 1
}

Write-Host "[INFO] Got token: $TOKEN"

# -------------------------
# 2️⃣ Transcribe files
# -------------------------
foreach ($file in $AUDIO_FILES) {
    Write-Host "[INFO] Transcribing $file ..."
    $response = curl.exe -s -X POST "$BASE_URL/whisper/transcribe?model_size=$MODEL_SIZE&language=bn" `
        -H "Authorization: Bearer $TOKEN" `
        -F "file=@$file;type=audio/wav"

    Write-Host "[RESULT] $file => $response"
}

# -------------------------
# 3️⃣ Check status
# -------------------------
Write-Host "[INFO] Checking status..."
$status = curl.exe -s -X GET "$BASE_URL/whisper/status" -H "Authorization: Bearer $TOKEN"
Write-Host "[STATUS] $status"
