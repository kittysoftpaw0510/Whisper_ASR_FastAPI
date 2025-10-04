#!/bin/bash

# Shobdo.ai API - Comprehensive Curl Examples
# This script demonstrates how to use the Shobdo.ai API with curl commands
#
# Usage:
#   # Set environment variables
#   export SHOBDO_USERNAME="your_username"
#   export SHOBDO_PASSWORD="your_password"
#   export SHOBDO_BASE_URL="https://api.shobdo.ai:3751"  # Optional
#
#   # Run the script
#   bash curl_examples.sh path/to/audio.wav

# Configuration from environment variables with defaults
BASE_URL="${SHOBDO_BASE_URL:-https://api.shobdo.ai:3751}"
USERNAME="${SHOBDO_USERNAME}"
PASSWORD="${SHOBDO_PASSWORD}"
EMAIL="${SHOBDO_EMAIL:-test@example.com}"

# Get audio file from command line argument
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

echo "🎤 Shobdo.ai API - Comprehensive Curl Examples"
echo "=============================================="
echo "Base URL: $BASE_URL"
echo "Audio file: $AUDIO_FILE"
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored output
print_step() {
    echo -e "\n${BLUE}$1${NC}"
}

print_success() {
    echo -e "${GREEN}✅ $1${NC}"
}

print_error() {
    echo -e "${RED}❌ $1${NC}"
}

print_info() {
    echo -e "${YELLOW}ℹ️ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠️ $1${NC}"
}

# Function to check curl response
check_response() {
    local response="$1"
    local expected_status="$2"
    local description="$3"

    if echo "$response" | grep -q "HTTP.*$expected_status"; then
        print_success "$description successful"
        return 0
    else
        print_error "$description failed"
        echo "Response: $response"
        return 1
    fi
}

# Step 1: Health Check
print_step "1. Health Check"
print_info "Testing API connectivity..."
echo "Command: curl -s -w \"HTTP %{http_code}\" -X GET \"$BASE_URL/\""

response=$(curl -s -w "HTTP %{http_code}" -X GET "$BASE_URL/")
if check_response "$response" "200" "Health check"; then
    echo "API Response: $(echo "$response" | sed 's/HTTP [0-9]*//')"
else
    print_error "Cannot connect to API. Please check the BASE_URL."
    exit 1
fi

# Step 2: Register User (Optional)
print_step "2. Register New User (Optional)"
print_info "Attempting to register user (may fail if user already exists)..."
echo "Command: curl -s -w \"HTTP %{http_code}\" -X POST \"$BASE_URL/auth/register\" \\"
echo "  -H \"Content-Type: application/json\" \\"
echo "  -d '{\"username\": \"$USERNAME\", \"password\": \"$PASSWORD\", \"email\": \"$EMAIL\"}'"

register_response=$(curl -s -w "HTTP %{http_code}" -X POST "$BASE_URL/auth/register" \
  -H "Content-Type: application/json" \
  -d "{\"username\": \"$USERNAME\", \"password\": \"$PASSWORD\", \"email\": \"$EMAIL\"}")

if echo "$register_response" | grep -q "HTTP.*201"; then
    print_success "User registered successfully"
elif echo "$register_response" | grep -q "HTTP.*400"; then
    print_warning "User may already exist (this is normal)"
else
    print_warning "Registration response: $register_response"
fi

# Step 3: Login and Get Token
print_step "3. Login and Get Access Token"
print_info "Authenticating with username and password..."
echo "Command: curl -s -w \"HTTP %{http_code}\" -X POST \"$BASE_URL/auth/token\" \\"
echo "  -H \"Content-Type: application/x-www-form-urlencoded\" \\"
echo "  -d \"username=$USERNAME&password=$PASSWORD\""

token_response=$(curl -s -w "HTTP %{http_code}" -X POST "$BASE_URL/auth/token" \
  -H "Content-Type: application/x-www-form-urlencoded" \
  -d "username=$USERNAME&password=$PASSWORD")

if echo "$token_response" | grep -q "HTTP.*200"; then
    # Extract token from response (remove HTTP status)
    json_response=$(echo "$token_response" | sed 's/HTTP [0-9]*//')
    TOKEN=$(echo "$json_response" | grep -o '"access_token":"[^"]*' | cut -d'"' -f4)

    if [[ -n "$TOKEN" ]]; then
        print_success "Authentication successful"
        print_info "Token: ${TOKEN:0:20}..."
    else
        print_error "Failed to extract token from response"
        echo "Response: $json_response"
        exit 1
    fi
else
    print_error "Authentication failed"
    echo "Response: $token_response"
    exit 1
fi
        echo "Response: $token_response"
        exit 1
    fi
else
    print_error "Login failed"
    exit 1
fi

# Step 4: Check API Status
print_step "4. Check API Status"
echo "curl -X GET \"$BASE_URL/whisper/status\" \\"
echo "  -H \"Authorization: Bearer \$TOKEN\""

status_response=$(curl -s -X GET "$BASE_URL/whisper/status" \
  -H "Authorization: Bearer $TOKEN")

if [[ $? -eq 0 ]]; then
    print_success "Status check successful"
    echo "Response: $status_response"
else
    print_error "Status check failed"
fi

# Step 5: Check Credit Balance
print_step "5. Check Credit Balance"
echo "curl -X GET \"$BASE_URL/billing/balance\" \\"
echo "  -H \"Authorization: Bearer \$TOKEN\""

balance_response=$(curl -s -X GET "$BASE_URL/billing/balance" \
  -H "Authorization: Bearer $TOKEN")

if [[ $? -eq 0 ]]; then
    print_success "Balance check successful"
    echo "Response: $balance_response"
else
    print_error "Balance check failed"
fi

# Step 6: Get Pricing Information
print_step "6. Get Pricing Information"
echo "curl -X GET \"$BASE_URL/billing/pricing\""

pricing_response=$(curl -s -X GET "$BASE_URL/billing/pricing")

if [[ $? -eq 0 ]]; then
    print_success "Pricing information retrieved"
    echo "Response: $pricing_response"
else
    print_error "Failed to get pricing information"
fi

# Step 7: Estimate Transcription Cost
print_step "7. Estimate Transcription Cost"
echo "curl -X POST \"$BASE_URL/billing/credits/estimate\" \\"
echo "  -H \"Authorization: Bearer \$TOKEN\" \\"
echo "  -H \"Content-Type: application/json\" \\"
echo "  -d '{\"file_size_mb\": 5.0, \"model_size\": \"medium\"}'"

estimate_response=$(curl -s -X POST "$BASE_URL/billing/credits/estimate" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"file_size_mb": 5.0, "model_size": "medium"}')

if [[ $? -eq 0 ]]; then
    print_success "Cost estimation successful"
    echo "Response: $estimate_response"
else
    print_error "Cost estimation failed"
fi

# Step 8: Transcribe Audio File (if file exists)
print_step "8. Transcribe Audio File"
if [[ -f "$AUDIO_FILE" ]]; then
    echo "curl -X POST \"$BASE_URL/whisper/transcribe\" \\"
    echo "  -H \"Authorization: Bearer \$TOKEN\" \\"
    echo "  -F \"file=@$AUDIO_FILE\" \\"
    echo "  -F \"model_size=small\" \\"
    echo "  -F \"language=en\""
    
    transcribe_response=$(curl -s -X POST "$BASE_URL/whisper/transcribe" \
      -H "Authorization: Bearer $TOKEN" \
      -F "file=@$AUDIO_FILE" \
      -F "model_size=small" \
      -F "language=en")
    
    if [[ $? -eq 0 ]]; then
        print_success "Transcription request sent"
        echo "Response: $transcribe_response"
    else
        print_error "Transcription failed"
    fi
else
    print_info "Audio file '$AUDIO_FILE' not found. Skipping transcription test."
    print_info "To test transcription, place an audio file named '$AUDIO_FILE' in this directory."
fi

# Step 9: Get Usage Summary
print_step "9. Get Usage Summary"
echo "curl -X GET \"$BASE_URL/billing/usage/summary\" \\"
echo "  -H \"Authorization: Bearer \$TOKEN\""

usage_summary_response=$(curl -s -X GET "$BASE_URL/billing/usage/summary" \
  -H "Authorization: Bearer $TOKEN")

if [[ $? -eq 0 ]]; then
    print_success "Usage summary retrieved"
    echo "Response: $usage_summary_response"
else
    print_error "Failed to get usage summary"
fi

# Step 10: Get Usage Records
print_step "10. Get Usage Records"
echo "curl -X GET \"$BASE_URL/billing/usage/records?limit=5&offset=0\" \\"
echo "  -H \"Authorization: Bearer \$TOKEN\""

usage_records_response=$(curl -s -X GET "$BASE_URL/billing/usage/records?limit=5&offset=0" \
  -H "Authorization: Bearer $TOKEN")

if [[ $? -eq 0 ]]; then
    print_success "Usage records retrieved"
    echo "Response: $usage_records_response"
else
    print_error "Failed to get usage records"
fi

# Step 11: Get Billing History
print_step "11. Get Billing History"
echo "curl -X GET \"$BASE_URL/billing/history?days=30&limit=10\" \\"
echo "  -H \"Authorization: Bearer \$TOKEN\""

billing_history_response=$(curl -s -X GET "$BASE_URL/billing/history?days=30&limit=10" \
  -H "Authorization: Bearer $TOKEN")

if [[ $? -eq 0 ]]; then
    print_success "Billing history retrieved"
    echo "Response: $billing_history_response"
else
    print_error "Failed to get billing history"
fi

print_step "🎉 All examples completed!"
echo ""
print_info "Tips:"
echo "  - Save your token securely (expires in 60 minutes)"
echo "  - Check your credit balance before large transcriptions"
echo "  - Use appropriate model sizes for your needs"
echo "  - Monitor your usage with the billing endpoints"
echo ""
print_info "For more information, see the documentation:"
echo "  - docs/API_DOCUMENTATION.md"
echo "  - docs/USER_GUIDE.md"
echo "  - docs/QUICK_REFERENCE.md"
