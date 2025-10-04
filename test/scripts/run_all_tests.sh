#!/bin/bash

# Simple test runner for Shobdo.ai API
set -e

echo "🧪 Running Shobdo.ai Tests"
echo "========================="

# Check credentials
if [[ -z "$TEST_USERNAME" || -z "$TEST_PASSWORD" ]]; then
    echo "⚠️  Set TEST_USERNAME and TEST_PASSWORD environment variables"
    echo "   Some tests will be skipped"
fi

# Run tests
echo ""
echo "Running integration tests..."
if command -v pytest &> /dev/null; then
    pytest test/integration/ -v
else
    echo "pytest not found. Install with: pip install pytest"
    exit 1
fi

echo ""
echo "✅ Tests completed!"

