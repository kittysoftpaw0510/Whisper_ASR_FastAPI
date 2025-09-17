# Tests

Simple tests for the Shobdo.ai API.

## Quick Start

1. **Set credentials:**
   ```bash
   export TEST_USERNAME="your_username"
   export TEST_PASSWORD="your_password"
   ```

2. **Run tests:**
   ```bash
   # Simple test
   bash test/scripts/run_all_tests.sh

   # Or with pytest
   pytest test/integration/
   ```

## Files

- `integration/test_api_endpoints.py` - Basic API tests
- `integration/test_evaluation_en.py` - Model evaluation
- `clients/sync_client.py` - Test client
- `scripts/run_all_tests.sh` - Run all tests

That's it! Simple testing.