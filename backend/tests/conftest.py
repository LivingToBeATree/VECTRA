"""
Shared pytest configuration.

Provide a placeholder Gemini API key so the suite can import and validate
application settings on a clean checkout without a local .env file.
"""

import os

os.environ.setdefault("GEMINI_API_KEY", "test-gemini-api-key")
