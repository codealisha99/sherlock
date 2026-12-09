"""Configuration settings for user_management fixture."""

import os

DATABASE_URL = os.getenv("USER_DB_URL", "sqlite:///users.db")
API_PORT = int(os.getenv("USER_API_PORT", "8081"))
TOKEN_TTL_SECONDS = int(os.getenv("TOKEN_TTL_SECONDS", "3600"))
HASH_ALGORITHM = "sha256"
