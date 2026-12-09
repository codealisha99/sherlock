"""Session token issuance and verification."""

import hashlib
import time
from typing import Optional

from config import TOKEN_TTL_SECONDS


class TokenService:
    def __init__(self, ttl_seconds: int = TOKEN_TTL_SECONDS):
        self.ttl_seconds = ttl_seconds
        self._tokens: dict[str, tuple[str, float]] = {}

    def issue_token(self, user_id: str) -> str:
        raw = f"{user_id}:{time.time()}"
        token = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        self._tokens[token] = (user_id, time.time() + self.ttl_seconds)
        return token

    def verify_token(self, token: str) -> Optional[str]:
        entry = self._tokens.get(token)
        if entry is None:
            return None
        user_id, expires_at = entry
        if time.time() > expires_at:
            self._tokens.pop(token, None)
            return None
        return user_id
