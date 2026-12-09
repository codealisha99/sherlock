"""User domain model."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class UserRecord:
    user_id: str
    email: str
    full_name: str
    password_hash: str
    is_active: bool = True
    role: str = "member"
    notes: Optional[str] = None
